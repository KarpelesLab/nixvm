//! Sockets nixvm itself serves inside the guest: a listening `AF_UNIX` socket
//! at a path in the guest's filesystem whose connections nixvm, not a guest
//! process, answers. The built-in Wayland display ([`crate::display`]) is
//! one: a guest client connects to `/tmp/wayland-0` like it would to a
//! compositor, and nixvm reads its requests and writes the events back.
//!
//! The host holds the listener and the server end (end 1) of every connected
//! [`Pair`] the way a guest fd would — one reference each, so the guest sees
//! a hangup when nixvm closes a connection and nixvm sees one when the last
//! guest fd on the client end closes. `SCM_RIGHTS` descriptors ride both ways
//! as [`ServedFd`]s, each owning the in-flight backing reference.
//!
//! Lock order: these take `vfs` and `net` (in that order), never while the
//! caller holds either.

use std::collections::VecDeque;

use super::{Addr, Kind, Pair, Sock, Ucred, unix_key};
use crate::abi::errno::Errno;
use crate::kernel::fd::{Fd, FileOffset};
use crate::kernel::{Kernel, err};

/// The mount namespace (and root) host-held sockets are named in: the VM's
/// first, which the guest's init starts in.
const HOST_NS: u32 = 0;

/// A file descriptor in flight between the guest and nixvm: received with a
/// message from a guest client, or made by nixvm to send to one. It owns one
/// backing reference, released by [`Kernel::served_drop_fd`] (or by sending it).
#[derive(Debug)]
pub struct ServedFd(pub(crate) Fd);

/// What [`Kernel::served_recv`] found on a connection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ServedRecv {
    /// Still connected (whatever was queued was appended).
    Open,
    /// Every guest fd on the client end is closed and nothing is left to read.
    Closed,
}

impl Kernel {
    /// Listen on `AF_UNIX` path `path` (absolute, in the guest's first mount
    /// namespace), making the socket's name there as `bind` would. Returns
    /// the listener's handle for [`Self::served_accept`].
    ///
    /// # Errors
    /// A negative errno: `EADDRINUSE` if `path` exists, or whatever creating
    /// a node there fails with.
    pub fn served_listen(&self, path: &str) -> Result<usize, i64> {
        self.listen_at(path, true)
    }

    /// A listening `AF_UNIX` socket at `path` (made as [`Self::served_listen`]
    /// makes its own) for a guest process to accept on: the descriptor a
    /// server started with `-listenfd` (Xwayland) is handed. Connections
    /// queue on it from the moment it exists, so clients can connect before
    /// the server runs.
    ///
    /// # Errors
    /// As [`Self::served_listen`].
    pub fn served_listen_fd(&self, path: &str) -> Result<ServedFd, i64> {
        let idx = self.listen_at(path, false)?;
        Ok(ServedFd(Fd::Socket { sock: idx, end: 0 }))
    }

    /// A connected stream socket pair between nixvm and a guest process:
    /// nixvm's end as a connection handle (for [`Self::served_recv`],
    /// [`Self::served_send`] and [`Self::served_close`], like an accepted
    /// one), and the guest's end as a descriptor to hand it — a server's
    /// connection to nixvm made before it starts (Xwayland's `-wm` and
    /// `WAYLAND_SOCKET`).
    pub fn served_socketpair(&self) -> (usize, ServedFd) {
        let mut net = self.net.lock().unwrap();
        let idx = net.socks.len();
        net.socks
            .push(Sock::new(0, super::AF_UNIX, Kind::Pair(Pair::new()), false));
        (idx, ServedFd(Fd::Socket { sock: idx, end: 0 }))
    }

    /// Start the first process with `fd` open as descriptor `n` (without
    /// `FD_CLOEXEC`), before [`Kernel::run`]: what a server it starts
    /// inherits (see [`Self::served_listen_fd`]).
    pub fn served_seed_fd(&mut self, n: i32, fd: ServedFd) {
        if let Some(old) = self.seed.fds.insert(n, fd.0) {
            self.served_drop_fd(ServedFd(old));
        }
    }

    /// Make the listener at `path`: its socket's index, holding the one
    /// reference a new socket starts with.
    fn listen_at(&self, path: &str, nonblock: bool) -> Result<usize, i64> {
        let (key, file) = {
            let mut vfs = self.vfs.lock().unwrap();
            vfs.enter(HOST_NS, "/");
            if vfs.stat(path).is_some() {
                return Err(err(Errno::EADDRINUSE));
            }
            vfs.mknod(path, 0o140_777)
                .map_err(|e| -i64::from(e.raw_os_error().unwrap_or(Errno::EIO.0)))?;
            let key = unix_key(0, path, Some(&vfs.socket_identity(path).0));
            (key, vfs.identity(path))
        };
        let mut net = self.net.lock().unwrap();
        let idx = net.socks.len();
        let mut listener = Sock::new(
            0,
            super::AF_UNIX,
            Kind::Listener {
                addr: Some(Addr::Unix(path.to_string())),
                backlog: VecDeque::new(),
                cred: Ucred::default(),
            },
            nonblock,
        );
        listener.unix_bound_key = Some(key.clone());
        listener.unix_file = Some(file);
        net.socks.push(listener);
        net.listeners.insert(key, vec![idx]);
        Ok(idx)
    }

    /// The next connection waiting on host listener `listener`, as a handle
    /// for [`Self::served_recv`]/[`Self::served_send`]/[`Self::served_close`].
    pub fn served_accept(&self, listener: usize) -> Option<usize> {
        let mut net = self.net.lock().unwrap();
        let Kind::Listener { backlog, .. } = &mut net.socks.get_mut(listener)?.kind else {
            return None;
        };
        backlog.pop_front()
    }

    /// Move everything queued toward nixvm on connection `conn` into `out`,
    /// and the descriptors that came with it into `fds`, in order.
    pub fn served_recv(
        &self,
        conn: usize,
        out: &mut Vec<u8>,
        fds: &mut Vec<ServedFd>,
    ) -> ServedRecv {
        let mut net = self.net.lock().unwrap();
        let Some(Kind::Pair(p)) = net.socks.get_mut(conn).map(|s| &mut s.kind) else {
            return ServedRecv::Closed;
        };
        let n = p.to[1].len();
        let mut got = Vec::new();
        if n > 0 {
            out.extend(p.to[1].drain(..));
            got = p.scm_take(1, n);
        }
        let closed = p.refs[0] == 0 || p.shut_wr[0];
        let p_empty = p.to[1].is_empty();
        net.dequeued(&got);
        fds.extend(got.into_iter().map(ServedFd));
        if n > 0 {
            // The writer may have been waiting for room.
            net.note_event(conn);
        }
        if closed && p_empty {
            ServedRecv::Closed
        } else {
            ServedRecv::Open
        }
    }

    /// Queue `data` toward the guest client on connection `conn`, with `fds`
    /// riding its first byte. `false` (dropping `fds`) if the client is gone.
    pub fn served_send(&self, conn: usize, data: &[u8], fds: Vec<ServedFd>) -> bool {
        let mut net = self.net.lock().unwrap();
        let Some(Kind::Pair(p)) = net.socks.get_mut(conn).map(|s| &mut s.kind) else {
            drop(net);
            for f in fds {
                self.served_drop_fd(f);
            }
            return false;
        };
        if p.refs[0] == 0 || p.shut_rd[0] {
            drop(net);
            for f in fds {
                self.served_drop_fd(f);
            }
            return false;
        }
        let fds: Vec<Fd> = fds.into_iter().map(|f| f.0).collect();
        if !fds.is_empty() {
            let pos = p.to[0].len();
            p.scm[0].push_back((pos, fds.clone()));
        }
        p.to[0].extend(data);
        net.hold_inflight(&fds);
        net.bump_edge(conn);
        true
    }

    /// How many bytes [`Self::served_send`] queued toward the client on
    /// connection `conn` that it hasn't read yet (they are host memory: a
    /// service decides how much of it a client that doesn't read is worth).
    pub fn served_queued(&self, conn: usize) -> usize {
        let net = self.net.lock().unwrap();
        match net.socks.get(conn).map(|s| &s.kind) {
            Some(Kind::Pair(p)) => p.to[0].len(),
            _ => 0,
        }
    }

    /// Close nixvm's end of connection `conn`: the client reads EOF.
    pub fn served_close(&self, conn: usize) {
        let mut net = self.net.lock().unwrap();
        // Whatever the client sent that nixvm never read goes with it.
        let dropped = match net.socks.get_mut(conn).map(|s| &mut s.kind) {
            Some(Kind::Pair(p)) => {
                let n = p.to[1].len();
                p.to[1].clear();
                p.scm_take(1, n)
            }
            _ => Vec::new(),
        };
        self.release_queued(&mut net, &dropped);
        net.bump(&Fd::Socket { sock: conn, end: 1 }, false);
        self.release_orphans(&mut net);
    }

    /// Release descriptor `fd` (what its holder's `close` would do).
    #[allow(clippy::needless_pass_by_value)] // consumes the reference it owns
    pub fn served_drop_fd(&self, fd: ServedFd) {
        let mut net = self.net.lock().unwrap();
        self.scm_ref(&mut net, &fd.0, false);
    }

    /// The size of the file `fd` is open on, if it is a regular file (or
    /// memfd) — what a shared-memory pool a client passed can be read up to.
    pub fn served_file_size(&self, fd: &ServedFd) -> Option<u64> {
        let Fd::File { path, .. } = &fd.0 else {
            return None;
        };
        let mut vfs = self.vfs.lock().unwrap();
        vfs.enter(HOST_NS, "/");
        vfs.stat(&path.get()).map(|a| a.size)
    }

    /// Read the file `fd` is open on at `off` into `buf`, as the guest's
    /// mappings of it see it (a shared mapping's stores included). Returns
    /// how many bytes were read; short at end of file, 0 if `fd` isn't a file.
    pub fn served_file_read(&self, fd: &ServedFd, off: u64, buf: &mut [u8]) -> usize {
        let Fd::File { path, .. } = &fd.0 else {
            return 0;
        };
        let mut vfs = self.vfs.lock().unwrap();
        vfs.enter(HOST_NS, "/");
        // A memfd's (and /dev/shm file's) contents are its pages.
        if let Some(id) = vfs.page_id(&path.get())
            && let Some(obj) = self.shm.obj(id)
        {
            return obj.read(off, buf);
        }
        let mut got = 0;
        while got < buf.len() {
            match vfs.read_at(&path.get(), off + got as u64, &mut buf[got..]) {
                Ok(k) if k > 0 => got += k,
                _ => break,
            }
        }
        self.pc_after_read(&mut vfs, &path.get(), off, &mut buf[..got]);
        got
    }

    /// The GPU resource behind `fd` if it is a dma-buf exported from this
    /// VM's render node (a buffer a client rendered and shared), with the
    /// buffer's size in bytes. The resource lives at least as long as `fd`.
    #[cfg(feature = "gpu")]
    pub fn served_gpu_resource(&self, fd: &ServedFd) -> Option<(u32, u64)> {
        let Fd::DmaBuf(b) = &fd.0 else {
            return None;
        };
        let dev = self.gpu.get()?;
        b.device().same(dev).then(|| (b.resource(), b.size()))
    }

    /// A read-only descriptor on the guest file at `path` (absolute, in the
    /// guest's first mount namespace), for sending to a client: a keymap
    /// nixvm wrote into the guest's filesystem, say.
    pub fn served_open_file(&self, path: &str) -> Option<ServedFd> {
        let mut vfs = self.vfs.lock().unwrap();
        vfs.enter(HOST_NS, "/");
        vfs.stat(path)?;
        Some(ServedFd(Fd::File {
            path: vfs.open_path(path),
            offset: FileOffset::new(0),
            readable: true,
            writable: false,
        }))
    }

    /// Write `data` to a new file at `path` (absolute, in the guest's first
    /// mount namespace; replaced if it exists), mode `mode`: what nixvm hands
    /// its clients by [`Self::served_open_file`], like a keyboard keymap.
    ///
    /// # Errors
    /// A negative errno from creating or writing the file.
    pub fn served_write_file(&self, path: &str, data: &[u8], mode: u32) -> Result<(), i64> {
        let errno = |e: std::io::Error| -i64::from(e.raw_os_error().unwrap_or(Errno::EIO.0));
        let mut vfs = self.vfs.lock().unwrap();
        vfs.enter(HOST_NS, "/");
        if vfs.stat(path).is_some() {
            // (A client may have the last one open still.)
            self.unlink_keep_open(&mut vfs, path).map_err(errno)?;
        }
        vfs.create(path, mode).map_err(errno)?;
        let mut off = 0;
        while off < data.len() {
            match vfs.write_at(path, off as u64, &data[off..]) {
                Ok(0) => return Err(err(Errno::EIO)),
                Ok(k) => off += k,
                Err(e) => return Err(errno(e)),
            }
        }
        Ok(())
    }

    /// Bumps once per socket event in the VM: when it hasn't moved, no host
    /// connection has anything new to read.
    #[must_use]
    pub fn io_events(&self) -> u64 {
        self.io_events.load(std::sync::atomic::Ordering::Relaxed)
    }
}

/// The most one [`Kernel::served_pipe_read`] moves.
const SERVED_PIPE_CHUNK: usize = 1 << 16;

impl Kernel {
    /// A new pipe for nixvm to trade data with a guest client through: its
    /// read end and its write end, one reference each. nixvm keeps one end
    /// ([`Self::served_pipe_read`]/[`Self::served_pipe_write`]) and sends
    /// the other to the client, the way a Wayland compositor hands a
    /// clipboard owner the pipe to write its data into.
    pub fn served_pipe(&self) -> (ServedFd, ServedFd) {
        let mut pipes = self.pipes.lock().unwrap();
        let idx = pipes.len();
        let mut pipe = crate::kernel::Pipe::new(crate::kernel::PIPE_DEFAULT_CAPACITY, false, None);
        pipe.readers = 1;
        pipe.writers = 1;
        pipes.push(pipe);
        (
            ServedFd(Fd::PipeRead(idx, None)),
            ServedFd(Fd::PipeWrite(idx, None)),
        )
    }

    /// Move what the pipe `fd` (a read end) holds onto `out`, at most
    /// `max` bytes past what `out` already has. `Some(true)` once the pipe
    /// is empty and every write end is closed (end of file), `Some(false)`
    /// while more may come, `None` if `fd` is no pipe's read end.
    pub fn served_pipe_read(&self, fd: &ServedFd, out: &mut Vec<u8>, max: usize) -> Option<bool> {
        let Fd::PipeRead(i, _) = &fd.0 else {
            return None;
        };
        let mut pipes = self.pipes.lock().unwrap();
        let p = pipes.get_mut(*i)?;
        let n = p
            .buf
            .len()
            .min(max.saturating_sub(out.len()))
            .min(SERVED_PIPE_CHUNK);
        if n > 0 {
            out.extend(p.buf.drain(..n));
        }
        let eof = p.buf.is_empty() && p.writers == 0;
        drop(pipes);
        if n > 0 {
            // A writer waiting for room may go on.
            self.served_wake();
        }
        Some(eof)
    }

    /// Write as much of `data` into the pipe `fd` (a write end) as it has
    /// room for, without waiting: how many bytes went in, `None` if no one
    /// reads the pipe any more or `fd` is no pipe's write end.
    pub fn served_pipe_write(&self, fd: &ServedFd, data: &[u8]) -> Option<usize> {
        let i = fd.0.pipe_out()?;
        let mut pipes = self.pipes.lock().unwrap();
        let p = pipes.get_mut(i)?;
        if p.readers == 0 {
            return None;
        }
        let n = p.capacity.saturating_sub(p.buf.len()).min(data.len());
        if n > 0 {
            p.push(data[..n].iter().copied());
        }
        drop(pipes);
        if n > 0 {
            self.served_wake();
        }
        Some(n)
    }

    /// Release `fd` as [`Self::served_drop_fd`] does, and wake the guest's
    /// waiters on it: a reader of a pipe whose write end this was sees its
    /// end of file.
    pub fn served_close_fd(&self, fd: ServedFd) {
        self.served_drop_fd(fd);
        self.served_wake();
    }

    /// Have the guest's waiting tasks look again: something they may wait
    /// on changed from the host's side.
    fn served_wake(&self) {
        self.io_events
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}
