//! Sockets for Darwin tasks: BSD's calls on the VM's own socket layer
//! ([`crate::kernel::net`]), which a Linux guest's sockets are too — the
//! same namespaces, the same loopback inside the VM, the same embedder
//! policy on anything that leaves it. Nothing here opens a socket of its
//! own; each call rewrites its arguments into Linux's layout in the
//! thread's scratch area, runs the Linux call, and rewrites what comes
//! back:
//!
//! - addresses ([`sockaddr`](super::sockaddr): the length byte, `AF_INET6`
//!   30, `sockaddr_un`'s 104 bytes);
//! - `msghdr` (48 bytes, 32-bit `msg_iovlen` and `msg_controllen`) and
//!   control messages (a 12-byte header aligned to 4; `SCM_RIGHTS` alone);
//! - `MSG_*`, `SOL_SOCKET` and every option number
//!   ([`sockopt`](super::sockopt));
//! - what BSD does differently: an accepted socket inherits the
//!   listener's `O_NONBLOCK` and `SO_NOSIGPIPE`, an address written back
//!   is cut to the caller's buffer and its length says so, `SO_LINGER`
//!   counts ticks, a timeout's `timeval` has 32-bit microseconds, and
//!   `SO_NOSIGPIPE` (not a per-call flag) keeps `SIGPIPE` away.
//!
//! What a VM has no meaning for is refused the way XNU refuses what it
//! wasn't built with, and noted in the unsupported ledger: the address
//! families beyond `AF_UNIX`/`AF_INET`/`AF_INET6` (`EAFNOSUPPORT`), raw
//! and ICMP sockets (`EPROTONOSUPPORT`, `EPERM` without privilege),
//! options and flags [`sockopt`](super::sockopt) doesn't know
//! (`ENOPROTOOPT`, `EINVAL`), a `connectx` that names a source or sends
//! data (`EINVAL`), and `necp_*`, the nexus and channel calls and the
//! rest of the Network framework's kernel interface (`ENOSYS`, from the
//! table's default).
//!
//! The calls' numbers and argument lists are XNU's `syscalls.master`;
//! their semantics its `uipc_syscalls.c` and `uipc_socket.c`, as facts.

use super::bsd::int;
use super::sockaddr::{self, af};
use super::sockopt::{self, Opt, linux, lmsg};
use super::{Call, Post, is_err};
use crate::abi::arch::Sysno;
use crate::abi::errno::Errno;
use crate::darwin::abi::{self, sys};
use crate::kernel::{Fd, Kernel, ServiceCtx, err};
use crate::vcpu::{GuestMemory, Vcpu};

// Calls `crate::darwin::abi::sys` doesn't name.
const SETLOGIN: u64 = 50;
const CONNECTX: u64 = 447;
const DISCONNECTX: u64 = 448;
const RECVMSG_X: u64 = 480;
const SENDMSG_X: u64 = 481;

// Where a call's Linux-layout arguments go in the scratch area.
/// An address ([`sockaddr::ROOM`] bytes).
const ADDR: u64 = 0;
/// Its length, in and out.
const ADDR_LEN: u64 = 0x80;
/// An option's length, in and out.
const OPT_LEN: u64 = 0x90;
/// A Linux `msghdr`.
const MSG: u64 = 0xc0;
/// An option's value.
const OPT: u64 = 0x200;
const OPT_ROOM: usize = 0x400;
/// Control messages.
const CTL: u64 = super::SCRATCH_BIG;
const CTL_ROOM: usize = 0x4000;

/// The most control data a send carries (XNU's `MCLBYTES`).
const CTL_MAX: usize = 2048;
/// The most `iovec`s in a message (`UIO_MAXIOV`).
const IOV_MAX: i32 = 1024;
/// A Linux `msghdr`'s size.
const LINUX_MSG: usize = 56;
/// `struct msghdr_x`: a `msghdr` and `msg_datalen`.
const MSG_X: u64 = 56;

// Linux errnos `Errno` doesn't name.
const EPROTONOSUPPORT: Errno = Errno(93);
const ENOTCONN: Errno = Errno(107);
const ECONNREFUSED: Errno = Errno(111);
/// Where a connected `AF_UNIX` socket end keeps the path it connected to
/// ([`PEER_NAME`]) or was reached at ([`OWN_NAME`]), as a Linux address:
/// names no option has.
const PEER_NAME: u64 = 1 << 32;
const OWN_NAME: u64 = 1 << 32 | 1;

/// A socket call with nothing to convert but its error.
const PLAIN: Post = Post::Sock(After::Plain);

/// Darwin's socket types.
const SOCK_STREAM: u64 = 1;
const SOCK_DGRAM: u64 = 2;
const SOCK_RAW: u64 = 3;

/// `SO_LINGER`, the name its ticks are kept under.
const SO_LINGER: u64 = 0x80;

/// The longest login name with its terminator (`MAXLOGNAME`).
const MAXLOGNAME: usize = 255;

/// What a socket call's result still needs once its Linux call has
/// succeeded ([`Post::Sock`]). `scratch` is the thread's scratch area.
#[derive(Debug, Clone, Copy)]
pub(in crate::kernel) enum After {
    /// `accept`: the new socket takes the listener's (`fd`) `O_NONBLOCK`
    /// and `SO_NOSIGPIPE`, and the peer's address goes to `user`.
    Accept {
        fd: u64,
        scratch: u64,
        user: u64,
        lenp: u64,
        cap: u32,
    },
    /// `recvfrom`: the sender's address (Linux's, at `scratch`) for `user`.
    From {
        scratch: u64,
        user: u64,
        lenp: u64,
        cap: u32,
    },
    /// `recvfrom` on a stream: it names no sender, so the length at `lenp`
    /// reads 0.
    NoName { lenp: u64 },
    /// `recvmsg`: the Linux `msghdr` at `scratch` back into the caller's.
    Msg { scratch: u64, out: MsgOut },
    /// Nothing but the error numbers: a socket call's `EOPNOTSUPP` is
    /// Darwin's 102, which Linux's one number for it and `ENOTSUP` can't
    /// say.
    Plain,
    /// `connectx`: connected — nothing was sent (`len`), and the
    /// connection's ID (`cid`) is the only one a socket here has.
    Connectx { len: u64, cid: u64 },
}

/// Where a received message's address and control data go.
#[derive(Debug, Clone, Copy)]
pub(in crate::kernel) struct MsgOut {
    /// The caller's `msghdr`.
    msg: u64,
    name: u64,
    name_cap: u32,
    control: u64,
    control_cap: u32,
}

/// What Darwin tasks' sockets share across the VM.
#[derive(Debug, Default)]
pub(in crate::kernel) struct Shared {
    /// Sessions' login names (`setlogin`), by session ID.
    logins: std::sync::Mutex<std::collections::HashMap<i32, Vec<u8>>>,
    /// The name-resolution service's connections.
    pub(super) dns: super::dns::Service,
}

/// A Darwin `msghdr`, read.
struct MsgHdr {
    name: u64,
    namelen: u32,
    iov: u64,
    iovlen: i32,
    control: u64,
    controllen: u32,
}

fn read_msghdr(mem: &GuestMemory, at: u64) -> Result<MsgHdr, Errno> {
    let b = mem.read_vec(at, 48).map_err(|_| Errno::EFAULT)?;
    let q = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
    let w = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    let h = MsgHdr {
        name: q(0),
        namelen: w(8),
        iov: q(16),
        iovlen: w(24) as i32,
        control: q(32),
        controllen: w(40),
    };
    if h.iovlen <= 0 || h.iovlen > IOV_MAX {
        return Err(Errno::EMSGSIZE);
    }
    Ok(h)
}

/// Write a Linux `msghdr` at `at`.
fn put_linux_msg(
    mem: &mut GuestMemory,
    at: u64,
    name: (u64, u32),
    iov: (u64, u64),
    control: (u64, u64),
) -> Result<(), Errno> {
    let mut b = [0u8; LINUX_MSG];
    b[0..8].copy_from_slice(&name.0.to_le_bytes());
    b[8..12].copy_from_slice(&name.1.to_le_bytes());
    b[16..24].copy_from_slice(&iov.0.to_le_bytes());
    b[24..32].copy_from_slice(&iov.1.to_le_bytes());
    b[32..40].copy_from_slice(&control.0.to_le_bytes());
    b[40..48].copy_from_slice(&control.1.to_le_bytes());
    mem.write(at, &b).map_err(|_| Errno::EFAULT)
}

/// The address the Linux call left at `scratch`, Darwin's way, into the
/// `cap` bytes at `user`; the length written goes to `lenp` (XNU stores
/// what it copied, not what there was).
fn name_out(mem: &mut GuestMemory, scratch: u64, user: u64, lenp: u64, cap: u32) -> bool {
    let Ok(n) = mem.read_u32(scratch + ADDR_LEN) else {
        return false;
    };
    let Ok(l) = mem.read_vec(scratch + ADDR, (n as usize).min(sockaddr::ROOM)) else {
        return false;
    };
    let d = sockaddr::from_linux(&l);
    let n = d.len().min(cap as usize);
    mem.write(user, &d[..n]).is_ok() && mem.write(lenp, &(n as u32).to_le_bytes()).is_ok()
}

/// Finish a `recvmsg`: `(msg_namelen, msg_controllen, msg_flags)` written
/// to the caller's header, its address and control data converted.
fn msg_out(mem: &mut GuestMemory, scratch: u64, o: MsgOut) -> bool {
    let Ok(l) = mem.read_vec(scratch + MSG, LINUX_MSG) else {
        return false;
    };
    let namelen = u32::from_le_bytes(l[8..12].try_into().unwrap()) as usize;
    let controllen = u64::from_le_bytes(l[40..48].try_into().unwrap()) as usize;
    let mut flags =
        sockopt::msg_flags_from_linux(u64::from(u32::from_le_bytes(l[48..52].try_into().unwrap())));
    let mut named = 0u32;
    if o.name != 0 {
        let Ok(a) = mem.read_vec(scratch + ADDR, namelen.min(sockaddr::ROOM)) else {
            return false;
        };
        let d = sockaddr::from_linux(&a);
        let n = d.len().min(o.name_cap as usize);
        if mem.write(o.name, &d[..n]).is_err() {
            return false;
        }
        named = n as u32;
    }
    let mut controlled = 0u32;
    if o.control != 0 {
        let Ok(c) = mem.read_vec(scratch + CTL, controllen.min(CTL_ROOM)) else {
            return false;
        };
        let (d, cut) = sockopt::control_from_linux(&c, o.control_cap as usize);
        if cut {
            flags |= sockopt::msg::CTRUNC as u32;
        }
        if mem.write(o.control, &d).is_err() {
            return false;
        }
        controlled = d.len() as u32;
    }
    mem.write(o.msg + 8, &named.to_le_bytes()).is_ok()
        && mem.write(o.msg + 40, &controlled.to_le_bytes()).is_ok()
        && mem.write(o.msg + 44, &flags.to_le_bytes()).is_ok()
}

/// Whether Darwin makes a `(type, protocol)` socket in a family (`unix`:
/// `AF_UNIX`, else an Internet one), as `socreate` decides: `Err` with
/// the error and whether it is something Darwin has and the VM doesn't.
#[allow(clippy::match_same_arms)] // a table: one arm per case of `socreate`
fn socket_kind(unix: bool, ty: u64, proto: u64, root: bool) -> Result<(), (Errno, bool)> {
    const TCP: u64 = 6;
    const UDP: u64 = 17;
    const ICMP: u64 = 1;
    const ICMPV6: u64 = 58;
    let no = Err((EPROTONOSUPPORT, false));
    match (unix, ty, proto) {
        (true, SOCK_STREAM | SOCK_DGRAM, 0) => Ok(()),
        (true, ..) => no,
        (false, SOCK_STREAM, 0 | TCP) | (false, SOCK_DGRAM, 0 | UDP) => Ok(()),
        // The protocol exists, with the other type.
        (false, SOCK_STREAM, UDP) | (false, SOCK_DGRAM, TCP) => Err((Errno::EPROTOTYPE, false)),
        // Darwin's unprivileged ping sockets hand back the IP header,
        // which the socket layer's don't have.
        (false, SOCK_DGRAM, ICMP | ICMPV6) => Err((EPROTONOSUPPORT, true)),
        (false, SOCK_RAW, _) if !root => Err((Errno::EPERM, true)),
        (false, SOCK_RAW, _) => Err((EPROTONOSUPPORT, true)),
        _ => no,
    }
}

/// A `struct xucred` for a peer's `uid` and `gid`: version 0, one group.
fn xucred(uid: u32, gid: u32) -> Vec<u8> {
    let mut x = vec![0u8; 76];
    x[4..8].copy_from_slice(&uid.to_le_bytes());
    x[8..10].copy_from_slice(&1u16.to_le_bytes());
    x[12..16].copy_from_slice(&gid.to_le_bytes());
    x
}

fn int_of(raw: &[u8]) -> Option<i32> {
    Some(i32::from_le_bytes(raw.get(..4)?.try_into().ok()?))
}

impl Kernel {
    /// The socket calls (and `getlogin`/`setlogin`): `None` for another.
    pub(super) fn darwin_socket_call(
        &self,
        cx: &mut ServiceCtx,
        nr: u64,
        a: [u64; 8],
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Option<Call> {
        let fd = int(a[0]);
        Some(match nr {
            sys::SOCKET => self.darwin_socket(cx, a),
            sys::SOCKETPAIR => Self::darwin_socketpair(a),
            sys::BIND => self.darwin_to_address(cx, Sysno::Bind, a, vcpu, mem),
            sys::CONNECT | sys::CONNECT_NOCANCEL => {
                self.darwin_to_address(cx, Sysno::Connect, a, vcpu, mem)
            }
            sys::LISTEN => Call::linux(Sysno::Listen, [fd, int(a[1]), 0, 0, 0, 0], PLAIN),
            sys::ACCEPT | sys::ACCEPT_NOCANCEL => self.darwin_accept(cx, a, vcpu, mem),
            sys::GETSOCKNAME => self.darwin_sock_name(cx, Sysno::Getsockname, a, vcpu, mem),
            sys::GETPEERNAME => self.darwin_sock_name(cx, Sysno::Getpeername, a, vcpu, mem),
            sys::SHUTDOWN => Call::linux(Sysno::Shutdown, [fd, int(a[1]), 0, 0, 0, 0], PLAIN),
            sys::SENDTO | sys::SENDTO_NOCANCEL => self.darwin_sendto(cx, a, vcpu, mem),
            sys::RECVFROM | sys::RECVFROM_NOCANCEL => self.darwin_recvfrom(cx, a, vcpu, mem),
            sys::SENDMSG | sys::SENDMSG_NOCANCEL => self.darwin_sendmsg(cx, a, vcpu, mem),
            sys::RECVMSG | sys::RECVMSG_NOCANCEL => self.darwin_recvmsg(cx, a, vcpu, mem),
            SENDMSG_X => self.darwin_msg_x(cx, a, true, vcpu, mem),
            RECVMSG_X => self.darwin_msg_x(cx, a, false, vcpu, mem),
            sys::SETSOCKOPT => self.darwin_setsockopt(cx, a, vcpu, mem),
            sys::GETSOCKOPT => self.darwin_getsockopt(cx, a, vcpu, mem),
            CONNECTX => self.darwin_connectx(cx, a, vcpu, mem),
            DISCONNECTX => self.darwin_disconnectx(cx, a, vcpu, mem),
            sys::GETLOGIN => self.darwin_getlogin(cx, a, mem),
            SETLOGIN => self.darwin_setlogin(cx, a, mem),
            _ => return None,
        })
    }

    /// Finish a socket call ([`Post::Sock`]): `(x0, x1, error?)`.
    pub(super) fn darwin_sock_after(
        &self,
        cx: &ServiceCtx,
        after: After,
        ret: i64,
        mem: &mut GuestMemory,
    ) -> (u64, u64, bool) {
        let efault = (abi::errno::EFAULT, 0, true);
        match after {
            After::Plain => (ret as u64, 0, false),
            After::Accept {
                fd,
                scratch,
                user,
                lenp,
                cap,
            } => {
                self.darwin_inherit(cx, fd, ret as u64);
                if user != 0 && !name_out(mem, scratch, user, lenp, cap) {
                    return efault;
                }
                (ret as u64, 0, false)
            }
            After::From {
                scratch,
                user,
                lenp,
                cap,
            } => {
                if !name_out(mem, scratch, user, lenp, cap) {
                    return efault;
                }
                (ret as u64, 0, false)
            }
            After::NoName { lenp } => {
                if mem.write(lenp, &0u32.to_le_bytes()).is_err() {
                    return efault;
                }
                (ret as u64, 0, false)
            }
            After::Msg { scratch, out } => {
                if !msg_out(mem, scratch, out) {
                    return efault;
                }
                (ret as u64, 0, false)
            }
            After::Connectx { len, cid } => {
                if (len != 0 && mem.write_u64(len, 0).is_err())
                    || (cid != 0 && mem.write(cid, &1u32.to_le_bytes()).is_err())
                {
                    return efault;
                }
                (0, 0, false)
            }
        }
    }

    /// The socket slot and end `fd` names: `EBADF` for no descriptor,
    /// `ENOTSOCK` for another kind.
    fn darwin_sock_of(cx: &ServiceCtx, fd: u64) -> Result<(usize, usize), Errno> {
        match cx.cur.fds.get(fd as i32) {
            Some(Fd::Socket { sock, end }) => Ok((*sock, *end)),
            Some(_) => Err(Errno::ENOTSOCK),
            None => Err(Errno::EBADF),
        }
    }

    /// Whether `fd` is a socket with `SO_NOSIGPIPE` set.
    fn darwin_sock_quiet(&self, cx: &ServiceCtx, fd: u64) -> bool {
        let Ok((sock, end)) = Self::darwin_sock_of(cx, fd) else {
            return false;
        };
        let net = self.net.lock().unwrap();
        net.darwin_value(sock, end, sockopt::SO_NOSIGPIPE).is_some()
    }

    /// Whether `fd` is a datagram socket.
    fn darwin_is_dgram(&self, cx: &ServiceCtx, fd: u64) -> bool {
        let Ok((sock, end)) = Self::darwin_sock_of(cx, fd) else {
            return false;
        };
        let mut net = self.net.lock().unwrap();
        self.darwin_sock_state(&mut net, sock, end)
            .is_some_and(|st| st.dgram)
    }

    /// An accepted socket (`new`) takes its listener's (`fd`) `O_NONBLOCK`
    /// and `SO_NOSIGPIPE`, as BSD's do.
    fn darwin_inherit(&self, cx: &ServiceCtx, fd: u64, new: u64) {
        let (Ok((ls, le)), Ok((ns, ne))) =
            (Self::darwin_sock_of(cx, fd), Self::darwin_sock_of(cx, new))
        else {
            return;
        };
        let mut net = self.net.lock().unwrap();
        if net.is_nonblock(ls, le) {
            net.set_nonblock(ns, ne, true);
        }
        let quiet = net
            .darwin_value(ls, le, sockopt::SO_NOSIGPIPE)
            .map(<[u8]>::to_vec);
        net.darwin_set_value(ns, ne, sockopt::SO_NOSIGPIPE, quiet);
    }

    /// `write`/`writev` on a socket with `SO_NOSIGPIPE`: the send that
    /// raises no signal (`None`: an ordinary write).
    pub(super) fn darwin_quiet_write(
        &self,
        cx: &mut ServiceCtx,
        a: [u64; 8],
        vectored: bool,
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Option<Call> {
        let fd = int(a[0]);
        if !matches!(cx.cur.fds.get(fd as i32), Some(Fd::Socket { .. }))
            || !self.darwin_sock_quiet(cx, fd)
        {
            return None;
        }
        if !vectored {
            let args = [fd, a[1], a[2], lmsg::NOSIGNAL, 0, 0];
            return Some(Call::linux(Sysno::Sendto, args, PLAIN));
        }
        let s = self.darwin_scratch(cx, vcpu, mem)?;
        if let Err(e) = put_linux_msg(mem, s + MSG, (0, 0), (a[1], int(a[2])), (0, 0)) {
            return Some(Call::fail(e));
        }
        let args = [fd, s + MSG, lmsg::NOSIGNAL, 0, 0, 0];
        Some(Call::linux(Sysno::Sendmsg, args, PLAIN))
    }

    /// `fcntl(F_SETNOSIGPIPE)` (73) and `F_GETNOSIGPIPE` (74) on a socket:
    /// `SO_NOSIGPIPE` by another name (`None`: not a socket).
    pub(super) fn darwin_fcntl_nosigpipe(
        &self,
        cx: &ServiceCtx,
        fd: u64,
        cmd: u64,
        arg: u64,
    ) -> Option<Call> {
        let (sock, end) = Self::darwin_sock_of(cx, fd).ok()?;
        let mut net = self.net.lock().unwrap();
        if cmd == 74 {
            let on = net.darwin_value(sock, end, sockopt::SO_NOSIGPIPE).is_some();
            return Some(Call::done(i64::from(on), PLAIN));
        }
        let v = (arg as u32 != 0).then(|| vec![1]);
        net.darwin_set_value(sock, end, sockopt::SO_NOSIGPIPE, v);
        Some(Call::done(0, PLAIN))
    }

    /// `socket(domain, type, protocol)`.
    fn darwin_socket(&self, cx: &ServiceCtx, a: [u64; 8]) -> Call {
        let (domain, ty, proto) = (a[0] & 0xffff_ffff, a[1] & 0xffff_ffff, a[2] & 0xffff_ffff);
        let Some(family) = sockaddr::family_to_linux(domain) else {
            // A family XNU has (`AF_ROUTE`, `AF_SYSTEM`, `AF_NDRV`…) that
            // a VM doesn't.
            if (1..af::MAX).contains(&domain) {
                self.note_unsupported("Darwin socket domain", domain);
            }
            return Call::fail(Errno::EAFNOSUPPORT);
        };
        let unix = family == sockaddr::LINUX_UNIX;
        if let Err((e, noted)) = socket_kind(unix, ty, proto, cx.cur.creds.euid == 0) {
            if noted {
                self.note_unsupported("Darwin socket type", ty << 16 | proto);
            }
            return Call::fail(e);
        }
        let args = [u64::from(family), ty, proto, 0, 0, 0];
        Call::linux(Sysno::Socket, args, PLAIN)
    }

    /// `socketpair(domain, type, protocol, sv)`: `AF_UNIX`'s alone, as on
    /// Darwin.
    fn darwin_socketpair(a: [u64; 8]) -> Call {
        let (domain, ty, proto) = (a[0] & 0xffff_ffff, a[1] & 0xffff_ffff, a[2] & 0xffff_ffff);
        match sockaddr::family_to_linux(domain) {
            Some(sockaddr::LINUX_UNIX) => {}
            Some(_) => return Call::done(err(Errno::EOPNOTSUPP), PLAIN),
            None => return Call::fail(Errno::EAFNOSUPPORT),
        }
        if let Err((e, _)) = socket_kind(true, ty, proto, false) {
            return Call::fail(e);
        }
        let args = [u64::from(sockaddr::LINUX_UNIX), ty, 0, a[3], 0, 0];
        Call::linux(Sysno::Socketpair, args, PLAIN)
    }

    /// The Darwin address of `len` bytes at `addr`, Linux's at `at` in
    /// scratch: its length there.
    fn darwin_put_address(
        mem: &mut GuestMemory,
        addr: u64,
        len: u64,
        at: u64,
    ) -> Result<u64, Errno> {
        let len = len & 0xffff_ffff;
        if len > 255 {
            return Err(Errno::ENAMETOOLONG);
        }
        let raw = mem
            .read_vec(addr, len as usize)
            .map_err(|_| Errno::EFAULT)?;
        let l = sockaddr::to_linux(&raw)?;
        mem.write(at, &l).map_err(|_| Errno::EFAULT)?;
        Ok(l.len() as u64)
    }

    /// The Linux `AF_UNIX` address at `at`, if it names a path: the family
    /// and the path, without what follows it.
    fn darwin_unix_path(mem: &GuestMemory, at: u64, len: u64) -> Option<Vec<u8>> {
        let raw = mem
            .read_vec(at, len.min(sockaddr::ROOM as u64) as usize)
            .ok()?;
        let path = raw.get(2..)?.split(|&b| b == 0).next()?;
        (raw[..2] == sockaddr::LINUX_UNIX.to_le_bytes() && !path.is_empty())
            .then(|| raw[..2 + path.len()].to_vec())
    }

    /// `bind`/`connect(fd, addr, len)`.
    fn darwin_to_address(
        &self,
        cx: &mut ServiceCtx,
        sysno: Sysno,
        a: [u64; 8],
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        let Some(s) = self.darwin_scratch(cx, vcpu, mem) else {
            return Call::fail(Errno::ENOMEM);
        };
        match Self::darwin_put_address(mem, a[1], a[2], s + ADDR) {
            // A path: the pair it makes keeps no name, so the two ends
            // remember it here (`getpeername`, an accepted socket's
            // `getsockname`). The resolver daemon's path nixvm answers at
            // itself when nobody in the guest listens there.
            Ok(len)
                if sysno == Sysno::Connect
                    && Self::darwin_unix_path(mem, s + ADDR, len).is_some() =>
            {
                if let Some(denied) = self.darwin_denied(cx, sysno, mem) {
                    return denied;
                }
                let fd = int(a[0]);
                let r = self.darwin_sys(cx, sysno, [fd, s + ADDR, len, 0, 0, 0], vcpu, mem);
                let Some(name) = Self::darwin_unix_path(mem, s + ADDR, len) else {
                    return Call::done(r, PLAIN);
                };
                let nobody = r == -i64::from(Errno::ENOENT.0) || r == -i64::from(ECONNREFUSED.0);
                let resolver = name.get(2..).is_some_and(|p| p == super::dns::PATH);
                let served = nobody
                    && resolver
                    && matches!(Self::darwin_sock_of(cx, fd), Ok((sock, 0)) if self.darwin_dns_connect(cx, sock));
                if (r == 0 || served)
                    && let Ok((sock, end)) = Self::darwin_sock_of(cx, fd)
                {
                    let mut net = self.net.lock().unwrap();
                    net.darwin_set_value(sock, end, PEER_NAME, Some(name.clone()));
                    net.darwin_set_value(sock, 1 - end, OWN_NAME, Some(name));
                }
                Call::done(if served { 0 } else { r }, PLAIN)
            }
            Ok(len) => Call::linux(sysno, [int(a[0]), s + ADDR, len, 0, 0, 0], PLAIN),
            // An error in the address still comes after one in the
            // descriptor.
            Err(e) => Call::fail(Self::darwin_sock_of(cx, int(a[0])).err().unwrap_or(e)),
        }
    }

    /// The length a caller gives for an address to be written (`*lenp`,
    /// when it wants one).
    fn darwin_name_cap(mem: &GuestMemory, user: u64, lenp: u64) -> Result<u32, Errno> {
        if user == 0 {
            return Ok(0);
        }
        let cap = mem.read_u32(lenp).map_err(|_| Errno::EFAULT)?;
        if (cap as i32) < 0 {
            return Err(Errno::EINVAL);
        }
        Ok(cap)
    }

    /// `accept(fd, addr, lenp)`.
    fn darwin_accept(
        &self,
        cx: &mut ServiceCtx,
        a: [u64; 8],
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        let Some(s) = self.darwin_scratch(cx, vcpu, mem) else {
            return Call::fail(Errno::ENOMEM);
        };
        let cap = match Self::darwin_name_cap(mem, a[1], a[2]) {
            Ok(c) => c,
            Err(e) => return Call::fail(e),
        };
        if mem
            .write(s + ADDR_LEN, &(sockaddr::ROOM as u32).to_le_bytes())
            .is_err()
        {
            return Call::fail(Errno::EFAULT);
        }
        let fd = int(a[0]);
        let after = After::Accept {
            fd,
            scratch: s,
            user: a[1],
            lenp: a[2],
            cap,
        };
        let args = [fd, s + ADDR, s + ADDR_LEN, 0, 0, 0];
        Call::linux(Sysno::Accept4, args, Post::Sock(after))
    }

    /// `getsockname`/`getpeername(fd, addr, lenp)`.
    fn darwin_sock_name(
        &self,
        cx: &mut ServiceCtx,
        sysno: Sysno,
        a: [u64; 8],
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        if let Some(denied) = self.darwin_denied(cx, sysno, mem) {
            return denied;
        }
        let Some(s) = self.darwin_scratch(cx, vcpu, mem) else {
            return Call::fail(Errno::ENOMEM);
        };
        let room = (sockaddr::ROOM as u32).to_le_bytes();
        if mem.write(s + ADDR_LEN, &room).is_err() {
            return Call::fail(Errno::EFAULT);
        }
        let args = [int(a[0]), s + ADDR, s + ADDR_LEN, 0, 0, 0];
        let r = self.darwin_sys(cx, sysno, args, vcpu, mem);
        if is_err(r) {
            return Call::done(r, PLAIN);
        }
        // A connected `AF_UNIX` socket's path, which the pair doesn't keep.
        let which = if sysno == Sysno::Getpeername {
            PEER_NAME
        } else {
            OWN_NAME
        };
        let unnamed = mem.read_u32(s + ADDR_LEN).is_ok_and(|n| n <= 2)
            && mem
                .read_vec(s + ADDR, 2)
                .is_ok_and(|f| f == sockaddr::LINUX_UNIX.to_le_bytes());
        if unnamed && let Ok((sock, end)) = Self::darwin_sock_of(cx, int(a[0])) {
            let name = {
                let net = self.net.lock().unwrap();
                net.darwin_value(sock, end, which).map(<[u8]>::to_vec)
            };
            if let Some(name) = name
                && (mem.write(s + ADDR, &name).is_err()
                    || mem
                        .write(s + ADDR_LEN, &(name.len() as u32).to_le_bytes())
                        .is_err())
            {
                return Call::fail(Errno::EFAULT);
            }
        }
        let cap = match Self::darwin_name_cap(mem, a[1], a[2]) {
            Ok(c) => c,
            Err(e) => return Call::fail(e),
        };
        if a[1] == 0 || !name_out(mem, s, a[1], a[2], cap) {
            return Call::fail(Errno::EFAULT);
        }
        Call::done(0, PLAIN)
    }

    /// A send call's flags, Linux's: with `MSG_NOSIGNAL` for a socket
    /// that has `SO_NOSIGPIPE`.
    fn darwin_send_flags(&self, cx: &ServiceCtx, fd: u64, flags: u64) -> Result<u64, Errno> {
        match sockopt::send_flags(flags) {
            Ok(l) if self.darwin_sock_quiet(cx, fd) => Ok(l | lmsg::NOSIGNAL),
            Ok(l) => Ok(l),
            Err(left) => {
                self.note_unsupported("Darwin send flags", left);
                Err(Errno::EINVAL)
            }
        }
    }

    fn darwin_recv_flags(&self, flags: u64) -> Result<u64, Errno> {
        sockopt::recv_flags(flags).map_err(|left| {
            self.note_unsupported("Darwin recv flags", left);
            Errno::EINVAL
        })
    }

    /// `sendto(fd, buf, len, flags, to, tolen)`.
    fn darwin_sendto(
        &self,
        cx: &mut ServiceCtx,
        a: [u64; 8],
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        let fd = int(a[0]);
        let flags = match self.darwin_send_flags(cx, fd, a[3]) {
            Ok(f) => f,
            Err(e) => return Call::fail(e),
        };
        let mut to = (0, 0);
        if a[4] != 0 {
            let Some(s) = self.darwin_scratch(cx, vcpu, mem) else {
                return Call::fail(Errno::ENOMEM);
            };
            match Self::darwin_put_address(mem, a[4], a[5], s + ADDR) {
                Ok(len) => to = (s + ADDR, len),
                Err(e) => {
                    return Call::fail(Self::darwin_sock_of(cx, fd).err().unwrap_or(e));
                }
            }
        }
        let args = [fd, a[1], a[2], flags, to.0, to.1];
        Call::linux(Sysno::Sendto, args, PLAIN)
    }

    /// `recvfrom(fd, buf, len, flags, from, fromlenp)`.
    fn darwin_recvfrom(
        &self,
        cx: &mut ServiceCtx,
        a: [u64; 8],
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        let fd = int(a[0]);
        let flags = match self.darwin_recv_flags(a[3]) {
            Ok(f) => f,
            Err(e) => return Call::fail(e),
        };
        if a[4] == 0 {
            return Call::linux(Sysno::Recvfrom, [fd, a[1], a[2], flags, 0, 0], PLAIN);
        }
        // Only a datagram has a sender to name (XNU's streams return none).
        if !self.darwin_is_dgram(cx, fd) {
            let after = Post::Sock(After::NoName { lenp: a[5] });
            return Call::linux(Sysno::Recvfrom, [fd, a[1], a[2], flags, 0, 0], after);
        }
        let Some(s) = self.darwin_scratch(cx, vcpu, mem) else {
            return Call::fail(Errno::ENOMEM);
        };
        let cap = match Self::darwin_name_cap(mem, a[4], a[5]) {
            Ok(c) => c,
            Err(e) => return Call::fail(e),
        };
        let room = (sockaddr::ROOM as u32).to_le_bytes();
        if mem.write(s + ADDR_LEN, &room).is_err() {
            return Call::fail(Errno::EFAULT);
        }
        let after = After::From {
            scratch: s,
            user: a[4],
            lenp: a[5],
            cap,
        };
        let args = [fd, a[1], a[2], flags, s + ADDR, s + ADDR_LEN];
        Call::linux(Sysno::Recvfrom, args, Post::Sock(after))
    }

    /// The caller's `msghdr` at `msg` as a Linux one in scratch, for a
    /// send: its address and control messages converted.
    fn darwin_put_send_msg(&self, mem: &mut GuestMemory, s: u64, msg: u64) -> Result<(), Errno> {
        let h = read_msghdr(mem, msg)?;
        let mut name = (0, 0);
        if h.name != 0 && h.namelen != 0 {
            let len = Self::darwin_put_address(mem, h.name, u64::from(h.namelen), s + ADDR)?;
            name = (s + ADDR, len as u32);
        }
        let mut control = (0, 0);
        if h.control != 0 && h.controllen != 0 {
            let n = h.controllen as usize;
            if !(12..=CTL_MAX).contains(&n) {
                return Err(Errno::EINVAL);
            }
            let d = mem.read_vec(h.control, n).map_err(|_| Errno::EFAULT)?;
            let l = sockopt::control_to_linux(&d).map_err(|other| {
                if let Some((level, kind)) = other {
                    self.note_unsupported(
                        "Darwin control message",
                        u64::from(level) << 32 | u64::from(kind),
                    );
                }
                Errno::EINVAL
            })?;
            mem.write(s + CTL, &l).map_err(|_| Errno::EFAULT)?;
            control = (s + CTL, l.len() as u64);
        }
        put_linux_msg(mem, s + MSG, name, (h.iov, h.iovlen as u64), control)
    }

    /// The caller's `msghdr` at `msg` as a Linux one in scratch, for a
    /// receive: where its results go.
    fn darwin_put_recv_msg(
        mem: &mut GuestMemory,
        s: u64,
        msg: u64,
        dgram: bool,
    ) -> Result<MsgOut, Errno> {
        let mut h = read_msghdr(mem, msg)?;
        // Only a datagram has a sender to name.
        if !dgram {
            h.name = 0;
        }
        let name = if h.name == 0 {
            (0, 0)
        } else {
            (s + ADDR, sockaddr::ROOM as u32)
        };
        let room = sockopt::control_room(h.controllen as usize).min(CTL_ROOM);
        let control = if h.control == 0 || room == 0 {
            (0, 0)
        } else {
            (s + CTL, room as u64)
        };
        put_linux_msg(mem, s + MSG, name, (h.iov, h.iovlen as u64), control)?;
        Ok(MsgOut {
            msg,
            name: h.name,
            name_cap: h.namelen,
            control: h.control,
            control_cap: h.controllen,
        })
    }

    /// `sendmsg(fd, msg, flags)`.
    fn darwin_sendmsg(
        &self,
        cx: &mut ServiceCtx,
        a: [u64; 8],
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        let fd = int(a[0]);
        if let Err(e) = Self::darwin_sock_of(cx, fd) {
            return Call::fail(e);
        }
        let flags = match self.darwin_send_flags(cx, fd, a[2]) {
            Ok(f) => f,
            Err(e) => return Call::fail(e),
        };
        let Some(s) = self.darwin_scratch(cx, vcpu, mem) else {
            return Call::fail(Errno::ENOMEM);
        };
        if let Err(e) = self.darwin_put_send_msg(mem, s, a[1]) {
            return Call::fail(e);
        }
        Call::linux(Sysno::Sendmsg, [fd, s + MSG, flags, 0, 0, 0], PLAIN)
    }

    /// `recvmsg(fd, msg, flags)`.
    fn darwin_recvmsg(
        &self,
        cx: &mut ServiceCtx,
        a: [u64; 8],
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        let fd = int(a[0]);
        if let Err(e) = Self::darwin_sock_of(cx, fd) {
            return Call::fail(e);
        }
        let flags = match self.darwin_recv_flags(a[2]) {
            Ok(f) => f,
            Err(e) => return Call::fail(e),
        };
        let Some(s) = self.darwin_scratch(cx, vcpu, mem) else {
            return Call::fail(Errno::ENOMEM);
        };
        let dgram = self.darwin_is_dgram(cx, fd);
        let out = match Self::darwin_put_recv_msg(mem, s, a[1], dgram) {
            Ok(o) => o,
            Err(e) => return Call::fail(e),
        };
        let after = After::Msg { scratch: s, out };
        Call::linux(
            Sysno::Recvmsg,
            [fd, s + MSG, flags, 0, 0, 0],
            Post::Sock(after),
        )
    }

    /// `sendmsg_x`/`recvmsg_x(fd, msgs, count, flags)`: `count` messages
    /// (`struct msghdr_x`) in one call, each one's byte count stored in its
    /// `msg_datalen`; how many went. Only the first waits.
    fn darwin_msg_x(
        &self,
        cx: &mut ServiceCtx,
        a: [u64; 8],
        send: bool,
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        let fd = int(a[0]);
        let sysno = if send { Sysno::Sendmsg } else { Sysno::Recvmsg };
        if let Some(denied) = self.darwin_denied(cx, sysno, mem) {
            return denied;
        }
        if let Err(e) = Self::darwin_sock_of(cx, fd) {
            return Call::fail(e);
        }
        let count = a[2] & 0xffff_ffff;
        if count == 0 {
            return Call::fail(Errno::EINVAL);
        }
        if count > IOV_MAX as u64 {
            return Call::fail(Errno::EMSGSIZE);
        }
        let flags = if send {
            self.darwin_send_flags(cx, fd, a[3])
        } else {
            self.darwin_recv_flags(a[3])
        };
        let flags = match flags {
            Ok(f) => f,
            Err(e) => return Call::fail(e),
        };
        let Some(s) = self.darwin_scratch(cx, vcpu, mem) else {
            return Call::fail(Errno::ENOMEM);
        };
        let dgram = self.darwin_is_dgram(cx, fd);
        let mut done = 0u64;
        while done < count {
            let msg = a[1] + done * MSG_X;
            let mut out = None;
            let put = if send {
                self.darwin_put_send_msg(mem, s, msg)
            } else {
                Self::darwin_put_recv_msg(mem, s, msg, dgram).map(|o| out = Some(o))
            };
            let r = match put {
                // Nothing waits once a message has gone.
                Ok(()) => {
                    let f = flags | if done > 0 { lmsg::DONTWAIT } else { 0 };
                    self.darwin_sys(cx, sysno, [fd, s + MSG, f, 0, 0, 0], vcpu, mem)
                }
                Err(e) => err(e),
            };
            if cx.block {
                // The first message waits: the call runs again.
                return Call::done(0, PLAIN);
            }
            if is_err(r) {
                if done > 0 {
                    break;
                }
                return Call::done(r, PLAIN);
            }
            let stored =
                mem.write_u64(msg + 48, r as u64).is_ok() && out.is_none_or(|o| msg_out(mem, s, o));
            if !stored {
                return Call::fail(Errno::EFAULT);
            }
            done += 1;
        }
        Call::done(done as i64, PLAIN)
    }

    /// Linux option `(level, name)` of `fd`: its value.
    fn darwin_linux_opt(
        &self,
        cx: &mut ServiceCtx,
        s: u64,
        fd: u64,
        (level, name): (u64, u64),
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Result<Vec<u8>, i64> {
        let efault = err(Errno::EFAULT);
        mem.write(s + OPT_LEN, &(OPT_ROOM as u32).to_le_bytes())
            .map_err(|_| efault)?;
        let args = [fd, level, name, s + OPT, s + OPT_LEN, 0];
        let r = self.darwin_sys(cx, Sysno::Getsockopt, args, vcpu, mem);
        if is_err(r) {
            return Err(r);
        }
        let n = mem.read_u32(s + OPT_LEN).map_err(|_| efault)? as usize;
        mem.read_vec(s + OPT, n.min(OPT_ROOM)).map_err(|_| efault)
    }

    /// Set Linux option `(level, name)` of `fd` to `value`.
    #[allow(clippy::too_many_arguments)]
    fn darwin_set_linux_opt(
        &self,
        cx: &mut ServiceCtx,
        s: u64,
        fd: u64,
        (level, name): (u64, u64),
        value: &[u8],
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> i64 {
        if mem.write(s + OPT, value).is_err() {
            return err(Errno::EFAULT);
        }
        let args = [fd, level, name, s + OPT, value.len() as u64, 0];
        self.darwin_sys(cx, Sysno::Setsockopt, args, vcpu, mem)
    }

    /// The socket `fd` and what [`sockopt::lookup`] makes of its option
    /// `(level, name)`; one it doesn't know is noted (as `what`) and
    /// `ENOPROTOOPT`.
    fn darwin_opt(
        &self,
        cx: &ServiceCtx,
        fd: u64,
        level: u64,
        name: u64,
        what: &'static str,
    ) -> Result<(usize, usize, Opt), Errno> {
        let (sock, end) = Self::darwin_sock_of(cx, fd)?;
        let unix = {
            let mut net = self.net.lock().unwrap();
            self.darwin_sock_state(&mut net, sock, end)
                .is_some_and(|st| st.unix)
        };
        let (level, name) = (level & 0xffff_ffff, name & 0xffff_ffff);
        let Some(opt) = sockopt::lookup(level, name, unix) else {
            self.note_unsupported(what, level << 32 | name);
            return Err(Errno::ENOPROTOOPT);
        };
        Ok((sock, end, opt))
    }

    /// `setsockopt(fd, level, name, value, len)`.
    fn darwin_setsockopt(
        &self,
        cx: &mut ServiceCtx,
        a: [u64; 8],
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        let (fd, len) = (int(a[0]), (a[4] & 0xffff_ffff) as usize);
        if let Some(denied) = self.darwin_denied(cx, Sysno::Setsockopt, mem) {
            return denied;
        }
        let (sock, end, opt) = match self.darwin_opt(cx, fd, a[1], a[2], "Darwin setsockopt") {
            Ok(o) => o,
            Err(e) => return Call::fail(e),
        };
        let Some(s) = self.darwin_scratch(cx, vcpu, mem) else {
            return Call::fail(Errno::ENOMEM);
        };
        if len > OPT_ROOM {
            return Call::fail(Errno::EINVAL);
        }
        let Ok(raw) = mem.read_vec(a[3], len) else {
            return Call::fail(Errno::EFAULT);
        };
        let l = linux::SOL_SOCKET;
        let r = match opt {
            Opt::Same(level, name) => {
                self.darwin_set_linux_opt(cx, s, fd, (level, name), &raw, vcpu, mem)
            }
            Opt::Flag(level, name, _) => {
                let Some(v) = int_of(&raw) else {
                    return Call::fail(Errno::EINVAL);
                };
                let on = i32::from(v != 0).to_le_bytes();
                self.darwin_set_linux_opt(cx, s, fd, (level, name), &on, vcpu, mem)
            }
            Opt::Linger(ticks) => {
                let (Some(on), Some(time)) = (int_of(&raw), raw.get(4..).and_then(int_of)) else {
                    return Call::fail(Errno::EINVAL);
                };
                // A tick is 1/100 s; part of a second lingers a whole one.
                let secs = if ticks {
                    time.saturating_add(99) / 100
                } else {
                    time
                };
                let v = [on.to_le_bytes(), secs.to_le_bytes()].concat();
                let r = self.darwin_set_linux_opt(cx, s, fd, (l, linux::SO_LINGER), &v, vcpu, mem);
                if !is_err(r) {
                    // The ticks asked for, to read back as they were.
                    let asked = ticks.then(|| time.to_le_bytes().to_vec());
                    let mut net = self.net.lock().unwrap();
                    net.darwin_set_value(sock, end, SO_LINGER, asked);
                }
                r
            }
            Opt::Timeout(name) => {
                if raw.len() < 16 {
                    return Call::fail(Errno::EINVAL);
                }
                let sec = i64::from_le_bytes(raw[..8].try_into().unwrap());
                let usec = i64::from(int_of(&raw[8..]).unwrap_or(0));
                if sec < 0 || !(0..1_000_000).contains(&usec) {
                    return Call::fail(Errno::EDOM);
                }
                let v = [sec.to_le_bytes(), usec.to_le_bytes()].concat();
                self.darwin_set_linux_opt(cx, s, fd, (l, name), &v, vcpu, mem)
            }
            Opt::Buffer(name) => {
                let Some(v) = int_of(&raw).filter(|v| *v >= 1) else {
                    return Call::fail(Errno::EINVAL);
                };
                // Linux doubles what it is told: tell it half.
                let half = (v / 2).max(1).to_le_bytes();
                self.darwin_set_linux_opt(cx, s, fd, (l, name), &half, vcpu, mem)
            }
            Opt::LowWater => match int_of(&raw) {
                Some(1) => 0,
                Some(v) if v >= 1 => {
                    // A mark the socket layer wouldn't honour.
                    self.note_unsupported("Darwin setsockopt", a[1] << 32 | (a[2] & 0xffff));
                    err(Errno::ENOPROTOOPT)
                }
                _ => err(Errno::EINVAL),
            },
            Opt::NoSigPipe | Opt::Hint => {
                let Some(v) = int_of(&raw) else {
                    return Call::fail(Errno::EINVAL);
                };
                let name = a[2] & 0xffff_ffff;
                let keep = if matches!(opt, Opt::Hint) {
                    Some(v.to_le_bytes().to_vec())
                } else {
                    (v != 0).then(|| vec![1])
                };
                let mut net = self.net.lock().unwrap();
                net.darwin_set_value(sock, end, name, keep);
                0
            }
            // What can only be read.
            Opt::ReadOnly(..)
            | Opt::ReadFlag(..)
            | Opt::Error
            | Opt::Nread
            | Opt::Nwrite
            | Opt::Never
            | Opt::PeerCred
            | Opt::PeerPid => err(Errno::ENOPROTOOPT),
        };
        Call::done(r, PLAIN)
    }

    /// `getsockopt(fd, level, name, value, lenp)`.
    #[allow(clippy::too_many_lines)] // one arm per kind of option
    fn darwin_getsockopt(
        &self,
        cx: &mut ServiceCtx,
        a: [u64; 8],
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        let fd = int(a[0]);
        if let Some(denied) = self.darwin_denied(cx, Sysno::Getsockopt, mem) {
            return denied;
        }
        let (sock, end, opt) = match self.darwin_opt(cx, fd, a[1], a[2], "Darwin getsockopt") {
            Ok(o) => o,
            Err(e) => return Call::fail(e),
        };
        let Some(s) = self.darwin_scratch(cx, vcpu, mem) else {
            return Call::fail(Errno::ENOMEM);
        };
        let l = linux::SOL_SOCKET;
        let mut linux_opt = |cx: &mut ServiceCtx, mem: &mut GuestMemory, key: (u64, u64)| {
            self.darwin_linux_opt(cx, s, fd, key, vcpu, mem)
        };
        let int = |v: i32| v.to_le_bytes().to_vec();
        let state = |this: &Self| {
            let mut net = this.net.lock().unwrap();
            this.darwin_sock_state(&mut net, sock, end)
                .unwrap_or_default()
        };
        let value: Result<Vec<u8>, i64> = match opt {
            Opt::Same(level, name) | Opt::ReadOnly(level, name) => {
                linux_opt(cx, mem, (level, name))
            }
            Opt::Flag(level, name, bit) | Opt::ReadFlag(level, name, bit) => {
                linux_opt(cx, mem, (level, name))
                    .map(|v| int(if int_of(&v).unwrap_or(0) != 0 { bit } else { 0 }))
            }
            Opt::Buffer(name) => linux_opt(cx, mem, (l, name)),
            Opt::Linger(ticks) => linux_opt(cx, mem, (l, linux::SO_LINGER)).map(|v| {
                let on = int_of(&v).unwrap_or(0);
                let secs = v.get(4..).and_then(int_of).unwrap_or(0);
                let mut time = if ticks {
                    secs.saturating_mul(100)
                } else {
                    secs
                };
                // The ticks it was set with, while they are still what
                // the seconds kept came from.
                let net = self.net.lock().unwrap();
                let asked = net.darwin_value(sock, end, SO_LINGER).and_then(int_of);
                if let Some(t) = asked.filter(|t| ticks && t.saturating_add(99) / 100 == secs) {
                    time = t;
                }
                [on.to_le_bytes(), time.to_le_bytes()].concat()
            }),
            Opt::Timeout(name) => linux_opt(cx, mem, (l, name)).map(|v| {
                let mut d = vec![0u8; 16];
                if v.len() >= 16 {
                    d[..8].copy_from_slice(&v[..8]);
                    d[8..12].copy_from_slice(&v[8..12]);
                }
                d
            }),
            Opt::Error => {
                linux_opt(cx, mem, (l, linux::SO_ERROR)).map(|v| match int_of(&v).unwrap_or(0) {
                    0 => int(0),
                    e => int(abi::errno_from_linux(u64::from(e.unsigned_abs())) as i32),
                })
            }
            Opt::LowWater => Ok(int(1)),
            Opt::Never => Ok(int(0)),
            Opt::Nread => Ok(int(state(self).next.min(i32::MAX as u64) as i32)),
            Opt::Nwrite => Ok(int(state(self).unsent.min(i32::MAX as u64) as i32)),
            Opt::NoSigPipe | Opt::Hint => {
                let net = self.net.lock().unwrap();
                let v = net.darwin_value(sock, end, a[2] & 0xffff_ffff);
                Ok(match (opt, v) {
                    (Opt::Hint, Some(v)) => v.to_vec(),
                    (_, v) => int(i32::from(v.is_some())),
                })
            }
            Opt::PeerCred | Opt::PeerPid => {
                linux_opt(cx, mem, (l, linux::SO_PEERCRED)).and_then(|v| {
                    let word = |i: usize| v.get(i * 4..).and_then(int_of).unwrap_or(0);
                    // No peer: not connected.
                    if word(0) == 0 {
                        return Err(err(ENOTCONN));
                    }
                    Ok(if matches!(opt, Opt::PeerPid) {
                        int(abi::pid_from_linux(i64::from(word(0))) as i32)
                    } else {
                        xucred(word(1) as u32, word(2) as u32)
                    })
                })
            }
        };
        let value = match value {
            Ok(v) => v,
            Err(r) => return Call::done(r, PLAIN),
        };
        if a[3] == 0 {
            return Call::done(0, PLAIN);
        }
        let Ok(cap) = mem.read_u32(a[4]) else {
            return Call::fail(Errno::EFAULT);
        };
        let n = value.len().min(cap as usize);
        if mem.write(a[3], &value[..n]).is_err()
            || mem.write(a[4], &(n as u32).to_le_bytes()).is_err()
        {
            return Call::fail(Errno::EFAULT);
        }
        Call::done(0, PLAIN)
    }

    /// `connectx(fd, endpoints, associd, flags, iov, iovcnt, len, connid)`:
    /// `connect` to the endpoints' destination. A source address or
    /// interface, data to send with the handshake and the flags that go
    /// with it (TCP Fast Open) have nothing behind them here.
    fn darwin_connectx(
        &self,
        cx: &mut ServiceCtx,
        a: [u64; 8],
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        let fd = int(a[0]);
        if let Err(e) = Self::darwin_sock_of(cx, fd) {
            return Call::fail(e);
        }
        // sa_endpoints_t: the source interface, the source address and its
        // length, the destination and its length.
        let Ok(e) = mem.read_vec(a[1], 40) else {
            return Call::fail(Errno::EFAULT);
        };
        let q = |o: usize| u64::from_le_bytes(e[o..o + 8].try_into().unwrap());
        let w = |o: usize| u64::from(u32::from_le_bytes(e[o..o + 4].try_into().unwrap()));
        let (srcif, src, dst, dstlen) = (w(0), q(8), q(24), w(32));
        let (flags, iovcnt) = (a[3] & 0xffff_ffff, a[5] & 0xffff_ffff);
        // SAE_ASSOCID_ANY is the only association.
        if a[2] & 0xffff_ffff != 0 || dst == 0 {
            return Call::fail(Errno::EINVAL);
        }
        if srcif != 0 || src != 0 || flags != 0 || (a[4] != 0 && iovcnt != 0) {
            self.note_unsupported(
                "Darwin connectx",
                flags | u64::from(srcif != 0 || src != 0) << 32 | u64::from(iovcnt != 0) << 33,
            );
            return Call::fail(Errno::EINVAL);
        }
        let Some(s) = self.darwin_scratch(cx, vcpu, mem) else {
            return Call::fail(Errno::ENOMEM);
        };
        let len = match Self::darwin_put_address(mem, dst, dstlen, s + ADDR) {
            Ok(l) => l,
            Err(e) => return Call::fail(e),
        };
        let after = After::Connectx {
            len: a[6],
            cid: a[7],
        };
        Call::linux(
            Sysno::Connect,
            [fd, s + ADDR, len, 0, 0, 0],
            Post::Sock(after),
        )
    }

    /// `disconnectx(fd, associd, connid)`: a datagram socket forgets its
    /// peer; a stream's one connection is shut both ways.
    fn darwin_disconnectx(
        &self,
        cx: &mut ServiceCtx,
        a: [u64; 8],
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        let fd = int(a[0]);
        if let Err(e) = Self::darwin_sock_of(cx, fd) {
            return Call::fail(e);
        }
        // SAE_ASSOCID_ANY or _ALL; SAE_CONNID_ANY, _ALL or the one there is.
        let (aid, cid) = (a[1] as u32, a[2] as u32);
        if !matches!(aid, 0 | u32::MAX) || !matches!(cid, 0 | 1 | u32::MAX) {
            return Call::fail(Errno::EINVAL);
        }
        if !self.darwin_is_dgram(cx, fd) {
            return Call::linux(Sysno::Shutdown, [fd, 2, 0, 0, 0, 0], PLAIN);
        }
        let Some(s) = self.darwin_scratch(cx, vcpu, mem) else {
            return Call::fail(Errno::ENOMEM);
        };
        // connect(AF_UNSPEC).
        if mem.write(s + ADDR, &[0; 16]).is_err() {
            return Call::fail(Errno::EFAULT);
        }
        Call::linux(Sysno::Connect, [fd, s + ADDR, 16, 0, 0, 0], PLAIN)
    }

    /// The task's session's login name. launchd names its session `root`
    /// when it starts, and a new session takes its parent's name: so does
    /// every session here until `setlogin` says otherwise.
    fn darwin_login(&self, cx: &ServiceCtx) -> Vec<u8> {
        let shared = &self.darwin_bootstrap.get_or_init(Default::default).sockets;
        let logins = shared.logins.lock().unwrap();
        logins
            .get(&cx.cur.sid)
            .cloned()
            .unwrap_or_else(|| b"root".to_vec())
    }

    /// A session made by `setsid` (the caller's, now) keeps the login name
    /// of the one it left (`before`).
    pub(super) fn darwin_login_inherit(&self, cx: &ServiceCtx, before: Vec<u8>) {
        if before == b"root" {
            return;
        }
        let shared = &self.darwin_bootstrap.get_or_init(Default::default).sockets;
        shared.logins.lock().unwrap().insert(cx.cur.sid, before);
    }

    /// `setsid`, with the login name carried over.
    pub(super) fn darwin_setsid(
        &self,
        cx: &mut ServiceCtx,
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        if let Some(denied) = self.darwin_denied(cx, Sysno::Setsid, mem) {
            return denied;
        }
        let before = self.darwin_login(cx);
        let r = self.darwin_sys(cx, Sysno::Setsid, [0; 6], vcpu, mem);
        if !is_err(r) {
            self.darwin_login_inherit(cx, before);
        }
        Call::done(r, Post::Pid)
    }

    /// `getlogin(buf, len)`: the session's login name, cut to `len`.
    fn darwin_getlogin(&self, cx: &ServiceCtx, a: [u64; 8], mem: &mut GuestMemory) -> Call {
        let mut name = self.darwin_login(cx);
        name.push(0);
        let n = name.len().min((a[1] & 0xffff_ffff) as usize);
        if mem.write(a[0], &name[..n]).is_err() {
            return Call::fail(Errno::EFAULT);
        }
        Call::done(0, Post::Bsd)
    }

    /// `setlogin(name)`: the superuser names the session.
    fn darwin_setlogin(&self, cx: &ServiceCtx, a: [u64; 8], mem: &GuestMemory) -> Call {
        if cx.cur.creds.euid != 0 {
            return Call::fail(Errno::EPERM);
        }
        let Ok(name) = mem.read_cstr(a[0], MAXLOGNAME) else {
            return Call::fail(Errno::EFAULT);
        };
        // No terminator within MAXLOGNAME: too long a name.
        if name.len() >= MAXLOGNAME {
            return Call::fail(Errno::EINVAL);
        }
        let shared = &self.darwin_bootstrap.get_or_init(Default::default).sockets;
        shared.logins.lock().unwrap().insert(cx.cur.sid, name);
        Call::done(0, Post::Bsd)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn darwin_makes_the_sockets_the_vm_has() {
        // AF_UNIX: streams and datagrams, no protocol.
        assert_eq!(socket_kind(true, SOCK_STREAM, 0, false), Ok(()));
        assert_eq!(socket_kind(true, SOCK_DGRAM, 0, false), Ok(()));
        assert_eq!(
            socket_kind(true, 5, 0, false),
            Err((EPROTONOSUPPORT, false))
        );
        assert_eq!(
            socket_kind(true, SOCK_STREAM, 6, false),
            Err((EPROTONOSUPPORT, false))
        );
        // TCP and UDP, each with its own type.
        assert_eq!(socket_kind(false, SOCK_STREAM, 6, false), Ok(()));
        assert_eq!(socket_kind(false, SOCK_DGRAM, 17, false), Ok(()));
        assert_eq!(
            socket_kind(false, SOCK_STREAM, 17, false),
            Err((Errno::EPROTOTYPE, false))
        );
        assert_eq!(
            socket_kind(false, SOCK_DGRAM, 132, false),
            Err((EPROTONOSUPPORT, false))
        );
        // Raw and ICMP sockets are Darwin's, not the VM's: noted.
        assert_eq!(
            socket_kind(false, SOCK_RAW, 1, false),
            Err((Errno::EPERM, true))
        );
        assert_eq!(
            socket_kind(false, SOCK_RAW, 255, true),
            Err((EPROTONOSUPPORT, true))
        );
        assert_eq!(
            socket_kind(false, SOCK_DGRAM, 1, true),
            Err((EPROTONOSUPPORT, true))
        );
        // Linux's type flags mean nothing to Darwin.
        assert_eq!(
            socket_kind(false, SOCK_STREAM | 0o4000, 0, true),
            Err((EPROTONOSUPPORT, false))
        );
    }

    #[test]
    fn a_peer_reads_as_an_xucred() {
        let x = xucred(501, 20);
        assert_eq!(x.len(), 76);
        assert_eq!(&x[..4], [0; 4]); // XUCRED_VERSION
        assert_eq!(u32::from_le_bytes(x[4..8].try_into().unwrap()), 501);
        assert_eq!(u16::from_le_bytes(x[8..10].try_into().unwrap()), 1);
        assert_eq!(u32::from_le_bytes(x[12..16].try_into().unwrap()), 20);
    }
}
