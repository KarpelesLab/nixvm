//! Management exec. The new process belongs to this kernel and gets an
//! ordinary guest fd table. Only the master ends live here. The scheduler
//! copies between them and bounded host queues, never waiting for a client.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use super::{
    CloneArgs, ExecName, ExitCause, Fd, FdTable, Kernel, PIPE_DEFAULT_CAPACITY, Pipe, ProcInfo,
    RunState, ServiceCtx, Shared, snapshot::SnapCtl,
};
use crate::snapshot::{
    SnapshotError,
    image::{MachineImage, SessionImage},
    rec::Bytes,
};

const BUFFER: usize = 256 * 1024;

#[derive(Default)]
struct Buffers {
    /// Odd while a client owns this session. A detach invalidates all
    /// outstanding operations on its handle before the next client enters.
    generation: u64,
    input: VecDeque<u8>,
    output: VecDeque<u8>,
    resize: Option<(u16, u16)>,
    closed: bool,
    cancel: bool,
    result: Option<Result<i32, String>>,
}

#[derive(Default)]
struct Channel {
    buffers: Mutex<Buffers>,
    changed: Condvar,
}

/// A separate process in a running sandbox, with input and merged output.
/// Drain output concurrently with large writes. Dropping the session before
/// the command exits requests cancellation of the guest session.
pub struct ExecSession {
    pid: i32,
    tty: bool,
    generation: u64,
    channel: Arc<Channel>,
    scheduler: Arc<SnapCtl>,
}

impl std::fmt::Debug for ExecSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExecSession")
            .field("pid", &self.pid)
            .field("tty", &self.tty)
            .finish_non_exhaustive()
    }
}

impl ExecSession {
    /// The process ID in the sandbox.
    #[must_use]
    pub fn pid(&self) -> i32 {
        self.pid
    }

    /// Whether the command has a controlling terminal.
    #[must_use]
    pub fn is_tty(&self) -> bool {
        self.tty
    }

    /// Leave this process running for a subsequent controller to attach.
    pub fn detach(&self) -> Result<(), String> {
        let mut b = self.channel.buffers.lock().unwrap();
        if b.generation != self.generation || b.cancel || b.result.is_some() {
            return Err("session already closed or detached".into());
        }
        b.generation += 1;
        self.channel.changed.notify_all();
        Ok(())
    }

    /// Queue input, waiting for room if the guest falls behind.
    pub fn write(&self, mut data: &[u8]) -> Result<(), String> {
        while !data.is_empty() {
            let mut b = self.channel.buffers.lock().unwrap();
            while b.generation == self.generation
                && b.input.len() == BUFFER
                && !b.closed
                && !b.cancel
                && b.result.is_none()
            {
                b = self.channel.changed.wait(b).unwrap();
            }
            if b.generation != self.generation || b.closed || b.cancel || b.result.is_some() {
                return Err("the guest process's input is closed".into());
            }
            let n = data.len().min(BUFFER - b.input.len());
            b.input.extend(&data[..n]);
            data = &data[n..];
            drop(b);
            self.scheduler.poke();
        }
        Ok(())
    }

    /// Read terminal output, blocking until data is ready or the process ends.
    pub fn read(&self, dst: &mut [u8]) -> std::io::Result<usize> {
        if dst.is_empty() {
            return Ok(0);
        }
        let mut b = self.channel.buffers.lock().unwrap();
        while b.generation == self.generation
            && b.output.is_empty()
            && b.result.is_none()
            && !b.cancel
        {
            b = self.channel.changed.wait(b).unwrap();
        }
        if b.generation != self.generation {
            return Err(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "session detached",
            ));
        }
        let n = dst.len().min(b.output.len());
        for (out, byte) in dst.iter_mut().zip(b.output.drain(..n)) {
            *out = byte;
        }
        drop(b);
        if n != 0 {
            self.scheduler.poke();
        }
        Ok(n)
    }

    /// Close the input pipe after queued writes, or type Ctrl-D on a PTY.
    pub fn close_stdin(&self) {
        let mut b = self.channel.buffers.lock().unwrap();
        if b.generation != self.generation {
            return;
        }
        b.closed = true;
        drop(b);
        self.channel.changed.notify_all();
        self.scheduler.poke();
    }

    /// Resize the terminal and notify its foreground job.
    pub fn resize(&self, cols: u16, rows: u16) -> Result<(), String> {
        if !self.tty || cols == 0 || rows == 0 {
            return Err("resize needs a PTY and nonzero dimensions".into());
        }
        let mut b = self.channel.buffers.lock().unwrap();
        if b.generation != self.generation || b.cancel || b.result.is_some() {
            return Err("the session ended".into());
        }
        b.resize = Some((cols, rows));
        drop(b);
        self.scheduler.poke();
        Ok(())
    }

    /// Wait for the shell-style exit code. Drain output first or concurrently.
    pub fn wait(&self) -> Result<i32, String> {
        let mut b = self.channel.buffers.lock().unwrap();
        loop {
            if b.generation != self.generation {
                return Err("session detached".into());
            }
            if let Some(result) = &b.result {
                return result.clone();
            }
            b = self.channel.changed.wait(b).unwrap();
        }
    }

    /// Interrupt pending host I/O and kill the attached guest session.
    pub fn cancel(&self) {
        let mut b = self.channel.buffers.lock().unwrap();
        if b.generation == self.generation && b.result.is_none() && !b.cancel {
            b.cancel = true;
            self.channel.changed.notify_all();
            drop(b);
            self.scheduler.poke();
        }
    }
}

impl Drop for ExecSession {
    fn drop(&mut self) {
        self.cancel();
    }
}

#[derive(Default)]
pub(super) struct Sessions {
    active: AtomicBool,
    entries: Mutex<Vec<Attached>>,
    /// Slots of session pipes after the last guest and host references
    /// close. A long-lived supervisor can launch many short commands.
    free_pipes: Mutex<Vec<usize>>,
}

impl Sessions {
    pub(super) fn active(&self) -> bool {
        self.active.load(Ordering::Acquire)
    }

    /// Preserve the host queues as well as the in-kernel pipe/PTY buffers.
    pub(super) fn image(
        &self,
        mut pipe: impl FnMut(usize) -> u64,
    ) -> Result<Vec<SessionImage>, SnapshotError> {
        self.entries
            .lock()
            .unwrap()
            .iter()
            .map(|s| {
                let b = s.channel.buffers.lock().unwrap();
                if b.cancel {
                    return Err(SnapshotError::Unsupported(
                        "a session being cancelled".into(),
                    ));
                }
                let (pty, pipes) = match s.end {
                    End::Pty(index) => (Some(index as u64), None),
                    End::Pipes { input, output } => (None, Some((pipe(input), pipe(output)))),
                };
                Ok(SessionImage {
                    pid: s.pid,
                    pty,
                    pipes,
                    sent_eof: s.sent_eof,
                    closed: b.closed,
                    resize: b.resize,
                    input: Bytes(b.input.iter().copied().collect()),
                    output: Bytes(b.output.iter().copied().collect()),
                })
            })
            .collect()
    }

    pub(super) fn restore(&mut self, m: &MachineImage) -> Result<(), String> {
        let mut pids = std::collections::BTreeSet::new();
        let mut pipes = std::collections::BTreeSet::new();
        let mut ptys = std::collections::BTreeSet::new();
        let sessions = self.entries.get_mut().unwrap();
        for s in &m.sessions {
            if s.pid <= 1
                || !pids.insert(s.pid)
                || !m
                    .tasks
                    .iter()
                    .any(|p| p.pid == s.pid && p.tgid == s.pid && p.ppid == 0)
                || s.input.0.len() > BUFFER
                || s.output.0.len() > BUFFER
                || (s.sent_eof && !s.closed)
            {
                return Err("invalid exec session".into());
            }
            let end = match (s.pty, s.pipes) {
                (Some(n), None) => {
                    let i = usize::try_from(n).map_err(|_| "invalid PTY index")?;
                    if !ptys.insert(i)
                        || !m
                            .ptys
                            .as_ref()
                            .and_then(|t| t.ptys.get(i))
                            .is_some_and(|p| p.master_open && p.master_refs > 0)
                    {
                        return Err("missing or shared exec terminal".into());
                    }
                    End::Pty(i)
                }
                (None, Some((i, o))) => {
                    let input = usize::try_from(i).map_err(|_| "invalid pipe index")?;
                    let output = usize::try_from(o).map_err(|_| "invalid pipe index")?;
                    let state = |n: usize| m.pipes.get(n).and_then(Option::as_ref);
                    if !pipes.insert(input)
                        || !pipes.insert(output)
                        || !state(input).is_some_and(|p| s.sent_eof || p.writers > 0)
                        || state(output).is_none_or(|p| p.readers == 0)
                    {
                        return Err("missing or shared exec pipes".into());
                    }
                    End::Pipes { input, output }
                }
                _ => return Err("invalid exec session endpoints".into()),
            };
            let channel = Arc::new(Channel {
                buffers: Mutex::new(Buffers {
                    input: s.input.0.iter().copied().collect(),
                    output: s.output.0.iter().copied().collect(),
                    closed: s.closed,
                    resize: s.resize,
                    ..Buffers::default()
                }),
                changed: Condvar::default(),
            });
            sessions.push(Attached {
                pid: s.pid,
                channel,
                end,
                sent_eof: s.sent_eof,
                killed: false,
            });
        }
        self.active.store(!sessions.is_empty(), Ordering::Release);
        Ok(())
    }
}

enum End {
    Pipes { input: usize, output: usize },
    Pty(usize),
}

struct Attached {
    pid: i32,
    channel: Arc<Channel>,
    end: End,
    sent_eof: bool,
    killed: bool,
}

impl Drop for Attached {
    fn drop(&mut self) {
        let mut b = self.channel.buffers.lock().unwrap();
        if b.result.is_none() {
            b.result = Some(Err("the sandbox ended during exec".into()));
            self.channel.changed.notify_all();
        }
    }
}

fn winsize(cols: u16, rows: u16) -> [u8; 8] {
    let mut w = [0; 8];
    w[..2].copy_from_slice(&rows.to_le_bytes());
    w[2..4].copy_from_slice(&cols.to_le_bytes());
    w
}

impl Kernel {
    pub(crate) fn session_table(&self) -> String {
        use std::fmt::Write;
        let mut out = String::from("pid\tmode\tattached\n");
        for s in self.attached.entries.lock().unwrap().iter() {
            let mode = match s.end {
                End::Pty(_) => "tty",
                End::Pipes { .. } => "pipe",
            };
            let attached = s.channel.buffers.lock().unwrap().generation % 2 == 1;
            writeln!(
                out,
                "{}\t{mode}\t{}",
                s.pid,
                if attached { "yes" } else { "no" }
            )
            .unwrap();
        }
        out
    }

    pub(crate) fn reattach(&self, pid: i32) -> Result<ExecSession, String> {
        let sessions = self.attached.entries.lock().unwrap();
        let s = sessions
            .iter()
            .find(|s| s.pid == pid)
            .ok_or("unknown session")?;
        let mut b = s.channel.buffers.lock().unwrap();
        if b.generation % 2 == 1 || b.cancel {
            return Err("session is already attached or closing".into());
        }
        b.generation += 1;
        Ok(ExecSession {
            pid,
            tty: matches!(s.end, End::Pty(_)),
            generation: b.generation,
            channel: Arc::clone(&s.channel),
            scheduler: Arc::clone(&self.snap),
        })
    }

    pub(crate) fn process_table(&self) -> String {
        use std::fmt::Write;
        let sh = self.shared.lock().unwrap();
        let mut out = String::from("pid\tppid\tpgid\tsid\tuid\tstate\tcommand\n");
        for p in sh
            .procs
            .iter()
            .flatten()
            .map(|p| &p.info)
            .filter(|p| !p.is_thread)
        {
            let state = match p.run {
                RunState::Running if p.frozen => "frozen",
                RunState::Running if p.asleep() => "sleeping",
                RunState::Running => "runnable",
                RunState::Stopped(_) => "stopped",
                RunState::Traced => "traced",
                RunState::Zombie(_) => "zombie",
            };
            // comm is guest-controlled and can contain newlines, tabs or
            // terminal escapes. Keep each result to a single line.
            let comm = p.comm.replace(char::is_control, "?");
            let sid = if p.sid == 0 { p.pid } else { p.sid };
            writeln!(
                out,
                "{}\t{}\t{}\t{sid}\t{}\t{state}\t{comm}",
                p.pid,
                p.ppid,
                super::pgid_of(p),
                p.creds.euid
            )
            .unwrap();
        }
        out
    }

    pub(crate) fn signal_process(&self, pid: i32, sig: u32) -> Result<(), String> {
        let mut sh = self.shared.lock().unwrap();
        if !sh.procs.iter().flatten().any(|p| {
            p.info.pid == pid && !p.info.is_thread && !matches!(p.info.run, RunState::Zombie(_))
        }) {
            return Err(format!("no live guest process {pid}"));
        }
        let result = self.sys_kill(
            &mut sh,
            &mut ServiceCtx::default(),
            i64::from(pid),
            u64::from(sig),
        );
        if result < 0 {
            return Err(format!("signal failed (guest errno {})", -result));
        }
        Ok(())
    }

    pub(crate) fn set_control_context(
        &mut self,
        env: Vec<String>,
        console: Option<crate::console::Console>,
    ) {
        self.exec_env = env;
        if let Some(console) = console {
            let _ = self.snap.console.set(console);
        }
    }

    /// Called with every task checked in. Take the same fork and exec paths
    /// as guest code, including cgroup, task-limit and file permission checks.
    pub(crate) fn exec_attached(
        &self,
        argv: Vec<String>,
        tty: Option<(u16, u16)>,
    ) -> Result<ExecSession, String> {
        if argv.first().is_none_or(String::is_empty)
            || argv.iter().any(|a| a.contains('\0') || a.len() >= 131_072)
            || argv.iter().map(|a| a.len() + 1).sum::<usize>() > 2 * 1024 * 1024
        {
            return Err("invalid or oversized command".into());
        }
        if matches!(tty, Some((0, _) | (_, 0))) {
            return Err("terminal dimensions must be positive".into());
        }
        let mut env = self.exec_env.clone();
        if !env.iter().any(|e| e.starts_with("PATH=")) {
            env.push("PATH=/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin".into());
        }
        if tty.is_some() && !env.iter().any(|e| e.starts_with("TERM=")) {
            env.push("TERM=xterm-256color".into());
        }
        let mut sh = self.shared.lock().unwrap();
        let init = sh
            .procs
            .iter()
            .position(|p| p.as_ref().is_some_and(|p| p.info.pid == 1))
            .ok_or("PID 1 is unavailable")?;
        let p = &sh.procs[init].as_ref().unwrap().info;
        if matches!(p.run, RunState::Zombie(_)) {
            return Err("PID 1 has exited".into());
        }
        let fs = sh.cwd_tables[p.fs].as_ref().ok_or("PID 1 is busy")?;
        // Use the running init's execution context but never borrow its
        // descriptors, signal state, session, or in-progress syscall.
        let mut parent = ServiceCtx {
            cur: ProcInfo {
                pid: 1,
                tgid: 1,
                mm: p.mm,
                files: p.files,
                fs: p.fs,
                fds: FdTable::default(),
                cwd: fs.cwd.clone(),
                root: fs.root.clone(),
                umask: fs.umask,
                creds: p.creds,
                caps: p.caps,
                groups: p.groups.clone(),
                ns: p.ns,
                no_new_privs: p.no_new_privs,
                seccomp: p.seccomp.clone(),
                rlimits: p.rlimits.clone(),
                ..ProcInfo::default()
            },
            ..ServiceCtx::default()
        };
        parent.cur.ns.pid_for_children = parent.cur.ns.pid;
        parent.cur.ns.time_for_children = parent.cur.ns.time;
        let (path, abs) = self.attached_executable(&mut parent, &argv[0], &env)?;
        let mem = Arc::clone(&sh.spaces[parent.cur.mm]);
        let mut vcpu = sh.procs[init]
            .as_mut()
            .unwrap()
            .vcpu
            .take()
            .ok_or("PID 1 has no CPU")?;
        let pid = self.do_clone(
            &mut sh,
            &mut parent,
            &CloneArgs::default(),
            vcpu.as_mut(),
            &mut mem.lock().unwrap(),
        );
        sh.procs[init].as_mut().unwrap().vcpu = Some(vcpu);
        if pid < 0 {
            return Err(format!("cannot fork a guest process (errno {})", -pid));
        }
        let pid = pid as i32;
        let slot = sh
            .procs
            .iter()
            .position(|p| p.as_ref().is_some_and(|p| p.info.pid == pid))
            .expect("new process");
        let mut child = sh.procs[slot].take().unwrap();
        let mut cx = ServiceCtx {
            cur: child.info,
            ..ServiceCtx::default()
        };
        // Like init, this leader has a parent outside the guest. The host
        // reaps it, so PID 1 cannot steal its status with waitpid(-1).
        cx.cur.ppid = 0;
        cx.cur.pgid = pid;
        cx.cur.sid = pid;
        sh.check_out_files(&mut cx);
        let space = Arc::clone(&sh.spaces[cx.cur.mm]);
        let mut mem = space.lock().unwrap();
        let name = ExecName {
            filename: path.clone(),
            inaccessible: false,
            comm_from_file: false,
        };
        let result = self.exec_image(
            &mut sh,
            &mut self.vfs_for(&cx),
            &mut cx,
            &abs,
            &name,
            argv.into_iter().map(String::into_bytes).collect(),
            env.into_iter().map(String::into_bytes).collect(),
            child.vcpu.as_mut().unwrap().as_mut(),
            &mut mem,
        );
        if result != Some(0) {
            self.exit_task(&mut sh, &mut cx, ExitCause::Exited(126), &mut mem);
            sh.check_in_files(&mut cx);
            child.info = cx.cur;
            sh.procs[slot] = Some(child);
            sh.free_task_slot(slot, &parent);
            return Err(format!(
                "cannot execute {path:?} (guest errno {})",
                -result.unwrap_or(-12)
            ));
        }
        drop(mem);
        let end = self.attach_streams(&mut cx, tty);
        sh.check_in_files(&mut cx);
        child.info = cx.cur;
        sh.procs[slot] = Some(child);
        let channel = Arc::new(Channel::default());
        channel.buffers.lock().unwrap().generation = 1;
        self.attached.entries.lock().unwrap().push(Attached {
            pid,
            channel: Arc::clone(&channel),
            end,
            sent_eof: false,
            killed: false,
        });
        self.attached.active.store(true, Ordering::Release);
        Ok(ExecSession {
            pid,
            generation: 1,
            tty: tty.is_some(),
            channel,
            scheduler: Arc::clone(&self.snap),
        })
    }

    fn attached_executable(
        &self,
        cx: &mut ServiceCtx,
        cmd: &str,
        env: &[String],
    ) -> Result<(String, String), String> {
        let mut vfs = self.vfs_for(cx);
        let path = env
            .iter()
            .find_map(|s| s.strip_prefix("PATH="))
            .unwrap_or("");
        let mut denied = false;
        for dir in if cmd.contains('/') { "" } else { path }.split(':') {
            let name = if dir.is_empty() {
                cmd.to_owned()
            } else {
                format!("{dir}/{cmd}")
            };
            if let Ok(abs) = self.exec_lookup(&mut vfs, cx, super::AT_FDCWD, &name, true)
                && let Some(attr) = vfs.stat(&abs)
            {
                if attr.kind == super::NodeKind::File && self.may_exec(&mut vfs, cx, &attr, &abs) {
                    return Ok((name, abs));
                }
                denied = true;
            }
        }
        Err(if denied {
            format!("cannot execute {cmd:?} in guest")
        } else {
            format!("guest command not found: {cmd:?}")
        })
    }

    fn attach_streams(&self, cx: &mut ServiceCtx, tty: Option<(u16, u16)>) -> End {
        let fds = &mut cx.cur.fds;
        if let Some((cols, rows)) = tty {
            let mut ptys = self.ptys.lock().unwrap();
            let n = ptys.alloc();
            ptys.set_lock(n, false);
            ptys.set_ctty(n, cx.cur.sid, cx.cur.pgid);
            ptys.set_winsize(n, winsize(cols, rows));
            for fd in 0..3 {
                ptys.open_slave(n);
                fds.insert(fd, Fd::PtySlave(n));
            }
            End::Pty(n)
        } else {
            let mut pipes = self.pipes.lock().unwrap();
            let mut free = self.attached.free_pipes.lock().unwrap();
            let mut add = |writers| {
                let mut p = Pipe::new(PIPE_DEFAULT_CAPACITY, false, None);
                p.readers = 1;
                p.writers = writers;
                if let Some(n) = free.pop() {
                    pipes[n] = p;
                    return n;
                }
                let n = pipes.len();
                pipes.push(p);
                n
            };
            let input = add(1);
            let output = add(2);
            fds.insert(0, Fd::PipeRead(input, None));
            fds.insert(1, Fd::PipeWrite(output, None));
            fds.insert(2, Fd::PipeWrite(output, None));
            End::Pipes { input, output }
        }
    }

    pub(super) fn service_sessions(&self) {
        let mut sh = self.shared.lock().unwrap();
        let mut sessions = self.attached.entries.lock().unwrap();
        sessions.retain_mut(|s| s.service(self, &mut sh));
        self.attached
            .active
            .store(!sessions.is_empty(), Ordering::Release);
    }
}

impl Attached {
    /// Run once between slices. Avoid waiting for an entire group to exit
    /// before draining its output (large writers would deadlock).
    fn service(&mut self, k: &Kernel, sh: &mut Shared) -> bool {
        let mut b = self.channel.buffers.lock().unwrap();
        let mut progress = false;
        if b.cancel && !self.killed {
            self.killed = true;
            let targets: Vec<_> = sh
                .procs
                .iter()
                .flatten()
                .filter(|p| p.info.sid == self.pid || p.info.tgid == self.pid)
                .map(|p| p.info.pid)
                .collect();
            let mut cx = ServiceCtx::default();
            for pid in targets {
                k.sys_kill(sh, &mut cx, i64::from(pid), 9);
            }
            progress = true;
        }
        let room = if b.cancel {
            usize::MAX
        } else {
            BUFFER - b.output.len()
        };
        let empty = match self.end {
            End::Pipes { input, output } => {
                let mut pipes = k.pipes.lock().unwrap();
                let p = &mut pipes[input];
                if p.readers == 0 {
                    b.input.clear();
                    b.closed = true;
                }
                let n = b.input.len().min(p.capacity.saturating_sub(p.buf.len()));
                if n > 0 {
                    p.push(b.input.drain(..n));
                    progress = true;
                }
                if b.closed && b.input.is_empty() && !self.sent_eof {
                    p.writers -= 1;
                    self.sent_eof = true;
                    progress = true;
                }
                let p = &mut pipes[output];
                let n = room.min(p.buf.len());
                if n > 0 {
                    if b.cancel {
                        p.buf.clear();
                    } else {
                        b.output.extend(p.buf.drain(..n));
                    }
                    progress = true;
                }
                p.buf.is_empty()
            }
            End::Pty(n) => {
                let mut ptys = k.ptys.lock().unwrap();
                let mut signals = Vec::new();
                if let Some((cols, rows)) = b.resize.take() {
                    let w = winsize(cols, rows);
                    if ptys.get_winsize(n) != Some(w) {
                        ptys.set_winsize(n, w);
                        signals.push(28); // SIGWINCH
                        progress = true;
                    }
                }
                if b.closed && !self.sent_eof && b.input.len() < BUFFER {
                    b.input.push_back(4);
                    self.sent_eof = true;
                }
                let len = ptys.master_room(n).min(b.input.len()).min(8192);
                if len != 0 {
                    let bytes: Vec<u8> = b.input.drain(..len).collect();
                    signals.extend(ptys.master_write(n, &bytes).0);
                    progress = true;
                }
                if let Some(data) = ptys.master_read(n, room)
                    && !data.is_empty()
                {
                    if !b.cancel {
                        b.output.extend(data);
                    }
                    progress = true;
                }
                let empty = ptys.master_avail(n) == 0;
                let pg = ptys.fg_pgrp(n);
                drop(ptys);
                if pg > 1 && !signals.is_empty() {
                    let mut cx = ServiceCtx::default();
                    for sig in signals {
                        k.kernel_signal_pgrp(sh, &mut cx, pg, u64::from(sig));
                    }
                }
                empty
            }
        };
        if progress {
            sh.unpark_all();
            self.channel.changed.notify_all();
        }
        if !empty {
            return true;
        }
        let mut exit = None;
        for p in sh
            .procs
            .iter()
            .flatten()
            .filter(|p| p.info.tgid == self.pid)
        {
            let RunState::Zombie(cause) = p.info.run else {
                return true;
            };
            if !p.settled() {
                return true;
            }
            if p.info.pid == self.pid {
                exit = Some(cause.shell_code());
            }
        }
        match self.end {
            End::Pty(n) => k.ptys.lock().unwrap().close_master(n),
            End::Pipes { input, output } => {
                let mut pipes = k.pipes.lock().unwrap();
                if !self.sent_eof {
                    pipes[input].writers -= 1;
                }
                pipes[output].readers -= 1;
                let mut free = k.attached.free_pipes.lock().unwrap();
                for n in [input, output] {
                    if pipes[n].readers == 0 && pipes[n].writers == 0 {
                        pipes[n].buf = VecDeque::new();
                        free.push(n);
                    }
                }
            }
        }
        let mut cx = ServiceCtx::default();
        // No task is checked out by the scheduler on behalf of this caller.
        cx.cur.mm = usize::MAX;
        cx.cur.files = usize::MAX;
        cx.cur.fs = usize::MAX;
        sh.remove_task(self.pid, &cx);
        sh.unpark_all();
        b.result = Some(exit.ok_or_else(|| "guest process disappeared".into()));
        self.channel.changed.notify_all();
        false
    }
}
