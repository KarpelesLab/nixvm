//! Unix sockets for run/restore, snapshot take, and the management client.

use std::io::{self, BufReader, IsTerminal, Read, Write};
use std::net::Shutdown;
use std::os::fd::{AsFd, FromRawFd, OwnedFd};
use std::os::unix::net::UnixStream;
use std::process::ExitCode;
use std::sync::{Arc, Mutex, mpsc};
use std::thread;
use std::time::Duration;

use nixvm::sandbox::control::wire;

#[cfg(any(nixvm_linux, target_os = "macos"))]
#[path = "terminal_mode.rs"]
mod terminal_mode;

#[cfg(not(any(nixvm_linux, target_os = "macos")))]
mod terminal_mode {
    pub(super) struct Raw;
    impl Raw {
        pub(super) fn enter() -> std::io::Result<Self> {
            Err(std::io::Error::other(
                "no raw terminal support here, use exec -T",
            ))
        }
    }
}

#[derive(Default)]
pub(super) enum Control {
    #[default]
    None,
    Path(String),
    Stream(UnixStream),
}

impl Control {
    pub(super) fn parse(&mut self, args: &[String], i: usize) -> Result<(), ExitCode> {
        let fail = |msg: &str| {
            eprintln!("nixvm: {}: {msg}", args[i]);
            ExitCode::FAILURE
        };
        if !matches!(self, Self::None) {
            return Err(fail("choose either --control PATH or --control-fd FD once"));
        }
        let value = args.get(i + 1).ok_or_else(|| fail("missing argument"))?;
        *self = if args[i] == "--control" {
            Self::Path(value.clone())
        } else {
            let fd = value
                .parse::<i32>()
                .ok()
                .filter(|&n| n >= 3)
                .ok_or_else(|| fail("expected an inherited Unix stream descriptor >= 3"))?;
            Self::Stream(inherited(fd).map_err(|e| fail(&format!("{fd}: {e}")))?)
        };
        Ok(())
    }

    fn connect(self) -> io::Result<UnixStream> {
        match self {
            Self::None => Err(io::Error::other(
                "missing --control PATH or --control-fd FD",
            )),
            Self::Path(path) => {
                let conn = UnixStream::connect(&path)
                    .map_err(|e| io::Error::new(e.kind(), format!("{path}: {e}")))?;
                // Whatever answers there gets our commands and writes to our
                // terminal: it must be our own nixvm, not another user's.
                let theirs = peer_uid(&conn)?;
                let ours = peer_uid(&UnixStream::pair()?.0)?;
                if theirs != ours {
                    return Err(io::Error::new(
                        io::ErrorKind::PermissionDenied,
                        format!("{path}: served by UID {theirs}, not this user ({ours})"),
                    ));
                }
                Ok(conn)
            }
            Self::Stream(conn) => Ok(conn),
        }
    }

    pub(super) fn request(self, line: &str) -> io::Result<UnixStream> {
        let mut conn = self.connect()?;
        writeln!(conn, "{line}")?;
        Ok(conn)
    }
}

/// The effective UID of whoever opened the other end of `conn` (of a
/// [`UnixStream::pair`], this process's own: there is no libc `geteuid`).
fn peer_uid(conn: &UnixStream) -> io::Result<u32> {
    let sock = oscall::net::BorrowedSocket::from(conn.as_fd());
    Ok(oscall::net::unix::peer_cred(&sock)?.uid)
}

/// Adopt an inherited descriptor at argument parsing time, before the VM
/// starts. Reject invalid fds, stdin/out/err and private (CLOEXEC) handles
/// opened by this process; never manufacture an OwnedFd from unchecked input.
pub(super) fn inherited(fd: i32) -> io::Result<UnixStream> {
    const F_GETFD: i32 = 1;
    #[cfg(nixvm_linux)]
    // SAFETY: F_GETFD only checks a descriptor number, including a bad one.
    let flags = unsafe {
        #[cfg(target_pointer_width = "64")]
        {
            oscall::raw::linux::syscall!(FCNTL, fd, F_GETFD, 0)?
        }
        #[cfg(target_pointer_width = "32")]
        {
            oscall::raw::linux::syscall!(FCNTL64, fd, F_GETFD, 0)?
        }
    };
    #[cfg(not(nixvm_linux))]
    let flags = {
        unsafe extern "C" {
            fn fcntl(fd: i32, cmd: i32, ...) -> i32;
        }
        // SAFETY: F_GETFD has no additional arguments.
        let flags = unsafe { fcntl(fd, F_GETFD) };
        if flags < 0 {
            return Err(io::Error::last_os_error());
        }
        flags
    };
    if flags != 0 {
        return Err(io::Error::other("expected an inherited descriptor"));
    }
    // SAFETY: at startup this is an open, inherited descriptor >= 3.
    // There is exactly one --control-fd, which takes ownership of it.
    let owned = unsafe { OwnedFd::from_raw_fd(fd) };
    oscall::io::set_inheritable(oscall::BorrowedHandle::from(owned.as_fd()), false)?;
    let s = oscall::net::BorrowedSocket::from(owned.as_fd());
    if oscall::net::socket_type(&s)? != oscall::net::Type::Stream
        || oscall::net::peer_addr(&s)?.as_unix().is_none()
    {
        return Err(io::Error::other("expected a connected Unix stream"));
    }
    let stream = UnixStream::from(owned);
    stream.set_nonblocking(false)?;
    Ok(stream)
}

pub(super) fn cmd_ctl(args: &[String]) -> ExitCode {
    let mut control = Control::default();
    let mut words = Vec::new();
    let mut i = 0;
    while let Some(a) = args.get(i) {
        match a.as_str() {
            "--control" | "--control-fd" => {
                if let Err(e) = control.parse(args, i) {
                    return e;
                }
                i += 1;
            }
            "exec" | "shell" if words.is_empty() => {
                words.extend(args[i..].iter().map(String::as_str));
                break;
            }
            // Ahead of the command, what is written as an option is one
            // of ours or a slip for one.
            w if words.is_empty() && super::looks_like_option(w) => {
                return super::unknown_option("ctl", w, &["--control", "--control-fd"]);
            }
            w => words.push(w),
        }
        i += 1;
    }
    if words.is_empty() || matches!(control, Control::None) {
        eprintln!(
            "usage: nixvm ctl (--control PATH | --control-fd FD) \
            status | capabilities | pause | resume | stop | set-cpus N | set-memory SIZE | \
            network [ARGS] | console [ARGS] | vnc | vnc status | vnc enable [ADDR] | vnc disable | \
            vnc disconnect | vnc password set [--file PATH] | vnc password none | vnc password generate | events | processes | signal PID SIGNUM | \
            snapshot-status | update [check|restart] | disks | disk-snapshot MOUNT | sessions | attach PID | shell | exec [-d] [-t|-T] [--] CMD [ARGS]"
        );
        return ExitCode::FAILURE;
    }
    match dispatch(control, &words) {
        Ok(code) => ExitCode::from(code),
        Err(e) => {
            eprintln!("nixvm ctl: {e}");
            ExitCode::FAILURE
        }
    }
}

pub(super) fn dispatch(control: Control, words: &[&str]) -> io::Result<u8> {
    let terminal = io::stdin().is_terminal();
    let events = words == ["events"];
    let command = match words {
        ["events"] => "subscribe".to_owned(),
        ["exec", args @ ..] => {
            let (mut tty, mut detached) = (terminal, false);
            let mut argv = args;
            loop {
                match argv {
                    ["-t" | "--tty", rest @ ..] => {
                        tty = true;
                        argv = rest;
                    }
                    ["-T" | "--no-tty", rest @ ..] => {
                        tty = false;
                        argv = rest;
                    }
                    ["-d" | "--detach", rest @ ..] => {
                        detached = true;
                        argv = rest;
                    }
                    ["--", rest @ ..] => {
                        argv = rest;
                        break;
                    }
                    // Not the guest command: that one goes after `--` if
                    // it starts with `-`.
                    [word, ..] if super::looks_like_option(word) => {
                        let known = ["-t", "--tty", "-T", "--no-tty", "-d", "--detach"];
                        return Err(io::Error::other(format!(
                            "exec: {}",
                            super::unknown_option_text(word, &known)
                        )));
                    }
                    _ => break,
                }
            }
            if argv.is_empty() {
                return Err(io::Error::other("exec needs a guest command"));
            }
            exec_line(tty, detached, &argv.join("\0"))
        }
        ["shell"] => exec_line(true, false, "/bin/sh"),
        ["console", "clipboard", "set", value] => format!("console clipboard set\0{value}"),
        // The password goes as a parameter, from stdin or a file: never in
        // this command line, which other users can read (ps).
        ["vnc", "password", "set", rest @ ..] => {
            let text = match rest {
                [] => {
                    if terminal {
                        eprint!("VNC password: ");
                    }
                    let mut line = String::new();
                    io::stdin().read_line(&mut line)?;
                    line
                }
                ["--file", path] => std::fs::read_to_string(path)
                    .map_err(|e| io::Error::new(e.kind(), format!("{path}: {e}")))?,
                _ => {
                    return Err(io::Error::other(
                        "usage: vnc password set [--file PATH] (the password is read \
                         from stdin or the file's first line)",
                    ));
                }
            };
            let pw = text.lines().next().unwrap_or("");
            format!("vnc password set\0{pw}")
        }
        ["subscribe" | "unsubscribe" | "snapshot", ..] => {
            return Err(io::Error::other("use ctl events or snapshot take"));
        }
        _ => words.join(" "),
    };
    let mut conn = control.connect()?;
    let mut reader = BufReader::new(conn.try_clone()?);
    wire::hello(&mut reader, &mut conn)?;
    wire::send(&mut conn, 1, "request", command.as_bytes())?;
    let mut raw = None;
    let mut tx = None;
    // Guest bytes for a terminal lose their control characters, but a PTY
    // session's: those are the terminal's to interpret.
    let to_terminal = io::stdout().is_terminal();
    let mut pty = false;
    let mut guest_text = None;
    let mut stdout = io::stdout().lock();
    loop {
        let frame = match wire::read(&mut reader) {
            Err(e) if events && e.kind() == io::ErrorKind::UnexpectedEof => return Ok(0),
            result => result?,
        };
        let text = || String::from_utf8_lossy(&frame.payload).to_string();
        match frame.kind.as_str() {
            "ready" => {
                pty = text().lines().any(|l| l == "mode tty");
                if terminal && pty {
                    raw = Some(terminal_mode::Raw::enter()?);
                    if words.first() == Some(&"attach") {
                        let (cols, rows) = winsize();
                        wire::send(&mut conn, 1, "resize", format!("{cols} {rows}").as_bytes())?;
                    }
                }
                tx = Some(pump(conn.try_clone()?, raw.is_some())?);
            }
            "ack" => {
                if let Some(tx) = &tx {
                    let _ = tx.try_send(());
                }
            }
            "data" if to_terminal && !pty => {
                let safe = guest_text.get_or_insert_with(|| super::TerminalSafe::new(io::stdout()));
                safe.write_all(&frame.payload)?;
                safe.flush()?;
            }
            "data" => {
                stdout.write_all(&frame.payload)?;
                stdout.flush()?;
            }
            "event" if to_terminal => {
                writeln!(stdout, "{}", super::terminal_safe(&text()))?;
                stdout.flush()?;
            }
            "event" => {
                writeln!(stdout, "{}", text())?;
                stdout.flush()?;
            }
            "ok" if events => {}
            "ok" if tx.is_some() => {
                let status = text();
                if let Some(pid) = status.trim().strip_prefix("detached ") {
                    drop(raw);
                    eprintln!("nixvm ctl: detached PID {pid}");
                    return Ok(0);
                }
                if let Some(code) = status.trim().strip_prefix("exit ") {
                    return code
                        .parse::<i32>()
                        .map(|n| n as u8)
                        .map_err(|_| io::Error::other("invalid exit status"));
                }
                return Ok(0);
            }
            "ok" if to_terminal => {
                stdout.write_all(super::terminal_safe(&text()).as_bytes())?;
                return Ok(0);
            }
            "ok" => {
                stdout.write_all(&frame.payload)?;
                return Ok(0);
            }
            "error" => return Err(io::Error::other(text())),
            _ => return Err(io::Error::other("unexpected management message")),
        }
    }
}

fn exec_line(tty: bool, detached: bool, argv: &str) -> String {
    let mode = if detached { " detached" } else { "" };
    if tty {
        let (cols, rows) = winsize();
        format!("exec{mode} tty {cols} {rows}\0{argv}")
    } else {
        format!("exec{mode}\0{argv}")
    }
}

fn winsize() -> (u16, u16) {
    oscall::io::stdin()
        .and_then(|fd| oscall::io::terminal_size(fd).ok())
        .map(|size| (size.columns(), size.rows()))
        .filter(|&(c, r)| c != 0 && r != 0)
        .unwrap_or((80, 24))
}

/// Forward input only after the server reports a stream ready. Acknowledge
/// each packet before reading the next. The main thread drains output and
/// returns on command exit even when stdin remains blocked.
fn pump(conn: UnixStream, interactive: bool) -> io::Result<mpsc::SyncSender<()>> {
    let conn = Arc::new(Mutex::new(conn));
    if interactive {
        let conn = conn.clone();
        thread::Builder::new()
            .name("nixvm-winsize".into())
            .spawn(move || {
                let mut previous = winsize();
                loop {
                    thread::sleep(Duration::from_millis(150));
                    let size = winsize();
                    if size != previous {
                        previous = size;
                        let payload = format!("{} {}", size.0, size.1);
                        if wire::send(&mut *conn.lock().unwrap(), 1, "resize", payload.as_bytes())
                            .is_err()
                        {
                            break;
                        }
                    }
                }
            })?;
    }
    let (tx, rx) = mpsc::sync_channel(1);
    thread::Builder::new()
        .name("nixvm-stdin".into())
        .spawn(move || {
            let mut stdin = io::stdin().lock();
            let mut buf = [0; 16 * 1024];
            loop {
                let n = match stdin.read(&mut buf) {
                    Ok(n) => n,
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                    Err(_) => {
                        let _ = conn.lock().unwrap().shutdown(Shutdown::Both);
                        break;
                    }
                };
                // Ctrl-] detaches an interactive PTY. Pipe input and
                // RFB remain completely binary transparent.
                let detach = interactive
                    .then(|| buf[..n].iter().position(|&c| c == 0x1d))
                    .flatten();
                let bytes = &buf[..detach.unwrap_or(n)];
                if !bytes.is_empty() {
                    let sent = wire::send(&mut *conn.lock().unwrap(), 1, "data", bytes);
                    if sent.is_err() || rx.recv().is_err() {
                        break;
                    }
                }
                if n == 0 || detach.is_some() {
                    let kind = if n == 0 { "eof" } else { "detach" };
                    let _ = wire::send(&mut *conn.lock().unwrap(), 1, kind, &[]);
                    break;
                }
            }
        })?;
    Ok(tx)
}
