//! Same-host takeover. Only the running server chooses the executable
//! and release source. A private socket pair carries the handoff.

use std::io::{self, BufReader, BufWriter, Read, Write};
use std::os::fd::{AsFd, OwnedFd};
use std::os::unix::net::{UnixListener, UnixStream};
use std::process::{Child, Command, ExitCode};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use super::{Control, RunOptions, VERSION, handoff_io, management, run_result};
use nixvm::Sandbox;
use nixvm::kernel::{RestoreOptions, snapshot::Handoff};
use nixvm::sandbox::control::{ControlConnection, ControlSocket, Controller, LiveUpdate};

const HELLO: &[u8] = b"nixvm live update 1\n";
const TIMEOUT: Duration = Duration::from_secs(120);
const MAX_DIAGNOSTIC: usize = 2048;

pub(super) fn command(args: &[String]) -> ExitCode {
    let mut control = Control::default();
    let mut words = vec!["update"];
    let mut i = 0;
    while let Some(arg) = args.get(i) {
        match arg.as_str() {
            "--control" | "--control-fd" => {
                if let Err(code) = control.parse(args, i) {
                    return code;
                }
                i += 1;
            }
            "--check" | "--restart" if words.len() == 1 => words.push(&arg[2..]),
            _ => {
                eprintln!(
                    "usage: nixvm update (--control PATH | --control-fd FD) [--check | --restart]"
                );
                return ExitCode::from(2);
            }
        }
        i += 1;
    }
    match management::dispatch(control, &words) {
        Ok(code) => ExitCode::from(code),
        Err(e) => fail(e),
    }
}

fn fail(e: impl std::fmt::Display) -> ExitCode {
    eprintln!("nixvm update: {e}");
    ExitCode::FAILURE
}

#[derive(Debug)]
enum Endpoint {
    Path(UnixListener),
    Connected(UnixStream),
}

#[derive(Debug)]
struct Server {
    endpoint: Endpoint,
    options: RunOptions,
    active: Arc<AtomicBool>,
    updating: Mutex<()>,
    successor: Mutex<Option<Child>>,
}

enum Guard {
    Path { _socket: ControlSocket },
    Connected { _connection: ControlConnection },
}

impl Server {
    fn serve(self: &Arc<Self>, ctl: Controller, last: Option<u64>) -> io::Result<Guard> {
        let ctl = ctl.with_updates(self.clone());
        match &self.endpoint {
            Endpoint::Path(listener) => Ok(Guard::Path {
                _socket: ControlSocket::from_listener(listener.try_clone()?, ctl)?,
            }),
            Endpoint::Connected(stream) => Ok(Guard::Connected {
                _connection: match last {
                    None => ControlConnection::serve(stream.try_clone()?, ctl)?,
                    Some(id) => ControlConnection::resume(stream.try_clone()?, ctl, id)?,
                },
            }),
        }
    }

    fn new(endpoint: Endpoint, options: RunOptions, active: bool) -> Arc<Self> {
        Arc::new(Self {
            endpoint,
            options,
            active: Arc::new(AtomicBool::new(active)),
            updating: Mutex::new(()),
            successor: Mutex::new(None),
        })
    }

    // Release the old VM and its socket copies. Keep the foreground job
    // so the caller still waits for the guest's exit status.
    fn finish(
        self: Arc<Self>,
        guard: Guard,
        what: &str,
        result: Result<i32, nixvm::Error>,
    ) -> ExitCode {
        let child = self.successor.lock().unwrap().take();
        drop(guard);
        drop(self);
        let Some(mut child) = child else {
            return run_result(what, result);
        };
        match child.wait() {
            Ok(status) => ExitCode::from(
                status
                    .code()
                    .and_then(|n| u8::try_from(n).ok())
                    .unwrap_or(1),
            ),
            Err(e) => fail(e),
        }
    }

    fn replace(&self, ctl: &Controller, id: u64, target: Target) -> Result<String, String> {
        if let Some(reason) = ctl.snapshot_blocker()? {
            return Err(reason);
        }
        let (last, endpoint) = match &self.endpoint {
            Endpoint::Path(sock) => (0, sock.as_fd()),
            Endpoint::Connected(sock) => (id, sock.as_fd()),
        };
        let mut cmd = target.command;
        cmd.arg("__receive-update")
            .arg(last.to_string())
            .arg(self.options.on_exit.as_deref().unwrap_or(""))
            .arg(self.options.on_failure.as_deref().unwrap_or(""));
        if self.options.interp {
            cmd.env("NIXVM_INTERP", "1");
        }
        let (mut child, conn) =
            handoff_io::spawn(&mut cmd).map_err(|e| format!("starting replacement: {e}"))?;
        // The scheduler can return from run() before this control thread
        // wakes. Hold the slot until the child has been recorded.
        let mut slot = self.successor.lock().unwrap();
        let result = (|| -> io::Result<&'static str> {
            configure(&conn)?;
            expect(&conn, HELLO)?;
            let sink = BufWriter::with_capacity(128 << 10, conn.try_clone()?);
            let transfer = Arc::new(Transfer {
                endpoint: endpoint.try_clone_to_owned()?,
                conn,
                install: Mutex::new(target.install),
                active: self.active.clone(),
                shared: AtomicBool::new(false),
            });
            ctl.handoff(sink, transfer.clone()).map_err(|e| {
                // A receiver rejecting the image early can break the
                // snapshot writer before we reach the readiness barrier.
                // Check for a queued diagnostic without delaying rollback.
                if transfer.conn.set_nonblocking(true).is_ok()
                    && let Ok(Some(reason)) = readiness(&transfer.conn)
                {
                    return io::Error::other(reason);
                }
                io::Error::other(e)
            })?;
            Ok(if transfer.shared.load(Ordering::Relaxed) {
                "shared"
            } else {
                "streamed"
            })
        })();
        let ram = result.map_err(|e| {
            let _ = child.kill();
            let _ = child.wait();
            format!("handoff failed: {e}")
        })?;
        let pid = child.id();
        *slot = Some(child);
        Ok(format!(
            "version {}\nhost-pid {pid}\nram-transfer {ram}\n",
            target.version
        ))
    }
}

impl LiveUpdate for Server {
    fn active(&self) -> bool {
        self.active.load(Ordering::Acquire)
    }

    fn update(&self, ctl: &Controller, action: &str, id: u64) -> Result<String, String> {
        let _lock = self
            .updating
            .try_lock()
            .map_err(|_| "an update is already in progress")?;
        if !self.active() || !ctl.is_running() {
            return Err("guest is not running".into());
        }
        let exe = std::env::current_exe()
            .and_then(std::fs::canonicalize)
            .map_err(|e| format!("locating nixvm: {e}"))?;
        if action == "restart" {
            return self.replace(
                ctl,
                id,
                Target {
                    command: Command::new(exe),
                    version: VERSION.to_owned(),
                    install: None,
                },
            );
        }
        #[cfg(all(feature = "oci", feature = "fetch"))]
        {
            use nixvm::update;
            let api = std::env::var("NIXVM_UPDATE_API")
                .ok()
                .filter(|v| !v.is_empty())
                .unwrap_or_else(|| update::DEFAULT_API.into());
            if action == "check" {
                let latest = update::latest_release(&api)?;
                return Ok(format!("version {VERSION}\nlatest {}\n", latest.version));
            }
            let target = super::RELEASE_TARGET.ok_or(
                "source builds require a manual rebuild; use --restart to exercise handoff",
            )?;
            let Some(prepared) = update::prepare(&api, target, VERSION, &exe, &mut |m| {
                eprintln!("nixvm update: {m}");
            })?
            else {
                return Ok(format!("nixvm {VERSION} is up to date\n"));
            };
            self.replace(
                ctl,
                id,
                Target {
                    version: prepared.version().to_string(),
                    command: Command::new(prepared.path()),
                    install: Some(Box::new(move || prepared.commit())),
                },
            )
        }
        #[cfg(not(all(feature = "oci", feature = "fetch")))]
        Err(
            "this build has no GitHub updater (needs oci,fetch); use --restart to exercise handoff"
                .into(),
        )
    }
}

type Install = Box<dyn FnOnce() -> Result<(), String> + Send>;

struct Target {
    command: Command,
    version: String,
    install: Option<Install>,
}

struct Transfer {
    conn: UnixStream,
    endpoint: OwnedFd,
    install: Mutex<Option<Install>>,
    active: Arc<AtomicBool>,
    shared: AtomicBool,
}

impl std::fmt::Debug for Transfer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Transfer").finish_non_exhaustive()
    }
}

impl Handoff for Transfer {
    fn begin_shared(&self, mut sockets: Vec<OwnedFd>, ram: OwnedFd) -> io::Result<()> {
        self.shared.store(true, Ordering::Relaxed);
        sockets.push(ram);
        self.begin(sockets)
    }

    fn begin(&self, mut sockets: Vec<OwnedFd>) -> io::Result<()> {
        sockets.push(self.endpoint.try_clone()?);
        handoff_io::send_fds(&self.conn, &sockets)
    }

    fn commit(&self) -> io::Result<()> {
        if let Some(reason) = readiness(&self.conn)? {
            return Err(io::Error::other(reason));
        }
        if let Some(install) = self.install.lock().unwrap().take() {
            install().map_err(io::Error::other)?;
        }
        self.active.store(false, Ordering::Release);
        if let Err(e) = (&self.conn).write_all(b"G") {
            self.active.store(true, Ordering::Release);
            return Err(e);
        }
        // This process will stay around to wait for the successor. The
        // usual CLI teardown forks an unreaped child until process exit.
        #[cfg(all(nixvm_linux, target_arch = "x86_64"))]
        nixvm::vcpu::kvm::set_detached_teardown(false);
        Ok(())
    }
}

fn configure(conn: &UnixStream) -> io::Result<()> {
    conn.set_read_timeout(Some(TIMEOUT))?;
    conn.set_write_timeout(Some(TIMEOUT))
}

fn expect(mut conn: &UnixStream, token: &[u8]) -> io::Result<()> {
    let mut buf = vec![0; token.len()];
    conn.read_exact(&mut buf)?;
    if buf != token {
        return Err(io::Error::other("incompatible or rejected handoff"));
    }
    Ok(())
}

// The receiver can refuse a restore while the source is still writing.
// Send a bounded diagnostic in one message on the reverse channel.
fn reject(mut conn: &UnixStream, err: &dyn std::fmt::Display) {
    let text = err.to_string();
    let len = text.len().min(MAX_DIAGNOSTIC);
    let mut msg = Vec::with_capacity(8 + len);
    msg.extend_from_slice(b"error\n");
    msg.extend_from_slice(&(len as u16).to_le_bytes());
    msg.extend_from_slice(&text.as_bytes()[..len]);
    let _ = conn.write_all(&msg);
}

fn readiness(mut conn: &UnixStream) -> io::Result<Option<String>> {
    let mut tag = [0; 6];
    conn.read_exact(&mut tag)?;
    match &tag {
        b"ready\n" => Ok(None),
        b"error\n" => {
            let mut len = [0; 2];
            conn.read_exact(&mut len)?;
            let mut msg = [0; MAX_DIAGNOSTIC];
            let bytes = msg
                .get_mut(..usize::from(u16::from_le_bytes(len)))
                .ok_or(io::ErrorKind::InvalidData)?;
            conn.read_exact(bytes)?;
            Ok(Some(format!(
                "replacement: {}",
                String::from_utf8_lossy(bytes)
            )))
        }
        _ => Err(io::Error::other("incompatible or rejected handoff")),
    }
}

pub(super) fn run(
    what: &str,
    control: Control,
    ctl: Controller,
    options: RunOptions,
    run: impl FnOnce() -> Result<i32, nixvm::Error>,
) -> ExitCode {
    let endpoint = match control {
        Control::None => unreachable!(),
        Control::Path(path) => match UnixListener::bind(&path) {
            Ok(listener) => Endpoint::Path(listener),
            Err(e) => {
                eprintln!("nixvm: --control {path}: {e}");
                return ExitCode::FAILURE;
            }
        },
        Control::Stream(s) => Endpoint::Connected(s),
    };
    let server = Server::new(endpoint, options, true);
    match server.serve(ctl, None) {
        Ok(guard) => server.finish(guard, what, run()),
        Err(e) => fail(e),
    }
}

pub(super) fn receive(args: &[String]) -> ExitCode {
    receive_inner(args).unwrap_or_else(fail)
}

fn receive_inner(args: &[String]) -> io::Result<ExitCode> {
    let [last, exit, failure, fd] = args else {
        return Err(io::Error::other("expected a private handoff channel"));
    };
    let last = last.parse::<u64>().map_err(io::Error::other)?;
    let fd = fd
        .parse::<i32>()
        .ok()
        .filter(|fd| *fd >= 3)
        .ok_or_else(|| io::Error::other("invalid handoff fd"))?;
    let mut conn = management::inherited(fd)?;
    configure(&conn)?;
    conn.write_all(HELLO)?;
    let mut channel = Some(conn);
    let result = restore(&mut channel, last, exit, failure);
    if let (Some(conn), Err(e)) = (channel, &result) {
        reject(&conn, e);
    }
    result
}

fn restore(
    channel: &mut Option<UnixStream>,
    last: u64,
    exit: &str,
    failure: &str,
) -> io::Result<ExitCode> {
    let conn = channel.as_ref().unwrap();
    let mut sockets = handoff_io::recv_fds(conn)?;
    let control = sockets
        .pop()
        .ok_or_else(|| io::Error::other("missing control socket"))?;
    let (endpoint, last) = if last == 0 {
        (Endpoint::Path(UnixListener::from(control)), None)
    } else {
        (Endpoint::Connected(UnixStream::from(control)), Some(last))
    };
    let opts = RestoreOptions::default().handoff(sockets);
    let vm = Sandbox::restore(BufReader::with_capacity(128 << 10, conn), opts)
        .map_err(io::Error::other)?;
    let options = RunOptions {
        on_exit: (!exit.is_empty()).then(|| exit.to_owned()),
        on_failure: (!failure.is_empty()).then(|| failure.to_owned()),
        ..RunOptions::default()
    };
    let vm = options.configure(vm);
    let server = Server::new(endpoint, options, false);
    let guard = server.serve(vm.controller(), last)?;
    let result = vm.run_after(|| {
        let mut conn = channel.take().unwrap();
        conn.write_all(b"ready\n")?;
        expect(&conn, b"G")?;
        drop(conn);
        server.active.store(true, Ordering::Release);
        Ok(())
    });
    if channel.is_some()
        && let Err(e) = result
    {
        return Err(io::Error::other(e));
    }
    Ok(server.finish(guard, "nixvm update", result))
}

#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
#[path = "live_tests.rs"]
mod tests;
