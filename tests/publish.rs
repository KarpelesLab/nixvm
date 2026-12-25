//! Connections from outside into a guest (docs/publish.md): through a
//! published port of the host's loopback, and through the embedder's handle
//! (`nixvm::kernel::Ingress`), to `tests/guest/ingress.c`, a static C
//! server, on the host's own CPU, on the interpreter, and as an aarch64 and
//! a 32-bit ARM program where a compiler for them is installed (each says
//! `skipping` when it isn't run).
//!
//! Nothing here goes further than the host's loopback, on ports the system
//! chooses, and nothing is judged by how long it took: a bound is a count
//! of bytes or of connections, and a wait is for something to happen (the
//! long timeouts only turn a hang into a failure).
#![cfg(any(unix, nixvm_linux))]

use std::io::{ErrorKind, Read, Write};
use std::net::{IpAddr, Ipv6Addr, Shutdown, SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError, mpsc};
use std::time::{Duration, Instant};

use nixvm::kernel::{GuestStream, Ingress, Refused, RestoreOptions};
use nixvm::sandbox::{
    Capture, Controller, Network, Publish, Published, RunOutcome, Sandbox, SandboxBuilder,
};

const NIXVM: &str = env!("CARGO_BIN_EXE_nixvm");

/// The guest port the server listens on, and one nobody does.
const PORT: u16 = 7000;
const NOBODY: u16 = 7009;

/// How long anything may take before it counts as hung.
const LONG: Duration = Duration::from_secs(300);

/// More than the host's socket buffers of one loopback connection hold
/// (a few megabytes each way at most): what a published port's connection
/// may take from a side whose other side doesn't read.
const HOST_BUFFERS: usize = 64 << 20;

/// What `ingress.c` writes after its flood stalled (`FLOOD_MORE`).
const FLOOD_MORE: usize = 1 << 20;

/// What runs the server.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Guest {
    /// The host's own architecture on its default backend (KVM, HVF, or
    /// the interpreter where there is neither).
    Native,
    /// The same program on the interpreter.
    Interp,
    /// An aarch64 program (the interpreter, on an x86-64 host).
    Aarch64,
    /// A 32-bit ARM one (armv7).
    Arm,
}

fn runs(cc: &str) -> bool {
    Command::new(cc)
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

/// A compiler for static armv7 programs, with what goes before and after
/// the source (as `tests/guest_conformance.rs` finds one: a cross gcc, or
/// clang and lld over Alpine's musl, fetched once into the target dir).
fn arm_toolchain() -> Result<(String, Vec<String>, Vec<String>), String> {
    let flags = [
        "-march=armv7-a",
        "-mthumb",
        "-mfpu=vfpv3-d16",
        "-mfloat-abi=hard",
    ]
    .map(String::from);
    let gcc = std::env::var("NIXVM_ARM_CC")
        .ok()
        .into_iter()
        .chain(["arm-linux-gnueabihf-gcc".into()])
        .find(|cc| runs(cc));
    if let Some(cc) = gcc {
        return Ok((cc, flags.to_vec(), Vec::new()));
    }
    let mut clangs: Vec<String> = std::env::var("NIXVM_ARM_CLANG").ok().into_iter().collect();
    if runs("ld.lld") {
        clangs.push("clang".into());
        let mut llvm: Vec<(u32, PathBuf)> = std::fs::read_dir("/usr/lib/llvm")
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|e| {
                let v = e.file_name().to_str()?.parse().ok()?;
                Some((v, e.path().join("bin/clang")))
            })
            .collect();
        llvm.sort();
        clangs.extend(llvm.into_iter().rev().map(|(_, p)| p.display().to_string()));
    }
    let clang = clangs
        .into_iter()
        .find(|cc| runs(cc))
        .ok_or("no ARM cross compiler or clang with lld")?;
    let sysroot = Path::new(env!("CARGO_TARGET_TMPDIR")).join("alpine-armv7-sysroot");
    let made = Command::new("python3")
        .arg("-I")
        .arg("scripts/alpine-arm-sysroot.py")
        .arg(&sysroot)
        .output()
        .map_err(|e| format!("no armv7 musl sysroot: {e}"))?;
    if !made.status.success() {
        return Err(format!(
            "no armv7 musl sysroot: {}",
            String::from_utf8_lossy(&made.stderr)
        ));
    }
    let lib = sysroot.join("usr/lib");
    let in_lib = |name: &str| lib.join(name).display().to_string();
    let mut pre: Vec<String> = [
        "--target=armv7-alpine-linux-musleabihf",
        "-fuse-ld=lld",
        "-nostdlib",
    ]
    .map(String::from)
    .to_vec();
    pre.extend(flags);
    pre.extend([
        format!("--sysroot={}", sysroot.display()),
        in_lib("crt1.o"),
        in_lib("crti.o"),
    ]);
    let post = vec![
        "-lc".into(),
        in_lib("libclang_rt.builtins-armhf.a"),
        in_lib("crtn.o"),
    ];
    Ok((clang, pre, post))
}

impl Guest {
    /// The directory holding the server built for this guest (`/work` in
    /// it); `None`, after saying why, when it can't be built here.
    fn dir(self) -> Option<&'static Path> {
        static BUILT: [OnceLock<Option<PathBuf>>; 3] = [const { OnceLock::new() }; 3];
        let (slot, name) = match self {
            Self::Native | Self::Interp => (0, "native"),
            Self::Aarch64 => (1, "aarch64"),
            Self::Arm => (2, "arm"),
        };
        BUILT[slot]
            .get_or_init(|| {
                let toolchain = match self {
                    Self::Native | Self::Interp if cfg!(target_os = "linux") => {
                        Ok(("gcc".to_string(), Vec::new(), Vec::new()))
                    }
                    Self::Native | Self::Interp => Err("no Linux compiler on this host".into()),
                    Self::Aarch64 => std::env::var("NIXVM_AARCH64_CC")
                        .ok()
                        .into_iter()
                        .chain([
                            "aarch64-linux-gnu-gcc".to_string(),
                            "aarch64-unknown-linux-gnu-gcc".to_string(),
                        ])
                        .find(|cc| runs(cc))
                        .map(|cc| (cc, Vec::new(), Vec::new()))
                        .ok_or_else(|| "no aarch64 cross compiler".to_string()),
                    Self::Arm => arm_toolchain(),
                };
                let (cc, pre, post) = match toolchain {
                    Ok(t) => t,
                    Err(why) => {
                        eprintln!("skipping the {name} guest: can't build ingress.c: {why}");
                        return None;
                    }
                };
                let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
                    .join("publish")
                    .join(name);
                std::fs::create_dir_all(&dir).unwrap();
                let out = Command::new(&cc)
                    .args(&pre)
                    .args(["-static", "-O1", "-w", "-o"])
                    .arg(dir.join("ingress"))
                    .arg("tests/guest/ingress.c")
                    .args(&post)
                    .output();
                match out {
                    Ok(o) if o.status.success() => Some(dir),
                    Ok(o) => {
                        eprintln!(
                            "skipping the {name} guest: can't build ingress.c: {cc}: {}",
                            String::from_utf8_lossy(&o.stderr)
                        );
                        None
                    }
                    Err(e) => {
                        eprintln!("skipping the {name} guest: can't build ingress.c: {cc}: {e}");
                        None
                    }
                }
            })
            .as_deref()
    }
}

/// One VM at a time in this file (the machine is shared), and nothing
/// started beside it: a child being started holds copies of this process's
/// sockets until it runs its program (see
/// [`nixvm_run_refuses_what_it_cant_publish`]). Taken before a guest is
/// built, which runs compilers.
fn one_vm() -> MutexGuard<'static, ()> {
    static VM: Mutex<()> = Mutex::new(());
    VM.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Ends the test process if it isn't dropped within a quarter of an hour:
/// a read from a guest that never answers would otherwise hang the suite.
struct Watchdog(#[allow(dead_code)] mpsc::Sender<()>);

fn watchdog(test: &'static str) -> Watchdog {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        if rx.recv_timeout(Duration::from_mins(15)) == Err(mpsc::RecvTimeoutError::Timeout) {
            eprintln!("{test}: hung for 15 minutes, giving up");
            std::process::abort();
        }
    });
    Watchdog(tx)
}

/// Wait for `ok`.
fn wait(what: &str, mut ok: impl FnMut() -> bool) {
    let end = Instant::now() + LONG;
    while !ok() {
        assert!(Instant::now() < end, "never: {what}");
        std::thread::sleep(Duration::from_millis(2));
    }
}

/// A running server.
struct Server {
    ctl: Controller,
    way_in: Ingress,
    /// Where the host listens for it.
    ports: Vec<Published>,
    out: Capture,
    run: Option<std::thread::JoinHandle<Result<RunOutcome, nixvm::Error>>>,
    _watchdog: Watchdog,
    _vm: MutexGuard<'static, ()>,
}

impl Server {
    /// `ingress <args>` on `guest`, with `publish` published, once it
    /// listens on [`PORT`]. `None` when the guest can't be built here.
    fn start(
        guest: Guest,
        args: &[&str],
        publish: &[Publish],
        more: impl FnOnce(SandboxBuilder) -> SandboxBuilder,
    ) -> Option<Self> {
        let vm = one_vm();
        let dir = guest.dir()?;
        let out = Capture::new();
        let mut builder = Sandbox::builder()
            .work_dir(dir)
            .command(std::iter::once("/work/ingress").chain(args.iter().copied()))
            .stdout(out.writer())
            .prefer_interp(guest == Guest::Interp);
        for p in publish {
            builder = builder.publish(*p);
        }
        if publish.is_empty() {
            // The handle is the only way in: the guest is to wait for it.
            builder = builder.inbound();
        }
        let sandbox = more(builder).build();
        let ports = sandbox.publish_ports().unwrap();
        let ctl = sandbox.controller();
        let run = std::thread::spawn(move || sandbox.execute());
        wait("the machine runs", || {
            assert!(!run.is_finished(), "the guest ended: {}", out.text());
            ctl.is_running()
        });
        let way_in = ctl.ingress().unwrap();
        wait("the guest listens", || {
            assert!(!run.is_finished(), "the guest ended: {}", out.text());
            way_in.listening(PORT)
        });
        Some(Self {
            ctl,
            way_in,
            ports,
            out,
            run: Some(run),
            _watchdog: watchdog("a guest server"),
            _vm: vm,
        })
    }

    /// The published address of guest port `port` in `v6` or IPv4.
    fn port(&self, port: u16, v6: bool) -> Option<SocketAddr> {
        self.ports
            .iter()
            .find(|p| p.guest_port == port && p.host.is_ipv6() == v6)
            .map(|p| p.host)
    }

    /// Tell the server to exit, and check that it did, cleanly, and that
    /// nothing is left of its way in: the backend that ran it.
    fn quit(mut self) -> &'static str {
        let mut q = self.way_in.connect(PORT).unwrap();
        line(&mut q);
        q.write_all(b"q").unwrap();
        assert_eq!(line(&mut q), "PASS");
        let outcome = self.run.take().unwrap().join().unwrap().unwrap();
        assert!(outcome.success(), "{outcome:?}: {}", self.out.text());
        assert_eq!(self.out.text(), "");
        // The run is over: nothing listens on the host, and the handle
        // opens nothing.
        for p in &self.ports {
            let e = TcpStream::connect(p.host).unwrap_err();
            assert_eq!(e.kind(), ErrorKind::ConnectionRefused, "{p}");
        }
        assert_eq!(
            self.way_in.connect(PORT).unwrap_err(),
            Refused::NotListening
        );
        assert_eq!(self.way_in.connections(), 0);
        assert!(!self.ctl.is_running());
        outcome.backend
    }
}

/// One line of `c`, without its newline.
fn try_line<R: Read + ?Sized>(c: &mut R) -> std::io::Result<String> {
    let mut out = Vec::new();
    let mut b = [0u8];
    loop {
        match c.read(&mut b) {
            Ok(0) => break,
            Ok(_) if b[0] == b'\n' => break,
            Ok(_) => out.push(b[0]),
            Err(e) if e.kind() == ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(String::from_utf8_lossy(&out).into_owned())
}

fn line<R: Read + ?Sized>(c: &mut R) -> String {
    try_line(c).unwrap()
}

/// What is left of `c`, to its end.
fn rest<R: Read + ?Sized>(c: &mut R) -> Vec<u8> {
    let mut all = Vec::new();
    c.read_to_end(&mut all).unwrap();
    all
}

/// The byte at `i` of what a stalled connection is filled with, and the
/// sum `ingress.c` takes of the first `n` of them.
fn filler(i: usize) -> u8 {
    (i * 7 + 3) as u8
}

fn filler_sum(n: usize) -> u32 {
    (0..n).fold(0u32, |sum, i| {
        sum.wrapping_mul(31).wrapping_add(u32::from(filler(i)))
    })
}

/// The byte at `i` of `ingress.c`'s flood.
fn flood(i: usize) -> u8 {
    (i * 31 + (i >> 8)) as u8
}

/// The outside's end of a connection into the guest.
trait Conn: Read + Write {
    /// Send no more.
    fn finish(&mut self);
    /// Write [`filler`] until no more is taken, to a guest that doesn't
    /// read: how much went, checked against what may wait unread.
    fn fill(&mut self) -> usize;
    /// `n` bytes of the guest's wait unread here, written without
    /// blocking until it couldn't: check that against what may.
    fn check_flooded(&self, n: usize);
}

impl Conn for TcpStream {
    fn finish(&mut self) {
        self.shutdown(Shutdown::Write).unwrap();
    }

    fn fill(&mut self) -> usize {
        // (The timeout only ends the loop sooner or later: a write that
        // waits this long for room was not going to get any.)
        self.set_write_timeout(Some(Duration::from_millis(500)))
            .unwrap();
        let mut sent = 0;
        loop {
            let chunk: Vec<u8> = (sent..sent + 65536).map(filler).collect();
            match self.write(&chunk) {
                Ok(n) => sent += n,
                Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => break,
                Err(e) => panic!("filling: {e}"),
            }
            assert!(
                sent <= HOST_BUFFERS,
                "a guest that doesn't read took {sent} bytes"
            );
        }
        self.set_write_timeout(None).unwrap();
        sent
    }

    fn check_flooded(&self, n: usize) {
        assert!(n > 0 && n <= HOST_BUFFERS, "{n}");
    }
}

impl Conn for GuestStream {
    fn finish(&mut self) {
        self.shutdown_write();
    }

    fn fill(&mut self) -> usize {
        self.set_nonblocking(true);
        let mut sent = 0;
        loop {
            let chunk: Vec<u8> = (sent..sent + 4096).map(filler).collect();
            match self.write(&chunk) {
                Ok(n) => sent += n,
                Err(e) if e.kind() == ErrorKind::WouldBlock => break,
                Err(e) => panic!("filling: {e}"),
            }
            assert!(sent <= GuestStream::CAPACITY, "took {sent} bytes");
        }
        self.set_nonblocking(false);
        // Exactly what the stream holds, and all of it still waiting.
        assert_eq!(sent, GuestStream::CAPACITY);
        assert_eq!(self.buffered(), (GuestStream::CAPACITY, 0));
        sent
    }

    fn check_flooded(&self, n: usize) {
        assert_eq!(n, GuestStream::CAPACITY);
        assert_eq!(self.buffered(), (0, GuestStream::CAPACITY));
    }
}

/// A way into the server from outside.
trait Way {
    type C: Conn;
    /// A connection to [`PORT`].
    fn open(&self) -> Self::C;
    /// The greeting the server gives `c`: the addresses it must see.
    fn hello(&self, c: &Self::C) -> String;
    /// Try a connection to guest port `port` that must be refused, for
    /// `why`.
    fn refused(&self, port: u16, why: Refused);
}

/// A connection to published port `host` that nixvm refuses: the host took
/// it before nixvm could say no, so it is reset, which `connect` itself
/// says when the reset got there before it returned, and the first read
/// otherwise.
fn reset(host: SocketAddr) {
    let e = match TcpStream::connect(host) {
        Err(e) => e,
        Ok(mut c) => {
            c.set_read_timeout(Some(LONG)).unwrap();
            c.read(&mut [0; 8]).unwrap_err()
        }
    };
    assert_eq!(e.kind(), ErrorKind::ConnectionReset, "{host}");
}

/// Through the host's loopback, to a published port. The guest sees the
/// gateway (a peer on the host's loopback is no address of the guest's
/// world), with the port the connection really has.
struct ViaPort<'a>(&'a Server);

impl Way for ViaPort<'_> {
    type C = TcpStream;

    fn open(&self) -> TcpStream {
        let c = TcpStream::connect(self.0.port(PORT, false).unwrap()).unwrap();
        c.set_read_timeout(Some(LONG)).unwrap();
        c
    }

    fn hello(&self, c: &TcpStream) -> String {
        let from = c.local_addr().unwrap().port();
        format!("hello peer=10.0.2.2 {from} local=127.0.0.1 {PORT}")
    }

    fn refused(&self, port: u16, _: Refused) {
        reset(self.0.port(port, false).unwrap());
    }
}

/// Through the embedder's handle, naming no peer: the gateway again, with
/// a port of nixvm's choosing.
struct ViaHandle<'a>(&'a Server);

impl Way for ViaHandle<'_> {
    type C = GuestStream;

    fn open(&self) -> GuestStream {
        self.0.way_in.connect(PORT).unwrap()
    }

    fn hello(&self, c: &GuestStream) -> String {
        let from = c.shown_peer();
        assert_eq!(from.ip().to_string(), "10.0.2.2");
        assert!(from.port() >= 32768, "{from}");
        format!("hello peer=10.0.2.2 {} local=127.0.0.1 {PORT}", from.port())
    }

    fn refused(&self, port: u16, why: Refused) {
        assert_eq!(self.0.way_in.connect(port).unwrap_err(), why);
    }
}

/// Everything a connection from outside does, over `way`: `short` short
/// connections among it.
fn exercise<W: Way>(s: &Server, way: &W, short: usize) {
    let greeted = |c: &mut W::C| assert_eq!(line(c), way.hello(c), "{}", s.out.text());

    // Echo, in both directions at once, and a half-close: the guest reads
    // the end of the stream and can still answer.
    let mut c = way.open();
    greeted(&mut c);
    c.write_all(b"e").unwrap();
    for round in 0..8usize {
        let chunk: Vec<u8> = (0..16 * 1024).map(|i| (i * 13 + round) as u8).collect();
        c.write_all(&chunk).unwrap();
        let mut back = vec![0; chunk.len()];
        c.read_exact(&mut back).unwrap();
        assert!(back == chunk, "round {round}");
    }
    c.finish();
    assert_eq!(rest(&mut c), b"bye\n");

    // Many short ones, each gone without a trace.
    for i in 0..short {
        let mut c = way.open();
        greeted(&mut c);
        c.write_all(&[b'e', i as u8]).unwrap();
        c.finish();
        assert_eq!(rest(&mut c), [i as u8, b'b', b'y', b'e', b'\n'], "{i}");
    }
    assert_eq!(s.way_in.connections(), 0);

    // A guest that stops reading: what it is sent stays bounded, and is
    // all there when it reads again.
    let mut stalled = way.open();
    greeted(&mut stalled);
    stalled.write_all(b"s").unwrap();
    assert_eq!(line(&mut stalled), "stalled");
    let sent = stalled.fill();
    stalled.finish();
    let mut r = way.open();
    greeted(&mut r);
    r.write_all(b"r").unwrap();
    assert_eq!(
        line(&mut r),
        format!("drained {sent} {}", filler_sum(sent)),
        "{}",
        s.out.text()
    );
    assert_eq!(rest(&mut r), b"");
    assert_eq!(rest(&mut stalled), b"");

    // A peer that stops reading: the guest's writes stall (`EAGAIN`, then
    // a blocked `write`), with a bounded amount waiting, and go on when
    // the peer reads.
    let mut f = way.open();
    greeted(&mut f);
    f.write_all(b"f").unwrap();
    let mut n = way.open();
    greeted(&mut n);
    n.write_all(b"n").unwrap();
    let said = line(&mut n);
    let flooded: usize = said
        .strip_prefix("flooded ")
        .and_then(|n| n.parse().ok())
        .unwrap_or_else(|| panic!("{said:?}"));
    assert_eq!(rest(&mut n), b"");
    f.check_flooded(flooded);
    let all = rest(&mut f);
    assert_eq!(all.len(), flooded + FLOOD_MORE);
    assert!(all.iter().enumerate().all(|(i, &b)| b == flood(i)));

    // A reset (a close with a zero SO_LINGER) is one out here too.
    let mut l = way.open();
    greeted(&mut l);
    l.write_all(b"l").unwrap();
    let e = l.read(&mut [0; 8]).unwrap_err();
    assert_eq!(e.kind(), ErrorKind::ConnectionReset);

    // Nobody listens on that port.
    way.refused(NOBODY, Refused::NotListening);

    // At the VM's limit of inbound connections, one being served and one
    // waiting for `accept`, no third; and again once they are gone.
    assert_eq!(s.way_in.connections(), 0);
    s.way_in.set_limit(Some(2));
    let mut a = way.open();
    greeted(&mut a);
    let mut b = way.open();
    wait("the second is queued", || s.way_in.connections() == 2);
    way.refused(PORT, Refused::TooManyConnections);
    a.write_all(b"e").unwrap();
    a.finish();
    assert_eq!(rest(&mut a), b"bye\n");
    greeted(&mut b);
    b.write_all(b"e").unwrap();
    b.finish();
    assert_eq!(rest(&mut b), b"bye\n");
    let mut c = way.open();
    greeted(&mut c);
    c.write_all(b"e").unwrap();
    c.finish();
    assert_eq!(rest(&mut c), b"bye\n");
    s.way_in.set_limit(None);
    assert_eq!(s.way_in.connections(), 0);
}

/// The whole of [`exercise`], both ways in, on `guest`.
fn serves(guest: Guest, short: usize) {
    let publish = [Publish::tcp(PORT), Publish::tcp(NOBODY)];
    let Some(s) = Server::start(guest, &["7000", "4"], &publish, |b| b) else {
        return;
    };
    // A port the system chose, on both of the host's loopbacks (where it
    // has both).
    let v4 = s.port(PORT, false).unwrap();
    assert!(v4.ip().is_loopback() && v4.port() != 0, "{v4}");
    if let Some(v6) = s.port(PORT, true) {
        assert_eq!(
            (v6.ip(), v6.port()),
            (IpAddr::V6(Ipv6Addr::LOCALHOST), v4.port())
        );
    }
    exercise(&s, &ViaHandle(&s), short);
    exercise(&s, &ViaPort(&s), short);
    let backend = s.quit();
    eprintln!("served on {guest:?}: backend {backend}");
}

#[test]
fn a_guest_serves_connections_from_outside() {
    serves(Guest::Native, 200);
}

#[test]
fn a_guest_on_the_interpreter_serves_connections_from_outside() {
    serves(Guest::Interp, 40);
}

#[test]
fn an_aarch64_guest_serves_connections_from_outside() {
    serves(Guest::Aarch64, 40);
}

#[test]
fn a_32_bit_arm_guest_serves_connections_from_outside() {
    serves(Guest::Arm, 40);
}

/// The server's greeting to `c`.
fn greeting(mut c: impl Conn) -> String {
    let hello = line(&mut c);
    c.write_all(b"e").unwrap();
    c.finish();
    assert_eq!(rest(&mut c), b"bye\n");
    hello
}

/// Whether this host has an IPv6 loopback to listen on.
fn host_has_ipv6() -> bool {
    let has = TcpListener::bind((Ipv6Addr::LOCALHOST, 0)).is_ok();
    if !has {
        eprintln!("skipping the connections over the host's ::1: it has none");
    }
    has
}

/// Which listener takes a connection, and the addresses it sees, by the
/// family it came over: IPv4 and IPv6 from the host's two loopbacks, and
/// through the handle a peer that is shown as itself.
#[test]
fn each_family_reaches_a_listener_and_sees_a_peer_it_can_name() {
    let tcp = |a: SocketAddr| {
        let c = TcpStream::connect(a).unwrap();
        c.set_read_timeout(Some(LONG)).unwrap();
        let from = c.local_addr().unwrap().port();
        (c, from)
    };
    let v6 = host_has_ipv6();
    let peer4: SocketAddr = "203.0.113.7:4242".parse().unwrap();
    let peer6: SocketAddr = "[2001:db8::7]:4343".parse().unwrap();

    // A listener on [::] that takes IPv4 too: IPv4 peers as mapped
    // addresses, IPv6 ones as they are.
    let Some(s) = Server::start(Guest::Native, &["7000", "d"], &[Publish::tcp(PORT)], |b| b) else {
        return;
    };
    let (c, from) = tcp(s.port(PORT, false).unwrap());
    assert_eq!(
        greeting(c),
        format!("hello peer=::ffff:10.0.2.2 {from} local=::ffff:127.0.0.1 {PORT}")
    );
    if v6 {
        let (c, from) = tcp(s.port(PORT, true).unwrap());
        assert_eq!(
            greeting(c),
            format!("hello peer=fd00:6e78::2 {from} local=::1 {PORT}")
        );
    }
    assert_eq!(
        greeting(s.way_in.connect_from(PORT, peer4).unwrap()),
        format!("hello peer=::ffff:203.0.113.7 4242 local=::ffff:127.0.0.1 {PORT}")
    );
    assert_eq!(
        greeting(s.way_in.connect_from(PORT, peer6).unwrap()),
        format!("hello peer=2001:db8::7 4343 local=::1 {PORT}")
    );
    s.quit();

    // An IPv4 listener, in a VM with a network: its own address on the
    // link is what it listens on, and an IPv6 peer is the IPv4 gateway.
    let Some(s) = Server::start(Guest::Native, &["7000", "4"], &[Publish::tcp(PORT)], |b| {
        b.network(Network::Host)
    }) else {
        return;
    };
    let (c, from) = tcp(s.port(PORT, false).unwrap());
    assert_eq!(
        greeting(c),
        format!("hello peer=10.0.2.2 {from} local=10.0.2.15 {PORT}")
    );
    if v6 {
        let (c, from) = tcp(s.port(PORT, true).unwrap());
        assert_eq!(
            greeting(c),
            format!("hello peer=10.0.2.2 {from} local=10.0.2.15 {PORT}")
        );
    }
    assert_eq!(
        greeting(s.way_in.connect_from(PORT, peer4).unwrap()),
        format!("hello peer=203.0.113.7 4242 local=10.0.2.15 {PORT}")
    );
    assert_eq!(
        greeting(s.way_in.connect_from(PORT, peer6).unwrap()),
        format!("hello peer=10.0.2.2 4343 local=10.0.2.15 {PORT}")
    );
    s.quit();

    // An IPv6-only listener, published on the host's ::1 alone: an IPv4
    // peer is the IPv6 gateway.
    let only6 = if v6 {
        vec![Publish::tcp(PORT).on_address(Ipv6Addr::LOCALHOST.into())]
    } else {
        Vec::new()
    };
    let Some(s) = Server::start(Guest::Native, &["7000", "6"], &only6, |b| b) else {
        return;
    };
    if v6 {
        assert_eq!(s.ports.len(), 1, "{:?}", s.ports);
        let host = s.port(PORT, true).unwrap();
        let (c, from) = tcp(host);
        assert_eq!(
            greeting(c),
            format!("hello peer=fd00:6e78::2 {from} local=::1 {PORT}")
        );
        // Nothing of it on the IPv4 loopback.
        let e = TcpStream::connect(("127.0.0.1", host.port())).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::ConnectionRefused);
    }
    assert_eq!(
        greeting(s.way_in.connect_from(PORT, peer4).unwrap()),
        format!("hello peer=fd00:6e78::2 4242 local=::1 {PORT}")
    );
    s.quit();
}

/// The guest's `listen` backlog is the queue's length from outside too:
/// one more than it, as Linux counts, and whoever comes after is refused
/// until the guest accepts.
#[test]
fn a_full_backlog_refuses_until_the_guest_accepts() {
    let Some(s) = Server::start(
        Guest::Native,
        &["7000", "4", "hold", "2"],
        &[Publish::tcp(PORT)],
        |b| b,
    ) else {
        return;
    };
    let host = s.port(PORT, false).unwrap();
    let tcp = || {
        let c = TcpStream::connect(host).unwrap();
        c.set_read_timeout(Some(LONG)).unwrap();
        c
    };
    wait("the gate listens", || s.way_in.listening(PORT + 1));
    // Three wait (a backlog of 2), from both ways in.
    let mut a = s.way_in.connect(PORT).unwrap();
    let mut b = tcp();
    wait("the second is queued", || s.way_in.connections() == 2);
    let mut c = s.way_in.connect(PORT).unwrap();
    // No fourth.
    assert_eq!(s.way_in.connect(PORT).unwrap_err(), Refused::BacklogFull);
    reset(host);
    assert_eq!(s.way_in.connections(), 3);
    // The guest starts accepting: the three are served, in the order they
    // came, and there is room again.
    drop(s.way_in.connect(PORT + 1).unwrap());
    let from = b.local_addr().unwrap().port();
    let in_turn = |c: &mut dyn ReadWrite, port: Option<u16>| {
        let hello = line(c);
        match port {
            Some(p) => assert_eq!(
                hello,
                format!("hello peer=10.0.2.2 {p} local=127.0.0.1 {PORT}")
            ),
            None => assert!(hello.starts_with("hello peer=10.0.2.2 "), "{hello}"),
        }
        c.write_all(b"ex").unwrap();
        c.end();
        assert_eq!(rest(c), b"xbye\n");
    };
    in_turn(&mut a, None);
    in_turn(&mut b, Some(from));
    in_turn(&mut c, None);
    let again = tcp();
    let from = again.local_addr().unwrap().port();
    assert_eq!(
        greeting(again),
        format!("hello peer=10.0.2.2 {from} local=127.0.0.1 {PORT}")
    );
    s.quit();
}

/// Either kind of connection.
trait ReadWrite: Read + Write {
    fn end(&mut self);
}

impl<C: Conn> ReadWrite for C {
    fn end(&mut self) {
        self.finish();
    }
}

/// A port in use fails the start, naming it, before anything of the guest
/// is looked at, and leaves nothing behind.
#[test]
fn a_port_in_use_fails_the_start_by_name() {
    let _vm = one_vm();
    let taken_v4 = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = taken_v4.local_addr().unwrap().port();
    // (A program that isn't there: an error about it would mean the guest
    // was looked at first.)
    let sandbox = Sandbox::builder()
        .command(["/work/absent"])
        .publish(Publish::tcp(PORT).on_port(port))
        .build();
    let named = format!("can't publish 127.0.0.1:{port} (for guest port {PORT})");
    let e = sandbox.publish_ports().unwrap_err().to_string();
    assert!(e.contains(&named), "{e}");
    let e = sandbox.execute().unwrap_err().to_string();
    assert!(e.contains(&named), "{e}");

    // The command says the same and runs nothing.
    let out = Command::new(NIXVM)
        .args(["run", "--empty-root", "--no-workdir", "-p"])
        .arg(format!("{port}:{PORT}"))
        .args(["--", "/work/absent"])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1));
    let said = String::from_utf8_lossy(&out.stderr);
    assert!(said.contains(&named) && !said.contains("absent"), "{said}");

    // Taken on the IPv6 loopback only: the IPv4 one, bound first, is let
    // go again.
    if host_has_ipv6() {
        let (taken, port) = (0..64)
            .find_map(|_| {
                let l = TcpListener::bind((Ipv6Addr::LOCALHOST, 0)).ok()?;
                let port = l.local_addr().ok()?.port();
                // (Free on IPv4 at this moment, and left so.)
                TcpListener::bind(("127.0.0.1", port)).ok()?;
                Some((l, port))
            })
            .unwrap();
        let sandbox = Sandbox::builder()
            .command(["/work/absent"])
            .publish(Publish::tcp(PORT).on_port(port))
            .build();
        let e = sandbox.execute().unwrap_err().to_string();
        assert!(e.contains(&format!("can't publish [::1]:{port}")), "{e}");
        let e = TcpStream::connect(("127.0.0.1", port)).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::ConnectionRefused);
        drop(taken);
    }

    // A snapshot on exit couldn't hold the port: said at the start, with
    // nothing bound.
    let sandbox = Sandbox::builder()
        .command(["/work/absent"])
        .publish(Publish::tcp(PORT).on_port(port))
        .snapshot_on_exit("/nonexistent/snapshot")
        .build();
    drop(taken_v4);
    let e = sandbox.execute().unwrap_err().to_string();
    assert!(e.contains("published ports (-p) and a snapshot"), "{e}");
    TcpListener::bind(("127.0.0.1", port)).unwrap();

    // And with nothing published, nothing is bound.
    let plain = Sandbox::builder().command(["/work/absent"]).build();
    assert_eq!(plain.publish_ports().unwrap(), []);
}

/// A snapshot of a VM with published ports is refused, naming them; one of
/// a VM that only the handle leads into is taken, and its connection from
/// outside is a reset one in the restored machine, which listens as
/// before.
#[test]
fn a_snapshot_is_refused_with_published_ports_and_resets_a_connection_without() {
    let Some(s) = Server::start(Guest::Native, &["7000", "4"], &[Publish::tcp(PORT)], |b| b) else {
        return;
    };
    let why = s.ctl.snapshot_blocker().unwrap().unwrap();
    assert!(why.contains("published ports (-p)"), "{why}");
    let e = s.ctl.snapshot(std::io::sink()).unwrap_err().to_string();
    assert!(e.contains("published ports (-p)"), "{e}");
    // Refused, and none the worse for it.
    let c = TcpStream::connect(s.port(PORT, false).unwrap()).unwrap();
    c.set_read_timeout(Some(LONG)).unwrap();
    assert!(greeting(c).starts_with("hello "));
    s.quit();

    let Some(s) = Server::start(Guest::Native, &["7000", "4"], &[], |b| b) else {
        return;
    };
    assert_eq!(s.ctl.snapshot_blocker().unwrap(), None);
    // One connection the guest is serving (it waits for its first byte).
    let mut held = s.way_in.connect(PORT).unwrap();
    assert!(line(&mut held).starts_with("hello "));
    let image = Capture::new();
    s.ctl.snapshot(image.writer()).unwrap();
    // The run goes on with it.
    held.write_all(b"e").unwrap();
    held.finish();
    assert_eq!(rest(&mut held), b"bye\n");
    s.quit();

    let vm = one_vm();
    let _watchdog = watchdog("a restored server");
    // (A restored sandbox stays on the thread that made it.)
    let (image, tx_ctl) = (image.contents(), mpsc::channel());
    let (tx, rx) = tx_ctl;
    let out = Capture::new();
    let stdout = out.writer();
    let run = std::thread::spawn(move || {
        let restored = Sandbox::restore(&image[..], RestoreOptions::default()).unwrap();
        tx.send((restored.controller(), restored.ingress()))
            .unwrap();
        restored.stdout(stdout).execute()
    });
    let (ctl, way_in) = rx.recv_timeout(LONG).unwrap();
    wait("the restored machine runs", || {
        assert!(
            !run.is_finished(),
            "the restored guest ended: {}",
            out.text()
        );
        ctl.is_running()
    });
    // The connection it held was reset by the restore, and it went back
    // to its listener.
    wait("the restored guest listens", || way_in.listening(PORT));
    assert!(greeting(way_in.connect(PORT).unwrap()).starts_with("hello "));
    let mut q = way_in.connect(PORT).unwrap();
    line(&mut q);
    q.write_all(b"q").unwrap();
    assert_eq!(line(&mut q), "PASS");
    assert!(run.join().unwrap().unwrap().success());
    drop(vm);
}

/// A pumped machine (what a browser tab runs, with no thread of its own)
/// takes connections between pumps: the opener never waits, and nothing
/// asks to be pumped again for a guest that only listens.
#[test]
fn a_pumped_vm_takes_connections_between_pumps() {
    let _vm = one_vm();
    let Some(dir) = Guest::Native.dir() else {
        return;
    };
    let mut vm = nixvm::vm::Vm::boot_root(
        Box::new(nixvm::fs::Passthrough::new(dir)),
        ["/ingress", "7000", "4"].map(String::from).to_vec(),
        64 << 20,
    )
    .unwrap();
    vm.close_stdin();
    let way_in = vm.ingress();
    assert!(!way_in.listening(PORT));
    assert_eq!(vm.pump().unwrap().exit_code, None);
    assert!(way_in.listening(PORT) && !vm.has_pending_work());

    // Read what the guest has for `c` after a pump.
    let said = |vm: &mut nixvm::vm::Vm, c: &mut GuestStream| {
        assert_eq!(vm.pump().unwrap().exit_code, None);
        let mut all = Vec::new();
        let mut buf = [0u8; 256];
        loop {
            match c.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => all.extend_from_slice(&buf[..n]),
                Err(e) if e.kind() == ErrorKind::WouldBlock => break,
                Err(e) => panic!("{e}"),
            }
        }
        String::from_utf8(all).unwrap()
    };
    let mut c = way_in.connect(PORT).unwrap();
    c.set_nonblocking(true);
    // The guest hasn't run: nothing yet, and no waiting for it.
    assert_eq!(
        c.read(&mut [0; 8]).unwrap_err().kind(),
        ErrorKind::WouldBlock
    );
    let hello = said(&mut vm, &mut c);
    let from = c.shown_peer().port();
    assert_eq!(
        hello,
        format!("hello peer=10.0.2.2 {from} local=127.0.0.1 {PORT}\n")
    );
    c.write_all(b"eping").unwrap();
    assert_eq!(said(&mut vm, &mut c), "ping");
    c.shutdown_write();
    assert_eq!(said(&mut vm, &mut c), "bye\n");
    assert_eq!(c.read(&mut [0; 8]).unwrap(), 0);
    assert_eq!(way_in.connections(), 0);

    let mut q = way_in.connect(PORT).unwrap();
    q.set_nonblocking(true);
    q.write_all(b"q").unwrap();
    let step = vm.pump().unwrap();
    assert_eq!(step.exit_code, Some(0), "{step:?}");
    let mut last = String::new();
    q.read_to_string(&mut last).unwrap();
    assert!(last.ends_with("PASS\n"), "{last}");
}

/// A real userland's server, with `NIXVM_ALPINE_TAR` naming an
/// uncompressed Alpine root (as `tests/alpine_boot.rs` takes one): busybox
/// `nc -l` in a pumped machine, reached through the handle, both ways and
/// to its end.
#[test]
fn busybox_nc_listens_for_a_connection_from_outside() {
    let Ok(tar) = std::env::var("NIXVM_ALPINE_TAR") else {
        eprintln!("NIXVM_ALPINE_TAR not set; skipping busybox nc from outside");
        return;
    };
    nixvm::env::Env::from_process().install();
    let tar = std::fs::read(&tar).expect("read the Alpine tar");
    let _vm = one_vm();
    let script = "echo from-busybox | nc -l -p 7000; echo nc ended $?";
    let argv = ["/bin/busybox", "sh", "-c", script].map(String::from);
    let mut vm = nixvm::vm::Vm::boot(&tar, argv.to_vec(), 256 << 20).expect("boot busybox");
    vm.close_stdin();
    let way_in = vm.ingress();
    let mut out = Vec::new();
    // Pump until `done` (each pump runs the guest until it waits again).
    let mut pump_until =
        |vm: &mut nixvm::vm::Vm, what: &str, done: &mut dyn FnMut(&[u8]) -> bool| {
            let end = Instant::now() + LONG;
            loop {
                let step = vm.pump().expect("pump");
                out.extend_from_slice(&step.stdout);
                out.extend_from_slice(&step.stderr);
                if done(&out) {
                    return step.exit_code;
                }
                assert!(
                    step.exit_code.is_none() && Instant::now() < end,
                    "never {what}: {}",
                    String::from_utf8_lossy(&out)
                );
            }
        };
    pump_until(&mut vm, "listening", &mut |_| way_in.listening(PORT));
    let mut c = way_in.connect(PORT).unwrap();
    c.set_nonblocking(true);
    c.write_all(b"to-busybox\n").unwrap();
    c.shutdown_write();
    // What nc was given to send, then its end; and what it was sent, on its
    // stdout, before it ends in turn.
    let mut got = Vec::new();
    let mut ended = false;
    pump_until(&mut vm, "answered", &mut |_| {
        let mut buf = [0u8; 64];
        loop {
            match c.read(&mut buf) {
                Ok(0) => ended = true,
                Ok(n) => {
                    got.extend_from_slice(&buf[..n]);
                    continue;
                }
                Err(e) if e.kind() == ErrorKind::WouldBlock => {}
                Err(e) => panic!("{e}"),
            }
            return ended;
        }
    });
    assert_eq!(String::from_utf8_lossy(&got), "from-busybox\n");
    let code = pump_until(&mut vm, "ended", &mut |out| out.ends_with(b"nc ended 0\n"));
    assert_eq!(String::from_utf8_lossy(&out), "to-busybox\nnc ended 0\n");
    assert_eq!(code.or_else(|| vm.pump().unwrap().exit_code), Some(0));
}

/// A `nixvm` process, killed if the test leaves it.
struct Vm(Child);

impl Drop for Vm {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

impl Vm {
    /// `nixvm run --empty-root <options> -- /work/ingress 7000 4` in
    /// `dir`, and where it says it published [`PORT`]: the first `want`
    /// lines `nixvm: published <host address> -> 7000/tcp` on its stderr.
    fn run(dir: &Path, options: &[&std::ffi::OsStr], want: usize) -> (Self, Vec<SocketAddr>) {
        let mut vm = Self(
            Command::new(NIXVM)
                .args(["run", "--empty-root", "--workdir"])
                .arg(dir)
                .args(options)
                .args(["--", "/work/ingress", "7000", "4"])
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .unwrap(),
        );
        let err = vm.0.stderr.take().unwrap();
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            use std::io::BufRead;
            for l in std::io::BufReader::new(err).lines() {
                let Ok(l) = l else { break };
                eprintln!("nixvm run: {l}");
                if tx.send(l).is_err() {
                    break;
                }
            }
        });
        // The ports are said before the guest runs.
        let mut hosts = Vec::new();
        while hosts.len() < want {
            let l = rx
                .recv_timeout(LONG)
                .unwrap_or_else(|e| panic!("no published port said ({e}); had {hosts:?}"));
            if let Some(host) = l
                .strip_prefix("nixvm: published ")
                .and_then(|l| l.strip_suffix(" -> 7000/tcp"))
            {
                hosts.push(host.parse().unwrap());
            }
        }
        (vm, hosts)
    }

    /// The exit status, once its stdout is at its end.
    fn end(mut self) -> (Option<i32>, String) {
        let mut out = String::new();
        self.0
            .stdout
            .take()
            .unwrap()
            .read_to_string(&mut out)
            .unwrap();
        (self.0.wait().unwrap().code(), out)
    }
}

/// A connection to `host` that the guest answers, with its greeting: one
/// made before the guest listens is reset, so it is made again.
fn served(host: SocketAddr) -> (TcpStream, String) {
    let end = Instant::now() + LONG;
    loop {
        let greeted = TcpStream::connect(host).and_then(|mut c| {
            c.set_read_timeout(Some(LONG))?;
            let hello = try_line(&mut c)?;
            Ok((c, hello))
        });
        match greeted {
            Ok((c, hello)) if hello.starts_with("hello ") => return (c, hello),
            Ok((_, other)) => panic!("{other:?}"),
            Err(e) if e.kind() == ErrorKind::ConnectionReset => {}
            Err(e) => panic!("{e}"),
        }
        assert!(Instant::now() < end, "the guest never listened on {host}");
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// `nixvm run -p`: the port the system chose is said on stderr, both
/// loopbacks lead to the guest, also with `--no-network` (a way in only),
/// and nothing listens once it has exited.
#[test]
fn nixvm_run_publishes_a_port_says_which_and_closes_it() {
    let _vm = one_vm();
    let Some(dir) = Guest::Native.dir() else {
        return;
    };
    // The IPv4 loopback's first, then the IPv6 one's if the host has one.
    let want = if host_has_ipv6() { 2 } else { 1 };
    let (vm, hosts) = Vm::run(
        dir,
        &["--no-network".as_ref(), "-p".as_ref(), "7000".as_ref()],
        want,
    );
    assert!(
        hosts[0].ip().is_loopback() && hosts[0].is_ipv4(),
        "{hosts:?}"
    );
    assert!(
        hosts
            .iter()
            .all(|h| h.port() == hosts[0].port() && h.port() != 0)
    );
    for host in &hosts {
        let (mut c, hello) = served(*host);
        let from = c.local_addr().unwrap().port();
        assert_eq!(
            hello,
            format!("hello peer=10.0.2.2 {from} local=127.0.0.1 {PORT}")
        );
        c.write_all(b"eping").unwrap();
        c.finish();
        assert_eq!(rest(&mut c), b"pingbye\n");
    }
    let (mut q, _) = served(hosts[0]);
    q.write_all(b"q").unwrap();
    assert_eq!(line(&mut q), "PASS");
    assert_eq!(vm.end(), (Some(0), String::new()));
    for host in hosts {
        let e = TcpStream::connect(host).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::ConnectionRefused, "{host}");
    }
}

/// What `-p` doesn't take is said, and nothing runs.
#[test]
fn nixvm_run_refuses_what_it_cant_publish() {
    // Not beside another test either: a child being started holds copies of
    // this process's sockets until it runs its program, and on macOS a
    // listener closed meanwhile keeps its port (and takes connections) that
    // long, which the tests that check a port is free again would see.
    let _vm = one_vm();
    for (value, why) in [
        ("53/udp", "only TCP ports can be published"),
        ("8000-8010:8000-8010", "port ranges can't be published yet"),
        ("localhost:8080:80", "not an IPv4 address"),
        ("8080:0", "the guest port can't be 0"),
    ] {
        let out = Command::new(NIXVM)
            .args(["run", "--empty-root", "--no-workdir", "-p", value])
            .args(["--", "/work/absent"])
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(1), "{value}");
        let said = String::from_utf8_lossy(&out.stderr);
        assert!(
            said.contains(why) && !said.contains("absent"),
            "{value}: {said}"
        );
    }
    let out = Command::new(NIXVM)
        .args(["run", "--empty-root", "--publish"])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1));
    let said = String::from_utf8_lossy(&out.stderr);
    assert!(said.contains("--publish needs"), "{said}");
}

/// A snapshot and a live update of a machine with published ports, asked
/// for through its control socket, are refused naming them, and the
/// machine serves on as it was.
#[test]
fn a_snapshot_and_a_live_update_are_refused_by_name_with_published_ports() {
    let _vm = one_vm();
    let Some(dir) = Guest::Native.dir() else {
        return;
    };
    let scratch = Path::new(env!("CARGO_TARGET_TMPDIR")).join("publish");
    let sock = scratch.join(format!("ctl.{}.sock", std::process::id()));
    let snap = scratch.join(format!("refused.{}.nxs", std::process::id()));
    let _ = std::fs::remove_file(&sock);
    let (vm, hosts) = Vm::run(
        dir,
        &[
            "--control".as_ref(),
            sock.as_os_str(),
            "-p".as_ref(),
            "127.0.0.1::7000".as_ref(),
        ],
        1,
    );
    let (mut c, _) = served(hosts[0]);
    c.write_all(b"e!").unwrap();
    c.finish();
    assert_eq!(rest(&mut c), b"!bye\n");
    // One address named: that one alone.
    if host_has_ipv6() {
        let e = TcpStream::connect((Ipv6Addr::LOCALHOST, hosts[0].port())).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::ConnectionRefused);
    }
    let nixvm = |words: &[&std::ffi::OsStr]| {
        let out = Command::new(NIXVM).args(words).output().unwrap();
        (
            out.status.success(),
            String::from_utf8_lossy(&out.stdout).into_owned(),
            String::from_utf8_lossy(&out.stderr).into_owned(),
        )
    };
    let pid = |status: &str| {
        status
            .lines()
            .find_map(|l| l.strip_prefix("host-pid "))
            .unwrap_or_else(|| panic!("{status}"))
            .to_string()
    };
    let control = ["--control".as_ref(), sock.as_os_str()];
    let (ok, status, e) = nixvm(&[&["ctl".as_ref()], &control[..], &["status".as_ref()]].concat());
    assert!(ok, "{e}");
    let before = pid(&status);

    let (ok, _, e) = nixvm(
        &[
            &["snapshot".as_ref(), "take".as_ref()],
            &control[..],
            &[snap.as_os_str()],
        ]
        .concat(),
    );
    assert!(!ok && e.contains("published ports (-p)"), "{e}");
    assert!(!snap.exists());
    let (ok, _, e) = nixvm(&[&["update".as_ref(), "--restart".as_ref()], &control[..]].concat());
    assert!(!ok && e.contains("published ports (-p)"), "{e}");

    // The same process, the same port, still served.
    let (ok, status, e) = nixvm(&[&["ctl".as_ref()], &control[..], &["status".as_ref()]].concat());
    assert!(ok, "{e}");
    assert_eq!(pid(&status), before);
    let (mut q, _) = served(hosts[0]);
    q.write_all(b"q").unwrap();
    assert_eq!(line(&mut q), "PASS");
    assert_eq!(vm.end(), (Some(0), String::new()));
    assert!(!sock.exists());
}
