//! Darwin (Mach-O) guests end to end, on rsemu's AArch64 core: a static
//! program (`LC_UNIXTHREAD`) and a dynamic one (`LC_MAIN`) started through a
//! stand-in `dyld`, both making Darwin system calls and Mach traps
//! themselves (see `tests/darwin/`).
//!
//! The programs are built when the test runs, with `clang -target
//! arm64-apple-macos13` and `ld64.lld` (found on `PATH`, under
//! `/usr/lib/llvm/*/bin`, or named by `NIXVM_CLANG`/`NIXVM_LD64`); without
//! them the test says "skipping". A real macOS userland runs the same way
//! from a root named by `NIXVM_DARWIN_ROOT` (an extracted darwin-jail root,
//! say): `/bin/echo` there, or "skipping" without one.
//!
//! ```text
//! cargo test --features darwin --test darwin -- --nocapture
//! ```
#![cfg(feature = "darwin")]

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};

use nixvm::Sandbox;
use nixvm::abi::Arch;

/// x86-64 guests: the same, with that CPU's programs.
#[path = "darwin/x86.rs"]
mod x86;

/// arm64e programs: pointer authentication, on the software CPU.
#[path = "darwin/arm64e.rs"]
mod arm64e;

/// A writer the test reads back.
#[derive(Clone, Default)]
struct Capture(Arc<Mutex<Vec<u8>>>);

impl Write for Capture {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(b);
        Ok(b.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Capture {
    fn text(&self) -> String {
        String::from_utf8_lossy(&self.0.lock().unwrap()).into_owned()
    }
}

struct TempDir(PathBuf);

impl TempDir {
    /// A directory of its own: one per call, so a test and its run on the
    /// software CPU (tests/darwin/arm64e.rs), side by side in one process,
    /// build and remove theirs apart.
    fn new(tag: &str) -> Self {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("nixvm-darwin-{tag}-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        Self(p)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A tool from `env`, `PATH`, or the newest `/usr/lib/llvm/*/bin`.
fn tool(env: &str, name: &str) -> Option<PathBuf> {
    if let Some(p) = std::env::var_os(env) {
        return Some(PathBuf::from(p));
    }
    let on_path = std::env::var_os("PATH").and_then(|path| {
        std::env::split_paths(&path)
            .map(|d| d.join(name))
            .find(|p| p.is_file())
    });
    if on_path.is_some() {
        return on_path;
    }
    let mut llvm: Vec<PathBuf> = std::fs::read_dir("/usr/lib/llvm")
        .ok()?
        .flatten()
        .map(|e| e.path().join("bin").join(name))
        .filter(|p| p.is_file())
        .collect();
    llvm.sort();
    llvm.pop()
}

/// The toolchain, or `None` having said why the test skips.
fn toolchain() -> Option<(PathBuf, PathBuf)> {
    let (Some(clang), Some(ld)) = (tool("NIXVM_CLANG", "clang"), tool("NIXVM_LD64", "ld64.lld"))
    else {
        eprintln!("no clang and ld64.lld to build arm64 Mach-O test programs; skipping");
        return None;
    };
    // An arm64 Darwin object at all?
    let probe = Command::new(&clang)
        .args(["-target", "arm64-apple-macos13", "--print-targets"])
        .output();
    if !probe.is_ok_and(|o| o.status.success()) {
        eprintln!(
            "{} can't target arm64-apple-macos13; skipping",
            clang.display()
        );
        return None;
    }
    Some((clang, ld))
}

fn src(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/darwin")
        .join(name)
}

fn run(cmd: &mut Command) {
    let out = cmd.output().expect("run the toolchain");
    assert!(
        out.status.success(),
        "{cmd:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

/// Assemble `file` and return its `__text` section's bytes (it must be
/// position-independent: no relocations).
fn assemble(clang: &Path, file: &str, dir: &Path) -> Vec<u8> {
    let obj = dir.join(format!("{file}.o"));
    run(Command::new(clang)
        .args(["-target", "arm64-apple-macos13", "-c"])
        .arg(src(file))
        .arg("-o")
        .arg(&obj));
    let o = std::fs::read(&obj).unwrap();
    let u32_at = |at: usize| u32::from_le_bytes(o[at..at + 4].try_into().unwrap());
    let u64_at = |at: usize| u64::from_le_bytes(o[at..at + 8].try_into().unwrap());
    let ncmds = u32_at(16);
    let mut at = 32;
    for _ in 0..ncmds {
        let (cmd, size) = (u32_at(at), u32_at(at + 4) as usize);
        if cmd == 0x19 {
            let nsects = u32_at(at + 64) as usize;
            for i in 0..nsects {
                let s = at + 72 + i * 80;
                if &o[s..s + 6] == b"__text" {
                    let (len, off, nreloc) = (u64_at(s + 40), u32_at(s + 48), u32_at(s + 60));
                    assert_eq!(nreloc, 0, "{file} must need no relocations");
                    return o[off as usize..off as usize + len as usize].to_vec();
                }
            }
        }
        at += size;
    }
    panic!("{file}: no __text section");
}

/// An arm64 image of `filetype` (2: a program, 7: a dynamic linker) whose
/// `__TEXT` at `base` holds `code` at offset 0x1000, started there by an
/// `LC_UNIXTHREAD`.
fn thread_image(filetype: u32, base: u64, code: &[u8]) -> Vec<u8> {
    let mut cmds: Vec<u8> = Vec::new();
    let mut n = 0;
    let p32 = |v: &mut Vec<u8>, x: u32| v.extend_from_slice(&x.to_le_bytes());
    let p64 = |v: &mut Vec<u8>, x: u64| v.extend_from_slice(&x.to_le_bytes());
    let segment =
        |cmds: &mut Vec<u8>, name: &[u8], addr: u64, size: u64, filesize: u64, prot: u32| {
            p32(cmds, 0x19);
            p32(cmds, 72);
            let mut nm = [0u8; 16];
            nm[..name.len()].copy_from_slice(name);
            cmds.extend_from_slice(&nm);
            p64(cmds, addr);
            p64(cmds, size);
            p64(cmds, 0);
            p64(cmds, filesize);
            p32(cmds, prot);
            p32(cmds, prot);
            p32(cmds, 0);
            p32(cmds, 0);
        };
    if filetype == 2 {
        segment(&mut cmds, b"__PAGEZERO", 0, base, 0, 0);
        n += 1;
    }
    let filesize = 0x1000 + code.len() as u64;
    segment(
        &mut cmds,
        b"__TEXT",
        base,
        filesize.div_ceil(0x4000) * 0x4000,
        filesize,
        5,
    );
    n += 1;
    // LC_UNIXTHREAD, ARM_THREAD_STATE64: x0-x28, fp, lr, sp, pc, cpsr.
    p32(&mut cmds, 0x5);
    p32(&mut cmds, 16 + 68 * 4);
    p32(&mut cmds, 6);
    p32(&mut cmds, 68);
    for i in 0..34 {
        p64(&mut cmds, if i == 32 { base + 0x1000 } else { 0 });
    }
    n += 1;
    let mut out = Vec::new();
    for w in [
        0xfeed_facf,
        0x0100_000c,
        0,
        filetype,
        n,
        cmds.len() as u32,
        0,
        0,
    ] {
        p32(&mut out, w);
    }
    out.extend_from_slice(&cmds);
    out.resize(0x1000, 0);
    out.extend_from_slice(code);
    out
}

/// A root with the test programs: `/bin/static`, `/bin/probe` and its
/// `/usr/lib/dyld`, and the files `probe` looks at.
fn build_root(clang: &Path, ld: &Path, dir: &Path) -> PathBuf {
    let root = dir.join("root");
    for d in ["bin", "usr/lib", "etc", "probe-dir", "tmp"] {
        std::fs::create_dir_all(root.join(d)).unwrap();
    }
    let dyld = thread_image(7, 0, &assemble(clang, "dyld.S", dir));
    std::fs::write(root.join("usr/lib/dyld"), dyld).unwrap();
    let st = thread_image(2, 0x1_0000_0000, &assemble(clang, "static.S", dir));
    std::fs::write(root.join("bin/static"), st).unwrap();
    let obj = dir.join("probe.o");
    run(Command::new(clang)
        .args([
            "-target",
            "arm64-apple-macos13",
            "-ffreestanding",
            "-fno-builtin",
            "-fno-stack-protector",
            "-fno-stack-check",
            "-O1",
            "-c",
        ])
        .arg(src("probe.c"))
        .arg("-o")
        .arg(&obj));
    run(Command::new(ld)
        .args([
            "-arch",
            "arm64",
            "-platform_version",
            "macos",
            "13.0",
            "13.0",
            "-e",
            "_main",
            "-o",
        ])
        .arg(root.join("bin/probe"))
        .arg(&obj));
    build_program(clang, ld, dir, &root, "sockets", "arm64");
    std::fs::write(root.join("etc/darwin-probe"), "probe-data\n").unwrap();
    std::fs::write(root.join("probe-dir/alpha"), "").unwrap();
    std::fs::write(root.join("probe-dir/beta"), "").unwrap();
    root
}

/// Build `tests/darwin/<name>.c` for `arch` (ld64's name for it) the way the
/// probe is built — freestanding, `main` its entry for the stand-in dyld —
/// as `/bin/<name>` in `root`.
fn build_program(clang: &Path, ld: &Path, dir: &Path, root: &Path, name: &str, arch: &str) {
    let obj = dir.join(format!("{name}.o"));
    run(Command::new(clang)
        .args([
            "-target",
            &format!("{arch}-apple-macos13"),
            "-ffreestanding",
            "-fno-builtin",
            "-fno-stack-protector",
            "-fno-stack-check",
            "-O1",
            "-c",
        ])
        .arg(src(&format!("{name}.c")))
        .arg("-o")
        .arg(&obj));
    run(Command::new(ld)
        .args([
            "-arch",
            arch,
            "-platform_version",
            "macos",
            "13.0",
            "13.0",
            "-e",
            "_main",
            "-o",
        ])
        .arg(root.join("bin").join(name))
        .arg(&obj));
}

/// What `tests/darwin/sockets.c` prints when every socket call answers as
/// Darwin's does (the same on arm64 and x86-64).
const SOCKET_LINES: &[&str] = &[
    // What a VM has no meaning for, with XNU's errors: EAFNOSUPPORT,
    // EPROTONOSUPPORT, EPROTOTYPE, EOPNOTSUPP, ENOSYS, ENOTSOCK.
    "sock_af_system=47",
    "sock_af_route=47",
    "sock_af_none=47",
    "sock_raw=43",
    "sock_seqpacket=43",
    "sock_stream_udp=41",
    "pair_inet=102",
    "necp_open=78",
    "not_a_socket=38",
    // TCP over the VM's loopback.
    "reuseaddr_set=0",
    "reuseaddr=4",
    "tcp_bind=0",
    "tcp_listen=0",
    "acceptconn=2",
    "tcp_name_len=16",
    "tcp_name_sa_len=16",
    "tcp_name_family=2",
    "tcp_port_set=1",
    "name_cut=416",
    "accept_empty=35", // EAGAIN
    "kq_listen_idle=0",
    "tcp_connect=0",
    "kq_listen=11",
    "tcp_accept=1",
    "accept_len=16",
    "accept_family=2",
    "accept_nonblock=1",
    "tcp_peer=1",
    "so_type=1",
    "so_error=0",
    "nodelay=4",
    "so_timestamp=42", // ENOPROTOOPT
    "ip_bound_if=42",
    "dontwait=35",
    "tcp_send=5",
    "kq_read=15",
    "so_nread=5",
    "fionread=5",
    "peek=1",
    "tcp_recv=300",
    "kq_lowat_under=0",
    "kq_lowat=14",
    "kq_clear=101",
    "kq_write=1",
    "select=1",
    "poll=1",
    "rcvtimeo_set=0",
    "rcvtimeo=1",
    "rcvtimeo_expires=35",
    "rcvtimeo_bad=33", // EDOM
    "linger_ticks=250",
    "linger_secs=3",
    "shutdown=0",
    "kq_eof=1",
    "read_eof=0",
    "nosigpipe_set=0",
    "nosigpipe=1",
    "epipe_write=32",
    "epipe_writev=32",
    "epipe_send=32",
    "connectx=0",
    "connectx_cid=10",
    "connectx_accepted=1",
    "disconnectx=0",
    "disconnected=0",
    "connectx_tfo=22",
    // UDP, IPv4 and IPv6, and the batched calls.
    "udp_send=5",
    "udp_recv=1",
    "udp_from=16162",
    "sendmsg_x=2",
    "recvmsg_x=2",
    "recvmsg_x_len=35",
    "udp6_bind=0",
    "udp6_name=28283",
    "udp6_recv=1",
    // AF_UNIX: pairs, descriptors in control messages, peers, paths.
    "socketpair=0",
    "pair_read=1",
    "rights_send=1",
    "rights_recv=116",
    "rights_cmsg=1",
    "rights_use=1",
    "rights_cut=1",
    "creds_refused=22",
    "peercred=0",
    "peercred_shape=76010",
    "peerpid=1",
    "unix_bind=0",
    "unix_bind_again=1",
    "unix_connect=0",
    "unix_accept=1",
    "unix_name=1",
    "unix_peer=1",
    "unix_accepted_name=1",
    "iflist_err=0",
    "iflist=1102",
    "iflist_lo0=1",
    "ifflags=32841",
    "ifaddr=1",
    "if_unknown=6",
    "resolver_connect=0",
    "resolver_shared=1",
    "resolver_asked=1",
    "resolver_reply=68001",
    "resolver_error=65554",
    "resolver_name=1",
    "unix_no_path=2",
    "unix_absent=2",
    "getlogin=root",
    "setlogin=0",
    "getlogin_after=tester",
    "sockets done",
];

/// Check `out` (what `/bin/sockets` printed) against [`SOCKET_LINES`].
fn check_socket_lines(code: i32, out: &str, err: &str) {
    let lines: Vec<&str> = out.lines().collect();
    for w in SOCKET_LINES {
        assert!(lines.contains(w), "missing `{w}` in:\n{out}\nstderr: {err}");
    }
    assert_eq!(code, 0, "{out}{err}");
}

thread_local! {
    /// Whether this test's guests run on the software CPU whatever the host
    /// has: `tests/darwin/arm64e.rs` runs the real-root tests so.
    static SOFT_CPU: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Run `argv` in `root` on rsemu: (exit code, stdout, stderr).
fn boot(root: &Path, argv: &[&str]) -> (i32, String, String) {
    boot_with(root, argv, 256 << 20)
}

/// [`boot`] with `mem` bytes of guest memory.
fn boot_with(root: &Path, argv: &[&str], mem: u64) -> (i32, String, String) {
    boot_on(root, argv, mem, None)
}

/// [`boot_with`] on `network` (`None`: whatever `NIXVM_NET` says, which is
/// no network unless it is set).
fn boot_on(
    root: &Path,
    argv: &[&str],
    mem: u64,
    network: Option<nixvm::Network>,
) -> (i32, String, String) {
    let (out, err) = (Capture::default(), Capture::default());
    let mut builder = Sandbox::builder();
    if let Some(n) = network {
        builder = builder.network(n);
    }
    // A trace asked for (`NIXVM_DARWIN_TRACE`) is shown, each line with the
    // host thread its VM was started from (VMs run at the same time).
    if std::env::var_os("NIXVM_DARWIN_TRACE").is_some() {
        static ASKED: std::sync::Once = std::sync::Once::new();
        ASKED.call_once(|| {
            nixvm::env::Env::new()
                .with("NIXVM_DARWIN_TRACE", "1")
                .install();
        });
        let who = format!("{:?}", std::thread::current().id());
        builder = builder.on_notice(move |n| eprintln!("[{who}] {n}"));
    }
    let outcome = builder
        .arch(Arch::Aarch64)
        .prefer_interp(SOFT_CPU.get())
        .mem_bytes(mem)
        .root_dir(root)
        .no_work_dir()
        .command(argv.iter().copied())
        .stdout(out.clone())
        .stderr(err.clone())
        .execute()
        .expect("boot the Darwin program");
    for u in &outcome.unsupported {
        eprintln!("unsupported: {u:?}");
    }
    (outcome.exit_code, out.text(), err.text())
}

#[test]
fn darwin_programs_run_on_rsemu() {
    let Some((clang, ld)) = toolchain() else {
        return;
    };
    let dir = TempDir::new("progs");
    let root = build_root(&clang, &ld, &dir.0);

    // Static: the carry-flag error convention, no dyld.
    let (code, out, err) = boot(&root, &["/bin/static"]);
    assert_eq!((code, out.as_str()), (0, "static hello\n"), "stderr: {err}");

    // Dynamic, through the stand-in dyld: one line per check.
    let (code, out, err) = boot(&root, &["/bin/probe", "first-arg"]);
    eprintln!("{out}{err}");
    let want = [
        "argc=2",
        "argv1=first-arg",
        "apple0=executable_path=/bin/probe",
        "ptr_munge=1",
        "ostype=Darwin",
        "machine=arm64",
        "ncpu_ok=1",
        "pagesize=16384",
        "sysctl_unknown_errno=2",
        // PID 1 is launchd's: the first process is 2 to a Darwin task.
        "pid=2",
        "read=probe-data",
        "fstat_size=11",
        "fstat_mode=33188", // 0o100644
        "getpath=/etc/darwin-probe",
        "stat_size=11",
        "enoent=2",
        "dirents=7",
        "vnode=6",
        "task_self=259", // 0x103
        "task_for_pid=1",
        "reply_port_ok=1",
        "abstime_monotonic=1",
        "timebase_kr=0",
        "timebase=1001",
        "tsd=1",
        "mmap_aligned=1",
        "munmap=1",
        "vm_allocate_kr=0",
        "vm_aligned=1",
        "vm_deallocate_kr=0",
        "pipe=1",
        "getentropy=1",
        "sigmask=536870912", // 1 << 29: SIGUSR1 (30)
        "rlimit_nofile_ok=1",
        "ulock_wake=2",
        // psynch: libpthread's mutexes, read/write locks and condition
        // variables, as its kernel half answers them.
        "mutexdrop=0",
        "mutexwait=771",       // its sequence, K and E
        "mutexwait_fair=771",  // the drop made for the waiter after its U
        "rw_unlock_kept=517",  // the unlock's own L: kept for its waiter
        "rw_wrlock=259",       // one grant, K and E
        "rw_rdlock=256",       // one grant
        "rw_overlap=320",      // one more, with M
        "rw_as_mutex=10022",   // EINVAL
        "rw_longrdlock=10003", // ESRCH
        "rw_downgrade=0",
        "rw_unlock2=10045", // ENOTSUP
        "cvwait_signaled=256",
        "cvwait_no_place=10022",
        "cvclrprepost=0",
        "cvwait_timed=10060", // ETIMEDOUT
        "cvwait_dropped=771",
        // Files and structs.
        "statfs_on=/",
        "statfs_type=apfs",
        "statfs_bsize_ok=1",
        "getfsstat=1",
        "setxattr=0",
        "getxattr_size=5",
        "getxattr=hello",
        "listxattr=1",
        "setxattr_create=17",   // EEXIST
        "setxattr_replace=93",  // ENOATTR
        "setxattr_position=22", // EINVAL
        "fsetxattr=0",
        "fgetxattr=3",
        "flistxattr_size=24", // "com.example.note", "second"
        "removexattr=0",
        "getxattr_gone=93",
        "pathconf_name_max=255",
        "fpathconf_pipe_buf=512",
        "fpathconf_pipe_name=22",
        "pathconf_vdisable=22",
        "utimes=0",
        "utimes_atime=1000000000",
        "utimes_mtime=1234567890",
        "setattrlistat=0",
        "setattrlist_mtime=1111111111",
        "setattrlist_atime=1222222222",
        "setattrlist_mtime_nsec=7",
        "setattrlist_atime_nsec=9",
        "setattrlist_crtime=45", // ENOTSUP
        "birthtime_real=1",
        "birthtime_before_change=1",
        "birthtime_kept=1",
        "getattrlist_crtime=1",
        "getattrlist=0",
        "getattrlist_len=80",
        "getattrlist_returned=1",
        "getattrlist_name=darwin-probe",
        "getattrlist_objtype=1",
        "getattrlist_fullpath=/etc/darwin-probe",
        "getattrlist_short=1",
        "fgetattrlist_objtype=2",
        "getattrlist_private=22",
        "getattrlist_mountpoint=/",
        "getattrlist_fstypename=apfs",
        "rename_excl=17",
        "rename_swap=0",
        "rename_swap_size=3",
        "rename_both=22",
        "clonefile=0",
        "clonefile_exists=17",
        "clonefile_inode=1",
        "clonefile_size=3",
        "clonefile_mode=416", // 0640
        "clonefile_mtime=1234567890",
        "clonefile_mtime_usec=500000",
        "clonefile_xattr=kept",
        "clonefile_data=bbb",
        "fclonefile=0",
        "fclonefile_size=3",
        "fclonefile_position=3",
        "clonefile_dir=45", // ENOTSUP
        "clonefile_flags=22",
        "fsgetpath=/etc/darwin-probe",
        "fsgetpath_len=18",
        "chflags_none=0",
        "chflags_hidden=0",
        "st_flags=32768",
        "getattrlist_flags=32768",
        "chflags_uchg=0",
        "st_flags_uchg=32770",
        "uchg_open_write=1", // EPERM
        "uchg_unlink=1",
        "uchg_chmod=1",
        "fchflags_uappnd=0",
        "uappnd_open_write=1",
        "uappnd_open_append=0",
        "chflags_clear=0",
        "cleared_open_write=0",
        "chflags_dev=45", // ENOTSUP
        "guarded_open=0",
        "guarded_close=0",
        "guarded_open_no_cloexec=22",
        "lstat_extended=1",
        "mkfifo=0",
        "chmod_extended=416",
        "fchmod_extended=384",
        "fchmod_extended_owner=78",
        "fchmod_extended_acl=45",
        "mkfifo_mode=4516", // S_IFIFO | 0644
        "gettid=3",         // ESRCH
        // fcntl's structures.
        "ofd_setlk=0",
        "ofd_setlk_conflict=35", // EAGAIN
        "ofd_getlk=1",
        "ofd_unlock=0",
        "ofd_setlk_free=0",
        "setlk=0",
        "getlk_free=1",
        "setlk_bad_type=22",
        "preallocate=1",
        "preallocate_bad_mode=22",
        "getpath_pipe=9", // EBADF
        // A pseudo-terminal and its termios.
        "ptmx=1",
        "ptygrant=0",
        "ptyunlk=0",
        "ptygname=/dev/ttys000",
        "pty_slave=1",
        "tty_lstat=0",
        "tty_same_device=1",
        "tty_listed=1",
        "tty_list_end=0",
        "tty_getpath=1",
        "tty_access=0",
        "tty_no_such=2",
        "tiocgeta=0",
        "termios_cooked=1",
        "termios_cc=1",
        "termios_speed=1",
        "tiocseta=0",
        "termios_raw=1",
        "pty_raw_read=1",
        "tiocswinsz=0",
        "tiocgwinsz=24080",
        "fiodtype=3",
        "tiocdrain=0",
        "tiocflush=0",
        "tiocseta_bad_speed=22",
        "tiocgeta_file=25", // ENOTTY
        "ptygname_file=25",
        "select_empty=1",
        "select_ready=1",
        "select_bad_time=22",
        "poll=1",
        "poll_timeout=1",
        "sysctl_name2oid=818",
        "sysctl_oid_name=kern.argmax",
        "sysctl_next=19",
        "sysctl_loadavg=241",
        "kproc_all_size=1",
        "kproc_all=2",
        "kproc_all_first=1",
        "kproc_all_first_comm=launchd",
        "kproc_short=12001",
        "kproc_pid_len=648",
        "kproc_pid=1",
        "kproc_comm=probe",
        "kproc_stat=2",
        "kproc_lp64=1",
        "kproc_ppid=1",
        "kproc_pgid=1",
        "kproc_ngroups=1",
        "kproc_absent=0",
        "kproc_no_arg=22",
        "kproc_uid=1",
        "procargs2_argc=2",
        "procargs2_exe=/bin/probe",
        "procargs2_argv0=/bin/probe",
        "procargs2_argv1=first-arg",
        "procargs2_len=41",
        "procargs2_launchd=22",
        "listpids=2",
        "listpids_order=1",
        "listpids_size=1",
        "listpids_ppid=1",
        "listpids_bad_type=22",
        "bsdinfo_launchd=136",
        "bsdinfo_launchd_name=launchd",
        "taskinfo_launchd=1",
        "pidinfo_absent=3",
        "bsdinfo_short=12",
        "taskallinfo=232",
        "taskallinfo_pid=1",
        "taskallinfo_name=probe",
        "taskallinfo_ppid=1",
        "taskallinfo_threads=1",
        "taskallinfo_size=1",
        "listfds_file=1",
        "listfds_pipe=1",
        "listfds_size=1",
        "fdvnodepath=1200",
        "fdvnodepath_flags=1",
        "fdvnodepath_offset=6",
        "fdvnodepath_size=11",
        "fdvnodepath_type=1",
        "fdvnodepath_path=/etc/darwin-probe",
        "fdvnode=176",
        "fdpipe=184",
        "fdpipe_flags=2",
        "fdvnode_on_pipe=45",
        "fdinfo_bad_fd=9",
        "vnodepathinfo=2352",
        "vnodepathinfo_cwd=/root",
        "vnodepathinfo_cwd_type=2",
        "vnodepathinfo_root=/",
        "regions=1",
        "regions_end=22",
        "region_text_prot=5",
        "regioninfo=96",
        "regioninfo_holds=1",
        "regionpath2_file=1",
        "regionpath2_end=22",
        "listfileports=0",
        "pid_rusage=1",
        "pid_rusage_bad_flavor=22",
        "ledger_template=1",
        "ledger_entries=1",
        "ledger_one=1",
        "ledger_info=1",
        "ledger_bad_count=22",
        "ledger_nobody=3",
        "ledger_bad_cmd=22",
        "nice=0",
        "nice_set=0",
        "nice_now=5",
        "nice_below=1",
        "nice_group=1",
        "nice_nobody=3",
        "nice_which=22",
        "nice_last=2020",
        "nice_past_last=20",
        "nice_19=19",
        "bg_thread=1",
        "bg_thread_other=22",
        "nice_negative_pid=22",
        "policy_cpu_get=1",
        "policy_cpu_set=45", // ENOTSUP
        "policy_cpu_restore=0",
        "policy_background=45",
        "policy_scope=22",
        "policy_nobody=3",
        "policy_unknown=22",
        "policy_donate=0",
        "bg_launchd=1",
        "bg_process=1",
        "hello from darwin",
    ];
    let lines: Vec<&str> = out.lines().collect();
    for w in want {
        assert!(
            lines.contains(&w),
            "missing `{w}` in:\n{out}\nstderr: {err}"
        );
    }
    assert_eq!(code, 0, "{out}{err}");
}

/// Darwin's socket calls (`tests/darwin/sockets.c`) on the VM's socket
/// layer: TCP, UDP and `AF_UNIX` over the VM's own loopback, the BSD
/// address and message layouts, options, readiness and the refusals.
#[test]
fn darwin_sockets_run_on_rsemu() {
    let Some((clang, ld)) = toolchain() else {
        return;
    };
    let dir = TempDir::new("sockets");
    let root = build_root(&clang, &ld, &dir.0);
    let (code, out, err) = boot(&root, &["/bin/sockets"]);
    eprintln!("{out}{err}");
    check_socket_lines(code, &out, &err);
}

/// What `tests/darwin/taskport.c` prints when a task's port lets its holder
/// read and change the task's memory and registers as XNU's does (the same
/// on arm64 and x86-64).
const TASKPORT_LINES: &[&str] = &[
    "own_info=1",
    "bad_flavor=4", // KERN_INVALID_ARGUMENT
    "task_for_pid=1",
    "pid_for_task=1",
    "launchd_refused=1",
    "nobody_refused=1",
    "read=1",
    "read_hole=1", // KERN_INVALID_ADDRESS
    "region=1",
    "protect=0",
    "write_refused=2", // KERN_PROTECTION_FAILURE
    "unprotect=0",
    "write=0",
    "child_exit=42",
    "own_untouched=1",
    "threads=1",
    "suspend=0",
    "get_state=1",
    "small_state=1",
    "set_state=0",
    "resume=0",
    "resume_again=5", // KERN_FAILURE
    "sent_exit=77",
    // mach_vm_remap: the same pages twice, in one task and in two.
    "remap=0",
    "remap_same=1",
    "remap_copy=1",
    "remap_fork_copy=1",
    "remap_fork_share=1",
    "remap_bad_inherit=4", // KERN_INVALID_ARGUMENT
    "remap_hole=1",        // KERN_INVALID_ADDRESS
    "remap_new_ro=1",
    "remap_new_ro_stays=2", // KERN_PROTECTION_FAILURE
    "remap_new_refused=2",
    "remap_new_inside=4",
    "remap_resilient=1",
    "remap_child=0",
    "remap_child_exit=61",
    "remap_own_untouched=1",
    "done",
];

/// `tests/darwin/taskport.c` on rsemu: a parent gets a forked child's task
/// port, reads its memory, finds the region, protects and writes it (the
/// child exits with what was written), and sends a second child, stopped in
/// a system call, somewhere else with `thread_set_state` — the MIG requests
/// built by hand, as libsystem's stubs build them.
#[test]
fn darwin_task_ports_run_on_rsemu() {
    let Some((clang, ld)) = toolchain() else {
        return;
    };
    let dir = TempDir::new("taskport");
    let root = build_root(&clang, &ld, &dir.0);
    build_program(&clang, &ld, &dir.0, &root, "taskport", "arm64");
    let (code, out, err) = boot(&root, &["/bin/taskport"]);
    eprintln!("{out}{err}");
    check_taskport_lines(code, &out, &err);
}

fn check_taskport_lines(code: i32, out: &str, err: &str) {
    let lines: Vec<&str> = out.lines().collect();
    for w in TASKPORT_LINES {
        assert!(lines.contains(w), "missing `{w}` in:\n{out}\nstderr: {err}");
    }
    assert_eq!(code, 0, "{out}{err}");
}

/// What `tests/darwin/host.c` prints of the machine as the host port tells
/// it (the VM's memory, CPUs and CPU time, the empty I/O Kit registry, the
/// processor set's tasks) and of the clocks, the same on arm64 and x86-64.
const HOST_LINES: &[&str] = &[
    "page_size=1",
    "basic_info=1",
    "vm_info64=1",
    "vm_info64_kinds=1",
    "vm_info64_rev1=38",
    "vm_info64_short=5", // KERN_FAILURE
    "vm_info=1",
    "vm_info64_old=4", // KERN_INVALID_ARGUMENT
    "stats_unknown=4",
    "cpu_load=1",
    "cpu_rises=1",
    "load_info=1",
    "processor_info=1",
    "processor_unknown=4",
    "io_main=1",
    "io_version=20210810",
    "io_match=0",                  // success, and no iterator
    "io_match_garbage=3758097090", // kIOReturnBadArgument
    "io_match_string=3758097095",  // kIOReturnUnsupported
    "io_notify=1",
    "io_next=3758097088", // kIOReturnNoDevice
    "pset_tasks=1",
    "pset_bad_flavor=30004",
    "pset_user_refused=1",
    "clock_ports=1",
    "clock_unknown=4",
    "clock_time=1",
    "calendar_time=1",
    "clock_res=10000000",
    "clock_bad_attr=18", // KERN_INVALID_VALUE
    "sleep_for=1",
    "sleep_until=1",
    "sleep_past=1",
    "sleep_calendar=5",
    "sleep_no_clock=4",
    "sleep_bad_kind=18",
    "sleep_bad_time=18",
];

/// `tests/darwin/host.c` on rsemu: the host port's statistics are the VM's
/// (its memory in pages of the task's size, CPU ticks that go up as the
/// program runs), the I/O Kit registry matches nothing, the processor set
/// lists root the tasks it may reach, and a clock sleeps as XNU's does.
#[test]
fn darwin_host_statistics_and_clocks_run_on_rsemu() {
    let Some((clang, ld)) = toolchain() else {
        return;
    };
    let dir = TempDir::new("host");
    let root = build_root(&clang, &ld, &dir.0);
    build_program(&clang, &ld, &dir.0, &root, "host", "arm64");
    let (code, out, err) = boot(&root, &["/bin/host"]);
    eprintln!("{out}{err}");
    check_lines(HOST_LINES, code, &out, &err);
}

/// What `tests/darwin/qport.c` prints of a port's queue limit, as XNU keeps
/// it (the same on arm64 and x86-64).
const QPORT_LINES: &[&str] = &[
    "fill=0",
    "sixth=1", // MACH_SEND_TIMED_OUT
    "waited=1",
    "once=0",
    "limit=5", // MACH_PORT_QLIMIT_DEFAULT
    "status_limit=5",
    "queued=6",
    "set_too_big=18",     // KERN_INVALID_VALUE
    "set_not_receive=17", // KERN_INVALID_RIGHT
    "set=0",
    "more=0",
    "full_again=1",
    "request=0",
    "armed=1",
    "early=0",
    "took=500",
    "possible=1",
    "once_only=0",
    "drained=7",
    "construct=0",
    "one=0",
    "two=1",
    "took_one=500",
    "set_none=0",
    "none=1",
    "none_waited=1",
    "none_once=0",
    "none_limit=0",
    "none_raised=0",
    "construct_none=0",
    "construct_none_full=1",
    "construct_too_big=18",
    "done",
];

/// `tests/darwin/qport.c` on rsemu: a port's queue takes as many messages
/// as its limit says and a sender through a send right times out past it,
/// one through a send-once right doesn't; the limit told, set, and given
/// to a new port; the send-possible notification of a queue that was full.
#[test]
fn darwin_queue_limits_run_on_rsemu() {
    let Some((clang, ld)) = toolchain() else {
        return;
    };
    let dir = TempDir::new("qport");
    let root = build_root(&clang, &ld, &dir.0);
    build_program(&clang, &ld, &dir.0, &root, "qport", "arm64");
    let (code, out, err) = boot(&root, &["/bin/qport"]);
    eprintln!("{out}{err}");
    check_lines(QPORT_LINES, code, &out, &err);

    // Messages nobody receives stop at the VM's kernel-memory limit (32 MB
    // here), and are given back with their port.
    let (out, err) = (Capture::default(), Capture::default());
    let limits = nixvm::limits::Limits {
        kernel_memory: 32 << 20,
        ..nixvm::limits::Limits::for_this_host()
    };
    let outcome = Sandbox::builder()
        .arch(Arch::Aarch64)
        .prefer_interp(true)
        .mem_bytes(256 << 20)
        .limits(limits)
        .root_dir(&root)
        .no_work_dir()
        .command(["/bin/qport", "flood"])
        .stdout(out.clone())
        .stderr(err.clone())
        .execute()
        .expect("boot the Darwin program");
    let (out, err) = (out.text(), err.text());
    eprintln!("{out}{err}");
    let want = [
        "raise_limit=0",
        "flood_stopped=1",
        "flood_some=1",
        "destroy=0",
        "after=1",
        "done",
    ];
    check_lines(&want, outcome.exit_code, &out, &err);
}

/// What `tests/darwin/excport.c` prints when a fault is told to the task's
/// exception handler before it is a signal, as XNU tells it (the same on
/// arm64 and x86-64).
const EXCPORT_LINES: &[&str] = &[
    "bad_mask=4", // KERN_INVALID_ARGUMENT
    "bad_behavior=4",
    "bad_flavor=4",
    "set=0",
    "get=1",
    "raise=1",
    "codes=1",
    "state=1",
    "identity=1",
    "answer=0",
    "handled_exit=55",
    "refuse=0",
    "refused_exit=1011", // SIGSEGV
    "swap=1",
    "cleared=1",
    "unhandled_exit=1011",
    "set_default=0",
    "breakpoint=1",
    "step_over=0",
    "answer_default=0",
    "breakpoint_exit=66",
    "dead_handler=0",
    "dead_handler_exit=1011",
    "protected_narrow=4",
    "set_protected=0",
    "protected=1",
    "token=1",
    "token_flavor=4",
    "answer_protected=0",
    "protected_exit=56",
    "unanswered=0",
    "unanswered_exit=1015", // SIGTERM
    "blocked_signal=0",
    "blocked_signal_exit=57",
    "construct=0",
    "harden_plain=4",
    "adopt_early=53", // KERN_DENIED
    "harden_unkeyed=4",
    "harden=0",
    "harden_twice=4",
    "adopt_other=53",
    "adopt_more=53",
    "adopt=0",
    "adopted=1",
    "adopt_none=0",
    "unadopted=1",
    "done",
];

/// `tests/darwin/excport.c` on rsemu: a parent registers a port for its
/// task's bad accesses and breakpoints; forked children inherit it, fault,
/// and go on from the registers the parent's answer gives, die of the
/// signal when it refuses, step over a breakpoint through the thread port
/// the message carries — and die of the signal again once the handler is
/// taken away or its port is dead. Then the identity-protected behaviour
/// and its task token, and what a hardened handler may be registered and
/// adopted with.
#[test]
fn darwin_exception_ports_run_on_rsemu() {
    let Some((clang, ld)) = toolchain() else {
        return;
    };
    let dir = TempDir::new("excport");
    let root = build_root(&clang, &ld, &dir.0);
    build_program(&clang, &ld, &dir.0, &root, "excport", "arm64");
    let (code, out, err) = boot(&root, &["/bin/excport"]);
    eprintln!("{out}{err}");
    check_excport_lines(code, &out, &err);
}

fn check_excport_lines(code: i32, out: &str, err: &str) {
    check_lines(EXCPORT_LINES, code, out, err);
}

/// Each of `want` is a line of `out`, and the program ended well.
fn check_lines(want: &[&str], code: i32, out: &str, err: &str) {
    let lines: Vec<&str> = out.lines().collect();
    for w in want {
        assert!(lines.contains(w), "missing `{w}` in:\n{out}\nstderr: {err}");
    }
    assert_eq!(code, 0, "{out}{err}");
}

/// A real macOS userland, when one is at hand (`NIXVM_DARWIN_ROOT`; `/` on
/// a Mac, run codesigned under `scripts/hvf-itest.sh` so it's HVF): its
/// `/bin/echo`, `ls /`, `uname -a` and `sh -c`, through the real dyld and
/// shared cache.
#[test]
fn a_macos_root_runs_echo() {
    let Some(root) = std::env::var_os("NIXVM_DARWIN_ROOT") else {
        eprintln!("NIXVM_DARWIN_ROOT names no extracted macOS root; skipping");
        return;
    };
    let root = Path::new(&root);
    let (code, out, err) = boot(root, &["/bin/echo", "hello"]);
    assert_eq!((code, out.as_str()), (0, "hello\n"), "stderr: {err}");
    let (code, out, err) = boot(root, &["/bin/ls", "/"]);
    assert_eq!(code, 0, "ls: {err}");
    assert!(out.lines().any(|l| l == "usr"), "ls /: {out}");
    let (code, out, err) = boot(root, &["/usr/bin/uname", "-a"]);
    assert_eq!(code, 0, "uname: {err}");
    assert!(out.starts_with("Darwin "), "uname -a: {out}");
    let (code, out, err) = boot(root, &["/bin/sh", "-c", "echo $((1+2))"]);
    assert_eq!((code, out.as_str()), (0, "3\n"), "sh: {err}");
}

/// Several VMs of one host process boot a real macOS userland at the same
/// time (`NIXVM_DARWIN_ROOT`, as [`a_macos_root_runs_echo`]): each maps the
/// shared cache for itself, and each one's `dyld` must find it.
#[test]
fn macos_roots_boot_at_the_same_time() {
    let Some(root) = std::env::var_os("NIXVM_DARWIN_ROOT") else {
        eprintln!("NIXVM_DARWIN_ROOT names no extracted macOS root; skipping");
        return;
    };
    let root = Path::new(&root);
    let rounds: usize = std::env::var("NIXVM_DARWIN_ROUNDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(6);
    std::thread::scope(|s| {
        let vms: Vec<_> = (0..4)
            .map(|vm| {
                s.spawn(move || {
                    for round in 0..rounds {
                        let word = format!("vm{vm}-{round}");
                        let (code, out, err) = boot(root, &["/bin/echo", &word]);
                        assert_eq!(
                            (code, out.trim_end()),
                            (0, word.as_str()),
                            "vm {vm}, round {round}: {err}"
                        );
                    }
                })
            })
            .collect();
        for vm in vms {
            vm.join().expect("a VM's thread");
        }
    });
}

/// Tools of a real macOS userland that need threads, blocking waits,
/// libdispatch, Mach IPC between threads, port sets and Mach timers
/// (`NIXVM_DARWIN_ROOT`, as [`a_macos_root_runs_echo`]): `sw_vers`
/// (Foundation, an in-process XPC connection), `date`, `find`, `plutil`
/// (Swift's async main on a `CFRunLoop`), `perl`.
#[test]
fn a_macos_root_runs_dispatch_tools() {
    let Some(root) = std::env::var_os("NIXVM_DARWIN_ROOT") else {
        eprintln!("NIXVM_DARWIN_ROOT names no extracted macOS root; skipping");
        return;
    };
    let root = Path::new(&root);
    let mem = 1 << 30;
    let (code, out, err) = boot_with(root, &["/usr/bin/sw_vers"], mem);
    assert_eq!(code, 0, "sw_vers: {err}");
    assert!(out.contains("ProductVersion:"), "sw_vers: {out}");
    let (code, out, err) = boot_with(root, &["/bin/date", "+%Y"], mem);
    assert_eq!(code, 0, "date: {err}");
    assert!(
        out.trim().parse::<u32>().is_ok_and(|y| y >= 2024),
        "date: {out}"
    );
    let (code, out, err) = boot_with(root, &["/usr/bin/find", "/bin", "-name", "ls"], mem);
    assert_eq!((code, out.as_str()), (0, "/bin/ls\n"), "find: {err}");
    let plist = "/System/Library/CoreServices/SystemVersion.plist";
    let (code, out, err) = boot_with(root, &["/usr/bin/plutil", "-p", plist], mem);
    assert_eq!(code, 0, "plutil: {err}");
    assert!(out.contains("\"ProductVersion\" =>"), "plutil: {out}");
    let (code, out, err) = boot_with(root, &["/usr/bin/perl", "-e", "print 2"], mem);
    assert_eq!((code, out.as_str()), (0, "2"), "perl: {err}");
}

/// `tests/darwin/threads.c` — pthreads with mutexes and condition variables,
/// `os_unfair_lock`, a timed wait, a read/write lock, and libdispatch's
/// groups, timers, semaphores, serial queues and `dispatch_apply` — built by
/// the Mac's own clang (as arm64e and as arm64) and run against its own root
/// (`NIXVM_DARWIN_ROOT=/` on a Mac; skipping elsewhere).
#[test]
fn threads_and_dispatch_run_on_a_macos_root() {
    let Some(root) = std::env::var_os("NIXVM_DARWIN_ROOT") else {
        eprintln!("NIXVM_DARWIN_ROOT names no extracted macOS root; skipping");
        return;
    };
    if root != "/" || !cfg!(target_os = "macos") {
        eprintln!(
            "threads.c is built against the Mac's own SDK: needs NIXVM_DARWIN_ROOT=/ on a Mac; skipping"
        );
        return;
    }
    let dir = TempDir::new("threads");
    let exe = dir.0.join("threads");
    for arch in ["arm64e", "arm64"] {
        run(Command::new("clang")
            .args(["-arch", arch, "-O1", "-o"])
            .arg(&exe)
            .arg(src("threads.c")));
        let (code, out, err) = boot_with(Path::new("/"), &[exe.to_str().unwrap()], 1 << 30);
        eprintln!("{arch}: {out}{err}");
        let want = [
            "threads counter=4000 unfair=4000 joined=60",
            "timedwait=60",
            "group wait=0 total=5050",
            "after+semaphore=0",
            "serial order=10",
            "rwlock writes=400",
            "ping-pong rounds=50",
            "apply total=28",
            "done",
        ];
        let lines: Vec<&str> = out.lines().collect();
        for w in want {
            assert!(
                lines.contains(&w),
                "{arch}: missing `{w}` in:\n{out}\nstderr: {err}"
            );
        }
        assert_eq!(code, 0, "{arch}: {out}{err}");
    }
}

/// `tests/darwin/pthreads.c` — the real libpthread's mutexes (first-fit,
/// fair-share and recursive), condition variables and read/write locks,
/// contended by threads and, in shared memory, by two processes, so that
/// they come to the kernel's `psynch` calls — built by the Mac's own clang
/// (as arm64e and as arm64) and run against its own root
/// (`NIXVM_DARWIN_ROOT=/` on a Mac; skipping elsewhere).
#[test]
fn libpthread_locks_contend_on_a_macos_root() {
    let Some(root) = std::env::var_os("NIXVM_DARWIN_ROOT") else {
        eprintln!("NIXVM_DARWIN_ROOT names no extracted macOS root; skipping");
        return;
    };
    if root != "/" || !cfg!(target_os = "macos") {
        eprintln!(
            "pthreads.c is built against the Mac's own SDK: needs NIXVM_DARWIN_ROOT=/ on a Mac; skipping"
        );
        return;
    }
    let dir = TempDir::new("pthreads");
    let exe = dir.0.join("pthreads");
    for arch in ["arm64e", "arm64"] {
        run(Command::new("clang")
            .args(["-arch", arch, "-O1", "-o"])
            .arg(&exe)
            .arg(src("pthreads.c")));
        let (code, out, err) = boot_with(Path::new("/"), &[exe.to_str().unwrap()], 1 << 30);
        eprintln!("{arch}: {out}{err}");
        let want = [
            "mutex=1",
            "mutex_fair=1",
            "mutex_recursive=1",
            "cond=1",
            "cond_timed=1",
            "rwlock=1",
            "shared=1",
            "done",
        ];
        let lines: Vec<&str> = out.lines().collect();
        for w in want {
            assert!(
                lines.contains(&w),
                "{arch}: missing `{w}` in:\n{out}\nstderr: {err}"
            );
        }
        assert_eq!(code, 0, "{arch}: {out}{err}");
    }
}

/// Shells running pipelines and background jobs on a real macOS root
/// (`NIXVM_DARWIN_ROOT`, as [`a_macos_root_runs_echo`]): `fork`, `execve`
/// of Mach-O programs from a Darwin process, pipes between processes,
/// `wait4`, signals (`SIGCHLD`) and process groups.
#[test]
fn a_macos_root_runs_pipelines() {
    let Some(root) = std::env::var_os("NIXVM_DARWIN_ROOT") else {
        eprintln!("NIXVM_DARWIN_ROOT names no extracted macOS root; skipping");
        return;
    };
    let root = Path::new(&root);
    let mem = 1 << 30;
    let (code, out, err) = boot_with(root, &["/bin/sh", "-c", "ls /bin | wc -l"], mem);
    assert_eq!(code, 0, "ls | wc: {err}");
    assert!(
        out.trim().parse::<u32>().is_ok_and(|n| n > 10),
        "ls | wc: {out}"
    );
    let (code, out, err) = boot_with(root, &["/bin/sh", "-c", "echo hi | tr a-z A-Z"], mem);
    assert_eq!((code, out.as_str()), (0, "HI\n"), "tr: {err}");
    let (code, out, err) = boot_with(root, &["/usr/bin/env"], mem);
    assert_eq!(code, 0, "env: {err}");
    assert!(out.lines().any(|l| l.starts_with("PATH=")), "env: {out}");
    let script = "for i in 1 2 3; do echo $i; done | sort -r";
    let (code, out, err) = boot_with(root, &["/bin/bash", "-c", script], mem);
    assert_eq!((code, out.as_str()), (0, "3\n2\n1\n"), "bash: {err}");
    let script = "sleep 0.2 & a=$!; (echo bg; exit 3) & b=$!; \
                  wait $b; echo \"b=$?\"; wait $a; echo \"a=$?\"; echo end";
    let (code, out, err) = boot_with(root, &["/bin/bash", "-c", script], mem);
    assert_eq!(
        (code, out.as_str()),
        (0, "bg\nb=3\na=0\nend\n"),
        "jobs: {err}"
    );
}

/// File tools of a real macOS userland (`NIXVM_DARWIN_ROOT`, as
/// [`a_macos_root_runs_echo`]), in the sandbox's own `/tmp`: `df` and
/// `mount` (`getfsstat64`), `ls -l@O` (`getattrlistbulk`, extended
/// attributes, file flags), `xattr`, `touch -t` and `stat` (`setattrlist`
/// times), `cp -p`, `cp -c` (a clone, which here is a copy with the
/// source's attributes), `chflags` with `ls -lO` and what an immutable file
/// refuses, `mv`, `tar` and `find -newer`.
#[test]
fn a_macos_root_runs_file_tools() {
    let Some(root) = std::env::var_os("NIXVM_DARWIN_ROOT") else {
        eprintln!("NIXVM_DARWIN_ROOT names no extracted macOS root; skipping");
        return;
    };
    let root = Path::new(&root);
    let mem = 1 << 30;
    let (code, out, err) = boot_with(root, &["/bin/df", "-h", "/"], mem);
    assert_eq!(code, 0, "df: {err}");
    assert!(
        out.lines().nth(1).is_some_and(|l| l.ends_with(" /")),
        "df: {out}"
    );
    let (code, out, err) = boot_with(root, &["/sbin/mount"], mem);
    assert_eq!(code, 0, "mount: {err}");
    assert!(out.lines().any(|l| l.contains(" on / (")), "mount: {out}");
    assert!(
        out.lines().any(|l| l.contains(" on /dev (devfs")),
        "mount: {out}"
    );
    let (code, out, err) = boot_with(root, &["/bin/ls", "-l@O", "/"], mem);
    assert_eq!(code, 0, "ls -l@O: {err}");
    assert!(out.lines().any(|l| l.ends_with(" usr")), "ls -l@O: {out}");
    let script = "cd /tmp && echo hi > f \
        && touch -t 202001020304 f && stat -f %Sm -t %Y%m%d%H%M f \
        && cp -p f g && stat -f %Sm -t %Y g \
        && cp -c f c && cat c \
        && mv g h && ls h \
        && mkdir d && echo x > d/n && tar cf t.tar d && tar tf t.tar \
        && touch -t 203001010000 d/n && find d -newer t.tar -type f";
    let (code, out, err) = boot_with(root, &["/bin/sh", "-c", script], mem);
    assert_eq!(
        (code, out.as_str()),
        (0, "202001020304\n2020\nhi\nh\nd/\nd/n\nd/n\n"),
        "files: {err}"
    );
    if !root.join("usr/bin/xattr").exists() {
        eprintln!("no xattr(1) in the root; skipping its part");
        return;
    }
    let script = "cd /tmp && echo hi > f \
        && xattr -w com.example.k v1 f && xattr -p com.example.k f && xattr f \
        && ls -l@ f | grep -c com.example.k \
        && cp -p f g && xattr g \
        && xattr -d com.example.k f && xattr f | wc -l | tr -d ' '";
    let (code, out, err) = boot_with(root, &["/bin/sh", "-c", script], mem);
    assert_eq!(
        (code, out.as_str()),
        (0, "v1\ncom.example.k\n1\ncom.example.k\n0\n"),
        "xattr: {err}"
    );
}

/// Process and terminal tools of a real macOS userland
/// (`NIXVM_DARWIN_ROOT`, as [`a_macos_root_runs_echo`]): `ps` (`kern.proc`,
/// `kern.procargs2`), `lsof` (`proc_info`'s lists, a process's directories,
/// mapped files and descriptors), `sysctl`; and on a pseudo-terminal that
/// `script` makes, `tty` (the slave found in `/dev`), `stty` (`termios`
/// both ways), `ps`'s terminal column and an interactive `zsh`.
#[test]
fn a_macos_root_lists_processes() {
    let Some(root) = std::env::var_os("NIXVM_DARWIN_ROOT") else {
        eprintln!("NIXVM_DARWIN_ROOT names no extracted macOS root; skipping");
        return;
    };
    let root = Path::new(&root);
    let mem = 1 << 30;
    // The shell is PID 2, under the launchd every Darwin task sees at 1.
    let script = "sleep 600 & /bin/ps -axo pid=,ppid=,command=; kill $!";
    let (code, out, err) = boot_with(root, &["/bin/sh", "-c", script], mem);
    assert_eq!(code, 0, "ps: {err}");
    let rows: Vec<Vec<&str>> = out
        .lines()
        .map(|l| l.split_whitespace().collect())
        .collect();
    let has = |want: &[&str]| rows.iter().any(|r| r.starts_with(want));
    assert!(has(&["1", "0"]), "ps, launchd: {out}");
    assert!(
        rows.iter()
            .any(|r| r.starts_with(&["1"]) && r[2].contains("launchd")),
        "ps, launchd: {out}"
    );
    assert!(has(&["2", "1", "/bin/sh", "-c"]), "ps, the shell: {out}");
    assert!(
        rows.iter().any(|r| r[1..] == ["2", "sleep", "600"]),
        "ps, a child: {out}"
    );
    let script = "/usr/sbin/sysctl -n kern.ostype kern.argmax && /usr/sbin/sysctl vm.loadavg";
    let (code, out, err) = boot_with(root, &["/bin/sh", "-c", script], mem);
    assert_eq!(
        (code, out.as_str()),
        (0, "Darwin\n1048576\nvm.loadavg: { 0.00 0.00 0.00 }\n"),
        "sysctl: {err}"
    );
    if root.join("usr/sbin/lsof").exists() {
        let script = "sleep 600 & /usr/sbin/lsof -p $!; kill $!";
        let (code, out, err) = boot_with(root, &["/bin/sh", "-c", script], mem);
        assert_eq!(code, 0, "lsof: {err}");
        let rows: Vec<Vec<&str>> = out
            .lines()
            .map(|l| l.split_whitespace().collect())
            .collect();
        // COMMAND PID USER FD TYPE ... NAME
        let fd = |name: &str| rows.iter().find(|r| r.get(3) == Some(&name));
        assert!(
            fd("cwd").is_some_and(|r| r[0] == "sleep" && r[4] == "DIR"),
            "lsof, cwd: {out}"
        );
        assert!(
            fd("rtd").is_some_and(|r| r.last() == Some(&"/")),
            "lsof, root: {out}"
        );
        assert!(fd("txt").is_some_and(|r| r[4] == "REG"), "lsof, txt: {out}");
        assert!(
            fd("0r").is_some() || fd("0u").is_some(),
            "lsof, fd 0: {out}"
        );
    } else {
        eprintln!("no lsof(8) in the root; skipping its part");
    }
    // On a pseudo-terminal: its name, its settings, whose it is.
    let on_pty = |cmd: &[&str]| {
        let mut argv = vec!["/usr/bin/script", "-q", "/dev/null"];
        argv.extend_from_slice(cmd);
        boot_with(root, &argv, mem)
    };
    let script = "tty; stty -a | head -1; ps -o tty= -p $$; \
                  stty raw -echo; stty -a | grep -c -- '-icanon'; stty sane";
    let (code, out, err) = on_pty(&["/bin/sh", "-c", script]);
    assert_eq!(code, 0, "on a pty: {err}");
    let lines: Vec<&str> = out.lines().map(str::trim).collect();
    assert!(lines.contains(&"/dev/ttys000"), "tty: {out}");
    assert!(
        lines.iter().any(|l| l.starts_with("speed 38400 baud;")),
        "stty: {out}"
    );
    assert!(lines.contains(&"ttys000"), "ps on a pty: {out}");
    assert!(lines.contains(&"1"), "stty raw: {out}");
    let (code, out, err) = on_pty(&["/bin/zsh", "-f", "-i", "-c", "echo tty=$TTY $((6*7))"]);
    assert_eq!(code, 0, "zsh -i: {err}");
    assert!(
        out.lines().any(|l| l.trim() == "tty=/dev/ttys000 42"),
        "zsh -i: {out}"
    );
}

/// The machine as the tools of a real macOS userland read it
/// (`NIXVM_DARWIN_ROOT`, as [`a_macos_root_runs_echo`]), which is the VM
/// and not the host under it: `vm_stat` (`host_statistics64`: the guest's
/// RAM in pages), `uptime` (whose first request to the DNS configuration
/// service needs a workloop that gets its thread), `iostat` (CPU ticks and
/// an I/O Kit registry with no disk in it) and `top -l 1` (the processor
/// set's tasks, `task_info`, a task's port names).
#[test]
fn a_macos_root_tells_the_machines_state() {
    let Some(root) = std::env::var_os("NIXVM_DARWIN_ROOT") else {
        eprintln!("NIXVM_DARWIN_ROOT names no extracted macOS root; skipping");
        return;
    };
    let root = Path::new(&root);
    let mem: u64 = 1 << 30;
    // A count that ends a line: "Pages free:      128539."
    let count = |out: &str, label: &str| -> Option<u64> {
        let line = out.lines().find(|l| l.starts_with(label))?;
        line.split_whitespace()
            .last()?
            .trim_end_matches('.')
            .parse()
            .ok()
    };
    if root.join("usr/bin/vm_stat").exists() {
        let (code, out, err) = boot_with(root, &["/usr/bin/vm_stat"], mem);
        assert_eq!(code, 0, "vm_stat: {out}{err}");
        let page: u64 = out
            .split("page size of ")
            .nth(1)
            .and_then(|r| r.split_whitespace().next())
            .and_then(|n| n.parse().ok())
            .unwrap_or_else(|| panic!("vm_stat, page size: {out}"));
        let pages =
            |label: &str| count(&out, label).unwrap_or_else(|| panic!("vm_stat, {label} {out}"));
        let (free, active) = (pages("Pages free:"), pages("Pages active:"));
        let all = free + active + pages("Pages inactive:") + pages("Pages wired down:");
        // The guest's RAM, most of it free, some of it this program's.
        assert!(all * page <= mem && free * page > mem / 2, "vm_stat: {out}");
        assert!(
            active > 0 && pages("Anonymous pages:") == active,
            "vm_stat: {out}"
        );
    } else {
        eprintln!("no vm_stat(1) in the root; skipping its part");
    }
    let (code, out, err) = boot_with(root, &["/usr/bin/uptime"], mem);
    assert_eq!(code, 0, "uptime: {out}{err}");
    assert!(
        out.contains("load averages: 0.00 0.00 0.00"),
        "uptime: {out}"
    );
    if root.join("usr/sbin/iostat").exists() {
        let (code, out, err) = boot_with(root, &["/usr/sbin/iostat"], mem);
        assert_eq!(code, 0, "iostat: {out}{err}");
        let rows: Vec<Vec<&str>> = out
            .lines()
            .map(|l| l.split_whitespace().collect())
            .collect();
        // No disk's columns before the CPU's: user, system and idle shares
        // of the VM's CPU time, then the load averages.
        assert_eq!(rows[0], ["cpu", "load", "average"], "iostat: {out}");
        assert_eq!(
            rows[1],
            ["us", "sy", "id", "1m", "5m", "15m"],
            "iostat: {out}"
        );
        let shares: Vec<u32> = rows[2][..3].iter().map(|v| v.parse().unwrap()).collect();
        assert!(
            (99..=101).contains(&shares.iter().sum::<u32>()) && shares[0] > 0,
            "iostat: {out}"
        );
    } else {
        eprintln!("no iostat(8) in the root; skipping its part");
    }
    if root.join("usr/bin/top").exists() {
        let script = "sleep 600 & /usr/bin/top -l 1 -n 8 -stats pid,command,mem,threads,ports; \
                      echo top=$?; kill $!";
        let (code, out, err) = boot_with(root, &["/bin/sh", "-c", script], mem);
        assert_eq!(code, 0, "top: {out}{err}");
        assert!(out.lines().any(|l| l == "top=0"), "top: {out}{err}");
        // Megabytes: "1952M", "1G".
        let size = |v: &str| -> Option<u64> {
            let (n, unit) = v.split_at(v.len().checked_sub(1)?);
            let n: u64 = n.parse().ok()?;
            Some(match unit {
                "K" => n >> 10,
                "M" => n,
                "G" => n << 10,
                _ => return None,
            })
        };
        // "Processes: 3 total, ...": the shell, sleep and top.
        let line = |start: &str| {
            out.lines()
                .find(|l| l.starts_with(start))
                .unwrap_or_else(|| panic!("top, {start} {out}"))
        };
        let words: Vec<&str> = line("Processes:").split_whitespace().collect();
        assert_eq!(words[1..3], ["3", "total,"], "top: {out}");
        // "PhysMem: 96M used (0B wired, 0B compressor), 928M unused."
        let words: Vec<&str> = line("PhysMem:").split_whitespace().collect();
        let (used, unused) = (size(words[1]), size(words[words.len() - 2]));
        assert!(
            used.is_some_and(|u| u > 0)
                && unused.is_some_and(|u| u > 512 && u + used.unwrap() <= 1024),
            "top, memory: {out}"
        );
        // PID COMMAND MEM #TH #PORTS
        let rows: Vec<Vec<&str>> = out
            .lines()
            .map(|l| l.split_whitespace().collect())
            .collect();
        let row = |name: &str| {
            rows.iter()
                .find(|r| r.len() == 5 && r[1] == name)
                .unwrap_or_else(|| panic!("top, {name}: {out}"))
        };
        let sleep = row("sleep");
        assert_eq!((sleep[0], sleep[3]), ("3", "1"), "top: {out}");
        assert!(size(sleep[2]).is_some_and(|m| m > 0), "top, memory: {out}");
        assert!(
            sleep[4].parse::<u32>().is_ok_and(|n| n > 0),
            "top, ports: {out}"
        );
        // (The shell under another name: macOS's `sh` runs `bash`.)
        assert_eq!(row("top")[0], "4", "top: {out}");
        assert!(
            rows.iter().any(|r| r.len() == 5 && r[0] == "2"),
            "top: {out}"
        );
    } else {
        eprintln!("no top(1) in the root; skipping its part");
    }
}

/// JavaScriptCore's shell, where a real macOS userland has it
/// (`NIXVM_DARWIN_ROOT`, as [`a_macos_root_runs_echo`]; a Mac's own does):
/// it registers a hardened exception handler for its task at start and has
/// each thread adopt it (`task_register_hardened_exception_handler`,
/// `thread_adopt_exception_handler`), and ends at once where either is
/// refused. It then runs a script, a loop hot enough for its compilers
/// included, and a WebAssembly module whose load past the end of its
/// memory is a fault: the handler is told the thread's state signed (the
/// program is arm64e) and answers with a pc it signed against the key it
/// registered, and the script catches the error.
#[test]
fn a_macos_root_runs_javascriptcore() {
    let Some(root) = std::env::var_os("NIXVM_DARWIN_ROOT") else {
        eprintln!("NIXVM_DARWIN_ROOT names no extracted macOS root; skipping");
        return;
    };
    let root = Path::new(&root);
    let jsc = "/System/Library/Frameworks/JavaScriptCore.framework/Versions/Current/Helpers/jsc";
    if !root.join(&jsc[1..]).exists() {
        eprintln!("no jsc in the root; skipping");
        return;
    }
    let script = "let s = 0; for (let i = 0; i < 3000000; i++) s += i % 7; \
                  print(6 * 7, [3, 1, 2].sort().join(), JSON.stringify({a: 1}), s, \
                  new Map([[1, 2]]).size, /a+/.test('caat'))";
    let (code, out, err) = boot_with(root, &[jsc, "-e", script], 1 << 30);
    assert_eq!(code, 0, "jsc: {out}{err}");
    assert_eq!(
        out.trim(),
        r#"42 1,2,3 {"a":1} 8999994 1 true"#,
        "jsc: {err}"
    );
    // (module (memory 1) (func (export "load") (param i32) (result i32)
    //   local.get 0 i32.load))
    let wasm = "const m = new WebAssembly.Module(new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0, \
                1, 6, 1, 96, 1, 127, 1, 127, 3, 2, 1, 0, 5, 3, 1, 0, 1, \
                7, 8, 1, 4, 108, 111, 97, 100, 0, 0, 10, 9, 1, 7, 0, 32, 0, 40, 2, 0, 11])); \
                const load = new WebAssembly.Instance(m).exports.load; let s = 0; \
                for (let i = 0; i < 200000; i++) s += load(8); \
                for (const at of [0x7ffffff0, 70000]) { \
                try { load(at); print('no trap'); } \
                catch (e) { print(e instanceof WebAssembly.RuntimeError, e.message.slice(0, 27)); } } \
                print(s, load(4))";
    let (code, out, err) = boot_with(root, &[jsc, "-e", wasm], 1 << 30);
    assert_eq!(code, 0, "jsc, WebAssembly: {out}{err}");
    assert_eq!(
        out.trim(),
        "true Out of bounds memory access\ntrue Out of bounds memory access\n0 0",
        "jsc, WebAssembly: {err}"
    );
}

/// Tools of a real macOS userland that look into another process
/// (`NIXVM_DARWIN_ROOT`, as [`a_macos_root_runs_echo`]): `ps` telling a
/// sleeping process from a spinning one, with their sizes and CPU time, and
/// `vmmap` (where the root has it: a Mac's own) — a read port for the
/// process, where its `dyld` keeps the image list, its regions and which of
/// their pages are resident, with the process suspended meanwhile, and its
/// malloc zones, read through pages of its memory mapped into the tool's
/// own (`mach_vm_remap`) — `sample`, which stops a spinning process's
/// thread again and again to read its registers and stack, and `heap` and
/// `leaks`, which walk the zones' blocks and scan the process's memory and
/// registers for pointers to them (on a Mac's own root a program built
/// here, `tests/darwin/leak.c`, whose eight lost blocks `leaks` finds).
#[test]
fn a_macos_root_inspects_processes() {
    let Some(root) = std::env::var_os("NIXVM_DARWIN_ROOT") else {
        eprintln!("NIXVM_DARWIN_ROOT names no extracted macOS root; skipping");
        return;
    };
    let root = Path::new(&root);
    // (`yes` writes to nothing: it only spins.)
    let script = "sleep 600 & /usr/bin/yes > /dev/null & sleep 2; \
                  /bin/ps -axo stat=,rss=,vsz=,time=,comm=; kill %1 %2";
    let (code, out, err) = boot_with(root, &["/bin/sh", "-c", script], 1 << 30);
    assert_eq!(code, 0, "ps: {err}");
    let rows: Vec<Vec<&str>> = out
        .lines()
        .map(|l| l.split_whitespace().collect())
        .collect();
    let row = |comm: &str| {
        rows.iter()
            .find(|r| r.len() == 5 && r[4].ends_with(comm))
            .unwrap_or_else(|| panic!("ps, no {comm}: {out}"))
    };
    let seconds = |t: &str| -> f64 {
        let (m, s) = t.split_once(':').expect("a time");
        m.parse::<f64>().unwrap() * 60.0 + s.parse::<f64>().unwrap()
    };
    let (sleep, yes) = (row("sleep"), row("yes"));
    assert!(sleep[0].starts_with('S'), "ps, a sleeper's state: {out}");
    assert!(yes[0].starts_with('R'), "ps, a spinner's state: {out}");
    assert!(seconds(yes[3]) > 0.5, "ps, a spinner's CPU time: {out}");
    // (Starting it takes some, more of it on a slow or busy host, as it does
    // the spinner.)
    assert!(
        seconds(sleep[3]) < seconds(yes[3]) / 2.0,
        "ps, a sleeper's CPU time: {out}"
    );
    for r in [sleep, yes] {
        let (rss, vsz): (u64, u64) = (r[1].parse().unwrap(), r[2].parse().unwrap());
        assert!(rss > 0 && rss < vsz, "ps, sizes: {out}");
    }
    if !root.join("usr/bin/vmmap").exists() {
        eprintln!("no vmmap(1) in the root; skipping its part");
        return;
    }
    let script = "sleep 600 & sleep 1; /usr/bin/vmmap $! 2>/dev/null; kill $!";
    let (code, out, err) = boot_with(root, &["/bin/sh", "-c", script], 4 << 30);
    assert_eq!(code, 0, "vmmap: {err}");
    let has = |want: &[&str]| {
        out.lines().any(|l| {
            let words: Vec<&str> = l.split_whitespace().collect();
            want.iter().all(|w| words.contains(w))
        })
    };
    assert!(has(&["Path:", "/bin/sleep"]), "vmmap, the program: {out}");
    assert!(
        has(&["Virtual", "Memory", "Map", "of", "process", "3", "(sleep)"]),
        "vmmap: {out}"
    );
    // The program's own code, some of it resident; a library by its name
    // (where the root has a shared cache); the totals.
    let text = out
        .lines()
        .map(|l| l.split_whitespace().collect::<Vec<_>>())
        .find(|w| w.iter().any(|w| w.starts_with("100000000-")))
        .unwrap_or_else(|| panic!("vmmap, the program's first region: {out}"));
    let rsdnt = text
        .iter()
        .position(|w| *w == "[")
        .map(|i| text[i + 2])
        .expect("vmmap, a size column");
    assert!(text.contains(&"r-x/rwx"), "vmmap, code: {out}");
    assert_ne!(rsdnt, "0K", "vmmap, resident code: {out}");
    assert!(has(&["==== Summary for process 3"]) || has(&["Summary", "for", "process", "3"]));
    assert!(has(&["TOTAL"]), "vmmap, totals: {out}");
    // Its malloc zones: the default one, with the blocks allocated in it
    // (the sixth column), and regions named for it.
    assert!(has(&["MALLOC", "ZONE", "ALLOCATED"]), "vmmap, zones: {out}");
    let zone = out
        .lines()
        .map(|l| l.split_whitespace().collect::<Vec<_>>())
        .find(|w| w.len() == 10 && w[0].starts_with("DefaultMallocZone_"))
        .unwrap_or_else(|| panic!("vmmap, the default zone: {out}"));
    assert!(zone[5].parse::<u64>().is_ok_and(|n| n > 0), "vmmap: {out}");
    assert!(
        out.lines()
            .any(|l| l.starts_with("Malloc") && l.contains("DefaultMallocZone_")),
        "vmmap, a zone's regions: {out}"
    );
    if !root.join("usr/bin/sample").exists() {
        eprintln!("no sample(1) in the root; skipping its part");
        return;
    }
    // A spinning process sampled for a second: each sample suspends its
    // thread, reads its registers and walks its stack through the task's
    // port; the frames are named from the images `dyld` lists.
    let script = "/usr/bin/yes > /dev/null & sleep 1; \
                  /usr/bin/sample $! 1 -file /tmp/sample.txt 2>/dev/null; \
                  cat /tmp/sample.txt; kill $!";
    let (code, out, err) = boot_with(root, &["/bin/sh", "-c", script], 4 << 30);
    assert_eq!(code, 0, "sample: {err}");
    let has = |want: &str| out.lines().any(|l| l.contains(want));
    assert!(has("Analysis of sampling yes (pid 3)"), "sample: {out}");
    assert!(has("Call graph:"), "sample, a call graph: {out}");
    assert!(
        has("(in libsystem_kernel.dylib)") && has("(in yes)"),
        "sample, frames by image: {out}"
    );
    assert!(
        has("/usr/lib/system/libsystem_kernel.dylib"),
        "sample, images: {out}"
    );
    if !root.join("usr/bin/heap").exists() || !root.join("usr/bin/leaks").exists() {
        eprintln!("no heap(1) and leaks(1) in the root; skipping their part");
        return;
    }
    // `heap` lists a process's malloc blocks by size and kind; `leaks`
    // tells which of them nothing in its memory or registers points to.
    // On a Mac's own root, of a program built here that loses eight blocks
    // of 5000 bytes (as the Mac's own `leaks` says of it, run there);
    // elsewhere of a `sleep`, which loses none.
    let dir = TempDir::new("leak");
    let mine = root == Path::new("/") && cfg!(target_os = "macos");
    let target = if mine {
        let exe = dir.0.join("leak");
        run(Command::new("clang")
            .args(["-O1", "-o"])
            .arg(&exe)
            .arg(src("leak.c")));
        exe.to_str().unwrap().to_string()
    } else {
        eprintln!("leak.c is built against the Mac's own SDK: heap and leaks look at a sleep");
        "sleep 600".to_string()
    };
    let script = format!(
        "{target} > /dev/null & sleep 1; /usr/bin/heap $! 2>/dev/null; echo heap=$?; \
         /usr/bin/leaks $! 2>/dev/null; echo leaks=$?; kill $!"
    );
    let (code, out, err) = boot_with(root, &["/bin/sh", "-c", &script], 4 << 30);
    assert_eq!(code, 0, "heap and leaks: {err}");
    let has = |want: &str| out.lines().any(|l| l.contains(want));
    let line = |with: &str| {
        out.lines()
            .find(|l| l.contains(with))
            .unwrap_or_else(|| panic!("no `{with}`: {out}"))
    };
    assert!(has("heap=0"), "heap: {out}");
    assert!(line("Process 3: ").ends_with("zones"), "heap: {out}");
    let nodes: u64 = line("nodes malloced - Sizes:")
        .split_whitespace()
        .nth(2)
        .and_then(|n| n.parse().ok())
        .expect("heap, how many blocks");
    assert!(nodes > 50, "heap: {out}");
    assert!(has("non-object"), "heap, blocks by kind: {out}");
    assert!(has("nodes malloced for"), "leaks: {out}");
    if mine {
        assert!(line("- Sizes:").contains("5KB[8]"), "heap, sizes: {out}");
        assert!(
            has("Process 3: 8 leaks for 40960 total leaked bytes."),
            "leaks: {out}"
        );
        let roots = out
            .lines()
            .filter(|l| l.contains("ROOT LEAK:") && l.ends_with("[5120]"))
            .count();
        assert_eq!(roots, 8, "leaks, each lost block: {out}");
        // (It ends with 1 when it found leaks.)
        assert!(has("leaks=1"), "leaks: {out}");
    } else {
        assert!(
            has("Process 3: 0 leaks for 0 total leaked bytes."),
            "leaks: {out}"
        );
        assert!(has("leaks=0"), "leaks: {out}");
    }
}

/// Tools of a real macOS userland on the VM's sockets, with no network
/// granted (`NIXVM_DARWIN_ROOT`, as [`a_macos_root_runs_echo`]): `nc` both
/// ways over loopback, `rsync` between two directories (a `socketpair` to
/// its own child), `ifconfig` (`getifaddrs`), `curl` to a server inside the
/// VM, a name that `/etc/hosts` has, a name only a resolver has (which
/// nothing here reaches: the lookup fails, at once), and
/// `tests/darwin/sockets.py` when the root has `python3`.
#[test]
fn a_macos_root_runs_socket_tools() {
    let Some(root) = std::env::var_os("NIXVM_DARWIN_ROOT") else {
        eprintln!("NIXVM_DARWIN_ROOT names no extracted macOS root; skipping");
        return;
    };
    let root = Path::new(&root);
    let mem = 1 << 30;
    let off = || Some(nixvm::Network::None);
    let sh = |script: &str| boot_on(root, &["/bin/sh", "-c", script], mem, off());
    // The listener may take a while to be there on a busy host: the client
    // asks until it is.
    let (code, out, err) = sh(
        "(echo served | /usr/bin/nc -l 127.0.0.1 7001 > /tmp/nc.got) & \
         n=0; until echo asked | /usr/bin/nc 127.0.0.1 7001; do \
           n=$((n+1)); [ $n -lt 120 ] || exit 9; sleep 1; done; wait; cat /tmp/nc.got",
    );
    assert_eq!((code, out.as_str()), (0, "served\nasked\n"), "nc: {err}");
    let (code, out, err) = sh("mkdir -p /tmp/a/sub /tmp/b && echo one > /tmp/a/x && \
         echo two > /tmp/a/sub/y && /usr/bin/rsync -a /tmp/a/ /tmp/b/ && cat /tmp/b/x /tmp/b/sub/y");
    assert_eq!((code, out.as_str()), (0, "one\ntwo\n"), "rsync: {err}");
    let (code, out, err) = boot_on(root, &["/sbin/ifconfig", "lo0"], mem, off());
    assert_eq!(code, 0, "ifconfig: {err}");
    assert!(
        out.contains("lo0: flags=8049<UP,LOOPBACK,RUNNING,MULTICAST>")
            && out.contains("inet 127.0.0.1 netmask 0xff000000"),
        "ifconfig lo0: {out}{err}"
    );
    // A name the resolver daemon would have to ask for: nixvm answers in
    // its place, and with no network there is nobody to ask.
    let (code, _, err) = boot_on(
        root,
        &["/usr/bin/curl", "-sS", "-m", "120", "http://example.com/"],
        mem,
        off(),
    );
    assert_eq!(code, 6, "curl without a network: {err}");
    assert!(err.contains("Could not resolve host"), "curl: {err}");
    if !root
        .join("Library/Developer/CommandLineTools/usr/bin/python3")
        .exists()
    {
        eprintln!("no Command Line Tools in the root (python3); skipping the python parts");
        return;
    }
    let script = std::fs::read_to_string(src("sockets.py")).unwrap();
    let (code, out, err) = boot_on(root, &["/usr/bin/python3", "-c", &script], mem, off());
    assert_eq!(code, 0, "sockets.py: {err}");
    let want = [
        "tcp b'TCP HELLO' 127.0.0.1 b''",
        "udp b'udp hello' b'olleh pdu' 127.0.0.1",
        "udp6 b'six'",
        "unix b'fd' True True b'through' /tmp/py.sock /tmp/py.sock",
        "pair b'dg'",
        "poll 1 1 True 127.0.0.1",
    ];
    assert_eq!(out.lines().collect::<Vec<_>>(), want, "sockets.py: {err}");
    // A server in the VM, by address and by a name of `/etc/hosts`.
    let (code, out, err) = sh(
        "mkdir -p /tmp/www && echo 'served by the guest' > /tmp/www/index.html && \
         cd /tmp/www && (/usr/bin/python3 -m http.server 8088 --bind 127.0.0.1 >/dev/null 2>&1 &) ; \
         n=0; until /usr/bin/curl -sS -m 60 http://127.0.0.1:8088/index.html 2>/dev/null; do \
           n=$((n+1)); [ $n -lt 120 ] || exit 9; sleep 1; done; \
         /usr/bin/curl -sS -m 60 http://localhost:8088/index.html",
    );
    assert_eq!(
        (code, out.as_str()),
        (0, "served by the guest\nserved by the guest\n"),
        "curl to the guest's own server: {err}"
    );
}

/// A real macOS userland on the host's network (`NIXVM_DARWIN_ROOT`, and
/// `NIXVM_NET=host`: skipping without, so the default suite needs no
/// internet): `getaddrinfo` of a public name, answered from the VM's
/// resolvers where the root's `mDNSResponder` would be; `curl` over HTTP
/// and over TLS; `git ls-remote` over HTTPS.
#[test]
fn a_macos_root_reaches_the_network() {
    let Some(root) = std::env::var_os("NIXVM_DARWIN_ROOT") else {
        eprintln!("NIXVM_DARWIN_ROOT names no extracted macOS root; skipping");
        return;
    };
    if std::env::var("NIXVM_NET").as_deref() != Ok("host") {
        eprintln!("NIXVM_NET=host not set (these reach the internet); skipping");
        return;
    }
    let root = Path::new(&root);
    let mem = 1 << 30;
    let on = || Some(nixvm::Network::Host);
    let curl = |url: &str| {
        let argv = ["/usr/bin/curl", "-sS", "-m", "300", "-o", "/dev/null"];
        let argv = [&argv[..], &["-w", "%{http_code}", url]].concat();
        boot_on(root, &argv, mem, on())
    };
    let (code, out, err) = curl("http://example.com/");
    assert_eq!(
        (code, out.as_str()),
        (0, "200"),
        "curl http://example.com: {err}"
    );
    let (code, out, err) = curl("https://www.apple.com/");
    assert_eq!(code, 0, "curl https://www.apple.com: {err}");
    assert!(out.starts_with('2') || out.starts_with('3'), "https: {out}");
    if !root
        .join("Library/Developer/CommandLineTools/usr/bin/git")
        .exists()
    {
        eprintln!("no Command Line Tools in the root (python3, git); skipping those");
        return;
    }
    let lookup = "import socket\n\
         a = socket.getaddrinfo('example.com', 80, 0, socket.SOCK_STREAM)\n\
         print(len(a) > 0, all(x[4][1] == 80 for x in a))";
    let (code, out, err) = boot_on(root, &["/usr/bin/python3", "-c", lookup], mem, on());
    assert_eq!(
        (code, out.as_str()),
        (0, "True True\n"),
        "getaddrinfo: {err}"
    );
    let argv = [
        "/usr/bin/git",
        "ls-remote",
        "https://github.com/git/git.git",
        "HEAD",
    ];
    let (code, out, err) = boot_on(root, &argv, mem, on());
    assert_eq!(code, 0, "git ls-remote: {err}");
    assert!(out.trim_end().ends_with("\tHEAD"), "git ls-remote: {out}");
}

/// The Command Line Tools' shims (`NIXVM_DARWIN_ROOT=/` on a Mac with the
/// CLT installed; skipping elsewhere): `/usr/bin/make`, `python3` and `git`
/// find the real tool through `xcrun` and exec it — an arm64 program, on
/// the shared region whose authenticated pointers are unsigned.
#[test]
fn a_macos_root_runs_the_command_line_tools() {
    let Some(root) = std::env::var_os("NIXVM_DARWIN_ROOT") else {
        eprintln!("NIXVM_DARWIN_ROOT names no extracted macOS root; skipping");
        return;
    };
    let root = Path::new(&root);
    if !root
        .join("Library/Developer/CommandLineTools/usr/bin/make")
        .exists()
    {
        eprintln!("no Command Line Tools in the root; skipping");
        return;
    }
    let mem = 1 << 30;
    let (code, out, err) = boot_with(root, &["/usr/bin/make", "--version"], mem);
    assert_eq!(code, 0, "make: {err}");
    assert!(out.starts_with("GNU Make"), "make: {out}");
    let (code, out, err) = boot_with(root, &["/usr/bin/python3", "-c", "print(1)"], mem);
    assert_eq!((code, out.as_str()), (0, "1\n"), "python3: {err}");
    let (code, out, err) = boot_with(root, &["/usr/bin/git", "--version"], mem);
    assert_eq!(code, 0, "git: {err}");
    assert!(out.starts_with("git version"), "git: {out}");
}

/// `tests/darwin/signals.c` (handlers, `setitimer`, `SA_RESTART`,
/// `sigaltstack`, `siglongjmp`, a fault caught, `sigwait`, signal-killed
/// children),
/// `tests/darwin/procs.c` (`fork`, `posix_spawn` with file actions and
/// attributes, `waitid`, process groups, `EVFILT_PROC` and `EVFILT_SIGNAL`
/// directly and as libdispatch sources), `tests/darwin/ports.c` (port
/// rights handed to children through registered and bootstrap ports,
/// messages both ways, the port notifications, libdispatch's Mach sources
/// with a child that sends at once and one that sends late),
/// `tests/darwin/tasks.c` (a task's and a thread's ports: what they tell,
/// suspending, another task's memory and registers read and changed),
/// `tests/darwin/exc.c` (a thread's bad access told to its own handler,
/// then its task's, then as the signal; a forked child's answered by its
/// parent through the inherited port),
/// `tests/darwin/cold.c` (each kind of libdispatch source firing for the
/// first time while its whole process sleeps in the kernel),
/// `tests/darwin/events.c` (file and directory changes, fork, exec
/// and exit) and `tests/darwin/netsrc.c` (libdispatch's sources on
/// sockets, `getifaddrs`, `getaddrinfo`), built by the Mac's own clang as
/// arm64e and as arm64 and run against its own root (`NIXVM_DARWIN_ROOT=/`
/// on a Mac; skipping elsewhere).
#[test]
fn signals_and_processes_run_on_a_macos_root() {
    let Some(root) = std::env::var_os("NIXVM_DARWIN_ROOT") else {
        eprintln!("NIXVM_DARWIN_ROOT names no extracted macOS root; skipping");
        return;
    };
    if root != "/" || !cfg!(target_os = "macos") {
        eprintln!(
            "signals.c is built against the Mac's own SDK: needs NIXVM_DARWIN_ROOT=/ on a Mac; skipping"
        );
        return;
    }
    let dir = TempDir::new("signals");
    let cases: [(&str, &[&str]); 8] = [
        (
            "signals",
            &[
                "raise got=1 sig=30 pc=1",
                "kill got=2 code=0 pid_ok=1",
                "oact siginfo=1 same=1",
                "alarm got=1 sig=14 suspend=-1 eintr=1",
                "restart read=1 c=x",
                "norestart read=-1 eintr=1",
                "sigaltstack=0",
                "onstack=1 after=0",
                "longjmp=31 unblocked=1",
                "fault sig=1 addr=0x10 maperr=1",
                "pending=1 sigwait=0 sig=31",
                "usleep ok=1",
                "child 1 signaled=1 sig=15",
                "child 1 signaled=1 sig=30",
                "child 1 signaled=1 sig=9",
                "child exited=1 code=7",
                "sigchld got=1 sig=20",
                "done",
            ],
        ),
        (
            "procs",
            &[
                "closed",
                "fork ppid_ok=1 pid_new=1 wait=1 code=3",
                "spawn r=0 code=4 out=spawned pgrp_own=1 ppid_ok=1 fd5=1",
                "spawn_ids r=0 code=6 nice_set=1 root=1 spawned session_own=1 euid_real=1 egid_real=1 nice=7",
                "priority now=7 pid=7 group=1 lowered=1 nobody=1 negative=1 other_thread=1 bg=1 bg_process=1 launchd=1 no_process=1",
                "spawnp r=0 out=via path",
                "spawn_enoent=1 nochild=1",
                "cloexec_default r=0",
                "waitid r=0 pid_ok=1 code=1 status=9",
                "pgrp_kill signaled=1 sig=15 getpgid_ok=1",
                "kq proc=1 code=5 signal=1 count=2",
                "dispatch signal=1 proc=1 timeouts=0",
                "done",
            ],
        ),
        (
            "ports",
            &[
                "service missing=1 register=0 reached=1 code=0 gone=1",
                "guard set=1 holds=1 destruct=1",
                "qlimit filled=5 timed_out=1 once=1 told=1 waits=1 room=1 sent=0 too_big=1 raised=1",
                "task_for_pid self=1 other_fails=1",
                "spawn_registered r=0 hello=1 req=0 pong=1 refs=1 code=0",
                "dead_name got=1 name_ok=1 type_dead=1 refs=2",
                "fork_bootstrap forked=1 restored=1 req=0 early=0 nosenders=1 mscount=1 srights=1 code=0",
                "port_destroyed req=0 got=1 receive=1",
                "send_once req=0 got=1 deleted=1",
                "dispatch_cold recv=1 dead=1 timeout=0 code=0",
                "dispatch recv=1 dead=1 timeout=0 code=0",
                "dispatch_late recv=1 dead=1 timeout=0 code=0",
                "done",
            ],
        ),
        (
            "tasks",
            &[
                "own sizes=1 vm=1 threads=1 same=1 ident=1 basic=1 ext=1 bad_flavor=1",
                "thread listed=1 suspended=1 stopped=1 told=1 where=1 neon=1 small=1 resumed=1 runs=1 over=1 set=1 landed=1",
                "child port=1 pid=1 name=1 name_info=1 name_only=1 threads=1 info=1 held=1 token=1 dyld=1",
                "memory overwrite=1 ool=1 nowhere=1 remap=1 resident=1 region=1 recurse=1 end=1 guarded=1 wrote=1 own_untouched=1 code=42",
                "registers got=1 where=1 set=1 code=77",
                "who launchd=1 nobody=1 other_user=refused",
                "done",
            ],
        ),
        (
            "exc",
            &[
                "own registered=1 caught=1 whose=1 far=1 fixed=1 value=4242",
                "order set=1 told=1 thread_first=1 then_task=1 state=1 answered=1 value=4242",
                "signal after_both=1 refused=1 sig=1",
                "child raised=1 its=1 state=1 answered=1 exit=42",
                "gone swapped=1 signaled=1",
                "died handler=1 child_gone=1",
                "hardened made=1 plain=1 early=1 unkeyed=1 registered=1 twice=1 other=1 more=1",
                "adopted=1 raised=1 thread=1 token=1 answered=1 landed=1 only_pc=1",
                "done",
            ],
        ),
        (
            "cold",
            &[
                "cold machport serial=0",
                "cold machport global=0",
                "cold proc serial=0",
                "cold proc global=0",
                "cold signal serial=0",
                "cold signal global=0",
                "cold read serial=0",
                "cold read global=0",
                "cold vnode serial=0",
                "cold vnode global=0",
                "cold timer serial=0",
                "cold timer global=0",
                "cold after serial=0",
                "cold after global=0",
                "cold pair serial=0",
                "done",
            ],
        ),
        (
            "events",
            &[
                "vnode create=1 quiet=1 combined=1 clear=1 overwrite=1 link=1 rename=1",
                "proc fork=1 exec=1 exit=1 code=7 child_write=1",
                "vnode deleted=1 directory=1 closed=1",
                "dispatch vnode=1",
            ],
        ),
        (
            "netsrc",
            &[
                "read source fired=1 data=5 read=5 timeout=0",
                "write source room=1 timeout=0",
                "eof source fired=2 read=0 timeout=0",
                "accept source connect=0 pending=1 accepted=1 timeout=0",
                "getifaddrs lo0=1 inet=1 inet6=1",
                "getaddrinfo localhost=0 loopback=1",
                "getaddrinfo unreachable=1 none=1",
                "done",
            ],
        ),
    ];
    for (name, want) in cases {
        let exe = dir.0.join(name);
        for arch in ["arm64e", "arm64"] {
            run(Command::new("clang")
                .args(["-arch", arch, "-O1", "-o"])
                .arg(&exe)
                .arg(src(&format!("{name}.c"))));
            // No network, whatever `NIXVM_NET` says: netsrc.c counts on it.
            let off = Some(nixvm::Network::None);
            let (code, out, err) = boot_on(Path::new("/"), &[exe.to_str().unwrap()], 1 << 30, off);
            eprintln!("{name} {arch}: {out}{err}");
            let lines: Vec<&str> = out.lines().collect();
            for w in want {
                assert!(
                    lines.contains(w),
                    "{name} {arch}: missing `{w}` in:\n{out}\nstderr: {err}"
                );
            }
            assert_eq!(code, 0, "{name} {arch}: {out}{err}");
        }
    }
}
