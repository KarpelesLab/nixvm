//! AzusaOS userlands from the real package repository (`apkg` feature).
//!
//! These need the AzusaOS package database: a cached copy (in
//! `NIXVM_APKG_CACHE`, else `~/.nixvm/apkg`) or the network to fetch it
//! (`https://data.apkg.net/`). Without either — no index cached and the
//! repository unreachable (DNS or connection failure) — they print
//! `skipping` and the reason, and pass; any other failure to open the
//! database fails them. `NIXVM_AZUSA_TESTS=0` skips them outright.

#![cfg(feature = "apkg")]

use std::path::PathBuf;
use std::time::Duration;

use nixvm::azusa::{self, Azusa, Root};
use nixvm::fs::{MountFs, NodeKind};
use nixvm::sandbox::{Capture, Network, Sandbox, SandboxBuilder};

fn cache_dir() -> PathBuf {
    std::env::var_os("NIXVM_APKG_CACHE").map_or_else(azusa::default_cache_dir, PathBuf::from)
}

/// Whether `e` says the repository can't be reached: a transport error
/// (rsurl's `io error: …` — DNS, connect, timeout), not an HTTP status, a
/// bad response or anything local. apkg hands network errors over as text.
fn unreachable(e: &azusa::apkg::Error) -> bool {
    e.is_unreachable()
}

/// The database, or `None` (having said why) when the tests can't run.
fn open(test: &str) -> Option<Azusa> {
    open_for(test, nixvm::Arch::X86_64)
}

/// [`open`] for `arch`'s packages.
fn open_for(test: &str, arch: nixvm::Arch) -> Option<Azusa> {
    // Before the defaults are read: `NIXVM_HOST_PKG=0` runs these on
    // nixvm's own `/pkg/main`.
    nixvm::env::Env::from_process().install();
    open_opts(
        test,
        &azusa::OpenOptions {
            arch,
            ..azusa::OpenOptions::default()
        },
    )
}

/// [`open`] with `opts`.
fn open_opts(test: &str, opts: &azusa::OpenOptions) -> Option<Azusa> {
    nixvm::env::Env::from_process().install();
    let arch = opts.arch;
    if std::env::var_os("NIXVM_AZUSA_TESTS").is_some_and(|v| v == "0") {
        eprintln!("{test}: NIXVM_AZUSA_TESTS=0; skipping");
        return None;
    }
    azusa::apkg::set_quiet(true);
    match azusa::open_with(&cache_dir(), opts) {
        Ok(az) => Some(az),
        Err(e) if unreachable(&e) && !cached(arch) => {
            eprintln!(
                "{test}: skipping: the AzusaOS package database is neither cached in {} nor \
                 downloadable (offline?): {e}",
                cache_dir().display()
            );
            None
        }
        Err(e) => panic!(
            "{test}: opening the AzusaOS package database in {}: {e}",
            cache_dir().display()
        ),
    }
}

/// Whether the cache holds `arch`'s index (then opening needs no network).
fn cached(arch: nixvm::Arch) -> bool {
    cache_dir()
        .join(format!(
            "{}.{}.apkgdb",
            azusa::DATABASE,
            azusa::platform(arch)
        ))
        .is_file()
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let p = std::env::temp_dir().join(format!("nixvm-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        Self(p)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn pkg_main_resolves_real_packages() {
    let Some(az) = open("pkg_main_resolves_real_packages") else {
        return;
    };
    let mut fs = az.pkg_fs();
    assert_eq!(fs.stat("").unwrap().kind, NodeKind::Dir);
    assert!(fs.readdir("").is_err(), "the root can't be listed");

    // A partial name is a link to the full name of its newest version...
    let a = fs.stat("sys-apps.busybox.core").expect("busybox resolves");
    assert_eq!(a.kind, NodeKind::Symlink);
    let full = fs.readlink("sys-apps.busybox.core").unwrap();
    assert!(
        full.starts_with("sys-apps.busybox.core.") && full.ends_with(".linux.amd64"),
        "{full}"
    );
    // ... as is one with the platform suffix,
    assert_eq!(
        fs.readlink("sys-apps.busybox.core.linux.amd64").unwrap(),
        full
    );
    // and the full name is the package's directory.
    assert_eq!(fs.stat(&full).unwrap().kind, NodeKind::Dir);
    assert!(
        fs.readdir(&format!("{full}/bin"))
            .unwrap()
            .iter()
            .any(|e| e.name == "busybox")
    );

    // A partial name traversed as a directory reaches the contents.
    let script = read(&mut *fs, "azusa.symlinks.core/azusa/makeroot.sh");
    assert!(script.starts_with("#!/bin/sh"), "{script}");
    assert!(script.contains("azusa.baselayout.core"));

    assert!(fs.stat("no-such.package.anywhere").is_none());
    assert!(fs.stat("ld.so.cache").unwrap().size > 0);
}

fn read(fs: &mut dyn MountFs, rel: &str) -> String {
    let size = fs.stat(rel).expect(rel).size as usize;
    let mut buf = vec![0; size];
    let mut done = 0;
    while done < size {
        match fs.read_at(rel, done as u64, &mut buf[done..]).unwrap() {
            0 => break,
            n => done += n,
        }
    }
    String::from_utf8_lossy(&buf[..done]).into_owned()
}

/// Run `script` with `sh -c` in an AzusaOS root; its exit status and output.
fn run(az: &Azusa, root: &Root, script: &str) -> (i32, String) {
    run_with(az, root, script, |b| b)
}

/// [`run`] in a sandbox `more` adds to.
fn run_with(
    az: &Azusa,
    root: &Root,
    script: &str,
    more: impl FnOnce(SandboxBuilder) -> SandboxBuilder,
) -> (i32, String) {
    let out = Capture::new();
    let builder = Sandbox::builder()
        .no_work_dir()
        .network(Network::None)
        .wall_time(Duration::from_secs(300))
        .mem_bytes(2 << 30)
        .stdout(out.writer())
        .stderr(out.writer());
    let builder = more(builder);
    let outcome = az
        .sandbox(builder, root, vec!["sh".into(), "-c".into(), script.into()])
        .expect("the root")
        .execute()
        .expect("the run");
    let text = out.text();
    eprintln!("--- {script}\n{text}");
    (outcome.exit_code, text)
}

#[test]
fn an_azusa_root_boots_and_runs_its_programs() {
    let Some(az) = open("an_azusa_root_boots_and_runs_its_programs") else {
        return;
    };
    let (code, out) = run(
        &az,
        &Root::Tmpfs,
        "echo shell=$BASH_VERSION; \
         ls /bin | grep -qx ls && echo ls-ok; \
         ls --version | head -n1; \
         grep -q '^ID=azusa' /etc/os-release && echo etc-ok; \
         grep -q '^root:' /etc/passwd && echo passwd-ok; \
         readlink /bin; \
         /pkg/main/dev-lang.python.core/bin/python3 -c 'print(\"py\", 6 * 7)'",
    );
    assert_eq!(code, 0, "{out}");
    // `sh` is the root's bash, `ls` its GNU coreutils: not busybox's applets.
    assert!(out.contains("shell=5."), "{out}");
    assert!(out.contains("GNU coreutils"), "{out}");
    for want in [
        "ls-ok",
        "etc-ok",
        "passwd-ok",
        "/pkg/main/azusa.symlinks.core.linux.amd64/bin",
        "py 42",
    ] {
        assert!(out.contains(want), "{want}: {out}");
    }
}

/// arm64: the root made by the x86-64 makeroot.sh with `amd64` swapped for
/// `arm64`, the programs arm64 builds (on the interpreter, on an x86-64 host).
#[test]
fn an_arm64_azusa_root_boots_and_runs_its_programs() {
    let Some(az) = open_for(
        "an_arm64_azusa_root_boots_and_runs_its_programs",
        nixvm::Arch::Aarch64,
    ) else {
        return;
    };
    let (code, out) = run(
        &az,
        &Root::Tmpfs,
        "uname -m; \
         grep -q '^ID=azusa' /etc/os-release && echo etc-ok; \
         readlink /bin; \
         python3 -c 'import platform; print(\"py\", platform.machine(), 6 * 7)'",
    );
    assert_eq!(code, 0, "{out}");
    for want in [
        "aarch64",
        "etc-ok",
        "/pkg/main/azusa.symlinks.core.linux.arm64/bin",
        "py aarch64 42",
    ] {
        assert!(out.contains(want), "{want}: {out}");
    }
}

/// Offline: with the index and the packages a run uses cached, a run that
/// may download nothing still boots and runs them.
#[test]
fn an_offline_database_serves_what_is_cached() {
    // Online first, so what the run needs is cached.
    let Some(az) = open("an_offline_database_serves_what_is_cached") else {
        return;
    };
    let script = "/pkg/main/dev-lang.python.core/bin/python3 -c 'print(\"py\", 6 * 7)'";
    assert_eq!(run(&az, &Root::Tmpfs, script).0, 0);
    let opts = azusa::OpenOptions {
        offline: true,
        ..azusa::OpenOptions::default()
    };
    let az = azusa::open_with(&cache_dir(), &opts).expect("the cached index, offline");
    let (code, out) = run(&az, &Root::Tmpfs, script);
    assert_eq!(code, 0, "{out}");
    assert!(out.contains("py 42"), "{out}");
}

/// A tmpfs root starts initialized (from the cached snapshot, makeroot.sh
/// isn't run in it), without the per-run files, and each run gets its own:
/// nothing one writes is there for the next.
#[test]
fn a_tmpfs_azusa_root_starts_initialized_and_is_thrown_away() {
    let Some(az) = open("a_tmpfs_azusa_root_starts_initialized_and_is_thrown_away") else {
        return;
    };
    let mut fs = az.open_root(&Root::Tmpfs).expect("the initialized root");
    assert!(fs.stat("usr/azusa/busybox").is_some(), "initialized");
    assert!(read(&mut *fs, "etc/os-release").contains("ID=azusa"));
    for per_run in ["etc/resolv.conf", "etc/hostname"] {
        assert!(fs.stat(per_run).is_none(), "{per_run} left to the run");
    }
    for dir in ["dev", "proc", "sys", "tmp", "pkg/main"] {
        assert_eq!(fs.stat(dir).unwrap().kind, NodeKind::Dir, "{dir}");
    }
    // An empty root (Root::open) is initialized by the guest instead.
    assert!(Root::Tmpfs.open().unwrap().stat("usr/azusa").is_none());

    let (code, out) = run(
        &az,
        &Root::Tmpfs,
        "cat /etc/hostname; echo kept >/root/note; echo '# mine' >>/etc/profile; echo done",
    );
    assert_eq!(code, 0, "{out}");
    assert!(out.contains("done") && out.contains("nixvm"), "{out}");
    let (code, out) = run(
        &az,
        &Root::Tmpfs,
        "test -e /root/note && echo note-kept; tail -n1 /etc/profile; echo done",
    );
    assert_eq!(code, 0, "{out}");
    assert!(out.contains("done"), "{out}");
    assert!(
        !out.contains("note-kept") && !out.contains("# mine"),
        "{out}"
    );
}

#[test]
fn a_persistent_azusa_root_is_initialized_once() {
    let Some(az) = open("a_persistent_azusa_root_is_initialized_once") else {
        return;
    };
    let dir = TempDir::new("azusa-root");
    let root = Root::Persistent(dir.0.clone());
    let (code, out) = run(
        &az,
        &root,
        "echo kept >/root/note; echo '# mine' >>/etc/profile; echo done",
    );
    assert_eq!(code, 0, "{out}");
    assert!(out.contains("done"), "{out}");
    // The second run finds the root as the first left it: initialized, with
    // its changes, and not initialized over.
    let (code, out) = run(
        &az,
        &root,
        "cat /root/note; tail -n1 /etc/profile; test -x /usr/azusa/busybox && echo init-ok",
    );
    assert_eq!(code, 0, "{out}");
    for want in ["kept", "# mine", "init-ok"] {
        assert!(out.contains(want), "{want}: {out}");
    }
    assert!(dir.0.join("etc/passwd").is_file());
}

#[test]
fn an_interactive_vm_boots_an_azusa_root() {
    let Some(az) = open("an_interactive_vm_boots_an_azusa_root") else {
        return;
    };
    // An empty root: the guest initializes it (makeroot.sh in the guest).
    let mut vm = nixvm::vm::Vm::boot_azusa(
        &az,
        Root::Tmpfs.open().unwrap(),
        vec![
            "sh".into(),
            "-c".into(),
            "echo vm=$(id -u):$(cat /etc/hostname 2>/dev/null || echo -)".into(),
        ],
        1 << 30,
    )
    .expect("boot");
    let mut out = Vec::new();
    let deadline = std::time::Instant::now() + Duration::from_secs(300);
    while vm.exit_code().is_none() && std::time::Instant::now() < deadline {
        let step = vm.pump_for(Duration::from_secs(1)).expect("pump");
        out.extend_from_slice(&step.stdout);
        out.extend_from_slice(&step.stderr);
    }
    let out = String::from_utf8_lossy(&out);
    assert_eq!(vm.exit_code(), Some(0), "{out}");
    assert!(out.contains("vm=0:"), "{out}");
}

/// apkg's ioctl queries (`docs/ioctl.md` of the `apkg` crate) from a guest
/// program: the protocol document's Python client, run by the root's
/// python, on the `/pkg/main` root and on a file of it. Its output, one
/// answer a line.
const APKG_QUERIES: &str = r#"import errno, fcntl, os, struct, sys

# docs/ioctl.md's client, the mount and its descriptor kept open
MOUNT = "/pkg/main"
# what to ask: a provided file, a prefix with a few of them
PROBE = os.environ.get("PROBE", "bin/bash")
PREFIX = os.environ.get("PREFIX", "bin/ba")
FD = os.open(MOUNT, os.O_RDONLY | os.O_DIRECTORY)

def apkg_ioctl(nr, query, flags=0, after="", platform="", size=16376, fd=FD):
    """Send one request; returns (entries, more)."""
    req = struct.pack("=II", flags, 0) + b"".join(
        s.encode() + b"\0" for s in (query, after, platform))
    buf = bytearray(req.ljust(size, b"\0"))
    fcntl.ioctl(fd, (3 << 30) | (size << 16) | (ord("a") << 8) | nr, buf, True)
    count, rflags = struct.unpack_from("=II", buf, 0)
    out, o = [], 8
    for _ in range(count):
        length, mode, fsize, l1, l2, l3, eflags = struct.unpack_from("=IIQHHHH", buf, o)
        s = o + 24
        strs = []
        for l in (l1, l2, l3):
            strs.append(buf[s:s + l].decode())
            s += l + 1
        out.append((*strs, mode, fsize, eflags))
        o += length
    return out, bool(rflags & 1)

def provided_under(prefix, size=16376):
    """Every path under `prefix`, with its best provider; and the pages."""
    after, pages, out = "", 0, []
    while True:
        page, more = apkg_ioctl(2, prefix, after=after, size=size)
        pages += 1
        out += page
        if not more or not page:
            return out, pages
        after = page[-1][0]

def errno_of(f):
    try:
        f()
    except OSError as e:
        return errno.errorcode.get(e.errno, e.errno)
    return "ok"

# the root opens but can't be listed
print("listdir", errno_of(lambda: os.listdir(MOUNT)))
print("pointer", struct.calcsize("P") * 8)

for path, pkg, target, mode, size, flags in apkg_ioctl(1, PROBE)[0]:
    print("provides", path, pkg, oct(mode), size, "current" if flags & 1 else "older")
print("provides-missing", errno_of(lambda: apkg_ioctl(1, "no/such/file/anywhere")))

# a listing a page of a few entries at a time, resumed, is the one-page one
whole, n = provided_under(PREFIX)
paged, pages = provided_under(PREFIX, size=256)
print("list", len(whole), n, len(paged), pages, whole == paged,
      [p[0] for p in paged] == sorted(set(p[0] for p in paged)))
dirs, _ = apkg_ioctl(2, "lib", flags=1)
print("collapsed", " ".join(sorted(p[0] for p in dirs if p[0].endswith("/"))[:3]))

for name, short, _, _, size, flags in apkg_ioctl(3, "dev-lang.python.core")[0]:
    if flags & 1:
        print("package", name, short)

# another file of the mount answers the same
cache = os.open(MOUNT + "/ld.so.cache", os.O_RDONLY)
print("on-a-file", apkg_ioctl(1, PROBE, fd=cache)[0][0][1])
os.close(cache)

# errors
print("too-small", errno_of(lambda: apkg_ioctl(1, PROBE, size=64)))
print("bad-platform", errno_of(lambda: apkg_ioctl(1, PROBE, platform="nope")))
print("not-apkg", errno_of(lambda: fcntl.ioctl(FD, 0x5413, bytearray(8), True)))
print("unknown-nr", errno_of(lambda: apkg_ioctl(9, "x")))

# another platform's database, loaded on demand
other = sys.argv[1] if len(sys.argv) > 1 else ""
if other:
    print("other", apkg_ioctl(1, "lib/libc.so.6", platform=other)[0][0][1])
for plat, name, version, _, count, flags in apkg_ioctl(4, "")[0]:
    print("database", plat, name, "primary" if flags & 1 else "other", count > 0)

# apkg-ctl, if a package has it
for path, pkg, *_ in apkg_ioctl(1, "bin/apkg-ctl")[0] if errno_of(lambda: apkg_ioctl(1, "bin/apkg-ctl")) == "ok" else []:
    print("apkg-ctl", MOUNT + "/" + pkg + "/" + path)
    break
"#;

/// Run [`APKG_QUERIES`] for `probe` (a file and its package, a prefix with
/// a few provided paths: [`BASH`]) — asking `other` platform's database, a
/// 32-bit one, for its libc too — and then `apkg-ctl`, if a package has
/// it or else [`apkg_ctl`] names one: the output.
fn apkg_queries(az: &Azusa, probe: Probe, other: &str) -> String {
    apkg_queries_by(az, PYTHON, probe, other)
}

/// The root's python.
const PYTHON: &str = "/pkg/main/dev-lang.python.core/bin/python3";

/// [`apkg_queries`] run by `python`.
fn apkg_queries_by(az: &Azusa, python: &str, probe: Probe, other: &str) -> String {
    let Probe { path, prefix, .. } = probe;
    let ctl = apkg_ctl(az.arch());
    let script = format!(
        "PROBE={path} PREFIX={prefix} {python} - {other} \
         >/tmp/q <<'EOF'\n{APKG_QUERIES}EOF\n\
         s=$?; cat /tmp/q; test $s = 0 || exit $s\n\
         ctl=$(sed -n 's/^apkg-ctl //p' /tmp/q)\n\
         if [ -z \"$ctl\" ] && [ -x /opt/apkg/apkg-ctl ]; then ctl=/opt/apkg/apkg-ctl; fi\n\
         if [ -n \"$ctl\" ]; then\n\
         echo \"ctl-provides: $($ctl provides {path})\"\n\
         echo \"ctl-ls: $($ctl ls -d lib | head -n 2 | tr '\\n' ' ')\"\n\
         fi\n"
    );
    let (code, out) = run_with(az, &Root::Tmpfs, &script, |b| match ctl {
        Some(ctl) => {
            let dir = ctl.parent().unwrap().to_path_buf();
            assert_eq!(ctl.file_name().unwrap(), "apkg-ctl", "{}", ctl.display());
            b.mount("/opt/apkg", move || {
                Box::new(nixvm::fs::Passthrough::read_only(dir.clone()))
            })
        }
        None => b,
    });
    assert_eq!(code, 0, "{out}");
    out
}

/// An `apkg-ctl` to run in a guest of `arch` when no package has one:
/// `NIXVM_APKG_CTL` (x86-64) or `NIXVM_APKG_CTL_ARM64`, a static build from
/// the `apkg` crate (`cargo build --release --features bin --bin apkg-ctl
/// --target x86_64-unknown-linux-musl`, or `aarch64-unknown-linux-musl`).
fn apkg_ctl(arch: nixvm::Arch) -> Option<PathBuf> {
    let var = match arch {
        nixvm::Arch::X86_64 => "NIXVM_APKG_CTL",
        nixvm::Arch::Aarch64 => "NIXVM_APKG_CTL_ARM64",
    };
    std::env::var_os(var).map(PathBuf::from)
}

/// What to ask [`APKG_QUERIES`]: a provided file, its package's name, a
/// prefix of a few provided paths.
#[derive(Clone, Copy)]
struct Probe {
    path: &'static str,
    package: &'static str,
    prefix: &'static str,
}

/// On amd64.
const BASH: Probe = Probe {
    path: "bin/bash",
    package: "app-shells.bash.core.",
    prefix: "bin/ba",
};

/// What [`apkg_queries`] answers on a guest of `platform`, whoever serves
/// it.
fn check_apkg_queries(out: &str, probe: Probe, platform: &str, other: Option<&str>) {
    let Probe { path, package, .. } = probe;
    let has = |want: &str| assert!(out.contains(want), "{want}: {out}");
    has("listdir EPERM");
    let bash = out
        .lines()
        .find(|l| l.starts_with(&format!("provides {path} {package}")))
        .unwrap_or_else(|| panic!("no bash: {out}"));
    assert!(
        bash.contains(&format!(".{platform} 0o100755 ")) && bash.ends_with(" current"),
        "{bash}"
    );
    has("provides-missing ENOENT");
    // The paged listing is the whole one, in order, in several pages.
    let list = out.lines().find(|l| l.starts_with("list ")).unwrap();
    let f: Vec<&str> = list.split(' ').collect();
    assert_eq!(f[1], f[3], "{list}");
    assert!(f[1].parse::<usize>().unwrap() > 2, "{list}");
    // How many of the largest pages (an ioctl's 14 bits of size) the whole
    // listing takes is the live database's to say: arm64's `bin/` outgrew
    // one. Small pages take more of them either way.
    let (largest, small): (usize, usize) = (f[2].parse().unwrap(), f[4].parse().unwrap());
    assert!(largest >= 1, "{list}");
    assert!(small > largest, "several pages: {list}");
    assert_eq!(&f[5..], ["True", "True"], "{list}");
    has("collapsed lib");
    has("package dev-lang.python.core.");
    has(&format!("on-a-file {package}"));
    has("too-small ERANGE");
    has("bad-platform EINVAL");
    has("not-apkg ENOTTY");
    has("unknown-nr ENOTTY");
    has(&format!("database {platform} main primary True"));
    if let Some(other) = other {
        has("other sys-libs.glibc.libs.");
        assert!(
            out.lines()
                .any(|l| l.starts_with("other ") && l.ends_with(other)),
            "{other}: {out}"
        );
        has(&format!("database {other} main other True"));
    }
    if out.contains("\napkg-ctl ") || out.contains("\nctl-provides: ") {
        has(&format!("ctl-provides: {path}\t{package}"));
        has("ctl-ls: lib/\t\t40755\t0\tcurrent");
    } else {
        eprintln!("no package provides bin/apkg-ctl, and no NIXVM_APKG_CTL(_ARM64): not run");
    }
}

/// apkg's queries on nixvm's own `/pkg/main` (the index's, not the host's):
/// the guest's platform by default, another one's loaded on demand.
#[test]
fn apkg_queries_answer_in_the_guest() {
    let Some(az) = open_opts(
        "apkg_queries_answer_in_the_guest",
        &azusa::OpenOptions {
            host_pkg: azusa::host::HostPkg::Off,
            ..azusa::OpenOptions::default()
        },
    ) else {
        return;
    };
    assert!(az.host_dir().is_none());
    let out = apkg_queries(&az, BASH, "linux.386");
    check_apkg_queries(&out, BASH, "linux.amd64", Some("linux.386"));
}

/// A 32-bit x86 program's queries (i386's python, on an x86-64 guest):
/// the same `ioctl`, through the compat syscall table.
#[test]
fn an_i386_programs_apkg_queries_are_answered() {
    let Some(az) = open_opts(
        "an_i386_programs_apkg_queries_are_answered",
        &azusa::OpenOptions {
            host_pkg: azusa::host::HostPkg::Off,
            ..azusa::OpenOptions::default()
        },
    ) else {
        return;
    };
    let python = "/pkg/main/dev-lang.python.core.linux.386/bin/python3";
    let out = apkg_queries_by(&az, python, BASH, "");
    assert!(out.contains("\npointer 32\n"), "a 32-bit program: {out}");
    check_apkg_queries(&out, BASH, "linux.amd64", None);
}

/// i386's python, by path on an x86-64 root.
const PYTHON_386: &str = "/pkg/main/dev-lang.python.core.linux.386/bin/python3";

/// How many i386 (`libc6`, not `libc6,x86-64`) libraries `/pkg/main`'s
/// merged `ld.so.cache` names, printed as `i386-libs N` (by the x86-64
/// glibc's `ldconfig`, which prints any loader cache).
const COUNT_386_LIBS: &str = "echo i386-libs $(/pkg/main/sys-libs.glibc.core.linux.amd64/sbin/ldconfig \
     -p -C /pkg/main/ld.so.cache | grep -c ' (libc6) => /pkg/main/.*\\.linux\\.386/')";

/// A dynamically linked i386 program from the packages, run by path on an
/// x86-64 root, finds its loader and its libraries: AzusaOS's i386 loader
/// reads the i386 cache compiled into it (`azusa.ldso.data.linux.386`),
/// whoever serves `/pkg/main`. `/pkg/main/ld.so.cache` then names the i386
/// libraries too, as the apkg daemon's does on a machine that runs them:
/// nixvm's adds them once i386 packages are in use (not before: a run that
/// uses none doesn't load their index), the host's daemon at its start.
#[test]
fn an_i386_program_finds_its_libraries() {
    let test = "an_i386_program_finds_its_libraries";
    let Some(az) = open(test) else {
        return;
    };
    if az.host_dir().is_none() {
        // Nothing 32-bit yet: the merged cache is x86-64's alone.
        let (code, out) = run(&az, &Root::Tmpfs, COUNT_386_LIBS);
        assert_eq!(code, 0, "{out}");
        assert!(out.contains("i386-libs 0\n"), "{out}");
    }
    let (code, out) = run(
        &az,
        &Root::Tmpfs,
        &format!(
            "LD_DEBUG=libs {PYTHON_386} -c 'import struct, zlib, ctypes; \
             print(\"py\", struct.calcsize(\"P\") * 8, zlib.crc32(b\"nixvm\"))' 2>/tmp/ld; s=$?; \
             grep -m1 -o 'search cache=[^ ]*' /tmp/ld; \
             grep -m1 -o 'trying file=[^ ]*libpython[^ ]*' /tmp/ld; \
             test $s = 0 || {{ tail -n 20 /tmp/ld; exit $s; }}; \
             {COUNT_386_LIBS}"
        ),
    );
    assert_eq!(code, 0, "{out}");
    assert!(out.contains("py 32 "), "a 32-bit python ran: {out}");
    assert!(
        out.contains("search cache=/pkg/main/azusa.ldso.data.linux.386/etc/ld.so.cache"),
        "{out}"
    );
    assert!(
        out.contains("trying file=/pkg/main/dev-lang.python.libs.")
            && out.contains(".linux.386/lib/libpython"),
        "libpython from the cache: {out}"
    );
    let n: usize = out
        .lines()
        .find_map(|l| l.strip_prefix("i386-libs "))
        .and_then(|n| n.trim().parse().ok())
        .unwrap_or_else(|| panic!("no count: {out}"));
    match az.host_dir() {
        None => assert!(n > 100, "i386 libraries once in use: {out}"),
        // The host daemon's: i386's if it found the host runs them.
        Some(dir) => eprintln!("{test}: {} names {n} i386 libraries", dir.display()),
    }
}

/// apkg's queries from a 32-bit ARM program: AzusaOS's own `apkg-ctl` for
/// `linux.arm` (a static armv7 build: AzusaOS packages nothing else for
/// 32-bit ARM, no libraries, so there is no `linux.arm` root) run as an
/// AArch32 task of an arm64 AzusaOS guest, on rsemu, the way Linux/arm64
/// runs one. Its `ioctl`s go through the AArch32 system-call table.
#[test]
fn a_32_bit_arm_programs_apkg_queries_are_answered() {
    let test = "a_32_bit_arm_programs_apkg_queries_are_answered";
    let Some(az) = open_for(test, nixvm::Arch::Aarch64) else {
        return;
    };
    let ctl = "/pkg/main/azusa.apkg.core.linux.arm/bin/apkg-ctl";
    // The arm64 root, initialized (made once, before the runs).
    drop(az.open_root(&Root::Tmpfs).expect("the arm64 root"));
    let ctl_run = |args: &[&str]| -> (i32, String) {
        let out = Capture::new();
        let (root, pkgs) = (az.clone(), az.clone());
        let mut argv = vec![ctl.to_string()];
        argv.extend(args.iter().map(|a| (*a).to_string()));
        let outcome = Sandbox::builder()
            .no_work_dir()
            .network(Network::None)
            .wall_time(Duration::from_secs(300))
            .mem_bytes(1 << 30)
            .arch(nixvm::Arch::Aarch64)
            .mount("/", move || {
                root.open_root(&Root::Tmpfs).expect("the arm64 root")
            })
            .mount(azusa::PKG_MAIN, move || pkgs.pkg_fs())
            .command(argv)
            .stdout(out.writer())
            .stderr(out.writer())
            .execute()
            .expect("the run");
        let text = out.text();
        eprintln!("--- apkg-ctl {}\n{text}", args.join(" "));
        (outcome.exit_code, text)
    };
    // arm64's database, the guest's.
    let (code, out) = ctl_run(&["-platform", "linux.arm64", "provides", "bin/make"]);
    assert_eq!(code, 0, "{out}");
    assert!(
        out.lines()
            .any(|l| l.starts_with("bin/make\tsys-devel.make.core.")
                && l.contains(".linux.arm64\t100755\t")
                && l.contains("\tcurrent")),
        "{out}"
    );
    // By default, this program's own platform's (linux.arm, loaded on
    // demand): its own package.
    let (code, out) = ctl_run(&["packages", "azusa.apkg.core"]);
    assert_eq!(code, 0, "{out}");
    assert!(
        out.lines()
            .any(|l| l.starts_with("azusa.apkg.core.") && l.contains(".linux.arm\t")),
        "{out}"
    );
    let (code, out) = ctl_run(&["databases"]);
    assert_eq!(code, 0, "{out}");
    assert!(out.contains("linux.arm64\tmain\t"), "{out}");
    assert!(out.contains("\tprimary"), "{out}");
}

/// An arm64 guest's queries ask arm64's database by default.
#[test]
fn an_arm64_guests_apkg_queries_ask_arm64s_database() {
    let Some(az) = open_for(
        "an_arm64_guests_apkg_queries_ask_arm64s_database",
        nixvm::Arch::Aarch64,
    ) else {
        return;
    };
    // arm64's bash predates the paths packages provide: make's.
    let make = Probe {
        path: "bin/make",
        package: "sys-devel.make.core.",
        prefix: "bin/",
    };
    let out = apkg_queries(&az, make, "");
    check_apkg_queries(&out, make, "linux.arm64", None);
}

/// The same through the host's `/pkg/main`, when it's a live apkg daemon's
/// mount whose daemon answers them (0.0.12 and later).
#[test]
fn apkg_queries_answer_through_the_hosts_pkg_main() {
    let test = "apkg_queries_answer_through_the_hosts_pkg_main";
    if azusa::host::detect(nixvm::Arch::X86_64).is_none() {
        eprintln!("{test}: skipping: no apkg daemon's mount at /pkg/main");
        return;
    }
    let Some(az) = open_opts(
        test,
        &azusa::OpenOptions {
            host_pkg: azusa::host::HostPkg::On,
            ..azusa::OpenOptions::default()
        },
    ) else {
        return;
    };
    assert!(az.host_dir().is_some());
    let mut fs = az.pkg_fs();
    let h = fs.ioctl_handler("ld.so.cache").expect("a handler");
    let mut req = vec![0u8; 4096];
    req[8..17].copy_from_slice(b"bin/bash\0");
    let cmd = azusa::apkg::provides::ioc(azusa::apkg::provides::IOC_PROVIDES, 4096);
    match h.ioctl(cmd, &req) {
        Ok(reply) => {
            let (found, _) = azusa::apkg::provides::parse_reply(&reply).expect("a reply");
            assert!(found[0].package.starts_with("app-shells.bash.core."));
        }
        // An older daemon: the guest gets the same answer.
        Err(25) => {
            let out = run(
                &az,
                &Root::Tmpfs,
                "/pkg/main/dev-lang.python.core/bin/python3 -c 'import fcntl, os; \
                 fd = os.open(\"/pkg/main/ld.so.cache\", os.O_RDONLY); \
                 fcntl.ioctl(fd, 0xc1006101, bytearray(256), True)' 2>&1 | tail -n1",
            )
            .1;
            assert!(out.contains("Errno 25"), "{out}");
            eprintln!("{test}: skipping the rest: the host's apkg daemon predates the queries");
            return;
        }
        Err(e) => panic!("the host's daemon: errno {e}"),
    }
    let out = apkg_queries(&az, BASH, "");
    check_apkg_queries(&out, BASH, "linux.amd64", None);
}

/// Issue #30's repro, as root and as a user in a directory of its own, on a
/// tmpfs and on a host directory: a file made 0444 with `O_CREAT|O_WRONLY` is
/// written through the descriptor that made it; opened again for writing,
/// root may and the user may not.
const READ_ONLY_CREATE: &str = r#"
import os

def repro(d, who):
    p = os.path.join(d, "ro.txt")
    fd = os.open(p, os.O_CREAT | os.O_WRONLY | os.O_EXCL, 0o444)
    n = os.write(fd, b"hello")
    os.close(fd)
    try:
        os.close(os.open(p, os.O_WRONLY))
        again = "reopened"
    except PermissionError:
        again = "EACCES"
    with open(p, "rb") as f:
        data = f.read().decode()
    mode = oct(os.stat(p).st_mode & 0o777)
    os.unlink(p)
    print(who, d, n, data, mode, again, flush=True)

# A user the host directory can belong to: its owner, unless that's root.
st = os.stat("/data")
uid, gid = (st.st_uid, st.st_gid) if st.st_uid else (1000, 1000)
for d in ["/tmp", "/data"]:
    repro(d, "root")
    sub = os.path.join(d, "user")
    os.mkdir(sub, 0o755)
    os.chown(sub, uid, gid)
    pid = os.fork()
    if pid == 0:
        os.setgroups([])
        os.setresgid(gid, gid, gid)
        os.setresuid(uid, uid, uid)
        repro(sub, "user")
        os._exit(0)
    os.waitpid(pid, 0)
    os.rmdir(sub)
"#;

#[test]
fn a_file_made_read_only_is_written_through_the_descriptor_that_made_it() {
    let test = "a_file_made_read_only_is_written_through_the_descriptor_that_made_it";
    let Some(az) = open(test) else { return };
    let host = std::env::temp_dir().join(format!("nixvm-{test}-{}", std::process::id()));
    std::fs::create_dir_all(&host).unwrap();
    let dir = host.clone();
    let script = format!("{PYTHON} - <<'EOF'\n{READ_ONLY_CREATE}EOF\n");
    let (code, out) = run_with(&az, &Root::Tmpfs, &script, |b| {
        b.mount("/data", move || {
            Box::new(nixvm::fs::Passthrough::new(dir.clone()))
        })
    });
    let _ = std::fs::remove_dir_all(&host);
    assert_eq!(code, 0, "{out}");
    for want in [
        "root /tmp 5 hello 0o444 reopened",
        "user /tmp/user 5 hello 0o444 EACCES",
        "root /data 5 hello 0o444 reopened",
        "user /data/user 5 hello 0o444 EACCES",
    ] {
        assert!(out.contains(want), "{want}: {out}");
    }
}

/// Issue #34: `sed -i` on a file bigger than its 4 KiB buffer in a host
/// directory. GNU sed 4.7 (arm64's) makes its temporary file `0600` under
/// `umask 0700`, so `0000`, and writes it before `fchmod`ing it to the
/// input's mode; x86-64's 4.8 is checked as well.
#[test]
fn sed_in_place_edits_a_big_file_in_a_host_directory() {
    let test = "sed_in_place_edits_a_big_file_in_a_host_directory";
    for arch in [nixvm::Arch::X86_64, nixvm::Arch::Aarch64] {
        let Some(az) = open_for(test, arch) else {
            return;
        };
        let host = TempDir::new(&format!("{test}-{arch:?}"));
        std::fs::create_dir_all(&host.0).unwrap();
        let line = "the quick brown fox jumps over the lazy dog\n";
        std::fs::write(host.0.join("big.h"), line.repeat(1000)).unwrap();
        let dir = host.0.clone();
        let (code, out) = run_with(
            &az,
            &Root::Tmpfs,
            "cd /data && sed --version | head -n1 && sed -i 's/fox/cat/' big.h && \
             grep -c cat big.h && ls -l big.h",
            |b| {
                b.mount("/data", move || {
                    Box::new(nixvm::fs::Passthrough::new(dir.clone()))
                })
            },
        );
        assert_eq!(code, 0, "{arch:?}: {out}");
        assert!(out.contains("GNU sed"), "{out}");
        assert!(out.contains("\n1000\n"), "{out}");
        let edited = std::fs::read_to_string(host.0.join("big.h")).unwrap();
        assert_eq!(edited, line.replace("fox", "cat").repeat(1000));
        let names: Vec<_> = std::fs::read_dir(&host.0)
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(names, ["big.h"], "sed's temporary file is left behind");
    }
}
