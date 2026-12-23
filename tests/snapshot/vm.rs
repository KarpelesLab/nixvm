//! Snapshots of a [`Vm`] (docs/snapshot.md § 5): the machine a browser tab
//! drives a pump at a time, saved to bytes between two pumps and carried on
//! from them — a shell session with input typed ahead, a background job
//! still running and files in its tmpfs.
//!
//! The session is `tests/guest/snap_vmsh.c`'s, a shell small enough to be
//! the whole root, so these run wherever gcc does; with `NIXVM_ALPINE_TAR`
//! (an uncompressed Alpine minirootfs, as for `tests/alpine_boot.rs`) the
//! same session is busybox `sh`'s too.
use super::*;
use nixvm::vm::{Vm, VmRestore};

/// A ustar archive of `entries`: a path ending in `/` is a directory, any
/// other a file (mode 0755) with the contents given.
fn tar_of(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut tar = Vec::new();
    for (path, data) in entries {
        let dir = path.ends_with('/');
        let mut h = [0u8; 512];
        h[..path.len()].copy_from_slice(path.as_bytes());
        h[100..108].copy_from_slice(b"0000755\0");
        h[108..116].copy_from_slice(b"0000000\0");
        h[116..124].copy_from_slice(b"0000000\0");
        h[124..136].copy_from_slice(format!("{:011o}\0", data.len()).as_bytes());
        h[136..148].copy_from_slice(b"00000000000\0");
        h[148..156].fill(b' ');
        h[156] = if dir { b'5' } else { b'0' };
        h[257..265].copy_from_slice(b"ustar\x0000");
        let sum: u32 = h.iter().map(|&b| u32::from(b)).sum();
        h[148..156].copy_from_slice(format!("{sum:06o}\0 ").as_bytes());
        tar.extend_from_slice(&h);
        tar.extend_from_slice(data);
        tar.resize(tar.len().next_multiple_of(512), 0);
    }
    tar.resize(tar.len() + 1024, 0);
    tar
}

/// A root that is `shell` at `/bin/vmsh`, a file `/etc/issue` and the
/// directories a machine mounts on.
fn shell_root(shell: &[u8]) -> Vec<u8> {
    tar_of(&[
        ("bin/", b""),
        ("bin/vmsh", shell),
        ("etc/", b""),
        ("etc/issue", ISSUE.as_bytes()),
        ("tmp/", b""),
        ("dev/", b""),
        ("proc/", b""),
        ("sys/", b""),
        ("run/", b""),
    ])
}

/// What differs between the shells a session is typed at.
#[derive(Clone, Copy)]
struct Shell {
    argv: &'static [&'static str],
    /// What it prints before it reads a line.
    prompt: &'static str,
    /// A background job that counts into `/tmp/ticks` ten times a second.
    job: &'static str,
    /// How many background jobs run, and what that prints for one.
    jobs: (&'static str, &'static str),
    /// A file of the root itself.
    issue: &'static str,
}

/// What [`shell_root`]'s `/etc/issue` holds.
const ISSUE: &str = "the root's own\n";

/// `snap_vmsh`.
const VMSH: Shell = Shell {
    argv: &["/bin/vmsh"],
    prompt: "$ ",
    job: "job /tmp/ticks",
    jobs: ("jobs", "jobs: 1\n"),
    issue: "/etc/issue",
};

/// busybox `sh` (it prints no prompt: its input isn't a terminal it knows).
#[cfg(feature = "fstool")]
const BUSYBOX: Shell = Shell {
    argv: &["/bin/busybox", "sh"],
    prompt: "",
    job: "(n=0; while :; do n=$((n+1)); echo $n > /tmp/ticks.new; \
          mv /tmp/ticks.new /tmp/ticks; sleep 0.1; done) &",
    jobs: ("jobs | grep -c Running", "1\n"),
    issue: "/etc/alpine-release",
};

/// A [`Vm`] being typed at, with what it has printed.
struct Session {
    vm: Vm,
    shell: Shell,
    /// What the root's own file holds ([`Shell::issue`]).
    issue: String,
    out: String,
    what: String,
}

impl Session {
    fn new(vm: Vm, shell: Shell, what: &str) -> Self {
        Self {
            vm,
            shell,
            issue: ISSUE.to_string(),
            out: String::new(),
            what: what.to_string(),
        }
    }

    /// In a root whose own file holds `issue`.
    #[cfg(feature = "fstool")]
    fn with_issue(mut self, issue: &str) -> Self {
        self.issue = issue.to_string();
        self
    }

    /// Pump once, keeping what it printed.
    fn pump(&mut self) {
        let step = self
            .vm
            .pump()
            .unwrap_or_else(|e| panic!("{}: {e}", self.what));
        self.out.push_str(&String::from_utf8_lossy(&step.stdout));
        self.out.push_str(&String::from_utf8_lossy(&step.stderr));
    }

    /// Pump until `done` says so of what it has printed (it sleeps and its
    /// job ticks in between: a pump returns as soon as everything waits).
    fn until(&mut self, done: impl Fn(&str) -> bool) {
        let start = Instant::now();
        loop {
            self.pump();
            if done(&self.out) {
                return;
            }
            assert!(
                self.vm.exit_code().is_none() && start.elapsed() < Duration::from_secs(60),
                "{}: got nowhere (exit {:?}) after {:?}",
                self.what,
                self.vm.exit_code(),
                self.out
            );
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    /// Type `line` and pump until it has printed `want` after it (and its
    /// prompt again); what it printed before is forgotten.
    fn run(&mut self, line: &str, want: &str) {
        self.out.clear();
        self.vm.write_stdin(format!("{line}\n").as_bytes());
        let all = format!("{want}{}", self.shell.prompt);
        self.until(|out| out.len() >= all.len());
        assert_eq!(self.out, all, "{}: after {line:?}", self.what);
    }

    /// The number its background job has counted to.
    fn ticks(&mut self) -> u64 {
        self.out.clear();
        self.vm.write_stdin(b"cat /tmp/ticks\n");
        let prompt = self.shell.prompt;
        self.until(|out| out.ends_with(&format!("\n{prompt}")));
        self.out
            .trim_end_matches(prompt)
            .trim()
            .parse()
            .unwrap_or_else(|_| panic!("{}: ticks: {:?}", self.what, self.out))
    }

    /// Type `exit <code>` and pump it to its end.
    fn exit(mut self, code: i32) {
        self.vm.write_stdin(format!("exit {code}\n").as_bytes());
        let start = Instant::now();
        while self.vm.exit_code().is_none() {
            self.pump();
            assert!(start.elapsed() < Duration::from_secs(60), "{}", self.what);
        }
        assert_eq!(self.vm.exit_code(), Some(code), "{}", self.what);
    }
}

/// A session at the point this file's snapshots are taken: a note in
/// `/tmp`, a file over the root, a background job counting, the shell
/// asleep in a foreground `sleep`, and two lines typed that nothing has
/// read.
fn session_to_save(mut s: Session) -> Session {
    let shell = s.shell;
    let what = &s.what.clone();
    s.until(|out| out == shell.prompt);
    s.run("echo kept > /tmp/note", "");
    s.run("echo over the root > /etc/new", "");
    s.run(shell.job, "");
    let start = Instant::now();
    while s.ticks() < 2 {
        assert!(
            start.elapsed() < Duration::from_secs(30),
            "{what}: no ticks"
        );
    }
    s.out.clear();
    s.vm.write_stdin(b"sleep 0.5\n");
    s.pump();
    assert_eq!(s.out, "", "{what}");
    assert!(!s.vm.awaiting_input(), "{what}: asleep, not reading");
    s.vm.write_stdin(b"echo typed ahead\ncat /tmp/note\n");
    s
}

/// What a session restored from [`session_to_save`]'s snapshot does: it
/// wakes from its sleep, reads what was typed ahead, has its files, and its
/// job is still counting, from no earlier than `ticks`.
fn session_carries_on(mut s: Session, ticks: u64) -> Session {
    let p = s.shell.prompt;
    let want = format!("{p}typed ahead\n{p}kept\n{p}");
    s.until(|out| out.len() >= want.len());
    assert_eq!(s.out, want, "{}: what was typed ahead", s.what);
    s.run("cat /etc/new", "over the root\n");
    let issue = s.issue.clone();
    s.run(&format!("cat {}", s.shell.issue), &issue);
    let (jobs, one) = s.shell.jobs;
    s.run(jobs, one);
    let first = s.ticks();
    assert!(first >= ticks, "{}: {first} < {ticks}", s.what);
    let start = Instant::now();
    while s.ticks() < first + 2 {
        assert!(
            start.elapsed() < Duration::from_secs(30),
            "{}: its job stopped at {first}",
            s.what
        );
    }
    s.run("echo typed after", "typed after\n");
    s
}

/// The count in a snapshot's `/tmp/ticks`.
fn saved_ticks(snap: &[u8]) -> u64 {
    let file = nixvm::snapshot::extract_file(snap, "/tmp/ticks")
        .unwrap()
        .expect("the job's file");
    String::from_utf8(file).unwrap().trim().parse().unwrap()
}

/// How to restore `snap` on `target`: as it is, or forced past the CPU
/// check where the software CPU showed the guest more than KVM's baseline
/// has ([`cpu_gap`]).
fn vm_restore(
    snap: &[u8],
    target: &str,
    with: impl Fn() -> VmRestore,
) -> Option<(Vm, &'static str)> {
    let on = || backend(target).map(|b| with().backend(b));
    Some(match Vm::restore(snap, on()?) {
        Ok(vm) => (vm, ""),
        Err(e) if e.contains("CPU features") => (
            Vm::restore(snap, on()?.force(true)).unwrap(),
            " (forced past the CPU check)",
        ),
        Err(e) => panic!("{target}: {e}"),
    })
}

/// A shell session in a [`Vm`] is saved to bytes between two pumps — with
/// lines typed that nothing has read, a background job running and files
/// in its tmpfs — and goes on from them on every backend, while the machine
/// it was taken of goes on too. A machine restored on the software CPU (the
/// only one a browser has) is saved again, and that restores as well.
#[test]
fn a_vm_session_is_saved_to_bytes_and_carries_on() {
    let Some(elf) = program("snap_vmsh") else {
        return;
    };
    setup_env();
    let tar = shell_root(&elf);
    let argv = || VMSH.argv.iter().map(ToString::to_string).collect();
    let vm = Vm::boot(&tar, argv(), 256 << 20).unwrap();
    let mut first = session_to_save(Session::new(vm, VMSH, "booted"));
    let snap = first.vm.snapshot().unwrap();

    // What the snapshot holds, read without restoring it.
    let m = machine(&snap);
    assert_eq!(m.stdin_unread.0, b"echo typed ahead\ncat /tmp/note\n");
    let rep = nixvm::snapshot::report::report(&snap[..]).unwrap();
    assert_eq!(rep.processes.len(), 2, "the shell and its job");
    let note = nixvm::snapshot::extract_file(&snap[..], "/tmp/note").unwrap();
    assert_eq!(note.as_deref(), Some(&b"kept\n"[..]));
    let ticks = saved_ticks(&snap);
    let from = rep.manifest.backend.clone();
    eprintln!("a Vm booted on {from} saved {} bytes", snap.len());

    // The machine it was taken of goes on as if nothing had happened.
    first = session_carries_on(first, ticks);
    first.exit(3);

    for target in backends() {
        let Some((vm, how)) = vm_restore(&snap, target, VmRestore::new) else {
            continue;
        };
        let what = format!("{from} -> {target}");
        let s = session_carries_on(Session::new(vm, VMSH, &what), ticks);
        eprintln!("vm session: {what}: ok{how}");
        if target != "rsemu" {
            s.exit(4);
            continue;
        }
        // The restored machine, saved again where it stands and restored
        // again: the browser's own round, software CPU to software CPU.
        let mut s = s;
        s.out.clear();
        s.vm.write_stdin(b"sleep 0.5\n");
        s.pump();
        s.vm.write_stdin(b"echo typed ahead\ncat /tmp/note\n");
        let again = s.vm.snapshot().unwrap();
        s.exit(4);
        for target in backends() {
            let Some((vm, how)) = vm_restore(&again, target, VmRestore::new) else {
                continue;
            };
            let what = format!("{from} -> rsemu -> {target}");
            session_carries_on(Session::new(vm, VMSH, &what), saved_ticks(&again)).exit(5);
            eprintln!("vm session: {what}: ok{how}");
        }
    }
}

/// The same on an aarch64 machine, which runs on the software CPU here.
#[test]
fn an_aarch64_vm_session_is_saved_to_bytes_and_carries_on() {
    let Some(dir) = arm::built_aarch64() else {
        return;
    };
    setup_env();
    let tar = shell_root(&std::fs::read(dir.join("snap_vmsh")).unwrap());
    let argv = VMSH.argv.iter().map(ToString::to_string).collect();
    let vm = Vm::boot(&tar, argv, 256 << 20).unwrap();
    let mut first = session_to_save(Session::new(vm, VMSH, "aarch64, booted"));
    let snap = first.vm.snapshot().unwrap();
    let rep = nixvm::snapshot::report::report(&snap[..]).unwrap();
    assert_eq!(rep.manifest.arch, "aarch64");
    let ticks = saved_ticks(&snap);
    first = session_carries_on(first, ticks);
    first.exit(3);
    let vm = Vm::restore(&snap[..], VmRestore::new()).unwrap();
    let what = format!("aarch64: {0} -> {0}", rep.manifest.backend);
    session_carries_on(Session::new(vm, VMSH, &what), ticks).exit(4);
    eprintln!("vm session: {what}: ok");
}

/// What a `Vm` can't save, or a snapshot it can't carry on, is refused by
/// name; a snapshot cut short is refused, not half-restored.
#[test]
fn a_vm_refuses_what_it_cant_save_or_restore() {
    let Some(elf) = program("snap_vmsh") else {
        return;
    };
    setup_env();
    let tar = shell_root(&elf);
    let argv = || {
        VMSH.argv
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
    };
    let vm = Vm::boot(&tar, argv(), 256 << 20).unwrap();
    let mut s = Session::new(vm, VMSH, "refusals");
    s.until(|out| out == VMSH.prompt);
    let snap = s.vm.snapshot().unwrap();

    // Cut short, or not a snapshot at all.
    for bad in [&snap[..snap.len() / 2], &snap[..10], b"not a snapshot"] {
        let e = Vm::restore(bad, VmRestore::new()).unwrap_err();
        assert!(e.starts_with("bad snapshot: "), "{e}");
    }

    // A display, which a restored `Vm` couldn't hand back.
    let display = nixvm::display::Display::new(64, 64);
    s.vm.attach_display(&display).unwrap();
    let e = s.vm.snapshot().unwrap_err();
    assert!(e.contains("a display is attached"), "{e}");
    s.exit(0);

    // A program that has exited.
    let mut vm = Vm::boot(&tar, argv(), 256 << 20).unwrap();
    vm.write_stdin(b"exit 7\n");
    let start = Instant::now();
    while vm.exit_code().is_none() {
        vm.pump().unwrap();
        assert!(start.elapsed() < Duration::from_secs(60));
    }
    let e = vm.snapshot().unwrap_err();
    assert!(e.contains("its program has exited"), "{e}");
}

/// A GPU isn't saved: the snapshot is refused naming it, and the machine
/// goes on.
#[cfg(feature = "gpu")]
#[test]
fn a_vm_with_a_gpu_is_refused_by_name() {
    let Some(elf) = program("snap_vmsh") else {
        return;
    };
    setup_env();
    let argv = VMSH.argv.iter().map(ToString::to_string).collect();
    let vm = Vm::boot(&shell_root(&elf), argv, 256 << 20).unwrap();
    let mut s = Session::new(vm, VMSH, "gpu");
    s.until(|out| out == VMSH.prompt);
    s.vm.attach_gpu(nixvm::gpu::GpuDevice::from_spec("null", false).unwrap())
        .unwrap();
    let e = s.vm.snapshot().unwrap_err();
    assert!(e.contains("a GPU"), "{e}");
    s.run("echo still here", "still here\n");
    s.exit(0);
}

/// The browser's layout — the root a squashfs made from a tar, read-only
/// under a tmpfs — is saved with the root by reference: the restore is
/// given the same tar and makes it again, refuses without it, and refuses
/// another.
#[cfg(feature = "fstool")]
#[test]
fn a_vm_on_a_squashfs_root_restores_given_the_same_root() {
    let Some(elf) = program("snap_vmsh") else {
        return;
    };
    setup_env();
    let tar = shell_root(&elf);
    let argv = || {
        VMSH.argv
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
    };
    let vm = Vm::boot_squashfs(&tar, argv(), 256 << 20).unwrap();
    let mut first = session_to_save(Session::new(vm, VMSH, "squashfs root, booted"));
    let snap = first.vm.snapshot().unwrap();
    let rep = nixvm::snapshot::report::report(&snap[..]).unwrap();
    let needs = &rep.manifest.needs;
    assert!(
        needs.iter().any(|n| n.point == "/"
            && n.kind == "memory-image"
            && n.what.starts_with("the squashfs image held in memory (")),
        "{needs:?}"
    );
    let ticks = saved_ticks(&snap);
    first = session_carries_on(first, ticks);
    first.exit(3);

    // Without the root, or with another.
    let e = Vm::restore(&snap[..], VmRestore::new()).unwrap_err();
    assert!(
        e.contains("the squashfs image held in memory (") && e.contains("wasn't given"),
        "{e}"
    );
    let mut other = elf.clone();
    *other.last_mut().unwrap() ^= 1;
    let other = || VmRestore::new().root_tar(&shell_root(&other)).unwrap();
    let e = Vm::restore(&snap[..], other()).unwrap_err();
    assert!(e.contains("isn't what the restore was given"), "{e}");
    // Forced, the root given is used as it is (this one differs in a byte
    // nothing reads).
    let vm = Vm::restore(&snap[..], other().force(true)).unwrap();
    session_carries_on(Session::new(vm, VMSH, "another root, forced"), ticks).exit(4);

    for target in backends() {
        let with = || VmRestore::new().root_tar(&tar).unwrap();
        let Some((vm, how)) = vm_restore(&snap, target, with) else {
            continue;
        };
        let what = format!("squashfs root: {} -> {target}", rep.manifest.backend);
        session_carries_on(Session::new(vm, VMSH, &what), ticks).exit(4);
        eprintln!("vm session: {what}: ok{how}");
    }

    // A root nothing names (built in memory by an embedder who doesn't say
    // what it is) can't be saved, and the snapshot says which mount.
    let lower = nixvm::fs::FsToolMount::from_tar(&tar).unwrap();
    let root = nixvm::fs::Overlay::new(Box::new(lower), Box::new(TmpFs::new()));
    let vm = Vm::boot_root(Box::new(root), argv(), 256 << 20).unwrap();
    let mut s = Session::new(vm, VMSH, "a root nothing names");
    s.until(|out| out == VMSH.prompt);
    let e = s.vm.snapshot().unwrap_err();
    assert!(
        e.contains("can't snapshot this machine") && e.contains('/'),
        "{e}"
    );
    s.run("echo still here", "still here\n");
    s.exit(0);
}

/// busybox `sh` from an Alpine root, in the browser's layout: the session
/// of [`a_vm_session_is_saved_to_bytes_and_carries_on`] typed at a real
/// shell, its job a subshell's loop. Needs `NIXVM_ALPINE_TAR`.
#[cfg(feature = "fstool")]
#[test]
fn an_alpine_shell_session_is_saved_to_bytes_and_carries_on() {
    let Ok(path) = std::env::var("NIXVM_ALPINE_TAR") else {
        eprintln!("skipping: NIXVM_ALPINE_TAR isn't set (an uncompressed Alpine minirootfs)");
        return;
    };
    setup_env();
    let tar = std::fs::read(&path).unwrap();
    // A file the session reads from the root itself.
    let issue = nixvm::fs::tar::find_file(&tar, &BUSYBOX.issue[1..]).expect("an Alpine root");
    let issue = String::from_utf8(issue.to_vec()).unwrap();
    let argv = || {
        BUSYBOX
            .argv
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
    };
    let vm = Vm::boot_squashfs(&tar, argv(), 256 << 20).unwrap();
    let session = |vm, what: &str| Session::new(vm, BUSYBOX, what).with_issue(&issue);
    let mut first = session_to_save(session(vm, "alpine, booted"));
    let snap = first.vm.snapshot().unwrap();
    let rep = nixvm::snapshot::report::report(&snap[..]).unwrap();
    eprintln!(
        "an Alpine shell on {} saved {} bytes, {} processes",
        rep.manifest.backend,
        snap.len(),
        rep.processes.len()
    );
    let ticks = saved_ticks(&snap);
    first = session_carries_on(first, ticks);
    first.exit(3);
    for target in backends() {
        let with = || VmRestore::new().root_tar(&tar).unwrap();
        let Some((vm, how)) = vm_restore(&snap, target, with) else {
            continue;
        };
        let what = format!("alpine: {} -> {target}", rep.manifest.backend);
        session_carries_on(session(vm, &what), ticks).exit(4);
        eprintln!("vm session: {what}: ok{how}");
    }
}

/// What a snapshot says of the node `name` of the guest directory `dir`.
#[cfg(feature = "fstool")]
fn saved_node(snap: &[u8], dir: &str, name: &str) -> nixvm::snapshot::report::Entry {
    nixvm::snapshot::report::ls(snap, dir)
        .unwrap()
        .unwrap_or_else(|| panic!("no {dir} in the snapshot"))
        .into_iter()
        .find(|e| e.name == name)
        .unwrap_or_else(|| panic!("no {dir}/{name} in the snapshot"))
}

/// What the guest wrote over its root and in `/tmp` is saved with all the
/// filesystem keeps of it, not only its contents: its modification and
/// status-change times to the nanosecond and the time it was made. A
/// machine restored from the snapshot has the same, which a snapshot of
/// *it* shows; and with busybox (`NIXVM_ALPINE_TAR`) the guest itself reads
/// the same times after the restore as before the save, and a file it made
/// immutable is still that, and still refuses to be removed.
#[cfg(feature = "fstool")]
#[test]
fn a_vm_keeps_its_files_times_and_flags_across_a_save() {
    let Some(elf) = program("snap_vmsh") else {
        return;
    };
    setup_env();
    let tar = shell_root(&elf);
    let argv = |shell: Shell| {
        shell
            .argv
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
    };
    let vm = Vm::boot_squashfs(&tar, argv(VMSH), 256 << 20).unwrap();
    let first = session_to_save(Session::new(vm, VMSH, "file times, booted"));
    let snap = first.vm.snapshot().unwrap();
    let ticks = saved_ticks(&snap);
    let times = |snap: &[u8], dir: &str, name: &str| {
        let e = saved_node(snap, dir, name);
        ((e.mtime, e.mtime_nsec), e.ctime, e.btime)
    };
    let (note, new) = (times(&snap, "/tmp", "note"), times(&snap, "/etc", "new"));
    for (what, (mtime, ctime, btime)) in [("/tmp/note", note), ("/etc/new", new)] {
        // Made moments ago, and not before it was made.
        let born = btime.unwrap_or_else(|| panic!("{what} has no birth time"));
        assert!(
            born.0 > 1_700_000_000 && born <= mtime && mtime <= ctime,
            "{what}: {born:?} {mtime:?} {ctime:?}"
        );
    }
    assert!(
        note.0.1 != 0 || new.0.1 != 0,
        "times are kept to the nanosecond: {note:?} {new:?}"
    );
    for target in backends() {
        let with = || VmRestore::new().root_tar(&tar).unwrap();
        let Some((vm, how)) = vm_restore(&snap, target, with) else {
            continue;
        };
        let what = format!("file times -> {target}");
        // It reads both files (which may bring their access times up to
        // date and nothing else), then is saved again.
        let s = session_carries_on(Session::new(vm, VMSH, &what), ticks);
        let again = s.vm.snapshot().unwrap();
        assert_eq!(times(&again, "/tmp", "note"), note, "{what}");
        assert_eq!(times(&again, "/etc", "new"), new, "{what}");
        s.exit(4);
        eprintln!("vm file times: {what}: ok{how}");
    }
    drop(first);

    let Ok(path) = std::env::var("NIXVM_ALPINE_TAR") else {
        eprintln!(
            "skipping the flags part: NIXVM_ALPINE_TAR isn't set (an uncompressed Alpine minirootfs)"
        );
        return;
    };
    let tar = std::fs::read(&path).unwrap();
    let vm = Vm::boot_squashfs(&tar, argv(BUSYBOX), 256 << 20).unwrap();
    let mut s = Session::new(vm, BUSYBOX, "file flags, booted");
    s.until(|out| out == BUSYBOX.prompt);
    s.run("echo one > /etc/kept; echo log > /tmp/log", "");
    s.run("touch -d '2021-03-04 05:06:07' /etc/kept", "");
    s.run(
        "chattr +i /etc/kept; chattr +a /tmp/log; chattr +d /etc/hostname",
        "",
    );
    s.run("stat -c '%y %z' /etc/kept /tmp/log > /tmp/before", "");
    let snap = s.vm.snapshot().unwrap();
    assert_eq!(saved_node(&snap, "/etc", "kept").flags, 0x10);
    assert_eq!(saved_node(&snap, "/tmp", "log").flags, 0x20);
    assert_eq!(
        saved_node(&snap, "/etc", "hostname").flags,
        0x40,
        "copied up for it"
    );
    assert_eq!(saved_node(&snap, "/etc", "kept").mtime, 1_614_834_367);
    s.exit(0);
    for target in backends() {
        let with = || VmRestore::new().root_tar(&tar).unwrap();
        let Some((vm, how)) = vm_restore(&snap, target, with) else {
            continue;
        };
        let what = format!("file flags -> {target}");
        let mut s = Session::new(vm, BUSYBOX, &what);
        s.run(
            "stat -c '%y %z' /etc/kept /tmp/log | cmp - /tmp/before && echo same",
            "same\n",
        );
        s.run(
            "stat -c %y /etc/kept",
            "2021-03-04 05:06:07.000000000 +0000\n",
        );
        s.run(
            "lsattr /etc/kept /tmp/log /etc/hostname | cut -c1-8",
            "----i---\n-----a--\n------d-\n",
        );
        s.run(
            "rm -f /etc/kept 2>/dev/null; (echo more > /etc/kept) 2>/dev/null; echo $?",
            "1\n",
        );
        s.run(
            "(echo over > /tmp/log) 2>/dev/null; echo more >> /tmp/log; cat /tmp/log",
            "log\nmore\n",
        );
        s.run("chattr -i /etc/kept && rm /etc/kept && echo gone", "gone\n");
        s.exit(4);
        eprintln!("vm file flags: {what}: ok{how}");
    }
}

/// A restored `Vm` carries on none of its connections to the outside (its
/// transport isn't the one it was saved on): a TCP connection over the
/// packet link reads what the guest had been shown of it, then fails as one
/// its peer reset; the link is down until its embedder brings it up, and
/// then carries new connections. The machine the snapshot was taken of
/// keeps its link and its connection.
#[cfg(all(feature = "fstool", feature = "tunnel"))]
#[test]
fn a_restored_vm_has_its_outside_connections_reset_and_its_link_down() {
    use nixvm::tunnel::{Lease, Tunnel};
    use pktkit::vclient::{Client, ClientConfig};
    use pktkit::{IpPrefix, L3Device, Packet};

    let Some(elf) = program("snap_vmsh") else {
        return;
    };
    setup_env();
    let tar = shell_root(&elf);
    let argv = VMSH.argv.iter().map(ToString::to_string).collect();
    let lease = |last: u8| Lease {
        v4: Some((std::net::Ipv4Addr::new(192, 0, 2, last), 24)),
        v6: None,
        mtu: 1400,
    };
    let tunnel = Tunnel::new();
    tunnel.up(lease(3));
    let vm = Vm::boot_squashfs_net(&tar, argv, 256 << 20, tunnel.clone()).unwrap();

    // The other end of the link: a host that listens on 203.0.113.7:443.
    let peer = Client::new(
        ClientConfig::default().prefix(IpPrefix::new("203.0.113.7".parse().unwrap(), 24)),
    );
    let inbound = Arc::new(Mutex::new(Vec::new()));
    let packets = inbound.clone();
    peer.set_handler(Arc::new(move |p: &Packet| {
        packets.lock().unwrap().push(p.as_bytes().to_vec());
        Ok(())
    }));
    let listener = peer.listen_tcp(443).unwrap();
    listener.set_nonblocking(true);
    // Carry packets both ways between `link` and the peer.
    let carry = |link: &Tunnel| {
        for p in link.take_outbound() {
            peer.send(Packet::from_slice(&p)).unwrap();
        }
        for p in inbound.lock().unwrap().drain(..) {
            link.inject(&p);
        }
    };
    // The connection the guest just made (its last ACK may still be on
    // its way).
    let accept = |link: &Tunnel| {
        let start = Instant::now();
        loop {
            carry(link);
            if let Ok(c) = listener.accept() {
                return c;
            }
            assert!(start.elapsed() < Duration::from_secs(10), "no connection");
            std::thread::sleep(Duration::from_millis(1));
        }
    };
    // Type `line` at `s` and pump, the link carried, until it has printed
    // `want` and its prompt.
    let run = |s: &mut Session, link: &Tunnel, line: &str, want: &str| {
        s.out.clear();
        s.vm.write_stdin(format!("{line}\n").as_bytes());
        let all = format!("{want}{}", VMSH.prompt);
        let start = Instant::now();
        while s.out.len() < all.len() {
            carry(link);
            s.pump();
            assert!(
                start.elapsed() < Duration::from_secs(30),
                "{}: {line:?} printed {:?}",
                s.what,
                s.out
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(s.out, all, "{}: after {line:?}", s.what);
    };

    let mut first = Session::new(vm, VMSH, "linked, booted");
    first.until(|out| out == VMSH.prompt);
    run(
        &mut first,
        &tunnel,
        "connect 203.0.113.7 443",
        "connected\n",
    );
    let accepted = accept(&tunnel);
    assert_eq!(accepted.write(b"hello").unwrap(), 5);
    // The guest is shown that there is something to read, and doesn't
    // read it.
    run(&mut first, &tunnel, "ready", "ready: 1\n");
    let snap = first.vm.snapshot().unwrap();
    assert_eq!(tunnel.lease(), Some(lease(3)), "its link stays up");

    // Restored with nothing said of its network: a link of its own, down.
    let vm = Vm::restore(&snap[..], VmRestore::new().root_tar(&tar).unwrap()).unwrap();
    let link = vm.tunnel().expect("the machine had a link").clone();
    assert_eq!(link.lease(), None, "the saved lease isn't its transport's");
    assert!(!link.has_outbound(), "nothing of the saved link goes out");
    // (It waits at the prompt it had printed.)
    let mut restored = Session::new(vm, VMSH, "linked, restored");
    run(&mut restored, &link, "recv", "recv: hello\n");
    run(&mut restored, &link, "recv", "recv: errno 104\n"); // ECONNRESET
    assert!(!link.has_outbound(), "a reset connection sends nothing");
    // ENETUNREACH, until the link is up; then it connects.
    run(
        &mut restored,
        &link,
        "connect 203.0.113.7 443",
        "connect: errno 101\n",
    );
    link.up(lease(9));
    run(
        &mut restored,
        &link,
        "connect 203.0.113.7 443",
        "connected\n",
    );
    let again = accept(&link);
    assert_eq!(again.write(b"anew").unwrap(), 4);
    run(&mut restored, &link, "recv", "recv: anew\n");
    restored.exit(4);

    // Restored onto a link its embedder already has up: reset all the same,
    // and new connections go over it at once.
    let given = Tunnel::new();
    given.up(lease(7));
    let with = VmRestore::new()
        .root_tar(&tar)
        .unwrap()
        .tunnel(given.clone());
    let vm = Vm::restore(&snap[..], with).unwrap();
    assert_eq!(vm.tunnel().and_then(Tunnel::lease), Some(lease(7)));
    let mut onto = Session::new(vm, VMSH, "linked, restored onto a link");
    run(&mut onto, &given, "recv", "recv: hello\n");
    run(&mut onto, &given, "recv", "recv: errno 104\n");
    run(&mut onto, &given, "connect 203.0.113.7 443", "connected\n");
    onto.exit(5);

    // The machine the snapshot was taken of still has its connection.
    run(&mut first, &tunnel, "recv", "recv: hello\n");
    assert_eq!(accepted.write(b"more").unwrap(), 4);
    run(&mut first, &tunnel, "recv", "recv: more\n");
    first.exit(3);
}

/// A session crosses between a native nixvm and the browser's (the wasm
/// module, in node: `web/scripts/snapshot-check.mjs --dir`), both ways,
/// through files in `NIXVM_VM_SNAPSHOT_DIR`: this leaves the root
/// (`root.tar`) and a native snapshot (`native.nxs`) there for the script to
/// carry on, and carries on the one the script left (`wasm.nxs`), if any.
/// Run it, the script, and it again.
#[cfg(feature = "fstool")]
#[test]
fn a_vm_session_crosses_to_and_from_the_browser() {
    let Ok(dir) = std::env::var("NIXVM_VM_SNAPSHOT_DIR") else {
        eprintln!("skipping: NIXVM_VM_SNAPSHOT_DIR isn't set (see web/scripts/snapshot-check.mjs)");
        return;
    };
    let Some(elf) = program("snap_vmsh") else {
        return;
    };
    setup_env();
    let dir = Path::new(&dir);
    let tar = shell_root(&elf);
    std::fs::write(dir.join("root.tar"), &tar).unwrap();
    let argv = VMSH.argv.iter().map(ToString::to_string).collect();
    let vm = Vm::boot_squashfs(&tar, argv, 256 << 20).unwrap();
    let first = session_to_save(Session::new(vm, VMSH, "to the browser"));
    let snap = first.vm.snapshot().unwrap();
    std::fs::write(dir.join("native.nxs"), &snap).unwrap();
    let from = nixvm::snapshot::info(&snap[..]).unwrap().manifest.backend;
    eprintln!("left a snapshot taken on {from} for the browser");

    let Ok(theirs) = std::fs::read(dir.join("wasm.nxs")) else {
        eprintln!("skipping the way back: the script hasn't left wasm.nxs yet");
        return;
    };
    let from = nixvm::snapshot::info(&theirs[..]).unwrap().manifest.backend;
    for target in backends() {
        let with = || VmRestore::new().root_tar(&tar).unwrap();
        let Some((vm, how)) = vm_restore(&theirs, target, with) else {
            continue;
        };
        let what = format!("from the browser ({from}) -> {target}");
        session_carries_on(Session::new(vm, VMSH, &what), saved_ticks(&theirs)).exit(4);
        eprintln!("vm session: {what}: ok{how}");
    }
}
