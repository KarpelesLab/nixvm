//! Fuzzes what reads a snapshot (`.nxs`, docs/snapshot.md): `nixvm restore`
//! and `Sandbox::restore` ([`Kernel::restore`]), `nixvm snapshot info`,
//! `ls`, `extract` and `core` ([`nixvm::snapshot::info`],
//! [`nixvm::snapshot::report`], [`nixvm::snapshot::extract_file`],
//! [`nixvm::snapshot::core::write_core`]). A snapshot is a file from
//! anywhere: a damaged or a made-up one must be refused with an error, and
//! never make the host panic, allocate by a number in it, or hang; and one
//! that restores must be a machine that runs, so a restored one is pumped
//! for a few system calls and snapshotted again.
//!
//! The snapshots mutated are real ones, taken here of the scripted machine
//! of `tests/fuzz_common/machine.rs` after some generated system calls (so
//! they hold files, pipes, sockets, mappings, timers, several tasks, on
//! x86-64, aarch64 and both 32-bit tables), and the two committed fixtures.
//! Three fuzzers, from the outside in:
//!
//! - `snapshot_bytes`: the file's bytes changed (the container's framing,
//!   its checksums and codecs), with chunk header checksums fixed up half
//!   of the time so that lengths that lie get past them;
//! - `snapshot_chunks`: chunk payloads changed, chunks dropped, repeated,
//!   reordered and taken from another snapshot, written back with valid
//!   checksums and digest (the record decoder, the order of the stream);
//! - `snapshot_records`: fields of the records changed (a count made huge,
//!   an index that names nothing, an id twice, a path that climbs out, an
//!   address that wraps, another architecture's state) and written back
//!   valid, which is what gets to the code that loads them.
//!
//! ```text
//! cargo test --test fuzz_snapshot -- --nocapture            # a few seconds
//! NIXVM_FUZZ_SECS=300 cargo test --release --test fuzz_snapshot -- --nocapture
//! NIXVM_FUZZ_SEED=0x1234 NIXVM_FUZZ_CASES=1 cargo test --test fuzz_snapshot records
//! ```
//!
//! The knobs are `tests/fuzz_syscalls.rs`'s, and `NIXVM_FUZZ_SAVE=<dir>`
//! writes a failing snapshot there. A failure of `snapshot_records` or
//! `snapshot_chunks` prints the changes that make it, minimized (`/9[2]/4`
//! is key 4 of the third entry of the array at key 9 of the chunk's record:
//! `src/snapshot/image.rs` names the keys).
//!
//! A snapshot may name host directories, image files, registries and URLs
//! for a restore to open (docs/snapshot.md § 6): those are never handed to
//! the restore here, so that nothing of the host is read or written.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

mod fuzz_common;

use std::io::{Seek, SeekFrom, Write};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use fuzz_common::cbor::{Cbor, Pool, mutate_tree};
use fuzz_common::machine::{
    Config, Devices, Machine, Op, Script, ScriptBackend, reproducer, snapshot_mounts,
};
use fuzz_common::sysgen::Gen;
use fuzz_common::{
    Failure, Rng, arm, check_bytes, drive, literal, minimize, mutate, panics, panics_quietly,
    place, seen,
};
use nixvm::abi::Arch;
use nixvm::kernel::{Kernel, RestoreOptions, SnapshotOptions};
use nixvm::snapshot::container::{self, Compression};
use nixvm::snapshot::core::{CoreOptions, write_core};
use nixvm::snapshot::{self, image as img, kind, rec, report};
use nixvm::vcpu::GuestMemory;

#[global_allocator]
static ALLOC: fuzz_common::CapAlloc = fuzz_common::CapAlloc;

// ---- snapshots to start from ---------------------------------------------------------

/// One chunk of a snapshot, decoded.
#[derive(Clone, Debug, PartialEq)]
struct Piece {
    kind: u32,
    critical: bool,
    data: Vec<u8>,
}

/// A valid snapshot.
struct Seed {
    name: String,
    bytes: Vec<u8>,
    pieces: Vec<Piece>,
    /// The numbers and strings its records hold.
    pool: Pool,
}

fn pieces(bytes: &[u8]) -> Option<Vec<Piece>> {
    let mut r = container::Reader::new(bytes).ok()?;
    let mut out = Vec::new();
    while let Some(c) = r.next_chunk().ok()? {
        out.push(Piece {
            kind: c.kind,
            critical: c.critical,
            data: c.data,
        });
    }
    Some(out)
}

/// The generated guest for a while, then every task waits for good: a
/// machine at rest with whatever the calls left it holding.
struct Until {
    inner: Gen,
    left: u64,
    arch: Arch,
}

impl Script for Until {
    fn next(&mut self, task: u32, mode32: bool, mem: &mut GuestMemory) -> Option<Op> {
        if self.left == 0 {
            // `pause`, or where there is none `ppoll` of nothing.
            let nr = match (self.arch, mode32) {
                (Arch::X86_64, false) => 34,
                (Arch::Aarch64, false) => 73,
                (_, true) => 29,
            };
            return Some(Op::sys(task, nr, [0; 6]));
        }
        self.left -= 1;
        self.inner.next(task, mode32, mem)
    }
    fn result(&mut self, task: u32, op: &Op, ret: u64) {
        self.inner.result(task, op, ret);
    }
    fn forked(&mut self, parent: u32, child: u32) {
        self.inner.forked(parent, child);
    }
}

/// A snapshot of `cfg`'s machine after `moves` generated calls, if it is
/// still running then and holds nothing a snapshot refuses.
fn take(
    cfg: Config,
    devices: Devices,
    seed: u64,
    moves: u64,
    opts: &SnapshotOptions,
) -> Result<Vec<u8>, String> {
    let cfg = Config {
        budget: moves + 64,
        ..cfg
    };
    let script = Until {
        inner: Gen::new(cfg.arch, seed, devices != Devices::None),
        left: moves,
        arch: cfg.arch,
    };
    let m = Machine::with_devices(
        cfg,
        snapshot_mounts(&cfg),
        devices,
        Box::new(script),
        Arc::new(AtomicU64::new(0)),
    );
    if let Some(code) = m.run() {
        return Err(format!("PID 1 exited ({code})"));
    }
    let mut out = Vec::new();
    m.kernel
        .snapshot(&mut out, opts)
        .map_err(|e| e.to_string())?;
    Ok(out)
}

const CONFIGS: [(&str, Config, Devices); 6] = [
    ("x86_64", config(Arch::X86_64, false), Devices::None),
    ("aarch64", config(Arch::Aarch64, false), Devices::None),
    ("i386", config(Arch::X86_64, true), Devices::None),
    ("arm32", config(Arch::Aarch64, true), Devices::None),
    ("console", config(Arch::X86_64, false), Devices::Console),
    ("display", config(Arch::Aarch64, false), Devices::Display),
];

const fn config(arch: Arch, mode32: bool) -> Config {
    Config {
        arch,
        mode32,
        devices: false,
        budget: 0,
    }
}

/// The snapshots every case starts from: for each machine a few taken
/// after more and more calls, each checked to restore and run as it is
/// (a seed that doesn't would test nothing), and the committed fixtures.
fn seeds() -> &'static [Seed] {
    static SEEDS: OnceLock<Vec<Seed>> = OnceLock::new();
    SEEDS.get_or_init(|| {
        let mut out = Vec::new();
        let mut refused = Vec::new();
        for (name, cfg, devices) in CONFIGS {
            let mut got = 0;
            for n in 0..40u64 {
                if got == 4 {
                    break;
                }
                let mut opts = SnapshotOptions::default();
                opts.compression =
                    [Compression::Lz4, Compression::Zstd, Compression::None][got % 3];
                opts.digest = got % 2 == 1;
                let moves = [0, 12, 40, 120][got];
                match take(cfg, devices, 0x5eed_0000 + n * 0x101, moves, &opts) {
                    Ok(bytes) => match restores(&bytes) {
                        Ok(()) => {
                            let pieces = pieces(&bytes).expect("its own snapshot reads");
                            let mut pool = Pool::default();
                            for p in &pieces {
                                if let Some(t) = Cbor::parse(&p.data) {
                                    t.collect(&mut pool);
                                }
                            }
                            out.push(Seed {
                                name: format!("{name}/{moves}/{n}"),
                                bytes,
                                pieces,
                                pool,
                            });
                            got += 1;
                        }
                        Err(why) => refused.push(format!("{name}/{moves}/{n} restore: {why}")),
                    },
                    Err(why) => refused.push(format!("{name}/{moves}/{n}: {why}")),
                }
            }
            assert!(got > 0, "no snapshot of the {name} machine: {refused:?}");
        }
        for (name, bytes) in [
            (
                "fixture-v1",
                &include_bytes!("fixtures/snapshot-v1.nxs")[..],
            ),
            (
                "fixture-v2",
                &include_bytes!("fixtures/snapshot-v2.nxs")[..],
            ),
        ] {
            let pieces = pieces(bytes).expect("a fixture reads");
            let mut pool = Pool::default();
            for p in &pieces {
                if let Some(t) = Cbor::parse(&p.data) {
                    t.collect(&mut pool);
                }
            }
            out.push(Seed {
                name: name.into(),
                bytes: bytes.to_vec(),
                pieces,
                pool,
            });
        }
        if std::env::var_os("NIXVM_FUZZ_DEBUG").is_some() {
            for r in &refused {
                eprintln!("fuzz snapshot: no seed from {r}");
            }
        }
        eprintln!(
            "fuzz snapshot: {} snapshots to start from ({} to {} bytes), {} machines gave none",
            out.len(),
            out.iter().map(|s| s.bytes.len()).min().unwrap_or(0),
            out.iter().map(|s| s.bytes.len()).max().unwrap_or(0),
            refused.len()
        );
        out
    })
}

/// Whether a snapshot as taken restores on the scripted backend and runs.
fn restores(bytes: &[u8]) -> Result<(), String> {
    let arch = arch_of(bytes).ok_or("no architecture")?;
    let backend = ScriptBackend::new(
        arch,
        Box::new(Gen::new(arch, 1, false)),
        8,
        Arc::new(AtomicU64::new(0)),
    );
    let r =
        Kernel::restore(bytes, options(Box::new(backend.again()), 0)).map_err(|e| e.to_string())?;
    let m = Machine::restored(r.kernel, &backend, Config::new(arch));
    m.run();
    Ok(())
}

// ---- what is asked of a snapshot ---------------------------------------------------------

/// The manifest's architecture, if the stream gets as far as saying one.
fn arch_of(bytes: &[u8]) -> Option<Arch> {
    let mut r = container::Reader::new(bytes).ok()?;
    let c = r.next_chunk().ok()??;
    let m: img::Manifest = rec::from_slice(&c.data).ok()?;
    match m.arch.as_str() {
        "x86_64" => Some(Arch::X86_64),
        "aarch64" => Some(Arch::Aarch64),
        _ => None,
    }
}

/// Whether a restore of `bytes` would open anything of the host: a
/// filesystem that isn't one of those made in memory, a host path, or a
/// filesystem by reference (an image file, a registry, URLs).
fn names_the_host(bytes: &[u8]) -> bool {
    const IN_MEMORY: [&str; 9] = [
        "tmpfs",
        "proc",
        "sysfs",
        "devtmpfs",
        "devtmpfs-nodes",
        "cgroup2",
        "nsfs",
        "console-nodes",
        "guest-overlay",
    ];
    let Ok(mut r) = container::Reader::new(bytes) else {
        return false;
    };
    while let Ok(Some(c)) = r.next_chunk() {
        if c.kind == kind::FS_TREE
            && let Ok(t) = rec::from_slice::<img::FsTree>(&c.data)
            && (!t.host_path.is_empty()
                || t.source.is_some()
                || t.qcow2.is_some()
                || !IN_MEMORY.contains(&t.kind.as_str()))
        {
            return true;
        }
    }
    false
}

/// Whether an address space of the snapshot `bytes` maps more than the
/// scripted machine's own programs ever do. A guest that maps gigabytes
/// (which cost nothing until touched) and hands them to one `sendto` makes
/// the kernel hold them all at once: `tests/fuzz_syscalls.rs`'s to find,
/// not a snapshot's doing, so such a machine is restored and not run.
fn maps_much(bytes: &[u8]) -> bool {
    let Ok(mut r) = container::Reader::new(bytes) else {
        return false;
    };
    while let Ok(Some(c)) = r.next_chunk() {
        if c.kind == kind::MACHINE
            && let Ok(m) = rec::from_slice::<img::MachineImage>(&c.data)
        {
            return m.spaces.iter().flatten().any(|s| {
                let mapped = s
                    .regions
                    .iter()
                    .fold(0u64, |n, r| n.saturating_add(r.end.saturating_sub(r.start)));
                mapped > 128 << 20
            });
        }
    }
    false
}

/// How a snapshot is restored here: on `backend`, with no way out to the
/// host's network, and as `how`'s bits say.
fn options(backend: Box<dyn nixvm::vcpu::Backend>, how: u64) -> RestoreOptions {
    let mut o = RestoreOptions::default()
        .backend(backend)
        .loopback_only(true);
    // (The pump runs one task at a time: mostly one CPU, whatever the
    // manifest says; and mostly the memory the machines here have.)
    if how & 3 != 3 {
        o = o.ncpus(1);
    }
    if how & 0xc != 0xc {
        o = o.mem_bytes(fuzz_common::machine::PHYS);
    }
    if how & 0x10 != 0 {
        o = o.force(true);
    }
    if how & 0x20 != 0 {
        o = o.reset_connections(true);
    }
    o
}

/// A core file nobody keeps: where it would end, and what was written.
#[derive(Default)]
struct Sparse {
    at: u64,
    end: u64,
    written: u64,
}

impl Write for Sparse {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        self.at = self.at.saturating_add(b.len() as u64);
        self.end = self.end.max(self.at);
        self.written += b.len() as u64;
        Ok(b.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Seek for Sparse {
    fn seek(&mut self, to: SeekFrom) -> std::io::Result<u64> {
        let at = match to {
            SeekFrom::Start(n) => Some(n),
            SeekFrom::Current(d) => self.at.checked_add_signed(d),
            SeekFrom::End(d) => self.end.checked_add_signed(d),
        };
        self.at = at.ok_or_else(|| std::io::Error::other("a seek before the start"))?;
        Ok(self.at)
    }
}

/// Everything that reads a snapshot without restoring it.
fn inspect(bytes: &[u8]) {
    let info = snapshot::info(bytes);
    for path in [
        "/d/f",
        "/bin/elf",
        "/tmp",
        "/",
        "",
        "d/f",
        "/d/../d/f",
        "/prog",
    ] {
        let _ = snapshot::extract_file(bytes, path);
    }
    let rep = report::report(bytes);
    if let Ok(rep) = &rep {
        let _ = rep.to_json();
        if let Some(f) = &rep.failure {
            let _ = report::describe_failure(f);
        }
    }
    for dir in ["/", "/d", "/tmp", "/bin/", "", "/d/e/.."] {
        let _ = report::ls(bytes, dir);
    }
    // A core of the process it was taken for, of PID 1, and of every task
    // the manifest lists (a few of them).
    let mut pids = vec![None, Some(1), Some(-1), Some(i32::MAX)];
    if let Ok(i) = &info {
        pids.extend(i.manifest.tasks.iter().take(6).map(|t| Some(t.pid)));
    }
    for pid in pids {
        let mut out = Sparse::default();
        let opts = match pid {
            Some(p) => CoreOptions::new().pid(p),
            None => CoreOptions::new(),
        };
        if let Ok(core) = write_core(std::io::Cursor::new(bytes), &opts, &mut out) {
            let _ = (core.summary(), core.to_json());
        }
        // What a core holds is what the snapshot holds of the process, and
        // headers for it: not more than the snapshot can account for.
        assert!(
            out.written <= (256 << 20) + 4096 * bytes.len() as u64,
            "a core of {} bytes written from a snapshot of {}",
            out.written,
            bytes.len()
        );
    }
}

/// How far the snapshots of a fuzzer got: a fuzzer whose every case is
/// refused at the first check tests little.
#[derive(Default)]
struct Stats {
    /// Restored, and run.
    restored: AtomicU64,
    /// Refused by the restore.
    refused: AtomicU64,
    /// Not handed to the restore: it named something of the host.
    host: AtomicU64,
    /// Calls the restored machines made.
    calls: AtomicU64,
}

impl Stats {
    fn line(&self, name: &str) {
        println!(
            "fuzz {name}: {} snapshots restored and ran {} calls, {} were refused, {} named the \
             host and were not restored",
            self.restored.load(Ordering::Relaxed),
            self.calls.load(Ordering::Relaxed),
            self.refused.load(Ordering::Relaxed),
            self.host.load(Ordering::Relaxed)
        );
    }
}

/// Restore `bytes` if it restores, run the machine for a few generated
/// calls and snapshot it again.
fn restore_and_run(bytes: &[u8], how: u64, tick: &Arc<AtomicU64>, stats: &Stats) {
    if names_the_host(bytes) {
        stats.host.fetch_add(1, Ordering::Relaxed);
        return;
    }
    let arch = arch_of(bytes).unwrap_or(Arch::X86_64);
    let backend = ScriptBackend::new(
        arch,
        Box::new(Gen::new(arch, how, how & 0x40 != 0)),
        24,
        Arc::clone(tick),
    );
    let Ok(r) = Kernel::restore(bytes, options(Box::new(backend.again()), how)) else {
        stats.refused.fetch_add(1, Ordering::Relaxed);
        return;
    };
    stats.restored.fetch_add(1, Ordering::Relaxed);
    tick.fetch_add(1, Ordering::Relaxed);
    let m = Machine::restored(r.kernel, &backend, Config::new(arch));
    // As it was restored, written out again: what the restore believed is
    // read back by the code that takes a snapshot.
    let mut again = Vec::new();
    let _ = m.kernel.snapshot(&mut again, &SnapshotOptions::default());
    let ran = panics(|| {
        if !maps_much(bytes) {
            m.run();
        }
    });
    let trace = m.trace();
    if ran.is_none() {
        let mut after = Vec::new();
        let _ = m.kernel.snapshot(&mut after, &SnapshotOptions::default());
    }
    let dropped = panics_quietly(move || drop(m));
    if let Some(msg) = ran.or(dropped) {
        panic!(
            "the restored machine: {msg}\n  after these calls:\n{}",
            reproducer(&Config::new(arch), &trace)
        );
    }
    stats.calls.fetch_add(trace.len() as u64, Ordering::Relaxed);
}

/// All of it.
fn target(bytes: &[u8], how: u64, tick: &Arc<AtomicU64>, stats: &Stats) {
    inspect(bytes);
    tick.fetch_add(1, Ordering::Relaxed);
    restore_and_run(bytes, how, tick, stats);
}

/// What a coverage-guided fuzzer (`fuzz/`) gives its input to: the bytes
/// of a snapshot.
pub fn snapshot_target(bytes: &[u8]) {
    target(bytes, 0, &Arc::new(AtomicU64::new(0)), &Stats::default());
}

// ---- snapshot_bytes ---------------------------------------------------------------------

fn crc32(b: &[u8]) -> u32 {
    let mut c = !0u32;
    for &x in b {
        c ^= u32::from(x);
        for _ in 0..8 {
            c = (c >> 1) ^ (0xedb8_8320 & (!(c & 1)).wrapping_add(1));
        }
    }
    !c
}

/// Make every chunk header's own checksum right again, as far as the
/// chunks can be walked: a header a mutation changed is then believed.
fn refit(bytes: &mut [u8]) {
    let mut at = 24usize;
    while at + 24 <= bytes.len() {
        let crc = crc32(&bytes[at..at + 20]);
        bytes[at + 20..at + 24].copy_from_slice(&crc.to_le_bytes());
        let stored = u32::from_le_bytes(bytes[at + 12..at + 16].try_into().unwrap());
        at = at.saturating_add(24).saturating_add(stored as usize);
    }
}

fn save(name: &str, seed: u64, bytes: &[u8]) -> String {
    let Some(dir) = std::env::var_os("NIXVM_FUZZ_SAVE") else {
        return String::new();
    };
    let path = std::path::Path::new(&dir).join(format!("{name}-{seed:#x}.nxs"));
    match std::fs::write(&path, bytes) {
        Ok(()) => format!("\n  saved as {}", path.display()),
        Err(e) => format!("\n  not saved ({e})"),
    }
}

#[test]
fn snapshot_bytes() {
    let name = "snapshot_bytes";
    fuzz_common::on_small_stack(1024, || {
        let seeds = seeds();
        let stats = Stats::default();
        drive(name, 300, |seed| {
            let mut rng = Rng::new(seed);
            let s = &seeds[rng.below(seeds.len() as u64) as usize];
            let mut input = s.bytes.clone();
            match rng.below(16) {
                // Only the head of one, and what nobody would call one.
                0 => input.truncate(rng.below(64) as usize),
                1 => {
                    let n = rng.below(96) as usize;
                    input = rng.bytes(n);
                }
                _ => {}
            }
            mutate(&mut rng, &mut input);
            if rng.flip() {
                refit(&mut input);
            }
            let how = rng.next();
            let tick = Arc::new(AtomicU64::new(0));
            let r = check_bytes(name, seed, &input, &|b| target(b, how, &tick, &stats));
            r.map(|()| 1).map_err(|mut f| {
                if !f.report.is_empty() {
                    let saved = save(name, seed, &input);
                    f.report = format!("{}\n  from {}{saved}", f.report, s.name);
                }
                f
            })
        });
        stats.line(name);
    });
}

// ---- snapshot_chunks and snapshot_records --------------------------------------------------

fn kind_name(k: u32) -> String {
    kind::ALL
        .iter()
        .find(|(n, _)| *n == k)
        .map_or_else(|| format!("kind {k}"), |(_, name)| (*name).to_string())
}

/// What a case does to a snapshot: each step is a seed of its own, so that
/// a step can be left out and the others still do what they did.
#[derive(Clone, Copy, PartialEq)]
enum Level {
    Chunks,
    Records,
}

/// A snapshot being changed.
struct Work {
    pieces: Vec<Piece>,
    compression: Compression,
    digest: bool,
}

/// One change to `w`; what it was, in words.
fn step(level: Level, step: u64, w: &mut Work, from: &Seed, all: &[Seed]) -> String {
    let mut rng = Rng::new(step);
    if w.pieces.is_empty() {
        return "nothing left to change".into();
    }
    let n = w.pieces.len() as u64;
    // Mostly a record that isn't pages (the state, not the contents).
    let mut at = rng.below(n) as usize;
    for _ in 0..3 {
        if matches!(
            w.pieces[at].kind,
            kind::PAGES | kind::FILE_DATA | kind::OBJ_PAGES | kind::SYSV_SHM_PAGES
        ) {
            at = rng.below(n) as usize;
        }
    }
    let what = kind_name(w.pieces[at].kind);
    let choice = rng.below(100);
    let field = match level {
        Level::Records => 72,
        Level::Chunks => 0,
    };
    if choice < field {
        let Some(mut tree) = Cbor::parse(&w.pieces[at].data) else {
            mutate(&mut rng, &mut w.pieces[at].data);
            return format!("chunk {at} ({what}): its bytes");
        };
        let did = mutate_tree(&mut rng, &mut tree, &from.pool);
        w.pieces[at].data = tree.encode();
        return format!("chunk {at} ({what}) {did}");
    }
    match (choice - field) * 100 / (100 - field) {
        0..=39 if level == Level::Chunks => {
            mutate(&mut rng, &mut w.pieces[at].data);
            format!("chunk {at} ({what}): its bytes")
        }
        0..=49 => {
            // The same chunk of another snapshot: another machine's state,
            // another architecture's.
            let other = &all[rng.below(all.len() as u64) as usize];
            let same: Vec<&Piece> = other
                .pieces
                .iter()
                .filter(|p| p.kind == w.pieces[at].kind)
                .collect();
            if same.is_empty() {
                return format!("chunk {at} ({what}): nothing like it in {}", other.name);
            }
            let p = same[rng.below(same.len() as u64) as usize].clone();
            if rng.flip() {
                w.pieces[at] = p;
                format!("chunk {at} ({what}): the one of {}", other.name)
            } else {
                w.pieces.insert(at, p);
                format!("chunk {at} ({what}): one of {} before it", other.name)
            }
        }
        50..=59 => {
            w.pieces.remove(at);
            format!("chunk {at} ({what}): dropped")
        }
        60..=69 => {
            let p = w.pieces[at].clone();
            let to = rng.below(n + 1) as usize;
            w.pieces.insert(to, p);
            format!("chunk {at} ({what}): again at {to}")
        }
        70..=77 => {
            let to = rng.below(n) as usize;
            w.pieces.swap(at, to);
            format!("chunk {at} ({what}): swapped with chunk {to}")
        }
        78..=84 => {
            w.pieces[at].kind = if rng.flip() {
                rng.pick(kind::ALL).0
            } else {
                rng.interesting() as u32
            };
            format!(
                "chunk {at} ({what}): made a {}",
                kind_name(w.pieces[at].kind)
            )
        }
        85..=89 => {
            w.pieces[at].critical ^= true;
            format!("chunk {at} ({what}): critical flipped")
        }
        90..=94 => {
            w.digest ^= true;
            format!("digest: {}", w.digest)
        }
        _ => {
            w.compression = rng.pick(&[Compression::None, Compression::Lz4, Compression::Zstd]);
            format!("compression: {:?}", w.compression)
        }
    }
}

/// A manifest with its "a digest ends the stream" flag (key 21) as `on`,
/// and nothing else of it touched.
fn with_digest_flag(manifest: &[u8], on: bool) -> Option<Vec<u8>> {
    let mut t = Cbor::parse(manifest)?;
    let Cbor::Map(entries, _) = &mut t else {
        return None;
    };
    let flag = Cbor::Simple(if on { 21 } else { 20 });
    match entries.iter_mut().find(|(k, _)| *k == Cbor::Uint(21)) {
        Some((_, v)) => *v = flag,
        // (An older snapshot says nothing of digests and has none.)
        None if !on => return None,
        None => entries.push((Cbor::Uint(21), flag)),
    }
    Some(t.encode())
}

/// `w` as a stream with valid checksums (and a valid digest, when it has
/// one, which the manifest then says).
fn frame(w: &Work) -> Vec<u8> {
    let mut out = container::Writer::with_digest(Vec::new(), w.compression, w.digest)
        .expect("writing to memory");
    let mut end = None;
    let mut first = true;
    for p in &w.pieces {
        if p.kind == kind::END && end.is_none() {
            end = Some(p.data.clone());
            continue;
        }
        let mut data = std::borrow::Cow::Borrowed(&p.data);
        // (The reader looks for the digest's flag in the first chunk.)
        if std::mem::take(&mut first)
            && p.kind == kind::MANIFEST
            && let Some(m) = with_digest_flag(&p.data, w.digest)
        {
            data = std::borrow::Cow::Owned(m);
        }
        // (A payload over the container's limit is the writer's to refuse.)
        let _ = out.chunk(p.kind, p.critical, &data);
    }
    out.finish(&end.unwrap_or_default())
        .expect("writing to memory")
}

impl Work {
    /// `s` as it is: its digest, if it has one, is the writer's to make
    /// again.
    fn of(s: &Seed) -> Self {
        Self {
            pieces: s
                .pieces
                .iter()
                .filter(|p| p.kind != kind::DIGEST)
                .cloned()
                .collect(),
            compression: Compression::None,
            digest: s.pieces.iter().any(|p| p.kind == kind::DIGEST),
        }
    }
}

fn build(level: Level, s: &Seed, steps: &[u64], all: &[Seed]) -> (Vec<u8>, Vec<String>) {
    let mut w = Work::of(s);
    let did = steps
        .iter()
        .map(|&st| step(level, st, &mut w, s, all))
        .collect();
    (frame(&w), did)
}

fn structured(name: &'static str, level: Level, default_cases: u64) {
    fuzz_common::on_small_stack(1024, || {
        let seeds = seeds();
        let stats = Stats::default();
        drive(name, default_cases, |seed| {
            let mut rng = Rng::new(seed);
            let at = rng.below(seeds.len() as u64) as usize;
            let s = &seeds[at];
            let steps: Vec<u64> = (0..=rng.below(4)).map(|_| rng.next()).collect();
            let how = rng.next();
            let (input, did) = build(level, s, &steps, seeds);
            let run = |bytes: &[u8], quiet: bool, did: &[String]| -> Option<String> {
                let shown = did.join("\n    ");
                let from = s.name.clone();
                let armed = arm(name, move || {
                    format!("seed {seed:#x}, from {from}, changed:\n    {shown}")
                });
                let tick = armed.ticker();
                let f = || target(bytes, how, &tick, &stats);
                let r = if quiet { panics_quietly(f) } else { panics(f) };
                drop(armed);
                r
            };
            let Some(first) = run(&input, false, &did) else {
                return Ok(1);
            };
            let want = place(&first).to_string();
            if seen(name, &want) {
                return Err(Failure {
                    place: want,
                    report: String::new(),
                });
            }
            // The fewest of the changes that still fail the same way.
            let mut same = |steps: &[u64]| {
                let (bytes, did) = build(level, s, steps, seeds);
                run(&bytes, true, &did).is_some_and(|m| place(&m) == want)
            };
            let min = minimize(&steps, &mut same);
            let (bytes, did) = build(level, s, &min, seeds);
            let small = if bytes.len() <= 512 {
                format!("\n  the snapshot: {}", literal(&bytes))
            } else {
                String::new()
            };
            Err(Failure {
                place: want,
                report: format!(
                    "fuzz {name}: seed {seed:#x} panicked: {first}\n  rerun: \
                     NIXVM_FUZZ_SEED={seed:#x} NIXVM_FUZZ_CASES=1\n  from {} ({} bytes), restored \
                     as {how:#x}, with:\n    {}{small}{}",
                    s.name,
                    bytes.len(),
                    did.join("\n    "),
                    save(name, seed, &bytes)
                ),
            })
        });
        stats.line(name);
    });
}

#[test]
fn snapshot_chunks() {
    structured("snapshot_chunks", Level::Chunks, 200);
}

#[test]
fn snapshot_records() {
    structured("snapshot_records", Level::Records, 300);
}

/// `NIXVM_FUZZ_REPLAY=<file>`: give one snapshot (a saved failure) to
/// everything the fuzzers give theirs to, restored as `NIXVM_FUZZ_HOW` says
/// (the number a failure's report gives). Nothing without it.
#[test]
fn replay_a_saved_snapshot() {
    let Some(path) = std::env::var_os("NIXVM_FUZZ_REPLAY") else {
        return;
    };
    let bytes = std::fs::read(&path).expect("the snapshot to replay");
    let how = std::env::var("NIXVM_FUZZ_HOW")
        .ok()
        .and_then(|s| u64::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok())
        .unwrap_or(0);
    let stats = Stats::default();
    let armed = arm("replay", || String::from("the snapshot given"));
    target(&bytes, how, &armed.ticker(), &stats);
    drop(armed);
    stats.line("replay");
}

/// The fuzzers start from snapshots that restore, of every machine, and a
/// snapshot written back unchanged is the one that was read.
#[test]
fn the_seeds_restore_and_reframe() {
    let seeds = seeds();
    for (name, ..) in CONFIGS {
        assert!(
            seeds.iter().any(|s| s.name.starts_with(name)),
            "no snapshot of the {name} machine"
        );
    }
    for s in seeds {
        // (But for the digest, which is of the bytes as they were stored.)
        let again = pieces(&frame(&Work::of(s))).expect("it reads again");
        let same = again.len() == s.pieces.len()
            && again
                .iter()
                .zip(&s.pieces)
                .all(|(a, b)| a == b || (a.kind, b.kind) == (kind::DIGEST, kind::DIGEST));
        assert!(same, "{} isn't what it was, written again", s.name);
        // Every record of it is read as a tree and written back the same.
        for p in &s.pieces {
            let t = Cbor::parse(&p.data).unwrap_or_else(|| panic!("{}: a record", s.name));
            assert_eq!(t.encode(), p.data, "{}: {}", s.name, kind_name(p.kind));
        }
    }
}

// ---- what the fuzzers found ----------------------------------------------------------------
//
// One test for each finding: a snapshot changed as the fuzzer changed it
// (here by the record's own type, so that the test says which field lies),
// which a restore must refuse by name and the other readers must take.

/// The first snapshot whose name starts with `name`.
fn seed(name: &str) -> &'static Seed {
    seeds()
        .iter()
        .find(|s| s.name.starts_with(name))
        .unwrap_or_else(|| panic!("no snapshot of {name}"))
}

/// `s` with its first record of kind `k` that `pick` takes changed by `f`.
fn edited_where<T: rec::Field>(
    s: &Seed,
    k: u32,
    pick: impl Fn(&T) -> bool,
    f: impl FnOnce(&mut T),
) -> Vec<u8> {
    let mut w = Work::of(s);
    for p in w.pieces.iter_mut().filter(|p| p.kind == k) {
        let mut v: T = rec::from_slice(&p.data).expect("the seed's record decodes");
        if pick(&v) {
            f(&mut v);
            p.data = rec::to_vec(&v);
            return frame(&w);
        }
    }
    panic!("{}: no such {} record", s.name, kind_name(k));
}

fn edited<T: rec::Field>(s: &Seed, k: u32, f: impl FnOnce(&mut T)) -> Vec<u8> {
    edited_where(s, k, |_| true, f)
}

/// `bytes` through everything the fuzzers give a snapshot to, under their
/// allocation cap and watchdog: no panic, whatever it is.
fn taken(bytes: &[u8]) {
    let armed = arm("a regression test", || String::from("the test's snapshot"));
    target(bytes, 0, &armed.ticker(), &Stats::default());
}

/// What a restore says of `bytes`, which it must refuse.
fn refusal(bytes: &[u8]) -> String {
    taken(bytes);
    let arch = arch_of(bytes).unwrap_or(Arch::X86_64);
    let backend = ScriptBackend::new(
        arch,
        Box::new(Gen::new(arch, 0, false)),
        0,
        Arc::new(AtomicU64::new(0)),
    );
    match Kernel::restore(bytes, options(Box::new(backend), 0)) {
        Ok(_) => panic!("it restored"),
        Err(e) => e.to_string(),
    }
}

/// `nixvm snapshot extract` made up a file of the size its node says, all
/// of it at once: an exabyte of zeros for a node that says so. A file is
/// what the snapshot holds of it and at most 64 MiB of holes.
#[test]
fn extract_refuses_a_file_that_is_mostly_a_hole() {
    let root = |t: &img::FsTree| t.nodes.iter().any(|n| n.path == "d/f");
    let sized = |size: u64| {
        edited_where(
            seed("x86_64/0/"),
            kind::FS_TREE,
            root,
            |t: &mut img::FsTree| {
                t.nodes.iter_mut().find(|n| n.path == "d/f").unwrap().size = size;
            },
        )
    };
    let file = snapshot::extract_file(&seed("x86_64/0/").bytes[..], "/d/f").unwrap();
    assert_eq!(file, Some(vec![0x5a; 5000]));
    // A hole after the data is the file's.
    let file = snapshot::extract_file(&sized(3 << 20)[..], "/d/f")
        .unwrap()
        .unwrap();
    assert_eq!(file.len(), 3 << 20);
    assert_eq!(file[..5000], [0x5a; 5000]);
    assert!(file[5000..].iter().all(|&b| b == 0));
    // A shorter file is cut.
    let file = snapshot::extract_file(&sized(100)[..], "/d/f").unwrap();
    assert_eq!(file, Some(vec![0x5a; 100]));
    for size in [1 << 60, u64::MAX, (64 << 20) + 16384] {
        let bytes = sized(size);
        taken(&bytes);
        let e = snapshot::extract_file(&bytes[..], "/d/f").unwrap_err();
        assert!(e.to_string().contains("too sparse"), "{e}");
    }
}

/// `nixvm snapshot info` adds up what a snapshot says its mappings and
/// shared pages are: a mapping that ends before it starts and a count of
/// pages that overflows panicked the sums.
#[test]
fn a_report_takes_sizes_that_do_not_add_up() {
    let s = seed("x86_64/0/");
    let bytes = edited(s, kind::MACHINE, |m: &mut img::MachineImage| {
        let space = m.spaces[0].as_mut().unwrap();
        space.regions[0].end = 0x10;
        let mut more = space.regions[0].clone();
        (more.start, more.end) = (0, u64::MAX);
        space.regions.push(more.clone());
        space.regions.push(more);
    });
    assert!(report::report(&bytes[..]).is_ok());
    let s = seeds()
        .iter()
        .find(|s| s.pieces.iter().any(|p| p.kind == kind::PAGE_REFS))
        .expect("a snapshot with pages alike");
    let bytes = edited(s, kind::PAGE_REFS, |r: &mut img::PageRefs| {
        r.refs[0].pages = 0x0ad4_64b6_a316_ac7a;
        let again = r.refs[0].clone();
        r.refs.push(again);
    });
    assert!(report::report(&bytes[..]).is_ok());
    let said = refusal(&bytes);
    assert!(said.contains("pages that wrap"), "{said}");
}

/// A snapshot of the x86-64 machine after `ops` (and then waiting).
fn after(ops: &[Op]) -> Seed {
    struct Then(fuzz_common::machine::Replay);
    impl Script for Then {
        fn next(&mut self, task: u32, mode32: bool, mem: &mut GuestMemory) -> Option<Op> {
            let park = Op::sys(task, 34, [0; 6]);
            Some(self.0.next(task, mode32, mem).unwrap_or(park))
        }
    }
    let cfg = Config {
        budget: ops.len() as u64 + 64,
        ..Config::new(Arch::X86_64)
    };
    let m = Machine::with_mounts(
        cfg,
        snapshot_mounts(&cfg),
        Box::new(Then(fuzz_common::machine::Replay::new(ops))),
        Arc::new(AtomicU64::new(0)),
    );
    assert_eq!(m.run(), None, "the machine is still there");
    let mut bytes = Vec::new();
    m.kernel
        .snapshot(&mut bytes, &SnapshotOptions::default())
        .expect("a snapshot");
    let pieces = pieces(&bytes).expect("it reads");
    Seed {
        name: "a test's".into(),
        bytes,
        pieces,
        pool: Pool::default(),
    }
}

const SCRATCH: u64 = fuzz_common::machine::SCRATCH;
const AT_FDCWD: u64 = -100i64 as u64;

/// A file mapping whose offset in the file overflows as bytes panicked
/// the guest's next read of `/proc/self/maps`; one whose length wraps, the
/// restore itself.
#[test]
fn a_file_mapping_that_wraps_is_refused() {
    // PROT_READ, MAP_PRIVATE of /d/f.
    let s = after(&[
        Op::sys(0, 257, [AT_FDCWD, SCRATCH, 0, 0, 0, 0]).poke(SCRATCH, b"/d/f\0"),
        Op::sys(0, 9, [0, 0x1000, 1, 2, 3, 0]),
    ]);
    let mapped = |m: &img::MemoryImage| m.spaces.iter().any(|s| !s.vmas.is_empty());
    assert!(restores(&s.bytes).is_ok());
    for (pages, pgoff) in [
        (1, u64::MAX >> 12),
        (1, u64::MAX),
        (u64::MAX >> 11, 0),
        (1 << 52, 0),
    ] {
        let bytes = edited_where(&s, kind::MEMORY, mapped, |m: &mut img::MemoryImage| {
            let v = &mut m.spaces[0].vmas[0];
            (v.pages, v.pgoff) = (pages, pgoff);
        });
        let said = refusal(&bytes);
        assert!(
            said.contains("a file mapping that wraps"),
            "{pages:#x} {pgoff:#x}: {said}"
        );
    }
}

/// The `[vvar]` page of an i386 program is mapped a page under its vDSO:
/// an address under one page underflowed, one off a page boundary mapped
/// two pages with one frame.
#[test]
fn a_32_bit_vdso_off_its_page_is_refused() {
    for at in [0x10, 0xff7f_bfff] {
        let bytes = edited(
            seed("i386/0/"),
            kind::MACHINE,
            |m: &mut img::MachineImage| {
                m.spaces[0].as_mut().unwrap().vdso32 = at;
            },
        );
        let said = refusal(&bytes);
        assert!(said.contains("32-bit vDSO"), "{at:#x}: {said}");
    }
}

/// A cgroup2 mount shows the hierarchy from a cgroup down: one of a cgroup
/// that isn't there panicked the first `stat` of its root.
#[test]
fn a_cgroup_mount_rooted_in_no_cgroup_is_refused() {
    let bytes = edited_where(
        seed("x86_64/0/"),
        kind::FS_TREE,
        |t: &img::FsTree| t.kind == "cgroup2",
        |t: &mut img::FsTree| t.cgroup_root = Some(0x642),
    );
    let said = refusal(&bytes);
    assert!(said.contains("cgroup"), "{said}");
}

/// The count of filesystems in the machine's record sized three tables
/// before any of the filesystems was read.
#[test]
fn a_count_of_filesystems_none_of_which_follow_is_not_believed() {
    for n in [u32::MAX, 0x7cd8_3201, 7] {
        let bytes = edited(
            seed("x86_64/0/"),
            kind::MACHINE,
            |m: &mut img::MachineImage| {
                m.filesystems = n;
            },
        );
        let said = refusal(&bytes);
        assert!(said.contains("a filesystem is missing"), "{n}: {said}");
    }
    // One fewer than there are: the last one is out of range.
    let bytes = edited(
        seed("x86_64/0/"),
        kind::MACHINE,
        |m: &mut img::MachineImage| {
            m.filesystems -= 1;
        },
    );
    let said = refusal(&bytes);
    assert!(said.contains("a filesystem out of range"), "{said}");
}

/// The network's event clock is added to at every event: one restored at
/// its last value overflowed at the first.
#[test]
fn a_network_event_clock_at_its_end_is_refused() {
    let bytes = edited(
        seed("x86_64/0/"),
        kind::MACHINE,
        |m: &mut img::MachineImage| {
            m.net.get_or_insert_default().event_clock = u64::MAX;
        },
    );
    let said = refusal(&bytes);
    assert!(said.contains("event clock"), "{said}");
}

/// An array's entry takes a byte to write (an empty record) and its type's
/// size to hold: megabytes of them, which compress to a few hundred bytes,
/// decoded to gigabytes. A record may hold what 16 times its size does
/// (and 32 MiB).
#[test]
fn a_record_of_more_entries_than_its_size_can_hold_is_refused() {
    // {1: [3 million empty records]}: the machine's tasks.
    let mut tasks = vec![0xbf, 0x01, 0x9a, 0x00, 0x30, 0x00, 0x00];
    tasks.resize(tasks.len() + (3 << 20), 0xa0);
    tasks.push(0xff);
    let mut w = Work::of(seed("x86_64/0/"));
    w.compression = Compression::Zstd;
    w.pieces
        .iter_mut()
        .find(|p| p.kind == kind::MACHINE)
        .unwrap()
        .data = tasks;
    let bytes = frame(&w);
    assert!(bytes.len() < 256 << 10, "{} bytes", bytes.len());
    let said = refusal(&bytes);
    assert!(
        said.contains("more entries than a record of its size can hold"),
        "{said}"
    );
}

/// What counts up in a machine (task ids, namespaces, inodes, socket
/// events, `memfd_create` names) is added to at its next use: one restored
/// at the end of its range overflowed there. No machine counts that far.
#[test]
fn a_counter_at_the_end_of_its_range_is_refused() {
    let s = seed("x86_64/0/");
    let said = refusal(&edited(s, kind::MACHINE, |m: &mut img::MachineImage| {
        m.next_pid = i32::MAX;
    }));
    assert!(said.contains("a next task id"), "{said}");
    let said = refusal(&edited(s, kind::MACHINE, |m: &mut img::MachineImage| {
        m.memfd_seq = u64::MAX;
    }));
    assert!(said.contains("a memfd counter"), "{said}");
    let said = refusal(&edited_where(
        s,
        kind::FS_TREE,
        |t: &img::FsTree| t.kind == "tmpfs",
        |t: &mut img::FsTree| t.next_inode = u64::MAX,
    ));
    assert!(said.contains("inode counter"), "{said}");
    // socket(AF_UNIX, SOCK_STREAM), unshare(CLONE_NEWUTS).
    let s = after(&[
        Op::sys(0, 41, [1, 1, 0, 0, 0, 0]),
        Op::sys(0, 272, [0x0400_0000, 0, 0, 0, 0, 0]),
    ]);
    assert!(restores(&s.bytes).is_ok());
    let said = refusal(&edited(&s, kind::MACHINE, |m: &mut img::MachineImage| {
        let net = m.net.as_mut().expect("a network");
        let sock = net.socks.iter_mut().flatten().next().expect("a socket");
        sock.edge_seq = u64::MAX;
    }));
    assert!(said.contains("a socket whose event counter"), "{said}");
    let said = refusal(&edited(&s, kind::NAMESPACES, |n: &mut img::NsImage| {
        n.next_ns_id = u32::MAX;
    }));
    assert!(said.contains("a namespace counter"), "{said}");
    for next in [i32::MAX, 0, -5] {
        let said = refusal(&edited(&s, kind::NAMESPACES, |n: &mut img::NsImage| {
            let mut ns = img::PidNsImage::default();
            (ns.id, ns.next) = (7, next);
            n.pid_ns.push(ns);
        }));
        assert!(
            said.contains("a PID namespace whose next task id"),
            "{said}"
        );
    }
}

/// A manifest can say the machine holds any amount of memory: the room
/// asked for it (a little more than it) overflowed.
#[test]
fn a_manifest_of_more_memory_than_fits_a_number_is_refused() {
    for resident in [u64::MAX, u64::MAX - (4 << 20), 1 << 62] {
        let bytes = edited(
            seed("aarch64/0/"),
            kind::MANIFEST,
            |m: &mut img::Manifest| {
                m.resident_bytes = resident;
            },
        );
        let said = refusal(&bytes);
        assert!(said.contains("of guest memory"), "{resident:#x}: {said}");
    }
}

/// A manifest can say the machine had any amount of memory, and room to
/// grow to any: more than a guest may be given here was only found out
/// where the memory is made (and the machine then said it had what it
/// didn't).
#[test]
fn a_manifest_of_more_memory_than_a_guest_may_have_is_refused() {
    let restore = |memory: u64, max: u64| {
        let bytes = edited(
            seed("x86_64/0/"),
            kind::MANIFEST,
            |m: &mut img::Manifest| {
                m.memory = memory;
                m.mem_bytes = memory;
                m.max_memory = max;
            },
        );
        let backend = ScriptBackend::new(
            Arch::X86_64,
            Box::new(Gen::new(Arch::X86_64, 0, false)),
            0,
            Arc::new(AtomicU64::new(0)),
        );
        // (0xc: with the memory the manifest says.)
        Kernel::restore(&bytes[..], options(Box::new(backend), 0xc)).map(|_| ())
    };
    let ceiling = nixvm::limits::guest_memory_ceiling();
    for memory in [ceiling + (1 << 20), 1 << 60, u64::MAX] {
        let said = restore(memory, memory).unwrap_err().to_string();
        assert!(said.contains("more than the"), "{memory:#x}: {said}");
    }
    // Room to grow to anything is room to grow to what there may be.
    restore(fuzz_common::machine::PHYS, u64::MAX).unwrap();
}

/// `nixvm snapshot info` lists each process with its threads. Tasks of a
/// thread group whose leader is not among them were each listed as a
/// process with all the others as its threads: a thousand of them, a
/// million lines; and every process was looked up among all the tasks.
#[test]
fn a_report_of_threads_without_a_leader_is_no_longer_than_they_are() {
    let s = seed("x86_64/0/");
    let before = report::report(&edited(s, kind::MACHINE, |_: &mut img::MachineImage| {})[..])
        .unwrap()
        .processes
        .len();
    let bytes = edited(s, kind::MACHINE, |m: &mut img::MachineImage| {
        let one = m.tasks[0].clone();
        for i in 0..1000 {
            let mut t = one.clone();
            (t.pid, t.tgid) = (5000 + i, 4999);
            m.tasks.push(t);
        }
        // And one process said many times.
        for _ in 0..1000 {
            m.tasks.push(one.clone());
        }
    });
    let rep = report::report(&bytes[..]).unwrap();
    assert_eq!(rep.processes.len(), before + 1);
    let orphans = rep.processes.iter().find(|p| p.pid == 5000).unwrap();
    assert_eq!(orphans.threads.len(), 999);
}

/// A user or PID namespace's ancestors are walked up to the initial one at
/// every check of a task's ids: one that is its own ancestor was walked for
/// ever, into a list that took all the memory there is.
#[test]
fn a_namespace_that_is_its_own_ancestor_is_refused() {
    // unshare(CLONE_NEWUSER).
    let s = after(&[Op::sys(0, 272, [0x1000_0000, 0, 0, 0, 0, 0])]);
    assert!(restores(&s.bytes).is_ok());
    let said = refusal(&edited(&s, kind::NAMESPACES, |n: &mut img::NsImage| {
        let ns = n.user_ns.first_mut().expect("a user namespace");
        ns.parent = ns.id;
    }));
    assert!(said.contains("its own ancestor"), "{said}");
    // Two, each the other's parent; and PID namespaces.
    let said = refusal(&edited(&s, kind::NAMESPACES, |n: &mut img::NsImage| {
        let mut other = n.user_ns[0].clone();
        (other.id, other.parent) = (n.user_ns[0].id + 1, n.user_ns[0].id);
        n.user_ns[0].parent = other.id;
        n.user_ns.push(other);
    }));
    assert!(said.contains("its own ancestor"), "{said}");
    let said = refusal(&edited(&s, kind::NAMESPACES, |n: &mut img::NsImage| {
        for (id, parent) in [(7, 8), (8, 7)] {
            let mut ns = img::PidNsImage::default();
            (ns.id, ns.parent, ns.next) = (id, parent, 1);
            n.pid_ns.push(ns);
        }
    }));
    assert!(said.contains("its own ancestor"), "{said}");
}

/// A mapping is whole pages: one from the middle of a page (to the end of
/// a 32-bit address space, as the fuzzer had it) was restored as the pages
/// around it.
#[test]
fn a_mapping_that_is_not_whole_pages_is_refused() {
    for (start, end) in [(0x13, 0), (0, 0x13), (0x2000, 0x2000), (0x3000, 0x2000)] {
        let bytes = edited(
            seed("arm32/0/"),
            kind::MACHINE,
            |m: &mut img::MachineImage| {
                let r = &mut m.spaces[0].as_mut().unwrap().regions[0];
                if start != 0 {
                    r.start = start;
                }
                if end != 0 {
                    r.end = end;
                }
            },
        );
        let said = refusal(&bytes);
        assert!(said.contains("whole pages"), "{start:#x} {end:#x}: {said}");
    }
}
