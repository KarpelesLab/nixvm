//! Fuzzes the devices a guest drives through their nodes: the KMS card
//! (`/dev/dri/card0`), the virtio-gpu render node (with the `gpu`
//! feature), the sound card's PCM, control and timer devices, the input
//! devices, the virtual terminal and a pty pair. The guest is the scripted
//! one of `tests/fuzz_syscalls.rs` on the same machine
//! (`tests/fuzz_common/machine.rs`), making nothing but calls on those
//! nodes, with the `ioctl` structures shaped
//! (`tests/fuzz_common/devgen.rs`): object ids, handles, counts, blob
//! lengths, modes, PCM parameters and pointers where the kernel reads
//! them.
//!
//! A case opens the nodes, sets some of them up as a program would (a
//! framebuffer on the screen, a PCM stream prepared) and makes a few
//! hundred calls, most of them on one device. Between the guest's calls
//! the host's side of the devices does what a frontend does, with numbers
//! as odd as the guest's: reads the frame (and holds the device to what a
//! frame promises: its pixels all there, its damage inside it), asks for
//! another size, sends keys, pointer moves and scrolls, takes the sound
//! played and gives some to record. The host must not panic, allocate by
//! a guest-chosen number, or hang; a failure prints the case's seed and
//! the calls that reproduce it, minimized, as the body of a regression
//! test (see the ones at the end).
//!
//! ```text
//! cargo test --test fuzz_devices -- --nocapture             # a few seconds
//! cargo test --features gpu --test fuzz_devices -- --nocapture
//! NIXVM_FUZZ_SECS=300 cargo test --features gpu --test fuzz_devices -- --nocapture
//! ```
//!
//! The environment is `tests/fuzz_syscalls.rs`'s (`NIXVM_FUZZ_SECS`,
//! `NIXVM_FUZZ_SEED`, `NIXVM_FUZZ_CASES`, `NIXVM_FUZZ_KEEP_GOING`, ...).
//!
//! Not reached from here: a GPU that draws (the render node's backend
//! records its calls; `tests/fuzz_gpu.rs` fuzzes the command stream
//! itself), frames larger than a case may allocate (a screen may be 8192
//! pixels a side, 256 MiB a frame), and what a mapping of a device's
//! buffer does when the guest's code touches it (the guest here makes
//! system calls and nothing else).

#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

mod fuzz_common;

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use fuzz_common::devgen::{self, Call, DEVS, Failed, HOST, Hosted, LAST};
use fuzz_common::machine::{
    Config, Machine, Op, PUMPS, Ran, Replay, SCRATCH, Script, What, numbers, reproducer,
};
use fuzz_common::{Failure, Rng, arm, drive, minimize, panics, panics_quietly, place, seen};
use nixvm::abi::Arch;
use nixvm::vcpu::GuestMemory;

#[global_allocator]
static ALLOC: fuzz_common::CapAlloc = fuzz_common::CapAlloc;

type Tracer = Box<dyn Fn() -> Vec<Op> + Send + Sync>;

/// The machine: x86-64 or aarch64, with every device.
const fn config(arch: Arch) -> Config {
    Config {
        arch,
        mode32: false,
        devices: true,
        budget: 320,
    }
}

/// An argument that stands for the descriptor the last `open` returned.
const ORIG: u64 = 0x0419_0419_0419_0419;

/// The guest: opens the nodes, then calls on them.
struct Guest {
    rng: Rng,
    nr: BTreeMap<String, u64>,
    plans: VecDeque<Op>,
    last: u64,
    /// The descriptor the last `open` returned.
    opened: u64,
    started: bool,
    /// The device most calls are on.
    focus: usize,
}

impl Guest {
    fn new(arch: Arch, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let focus = rng.below(DEVS.len() as u64) as usize;
        Self {
            rng,
            nr: numbers(arch),
            plans: VecDeque::new(),
            last: 0,
            opened: ORIG,
            started: false,
            focus,
        }
    }

    fn plan(&mut self, calls: Vec<Call>) {
        for (name, args, pokes) in calls {
            let Some(&nr) = self.nr.get(name) else {
                continue;
            };
            let mut op = Op::sys(0, nr, args);
            op.pokes = pokes;
            self.plans.push_back(op);
            // A node is kept at its own descriptor and nowhere else (a
            // PCM stream opens once).
            if name == "Dup3" {
                let close = self.nr["Close"];
                self.plans
                    .push_back(Op::sys(0, close, [ORIG, 0, 0, 0, 0, 0]));
            }
        }
    }
}

impl Script for Guest {
    fn next(&mut self, task: u32, _mode32: bool, _mem: &mut GuestMemory) -> Option<Op> {
        if self.rng.exhausted() || task != 0 {
            return None;
        }
        if !self.started {
            self.started = true;
            for dev in 0..DEVS.len() {
                if self.rng.chance(7, 8) {
                    let calls = devgen::open(&mut self.rng, dev, SCRATCH);
                    self.plan(calls);
                    if self.rng.chance(2, 3) {
                        let calls = devgen::setup(&mut self.rng, dev, SCRATCH);
                        self.plan(calls);
                    }
                }
            }
        }
        if self.plans.is_empty() {
            let dev = if self.rng.chance(2, 3) {
                self.focus
            } else {
                self.rng.below(DEVS.len() as u64) as usize
            };
            // The host's side does something now and then, and a device
            // closed is opened again.
            if self.rng.chance(1, 8) {
                let args = devgen::host(&mut self.rng);
                self.plans.push_back(Op::sys(0, HOST, args));
            } else if self.rng.chance(1, 40) {
                let calls = devgen::open(&mut self.rng, dev, SCRATCH);
                self.plan(calls);
            } else {
                let call = devgen::call(&mut self.rng, dev, SCRATCH);
                self.plan(vec![call]);
            }
        }
        let mut op = self.plans.pop_front()?;
        if let What::Sys { args, .. } = &mut op.what {
            for a in args.iter_mut() {
                if *a == LAST {
                    *a = self.last;
                } else if *a == ORIG {
                    *a = self.opened;
                }
            }
        }
        Some(op)
    }

    fn result(&mut self, _task: u32, op: &Op, ret: u64) {
        self.last = ret;
        if matches!(op.what, What::Sys { nr, .. } if nr == self.nr["Openat"]) {
            self.opened = ret;
        }
    }
}

/// A machine that plays `script`, with the host's side of its devices
/// acted on as the script says; and where that side's panic is left.
fn machine<S: Script + 'static>(cfg: Config, script: S, tick: Arc<AtomicU64>) -> (Machine, Failed) {
    let consoles = Arc::new(OnceLock::new());
    let failed = Arc::new(Mutex::new(None));
    let hosted = Hosted {
        inner: script,
        consoles: Arc::clone(&consoles),
        failed: Arc::clone(&failed),
    };
    let m = Machine::new(cfg, Box::new(hosted), tick);
    let _ = consoles.set(m.consoles.clone());
    (m, failed)
}

/// Run `ops` on a fresh machine: the panic's message if the host panicked.
fn replay_fails(name: &str, cfg: Config, ops: &[Op]) -> Option<String> {
    let cfg = Config {
        budget: ops.len() as u64 + 1,
        ..cfg
    };
    let shown = ops.to_vec();
    let armed = arm(name, move || reproducer(&cfg, &shown));
    let (m, host) = machine(cfg, Replay::new(ops), armed.ticker());
    let failed = panics_quietly(|| {
        m.run();
    });
    let dropped = panics_quietly(move || drop(m));
    let host = host.lock().unwrap().take().map(|(msg, _)| msg);
    failed.or(host).or(dropped)
}

/// Run `ops` on a fresh machine: what a regression test calls with a
/// minimized reproducer.
fn replay(cfg: Config, ops: &[Op]) -> Ran {
    let cfg = Config {
        budget: ops.len() as u64 + 1,
        ..cfg
    };
    let shown = ops.to_vec();
    let armed = arm("devices", move || reproducer(&cfg, &shown));
    let (m, host) = machine(cfg, Replay::new(ops), armed.ticker());
    let ran = m.finish();
    if let Some((msg, _)) = host.lock().unwrap().take() {
        panic!("the host's side: {msg}");
    }
    ran
}

/// A failing list of moves with less in each: without the memory a move
/// writes and the arguments it passes, as far as it still fails.
fn simplify(mut ops: Vec<Op>, same: &mut dyn FnMut(&[Op]) -> bool) -> Vec<Op> {
    for i in 0..ops.len() {
        let mut j = 0;
        while j < ops[i].pokes.len() {
            let mut t = ops.clone();
            t[i].pokes.remove(j);
            if same(&t) {
                ops = t;
            } else {
                j += 1;
            }
        }
        for j in 0..ops[i].pokes.len() {
            // What is still written, shorter, and zero where it can be.
            loop {
                let len = ops[i].pokes[j].1.len();
                let mut t = ops.clone();
                t[i].pokes[j].1.truncate(len / 2);
                if len <= 1 || !same(&t) {
                    break;
                }
                ops = t;
            }
            for at in (0..ops[i].pokes[j].1.len()).step_by(4) {
                let mut t = ops.clone();
                let b = &mut t[i].pokes[j].1;
                let end = (at + 4).min(b.len());
                if b[at..end].iter().all(|&x| x == 0) {
                    continue;
                }
                b[at..end].fill(0);
                if same(&t) {
                    ops = t;
                }
            }
        }
    }
    ops
}

/// One case: a fresh machine and a guest generated from `seed`. Returns
/// the number of moves it made.
fn case(name: &str, cfg: Config, seed: u64) -> Result<u64, Failure> {
    let tracer: Arc<OnceLock<Tracer>> = Arc::new(OnceLock::new());
    let runs: Arc<OnceLock<Arc<AtomicU64>>> = Arc::new(OnceLock::new());
    let armed = arm(name, {
        let (tracer, runs) = (Arc::clone(&tracer), Arc::clone(&runs));
        move || {
            let ticks = runs.get().map_or(0, |t| t.load(Ordering::Relaxed));
            let trace = tracer.get().map(|t| t()).unwrap_or_default();
            let tail = &trace[trace.len().saturating_sub(40)..];
            format!(
                "seed {seed:#x}; {} pumps and {} vcpu runs so far; the last {} of {} moves:\n{}",
                PUMPS.load(Ordering::Relaxed),
                ticks,
                tail.len(),
                trace.len(),
                reproducer(&cfg, tail)
            )
        }
    });
    let (m, host) = machine(cfg, Guest::new(cfg.arch, seed), armed.ticker());
    let _ = tracer.set(Box::new(m.tracer()));
    let _ = runs.set(armed.ticker());
    let failed = panics(|| {
        m.run();
    });
    let mut trace = m.trace();
    let dropped = panics_quietly(move || drop(m));
    // (The move the host's side panicked at was never made: it is the one
    // that follows the last.)
    let host = host.lock().unwrap().take().map(|(msg, op)| {
        trace.push(op);
        msg
    });
    let failed = failed.or(host).or(dropped);
    drop(armed);
    let Some(msg) = failed else {
        if std::env::var_os("NIXVM_FUZZ_DUMP").is_some() {
            eprintln!(
                "fuzz {name}: seed {seed:#x} made\n{}",
                reproducer(&cfg, &trace)
            );
        }
        return Ok(trace.len() as u64);
    };
    let want = place(&msg).to_string();
    if seen(name, &want) {
        return Err(Failure {
            place: want,
            report: String::new(),
        });
    }
    eprintln!(
        "fuzz {name}: seed {seed:#x} failed after {} moves ({msg}); minimizing",
        trace.len()
    );
    let mut same = |ops: &[Op]| replay_fails(name, cfg, ops).is_some_and(|m| place(&m) == want);
    let min = if same(&trace) {
        let min = minimize(&trace, &mut same);
        simplify(min, &mut same)
    } else {
        eprintln!(
            "fuzz {name}: replaying the {} moves didn't fail again",
            trace.len()
        );
        trace
    };
    Err(Failure {
        place: want,
        report: format!(
            "fuzz {name}: seed {seed:#x} panicked: {msg}\n  rerun: NIXVM_FUZZ_SEED={seed:#x} \
             NIXVM_FUZZ_CASES=1\n  reproducer ({} moves):\n{}",
            min.len(),
            reproducer(&cfg, &min)
        ),
    })
}

#[test]
fn devices_x86_64() {
    let cfg = config(Arch::X86_64);
    drive("devices_x86_64", 400, |seed| {
        case("devices_x86_64", cfg, seed)
    });
}

#[test]
fn devices_aarch64() {
    let cfg = config(Arch::Aarch64);
    drive("devices_aarch64", 200, |seed| {
        case("devices_aarch64", cfg, seed)
    });
}

/// The calls the generator makes get past the first check: of a few
/// cases' calls on each device, most are answered with something other
/// than "no such call" or "bad descriptor", and some succeed.
#[test]
fn the_calls_made_reach_the_devices() {
    let cfg = config(Arch::X86_64);
    // By descriptor: calls made, calls a device answered, calls that
    // succeeded.
    let mut by: BTreeMap<u64, [u32; 3]> = BTreeMap::new();
    for seed in 0..48 {
        let m = Machine::new(
            cfg,
            Box::new(Guest::new(cfg.arch, 0x5eed + seed)),
            Arc::new(AtomicU64::new(0)),
        );
        let ran: Ran = m.finish();
        for (op, r) in ran.trace.iter().zip(&ran.rets) {
            let What::Sys { args, .. } = &op.what else {
                continue;
            };
            let n = by.entry(args[0]).or_default();
            n[0] += 1;
            // ENOTTY, EBADF, ENOSYS: nobody was asked.
            n[1] += u32::from(!matches!(*r, -25 | -9 | -38));
            n[2] += u32::from(*r >= 0);
        }
    }
    for (i, (path, fd)) in DEVS.iter().enumerate() {
        let [made, taken, ok] = by.get(fd).copied().unwrap_or_default();
        eprintln!("fuzz devices: {path}: of {made} calls, {taken} reach it and {ok} succeed");
        // (The render node is there with the `gpu` feature.)
        if i == 2 && !cfg!(feature = "gpu") {
            continue;
        }
        assert!(made > 50, "{made} calls on {path}");
        assert!(taken * 3 >= made, "{taken} of {made} calls reach {path}");
        assert!(ok * 10 >= made, "{ok} of {made} calls on {path} succeed");
    }
}

// ---- what the fuzzer found ------------------------------------------------------------
//
// One test for each finding: the calls that made the host panic, which it
// must now answer.

const X64: Config = config(Arch::X86_64);

/// A call by name.
fn sys(name: &str, args: [u64; 6]) -> Op {
    Op::sys(0, numbers(Arch::X86_64)[name], args)
}

/// The moves of `calls`, on a machine where descriptor 3 is free (which
/// is what an `open` then returns).
fn moves(calls: Vec<Call>) -> Vec<Op> {
    calls
        .into_iter()
        .map(|(name, mut args, pokes)| {
            for a in args.iter_mut().filter(|a| **a == LAST) {
                *a = 3;
            }
            let mut op = sys(name, args);
            op.pokes = pokes;
            op
        })
        .collect()
}

/// Device `dev` of [`DEVS`] opened at its descriptor and set up as a
/// program would have it.
fn ready(dev: usize) -> Vec<Op> {
    let mut rng = Rng::new(1);
    let mut ops = moves(devgen::open(&mut rng, dev, SCRATCH));
    ops.push(sys("Close", [3, 0, 0, 0, 0, 0]));
    ops.extend(moves(devgen::setup(&mut rng, dev, SCRATCH)));
    ops
}

/// `ioctl(fd, req, SCRATCH)` with `arg` there.
fn ioctl(fd: u64, req: u64, arg: &[u8]) -> Op {
    sys("Ioctl", [fd, req, SCRATCH, 0, 0, 0]).poke(SCRATCH, arg)
}

/// Something of the host's side (see [`devgen::host`]).
fn host(what: u64, console: u64, a: u64, b: u64) -> Op {
    Op::sys(0, HOST, [what, console, a, b, 0, 0])
}

fn words(w: &[u32]) -> Vec<u8> {
    w.iter().flat_map(|w| w.to_le_bytes()).collect()
}

const PLAY: u64 = 226;
const CAPTURE: u64 = 227;
const CARD: u64 = 220;

/// A capture stream's rewind went back by what the buffer had free, which
/// at the start is all of it: before the stream's first frame, and below
/// zero.
#[test]
fn a_capture_rewound_before_its_first_frame_stays_at_it() {
    let mut ops = ready(7);
    ops.push(ioctl(CAPTURE, 0x4008_4146, &1000u64.to_le_bytes()));
    // And the delay and the status after it are answered.
    ops.push(ioctl(CAPTURE, 0x8008_4121, &[0; 8]));
    ops.push(ioctl(CAPTURE, 0x8098_4120, &[0; 152]));
    let ran = replay(X64, &ops);
    assert_eq!(ran.rets[ran.rets.len() - 3..], [0, 0, 0], "{:?}", ran.rets);
}

/// An interval's ends are the guest's: one from 2^32 - 1 down to 0 was
/// asked whether it holds a single value by adding one to its low end.
#[test]
fn hw_refine_takes_an_interval_that_ends_at_the_largest_number() {
    let mut ops = moves(devgen::open(&mut Rng::new(1), 6, SCRATCH));
    for (min, max, bits) in [
        (u32::MAX, 0, 0),
        (u32::MAX, u32::MAX, 3),
        (0, 1, 2),
        (5, 4, 1),
    ] {
        // Every mask full and every interval open, but the sample bits';
        // asked to refine everything, and nothing (which looks at the
        // intervals as they came).
        for rmask in [u32::MAX, 0] {
            let mut p = vec![0u8; 608];
            p[4..100].fill(0xff);
            for k in 0..12 {
                p[260 + k * 12 + 4..260 + k * 12 + 8].fill(0xff);
            }
            p[260..272].copy_from_slice(&words(&[min, max, bits]));
            p[512..516].copy_from_slice(&rmask.to_le_bytes());
            ops.push(ioctl(PLAY, 0xc260_4110, &p));
            // And as parameters to set, which chooses a value of each.
            ops.push(ioctl(PLAY, 0xc260_4111, &p));
        }
    }
    replay(X64, &ops);
}

/// The application's pointer is the guest's to set, and was taken as the
/// position nearest the last: stepped half a boundary on each time, it
/// ran past what positions are counted in.
#[test]
fn a_pcm_pointer_stepped_round_the_boundary_stays_within_the_buffer() {
    for (dev, fd) in [(6, PLAY), (7, CAPTURE)] {
        let mut ops = ready(dev);
        for i in 0..40u64 {
            // `snd_pcm_sync_ptr`: flags, then the status, then the
            // application's pointer and its minimum of frames.
            let mut p = vec![0u8; 136];
            p[72..80].copy_from_slice(&(i.wrapping_mul(0x3000_0000_0000_0000)).to_le_bytes());
            p[80..88].copy_from_slice(&1u64.to_le_bytes());
            ops.push(ioctl(fd, 0xc088_4123, &p));
        }
        ops.push(ioctl(fd, 0x8008_4121, &[0; 8]));
        ops.push(ioctl(fd, 0x8098_4120, &[0; 152]));
        ops.push(ioctl(fd, 0x4008_4146, &u64::MAX.to_le_bytes()));
        ops.push(ioctl(fd, 0x4008_4149, &u64::MAX.to_le_bytes()));
        replay(X64, &ops);
    }
}

/// A flip's damage is rectangles of the guest's, and the plane is where
/// the guest put it: the two were added and subtracted as they came, and
/// what was left was handed to the frame's reader as what changed,
/// wherever it lay.
#[test]
fn a_flip_with_damage_from_end_to_end_of_the_numbers_damages_the_screen() {
    let mut ops = ready(0);
    // A blob of two rectangles (its id is the next: 107), and a flip to
    // the other framebuffer that names it.
    let rects = [
        0x8000_0000,
        0x8000_0000,
        0x7fff_ffff,
        0x7fff_ffff,
        600,
        440,
        5000,
        5000,
    ];
    let mut blob = words(&[0, 0, 32, 0]);
    blob[..8].copy_from_slice(&(SCRATCH + 0x100).to_le_bytes());
    ops.push(ioctl(CARD, 0xc010_64bd, &blob).poke(SCRATCH + 0x100, &words(&rects)));
    let flip = |fb: u32, more: &[(u32, u64)]| {
        // objs, their counts, the properties and their values.
        let mut a = vec![0u8; 56];
        let at = |i: u64| SCRATCH + 0x100 * (i + 1);
        for i in 0..4 {
            a[8 + 8 * i..16 + 8 * i].copy_from_slice(&at(i as u64).to_le_bytes());
        }
        a[4..8].copy_from_slice(&1u32.to_le_bytes());
        let mut props = vec![21u32, 32];
        let mut values = vec![u64::from(fb), 107];
        for (p, v) in more {
            props.push(*p);
            values.push(*v);
        }
        let values: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        ioctl(CARD, 0xc038_64bc, &a)
            .poke(at(0), &words(&[34]))
            .poke(at(1), &words(&[props.len() as u32]))
            .poke(at(2), &words(&props))
            .poke(at(3), &values)
    };
    ops.push(flip(104, &[]));
    // The frame since the modeset's generation: the damage, on the screen.
    ops.push(host(0, 0, 1, 0));
    ops.push(host(0, 0, 2, 0));
    let ran = replay(X64, &ops);
    assert_eq!(
        ran.rets[ran.rets.len() - 4..ran.rets.len() - 2],
        [0, 0],
        "{:?}",
        ran.rets
    );
}

/// A scroll is a float from the frontend's peer: the largest there is
/// was more wheel clicks than the device counts in, and one that is no
/// number left the wheel dead.
#[test]
fn a_scroll_of_any_float_is_a_scroll_the_wheel_can_make() {
    let mut ops = ready(4);
    for f in [
        319.5,
        f64::MAX,
        f64::MAX,
        f64::MIN,
        f64::NAN,
        f64::INFINITY,
        50.0,
    ] {
        ops.push(host(7, 0, 5, f.to_bits()));
    }
    // After all of that a wheel step still arrives: an event to read.
    ops.push(sys("Read", [224, SCRATCH, 24 * 8, 0, 0, 0]));
    let ran = replay(X64, &ops);
    assert!(*ran.rets.last().unwrap() >= 24, "{:?}", ran.rets);
}
