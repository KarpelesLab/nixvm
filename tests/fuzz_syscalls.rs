//! Fuzzes the syscall engine with a hostile guest: the real kernel, scheduler
//! and signal delivery, driven by a scripted vcpu that issues generated
//! system calls (and faults) for several tasks, on x86-64, aarch64 and both
//! 32-bit tables. See `tests/fuzz_common/machine.rs` for the machine and
//! `tests/fuzz_common/sysgen.rs` for the guest.
//!
//! A case is a few hundred calls on a fresh machine. The host must not
//! panic, allocate by a guest-chosen number, or hang, whatever the guest
//! does; a failure prints the case's seed and the calls that reproduce it,
//! minimized, as the body of a regression test (see the ones at the end).
//!
//! ```text
//! cargo test --test fuzz_syscalls -- --nocapture            # a few seconds
//! NIXVM_FUZZ_SECS=300 NIXVM_FUZZ_ALLOC_REFUSE=1 cargo test --test fuzz_syscalls -- --nocapture
//! NIXVM_FUZZ_SEED=0x1234 NIXVM_FUZZ_CASES=1 cargo test --test fuzz_syscalls x86_64
//! ```
//!
//! By default each fuzzer runs a fixed number of cases from a fixed seed, so
//! a run asks the same thing every time. (The kernel's clock is the host's:
//! where a case has several tasks and one of them waits on a timer, which
//! of them makes the next call can change from one run to the next, and
//! the calls counted with it. A seed that fails without a timed wait fails
//! every time.) The environment makes it a long run or a rerun:
//!
//! - `NIXVM_FUZZ_SECS`: run for this many seconds, from a seed taken from
//!   the clock (printed first) unless `NIXVM_FUZZ_SEED` gives one.
//! - `NIXVM_FUZZ_CASES`: run this many cases.
//! - `NIXVM_FUZZ_SEED`: the first case's seed (case `n` has seed + `n`).
//! - `NIXVM_FUZZ_KEEP_GOING`: go on after a failure, and report each place
//!   that fails once.
//! - `NIXVM_FUZZ_HANG_SECS` (60) and `NIXVM_FUZZ_CASE_SECS` (120): how long
//!   a case may make no move, and may take, before it is reported as hung.
//! - `NIXVM_FUZZ_SLOW_MS`: name the cases that take this long.
//! - `NIXVM_FUZZ_LIVE_MB`: how much host memory a case may hold (512).
//! - `NIXVM_FUZZ_ALLOC_MB`: the largest single allocation a case may make
//!   (192).
//! - `NIXVM_FUZZ_ALLOC_REFUSE`: fail a larger allocation instead of stopping
//!   at it, and count them: a long run then goes on past the calls that are
//!   known to stage a whole buffer (see the ignored test at the end).
//! - `NIXVM_FUZZ_DUMP`: print every case's moves.
//!
//! A debug build is the one to fuzz with: overflow checks are on in it, and
//! an overflow on a number from the guest is a finding.

mod fuzz_common;

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use fuzz_common::machine::{
    Config, HOLE, Machine, Op, PUMPS, Ran, Replay, SCRATCH, Script, What, numbers, reproducer,
};
use fuzz_common::sysgen::Gen;
use fuzz_common::{Failure, arm, drive, minimize, panics, panics_quietly, place, seen};
use nixvm::abi::Arch;

#[global_allocator]
static ALLOC: fuzz_common::CapAlloc = fuzz_common::CapAlloc;

type Tracer = Box<dyn Fn() -> Vec<Op> + Send + Sync>;

/// Run `ops` on a fresh machine: the panic's message if the host panicked.
fn replay_fails(name: &str, cfg: Config, ops: &[Op]) -> Option<String> {
    let cfg = Config {
        budget: ops.len() as u64 + 1,
        ..cfg
    };
    let shown = ops.to_vec();
    let armed = arm(name, move || reproducer(&cfg, &shown));
    let m = Machine::new(cfg, Box::new(Replay::new(ops)), armed.ticker());
    let failed = panics_quietly(|| {
        m.run();
    });
    // Its locks may be poisoned by now: what dropping it says is not the
    // finding, the first panic is.
    let dropped = panics_quietly(move || drop(m));
    failed.or(dropped)
}

/// A failing list of moves, smaller: each move without the memory it
/// writes, the stack pointer it sets and the arguments it passes, as far as
/// it still fails.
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
        if ops[i].sp.is_some() {
            let mut t = ops.clone();
            t[i].sp = None;
            if same(&t) {
                ops = t;
            }
        }
        for k in 0..6 {
            let mut t = ops.clone();
            if let What::Sys { args, .. } = &mut t[i].what
                && args[k] != 0
            {
                args[k] = 0;
                if same(&t) {
                    ops = t;
                }
            }
        }
        // What is still written, shorter.
        for j in 0..ops[i].pokes.len() {
            loop {
                let len = ops[i].pokes[j].1.len();
                if len <= 1 {
                    break;
                }
                let mut t = ops.clone();
                t[i].pokes[j].1.truncate(len / 2);
                if !same(&t) {
                    break;
                }
                ops = t;
            }
        }
    }
    ops
}

/// One case: a fresh machine, a guest generated from `seed`. Returns the
/// number of moves it made.
fn case(name: &str, cfg: Config, seed: u64) -> Result<u64, Failure> {
    let tracer: Arc<OnceLock<Tracer>> = Arc::new(OnceLock::new());
    // The vcpus' run count (the watchdog's own progress counter), for the
    // report of a hang: set once `arm` has made it.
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
    let m = Machine::new(
        cfg,
        Box::new(Gen::new(cfg.arch, seed, cfg.devices)),
        armed.ticker(),
    );
    let _ = tracer.set(Box::new(m.tracer()));
    let _ = runs.set(armed.ticker());
    let failed = panics(|| {
        m.run();
    });
    let trace = m.trace();
    let dropped = panics_quietly(move || drop(m));
    let failed = failed.or(dropped);
    drop(armed);
    let Some(msg) = failed else {
        // `NIXVM_FUZZ_DUMP`: the moves of every case, to read what one did.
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
    // Said before the moves are minimized, which may take long: a run that
    // is killed meanwhile has told what to rerun.
    eprintln!(
        "fuzz {name}: seed {seed:#x} failed after {} moves ({msg}); minimizing",
        trace.len()
    );
    let mut same = |ops: &[Op]| replay_fails(name, cfg, ops).is_some_and(|m| place(&m) == want);
    let min = if same(&trace) {
        let min = minimize(&trace, &mut same);
        simplify(min, &mut same)
    } else {
        // It depended on more than the moves (timing between tasks, say).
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

fn fuzz(name: &str, cfg: Config, default_cases: u64) {
    drive(name, default_cases, |seed| case(name, cfg, seed));
}

#[test]
fn syscalls_x86_64() {
    fuzz("syscalls_x86_64", Config::new(Arch::X86_64), 400);
}

#[test]
fn syscalls_aarch64() {
    fuzz("syscalls_aarch64", Config::new(Arch::Aarch64), 400);
}

#[test]
fn syscalls_i386() {
    let cfg = Config {
        mode32: true,
        ..Config::new(Arch::X86_64)
    };
    fuzz("syscalls_i386", cfg, 400);
}

#[test]
fn syscalls_arm32() {
    let cfg = Config {
        mode32: true,
        ..Config::new(Arch::Aarch64)
    };
    fuzz("syscalls_arm32", cfg, 400);
}

#[test]
fn syscalls_with_devices() {
    let cfg = Config {
        devices: true,
        ..Config::new(Arch::X86_64)
    };
    fuzz("syscalls_with_devices", cfg, 400);
}

// ---- what the fuzzers found -----------------------------------------------------------
//
// One test for each finding: the minimized moves that made the host panic,
// loop or allocate without bound, which it must now take, with the error
// Linux answers where the call returns one.

const X64: Config = Config {
    arch: Arch::X86_64,
    mode32: false,
    devices: false,
    budget: 256,
};
const A64: Config = Config {
    arch: Arch::Aarch64,
    ..X64
};
const I386: Config = Config {
    mode32: true,
    ..X64
};
const ARM32: Config = Config {
    mode32: true,
    ..A64
};
const DEVICES: Config = Config {
    devices: true,
    ..X64
};

const EFAULT: i64 = -14;
const EINVAL: i64 = -22;
const ENOSPC: i64 = -28;
const ENOMEM: i64 = -12;
const EBADF: i64 = -9;

/// A system call of task 0, by its name in `cfg`'s 64-bit table.
fn sys(cfg: Config, name: &str, args: [u64; 6]) -> Op {
    let nr = *numbers(cfg.arch)
        .get(name)
        .unwrap_or_else(|| panic!("no {name} on {:?}", cfg.arch));
    Op::sys(0, nr, args)
}

/// Run `ops` on a fresh machine, under the watchdog and the allocation cap.
fn ran(cfg: Config, ops: &[Op]) -> Ran {
    let cfg = Config {
        budget: ops.len() as u64 + 1,
        ..cfg
    };
    let shown = ops.to_vec();
    let armed = arm("regression", move || reproducer(&cfg, &shown));
    Machine::new(cfg, Box::new(Replay::new(ops)), armed.ticker()).finish()
}

/// [`ran`]: what each answered call returned, in order.
fn took(cfg: Config, ops: &[Op]) -> Vec<i64> {
    ran(cfg, ops).rets
}

const AT_FDCWD: u64 = -100i64 as u64;

/// The top of the address space, where adding to a pointer wraps.
const WILD: u64 = 0xffff_ffff_ffff_fff9;

/// A task that never stops: a first move, then the same one for ever.
struct Spin(Option<Op>, Op);

impl Script for Spin {
    fn next(
        &mut self,
        task: u32,
        _mode32: bool,
        _mem: &mut nixvm::vcpu::GuestMemory,
    ) -> Option<Op> {
        Some(Op {
            task,
            ..self.0.take().unwrap_or_else(|| self.1.clone())
        })
    }
}

/// A guest may keep a task runnable for good, and `Kernel::pump` then runs
/// for good, as documented. What gets a single-threaded embedder its thread
/// back is `pump_for`'s budget, which must hold whatever the guest spins on
/// and without a vcpu that interrupts itself (these never do; neither does
/// one on wasm32, which has no timer): system calls, which the slice's own
/// count also bounds, and exits it doesn't count, interrupts and a fault
/// whose handler returns to it.
#[test]
fn a_time_budget_gets_the_embedder_back_from_a_guest_that_spins() {
    use nixvm::kernel::Pumped;
    use nixvm::vcpu::Exit;
    use std::time::{Duration, Instant};
    for cfg in [X64, A64, I386, ARM32] {
        let getpid = match (cfg.arch, cfg.mode32) {
            (Arch::X86_64, false) => 39,
            (Arch::Aarch64, false) => 172,
            (_, true) => 20,
        };
        let mut spins = vec![
            (None, Op::sys(0, getpid, [0; 6])),
            (None, Op::leave(0, Exit::Interrupted)),
        ];
        if !cfg.mode32 {
            // A SIGSEGV handler that doesn't block the signal (SA_SIGINFO |
            // SA_NODEFER, and SA_RESTORER where there is one), then the
            // fault, again and again from the same stack.
            let (handler, restorer) = (0x40_0800u64, 0x40_0a00u64);
            let act = match cfg.arch {
                Arch::X86_64 => [handler, 0x4400_0004, restorer, 0]
                    .map(u64::to_le_bytes)
                    .concat(),
                Arch::Aarch64 => [handler, 0x4000_0004, 0].map(u64::to_le_bytes).concat(),
            };
            spins.push((
                Some(sys(cfg, "RtSigaction", [11, SCRATCH, 0, 8, 0, 0]).poke(SCRATCH, &act)),
                Op::leave(
                    0,
                    Exit::MemFault {
                        addr: HOLE,
                        write: true,
                    },
                )
                .sp(SCRATCH + 0x1_0000),
            ));
        }
        for (i, (first, spin)) in spins.into_iter().enumerate() {
            let cfg = Config {
                budget: u64::MAX,
                ..cfg
            };
            let armed = arm("spin", move || format!("{cfg:?}, spin {i}"));
            let m = Machine::new(cfg, Box::new(Spin(first, spin)), armed.ticker());
            for round in 0..5 {
                let before = m.trace().len();
                let t0 = Instant::now();
                let r = m.kernel.pump_for(Duration::from_millis(5));
                let took = t0.elapsed();
                assert_eq!(
                    r.ok(),
                    Some(Pumped::Busy),
                    "{cfg:?}, spin {i}, round {round}"
                );
                assert!(took < Duration::from_secs(2), "{cfg:?}, spin {i}: {took:?}");
                // It did spin: the guest made moves all the while.
                assert!(m.trace().len() > before + 10, "{cfg:?}, spin {i}");
            }
        }
    }
}

/// `readv`, `writev`, `preadv` and `pwritev` added the entry's offset to an
/// iovec array pointer at the top of the address space, and took any count.
#[test]
fn vectored_io_takes_a_wild_iovec_array_and_refuses_a_huge_count() {
    for cfg in [X64, A64] {
        for name in ["Readv", "Writev", "Preadv", "Pwritev"] {
            // Standard input and output are there: the array is what is wrong.
            for fd in [0, 1] {
                let rets = took(cfg, &[sys(cfg, name, [fd, WILD, 7, 0, 0, 0])]);
                assert!(rets[0] == EFAULT || rets[0] == EBADF, "{name}: {rets:?}");
                let rets = took(cfg, &[sys(cfg, name, [fd, SCRATCH, 1025, 0, 0, 0])]);
                assert!(rets[0] == EINVAL || rets[0] == EBADF, "{name}: {rets:?}");
            }
        }
    }
}

/// `ppoll` and `epoll_pwait2` turned a timeout of more seconds than there
/// are milliseconds in 64 bits into milliseconds, and took a negative or
/// unnormalized one.
#[test]
fn ppoll_and_epoll_pwait2_refuse_a_timeout_out_of_range() {
    let timeouts: [(u64, u64); 4] = [
        (0x7fff_ffff_ffff_ffff, 1_341_787),
        (u64::MAX, 1_831_329),
        (0, 1_000_000_000),
        (1, u64::MAX),
    ];
    for cfg in [X64, A64] {
        for (sec, nsec) in timeouts {
            let ts = [sec.to_le_bytes(), nsec.to_le_bytes()].concat();
            // The first is in range for Linux, which waits; here nothing is
            // polled, so the call blocks and is never answered.
            let invalid = (sec as i64) < 0 || nsec >= 1_000_000_000;
            let rets = took(
                cfg,
                &[sys(cfg, "Ppoll", [0, 0, SCRATCH, 0, 0, 0]).poke(SCRATCH, &ts)],
            );
            assert_eq!(rets.first().copied(), invalid.then_some(EINVAL), "ppoll");
            let rets = took(
                cfg,
                &[
                    sys(cfg, "EpollCreate1", [0; 6]),
                    sys(cfg, "EpollPwait2", [3, SCRATCH + 64, 1, SCRATCH, 0, 0]).poke(SCRATCH, &ts),
                ],
            );
            assert_eq!(rets.get(1).copied(), invalid.then_some(EINVAL), "epoll");
        }
    }
    // The 32-bit entries read the same 64-bit timespec.
    let ts = [u64::MAX.to_le_bytes(), 1_831_329u64.to_le_bytes()].concat();
    let rets = took(
        ARM32,
        &[Op::sys(0, 414, [0, 0, SCRATCH + 8, 0, 0, 0]).poke(SCRATCH + 8, &ts)],
    );
    assert_eq!(rets, [EINVAL], "ppoll_time64 on ARM");
    let rets = took(
        I386,
        &[Op::sys(0, 441, [0, 0, 0, SCRATCH, 0, 0]).poke(SCRATCH, &ts)],
    );
    assert!(
        rets[0] == EINVAL || rets[0] == EBADF,
        "epoll_pwait2 on i386"
    );
}

/// `sigreturn` and `rt_sigreturn` of a 32-bit x86 task with a stack pointer
/// of zero looked for the frame just below the top of 64 bits.
#[test]
fn ia32_sigreturn_takes_a_stack_pointer_of_zero() {
    // 119 is sigreturn and 173 rt_sigreturn in the i386 table; the task
    // dies of the SIGSEGV an unreadable frame is.
    for nr in [119, 173] {
        took(I386, &[Op::sys(0, nr, [0; 6]).sp(0)]);
        took(I386, &[Op::sys(0, nr, [0; 6]).sp(3)]);
        took(X64, &[Op::sys(0, nr, [0; 6]).sp(0).compat()]);
    }
}

/// `rt_sigqueueinfo` and `rt_tgsigqueueinfo` added field offsets to a
/// `siginfo_t` pointer at the top of the address space, and sent the signal
/// with a made-up `siginfo_t` when the guest's couldn't be read.
#[test]
fn sigqueueinfo_answers_efault_for_an_unreadable_siginfo() {
    for cfg in [X64, A64] {
        for uinfo in [0xffff_ffff_ffff_fff7, 0, HOLE] {
            let rets = took(cfg, &[sys(cfg, "RtTgsigqueueinfo", [1, 1, 0, uinfo, 0, 0])]);
            assert_eq!(rets, [EFAULT]);
            let rets = took(cfg, &[sys(cfg, "RtSigqueueinfo", [1, 0, uinfo, 0, 0, 0])]);
            assert_eq!(rets, [EFAULT]);
        }
    }
}

/// A fault of a task whose stack pointer is at the top of the address space:
/// the fault report read the stack past the end of 64 bits.
#[test]
fn a_fault_with_a_wild_stack_pointer_is_reported() {
    use nixvm::vcpu::Exit;
    for cfg in [X64, A64, I386, DEVICES] {
        for exit in [
            Exit::IllegalInstruction { pc: 0x40_0200 },
            Exit::Misaligned {
                addr: 0,
                write: false,
            },
            Exit::MemFault {
                addr: HOLE,
                write: true,
            },
        ] {
            took(cfg, &[Op::leave(0, exit).sp(u64::MAX)]);
            took(cfg, &[Op::leave(0, exit).sp(u64::MAX - 8)]);
        }
    }
}

/// `write` and `pwrite` to a file staged the whole count in host memory: a
/// gigabyte from a mapping the guest never touched was a gigabyte of the
/// host's, whatever the guest's own memory limit.
#[test]
fn a_file_write_from_a_huge_untouched_mapping_is_staged_in_chunks() {
    const AT: u64 = 0x2000_0000;
    for cfg in [X64, A64] {
        // MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED | MAP_NORESERVE.
        let rets = took(
            cfg,
            &[
                sys(cfg, "Mmap", [AT, 1 << 30, 3, 0x4032, u64::MAX, 0]),
                sys(cfg, "Openat", [AT_FDCWD, SCRATCH, 0o102, 0o600, 0, 0])
                    .poke(SCRATCH, b"/tmp/big\0"),
                sys(cfg, "Pwrite64", [3, AT, 1 << 30, 0, 0, 0]),
                sys(cfg, "Write", [3, AT, 1 << 30, 0, 0, 0]),
            ],
        );
        assert_eq!(rets[..2], [AT as i64, 3]);
        // What the machine's limits leave room for (64 MiB of kernel memory
        // holds a tmpfs file's pages): a short write, or none of it.
        for r in &rets[2..] {
            assert!(*r == ENOSPC || (1..=64 << 20).contains(r), "{rets:?}");
        }
    }
}
