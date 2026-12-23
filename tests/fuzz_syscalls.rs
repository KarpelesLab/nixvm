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
//! NIXVM_FUZZ_SECS=300 cargo test --test fuzz_syscalls -- --nocapture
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
//!   at it, and count them: a long run then goes on past a call that is
//!   known to make one (none is, at the moment).
//! - `NIXVM_FUZZ_DUMP`: print every case's moves.
//!
//! A debug build is the one to fuzz with: overflow checks are on in it, and
//! an overflow on a number from the guest is a finding.

mod fuzz_common;

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use fuzz_common::machine::{
    Config, HOLE, Machine, Op, PUMPS, Ran, Replay, SCRATCH, SCRATCH_LEN, Script, What, numbers,
    reproducer,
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
///
/// The budget is the embedder's, on the clock, and a round is back within
/// it and what the vcpu was in the middle of, the time this thread waited
/// for a CPU left out. What the guest made of the budgets is counted
/// against the CPU time the pumps had, over as many rounds as it takes
/// them to have had five budgets' worth: a loaded host keeps this thread
/// off its CPUs for most of a 5 ms window now and then, and a round in
/// which the guest then made few moves, or none, is the host's doing.
/// (Counted a round at a time on the clock, this failed one run in four on
/// a machine with more to run than CPUs.)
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
            const BUDGET: Duration = Duration::from_millis(5);
            let (start, first_move) = (Instant::now(), m.trace().len());
            let (mut rounds, mut worked) = (0u32, Duration::ZERO);
            while rounds < 5 || worked < 5 * BUDGET {
                let (awake, before) = (fuzz_common::Awake::start(), fuzz_common::worked());
                let r = m.kernel.pump_for(BUDGET);
                let took = awake.elapsed();
                let round = fuzz_common::worked().saturating_sub(before);
                assert_eq!(
                    r.ok(),
                    Some(Pumped::Busy),
                    "{cfg:?}, spin {i}, round {rounds}"
                );
                assert!(took < Duration::from_secs(2), "{cfg:?}, spin {i}: {took:?}");
                rounds += 1;
                worked += round;
                assert!(
                    start.elapsed() < Duration::from_secs(600),
                    "{cfg:?}, spin {i}: {worked:?} of CPU in {rounds} rounds and ten minutes"
                );
            }
            // It did spin: the guest made moves all the while, more than
            // two for each budget the pumps had. (The slowest of these, the
            // fault an arm64 handler returns to, makes about thirty in a
            // debug build on an idle host, and a CPU shared with a busy
            // sibling does less in its time.)
            let moves = (m.trace().len() - first_move) as u128;
            assert!(
                moves * BUDGET.as_nanos() > 2 * worked.as_nanos(),
                "{cfg:?}, spin {i}: {moves} moves in {worked:?} of CPU, {rounds} rounds"
            );
        }
    }
}

/// The 64-bit Arm machine's tasks have pointer-authentication keys, as on
/// the software CPU, so the fuzzers reach the `prctl` options and `ptrace`
/// register sets that read and write them; the other machines' tasks have
/// none, and the options are EINVAL there.
#[test]
fn the_arm64_machine_has_pointer_authentication_keys() {
    const PR_PAC_RESET_KEYS: u64 = 54;
    const PR_PAC_SET_ENABLED_KEYS: u64 = 60;
    const PR_PAC_GET_ENABLED_KEYS: u64 = 61;
    let prctl = |cfg, option, a, b| sys(cfg, "Prctl", [option, a, b, 0, 0, 0]);
    let rets = took(
        A64,
        &[
            prctl(A64, PR_PAC_GET_ENABLED_KEYS, 0, 0),
            // Turn the data keys off, the first of them back on.
            prctl(A64, PR_PAC_SET_ENABLED_KEYS, 0xc, 0),
            prctl(A64, PR_PAC_SET_ENABLED_KEYS, 0x4, 0x4),
            prctl(A64, PR_PAC_GET_ENABLED_KEYS, 0, 0),
            prctl(A64, PR_PAC_RESET_KEYS, 0, 0),
            // A key there isn't, and one enabled outside the mask.
            prctl(A64, PR_PAC_RESET_KEYS, 0x20, 0),
            prctl(A64, PR_PAC_SET_ENABLED_KEYS, 0x1, 0x2),
        ],
    );
    assert_eq!(rets, [0xf, 0, 0, 0x7, 0, EINVAL, EINVAL]);
    assert_eq!(
        took(X64, &[prctl(X64, PR_PAC_GET_ENABLED_KEYS, 0, 0)]),
        [EINVAL]
    );
    // 172 is prctl in both 32-bit tables.
    for cfg in [I386, ARM32] {
        let get = Op::sys(0, 172, [PR_PAC_GET_ENABLED_KEYS, 0, 0, 0, 0, 0]);
        assert_eq!(took(cfg, &[get]), [EINVAL], "{cfg:?}");
    }
}

const ESPIPE: i64 = -29;

/// `readv`, `writev`, `preadv` and `pwritev` added the entry's offset to an
/// iovec array pointer at the top of the address space, and took any count.
/// (The positioned two look at the descriptor before the vector, as Linux's
/// `do_preadv` does: a stream has no position, `ESPIPE`.)
#[test]
fn vectored_io_takes_a_wild_iovec_array_and_refuses_a_huge_count() {
    for cfg in [X64, A64] {
        for name in ["Readv", "Writev", "Preadv", "Pwritev"] {
            // Standard input and output are there: the array is what is wrong.
            for fd in [0, 1] {
                let rets = took(cfg, &[sys(cfg, name, [fd, WILD, 7, 0, 0, 0])]);
                if name.starts_with('P') {
                    assert_eq!(rets, [ESPIPE], "{name}");
                    continue;
                }
                assert!(rets[0] == EFAULT || rets[0] == EBADF, "{name}: {rets:?}");
                let rets = took(cfg, &[sys(cfg, name, [fd, SCRATCH, 1025, 0, 0, 0])]);
                assert!(rets[0] == EINVAL || rets[0] == EBADF, "{name}: {rets:?}");
            }
            // And a file's, for all four.
            let rets = took(
                cfg,
                &[
                    sys(cfg, "Openat", [AT_FDCWD, SCRATCH, 0o102, 0o600, 0, 0])
                        .poke(SCRATCH, b"/tmp/v\0"),
                    sys(cfg, name, [3, WILD, 7, 0, 0, 0]),
                    sys(cfg, name, [3, SCRATCH, 1025, 0, 0, 0]),
                ],
            );
            assert_eq!(rets[1..], [EFAULT, EINVAL], "{name}: {rets:?}");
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

/// The largest length there is, which wraps when rounded up to a page.
const HUGE: u64 = u64::MAX;

/// `mmap` rounded a length within a page of 2^64 up to a page.
#[test]
fn mmap_answers_enomem_for_a_length_that_wraps() {
    for cfg in [X64, A64] {
        for len in [HUGE, HUGE - 4094, 0xffff_ffff_ffff_f001] {
            // Anonymous and private, then with every flag clear.
            let rets = took(cfg, &[sys(cfg, "Mmap", [0, len, 3, 0x22, u64::MAX, 0])]);
            assert_eq!(rets, [ENOMEM], "{len:#x}");
            let rets = took(cfg, &[sys(cfg, "Mmap", [0, len, 0, 0, 0, 0])]);
            assert!(rets[0] == ENOMEM || rets[0] == EINVAL, "{len:#x}: {rets:?}");
        }
    }
}

/// `munmap` rounded a length within a page of 2^64 up to a page.
#[test]
fn munmap_answers_einval_for_a_length_that_wraps() {
    for cfg in [X64, A64] {
        for len in [HUGE, 0xffff_ffff_ffff_ff81] {
            let rets = took(cfg, &[sys(cfg, "Munmap", [0, len, 0, 0, 0, 0])]);
            assert_eq!(rets, [EINVAL], "{len:#x}");
        }
    }
}

/// `mprotect` rounded a length within a page of 2^64 up to a page.
#[test]
fn mprotect_answers_enomem_for_a_length_that_wraps() {
    for cfg in [X64, A64, DEVICES] {
        for len in [HUGE - 1, 0xffff_ffff_ffff_ffc0, 0xffff_ffff_ffff_ff80] {
            let rets = took(cfg, &[sys(cfg, "Mprotect", [0, len, 0, 0, 0, 0])]);
            assert_eq!(rets, [ENOMEM], "{len:#x}");
        }
    }
}

/// `brk` rounded a break within a page of 2^64 up to a page.
#[test]
fn brk_refuses_a_break_at_the_top_of_the_address_space() {
    for cfg in [X64, A64] {
        let rets = took(
            cfg,
            &[
                sys(cfg, "Brk", [0; 6]),
                sys(cfg, "Brk", [HUGE, 0, 0, 0, 0, 0]),
                sys(cfg, "Brk", [HUGE - 4096, 0, 0, 0, 0, 0]),
            ],
        );
        // Refused: each answers the break there was.
        assert!(rets[0] > 0, "{rets:?}");
        assert_eq!(rets, [rets[0]; 3]);
    }
}

/// `mremap` rounded sizes within a page of 2^64 up to a page, and added a
/// huge old size to the old address.
#[test]
fn mremap_refuses_sizes_that_wrap() {
    for cfg in [X64, A64] {
        let at = SCRATCH + 0x1_5000;
        let rets = took(
            cfg,
            &[sys(
                cfg,
                "Mremap",
                [at, 0xffff_ffff_ffff_f000, 0x2000, 0, 0, 0],
            )],
        );
        assert_eq!(rets, [EFAULT]);
        let rets = took(cfg, &[sys(cfg, "Mremap", [at, 0x1000, HUGE, 1, 0, 0])]);
        assert_eq!(rets, [EINVAL]);
        // An old size that wraps is no old size, as Linux rounds it
        // (`do_mremap`): EINVAL on a private mapping, EFAULT on none.
        for old in [HUGE, 0] {
            assert_eq!(one(cfg, "Mremap", [at, old, 0x2000, 0, 0, 0]), EINVAL);
            assert_eq!(one(cfg, "Mremap", [HOLE, old, 0x2000, 0, 0, 0]), EFAULT);
        }
    }
}

/// `madvise` rounded the end of a range that reaches the top of the address
/// space up to a page.
#[test]
fn madvise_answers_einval_for_a_range_that_wraps() {
    for cfg in [X64, A64] {
        for (addr, len) in [
            (0x10f9_f000, 0xffff_ffff_ffff_f000),
            (0, HUGE),
            (0x1000, HUGE - 0x1000),
        ] {
            let rets = took(cfg, &[sys(cfg, "Madvise", [addr, len, 0, 0, 0, 0])]);
            assert_eq!(rets, [EINVAL], "{addr:#x}+{len:#x}");
        }
    }
}

/// `mseal` rounded a length within a page of 2^64 up to a page.
#[test]
fn mseal_answers_einval_for_a_length_that_wraps() {
    for cfg in [X64, A64] {
        let rets = took(cfg, &[sys(cfg, "Mseal", [0, HUGE - 1, 0, 0, 0, 0])]);
        assert_eq!(rets, [EINVAL]);
    }
}

/// `mbind` rounded a length within a page of 2^64 up to a page (the same
/// arithmetic as the calls above; found by reading them, not by a fuzzer
/// run).
#[test]
fn mbind_answers_einval_for_a_length_that_wraps() {
    for cfg in [X64, A64] {
        // MPOL_DEFAULT with no node mask.
        let rets = took(cfg, &[sys(cfg, "Mbind", [0, HUGE, 0, 0, 0, 0])]);
        assert_eq!(rets, [EINVAL]);
    }
}

/// `msync` rounded a length within a page of 2^64 up to a page, once there
/// was a shared file mapping to flush (found by reading it, like `mbind`).
#[test]
fn msync_answers_enomem_for_a_length_that_wraps() {
    for cfg in [X64, A64] {
        // A file, three pages of it mapped shared, then MS_ASYNC over a
        // range that wraps.
        let rets = took(
            cfg,
            &[
                sys(cfg, "Openat", [AT_FDCWD, SCRATCH, 0o102, 0o600, 0, 0])
                    .poke(SCRATCH, b"/tmp/m\0"),
                sys(cfg, "Ftruncate", [3, 0x3000, 0, 0, 0, 0]),
                sys(cfg, "Mmap", [0, 0x3000, 3, 1, 3, 0]),
                sys(cfg, "Msync", [0, HUGE, 1, 0, 0, 0]),
            ],
        );
        assert_eq!(rets[..2], [3, 0], "{rets:?}");
        assert!(rets[2] > 0, "the shared mapping: {rets:?}");
        assert_eq!(rets[3], ENOMEM, "msync: {rets:?}");
    }
}

/// One call on a fresh machine: what it returned.
fn one(cfg: Config, name: &str, args: [u64; 6]) -> i64 {
    took(cfg, &[sys(cfg, name, args)])[0]
}

/// Addresses in the last bytes of the address space: where a second field's
/// address, computed before the first was found unreadable, overflowed.
const TOP: [u64; 3] = [WILD, 0xffff_ffff_ffff_fffe, HUGE];

/// `mprotect` and `munmap` of ranges no address space holds. As Linux: an
/// address off a page boundary is EINVAL for both, a `mprotect` range that
/// wraps is ENOMEM, and a `munmap` length that reaches past the end of the
/// address space is EINVAL. (The page arithmetic under them overflowed.)
#[test]
fn mprotect_and_munmap_refuse_ranges_past_the_address_space() {
    for cfg in [X64, A64] {
        // The fuzzer's three.
        assert_eq!(one(cfg, "Mprotect", [HUGE, 0x7f, 3, 0, 0, 0]), EINVAL);
        assert_eq!(
            one(
                cfg,
                "Mprotect",
                [0x7fff_ffff_ffff_ffff, 0xb309_0408_c9d8_242c, 0, 0, 0, 0]
            ),
            EINVAL
        );
        assert_eq!(
            one(
                cfg,
                "Munmap",
                [0xff_ff6f_e000, 0xffff_ffff_0000_0001, 0, 0, 0, 0]
            ),
            EINVAL
        );
        // Aligned, and past the top.
        assert_eq!(
            one(
                cfg,
                "Mprotect",
                [0x7fff_ffff_ffff_f000, 0xb309_0408_c9d8_2000, 0, 0, 0, 0]
            ),
            ENOMEM
        );
        assert_eq!(
            one(cfg, "Mprotect", [HUGE & !0xfff, 0x1000, 3, 0, 0, 0]),
            ENOMEM
        );
        assert_eq!(
            one(cfg, "Mprotect", [SCRATCH, HUGE & !0xfff, 3, 0, 0, 0]),
            ENOMEM
        );
        assert_eq!(
            one(cfg, "Munmap", [HUGE & !0xfff, 0x1000, 0, 0, 0, 0]),
            EINVAL
        );
        assert_eq!(
            one(cfg, "Munmap", [SCRATCH, HUGE & !0xfff, 0, 0, 0, 0]),
            EINVAL
        );
        // Off a page boundary.
        assert_eq!(
            one(cfg, "Mprotect", [SCRATCH + 1, 0x1000, 3, 0, 0, 0]),
            EINVAL
        );
        assert_eq!(one(cfg, "Mprotect", [SCRATCH + 1, 0, 3, 0, 0, 0]), EINVAL);
        assert_eq!(
            one(cfg, "Munmap", [SCRATCH + 1, 0x1000, 0, 0, 0, 0]),
            EINVAL
        );
        // (What they are for still works: a page of the scratch area.)
        assert_eq!(one(cfg, "Mprotect", [SCRATCH, 1, 1, 0, 0, 0]), 0);
        assert_eq!(one(cfg, "Munmap", [SCRATCH, 1, 0, 0, 0, 0]), 0);
    }
}

/// `MAP_32BIT` with a hint at the top of the address space added the length
/// to it (`syscalls_aarch64` seed 0x18f3f2af5294b8c6): a hint that doesn't
/// fit is no hint, and the mapping goes in the window.
#[test]
fn a_32_bit_mapping_takes_a_hint_at_the_top_of_the_address_space() {
    // MAP_PRIVATE | MAP_ANONYMOUS | MAP_32BIT.
    for hint in TOP {
        let at = one(X64, "Mmap", [hint, 0x20_1000, 3, 0x62, u64::MAX, 0]);
        assert!(
            (0x4000_0000..0x8000_0000).contains(&at),
            "{hint:#x}: {at:#x}"
        );
    }
}

/// What a task that dies of `SIGSEGV` exits with.
const KILLED_BY_SIGSEGV: i32 = 128 + 11;

/// A 32-bit `sigreturn` whose frame can't be read raised `SIGSEGV` as an
/// ordinary pending signal: a task that ignored it went on after a return
/// that had restored nothing (and, landing on the same call, for good: the
/// fuzzer's case never ended, `syscalls_i386` seed 0x6e6978766f70). Linux
/// forces the signal (`signal_fault`, `force_sig`), which neither ignoring
/// nor blocking survives.
#[test]
fn a_32_bit_sigreturn_without_a_frame_kills_a_task_that_ignores_sigsegv() {
    // In the i386 table: 48 signal, 126 sigprocmask, 119 sigreturn, 173
    // rt_sigreturn.
    for sigreturn in [119, 173] {
        // Ignored: signal(SIGSEGV, SIG_IGN).
        let ignored = ran(
            I386,
            &[
                Op::sys(0, 48, [11, 1, 0, 0, 0, 0]),
                Op::sys(0, sigreturn, [0; 6]).sp(HOLE + 0x4000),
            ],
        );
        assert_eq!(ignored.exited, Some(KILLED_BY_SIGSEGV), "{ignored:?}");
        // Blocked: sigprocmask(SIG_BLOCK, {SIGSEGV}).
        let blocked = ran(
            I386,
            &[
                Op::sys(0, 126, [0, SCRATCH, 0, 0, 0, 0])
                    .poke(SCRATCH, &(1u32 << 10).to_le_bytes()),
                Op::sys(0, sigreturn, [0; 6]).sp(HOLE + 0x4000),
            ],
        );
        assert_eq!(blocked.exited, Some(KILLED_BY_SIGSEGV), "{blocked:?}");
        // And through `int $0x80` from a 64-bit task.
        let compat = ran(
            X64,
            &[
                sys(X64, "RtSigaction", [11, SCRATCH, 0, 8, 0, 0]).poke(
                    SCRATCH,
                    &[1u64.to_le_bytes(), [0; 8], [0; 8], [0; 8]].concat(),
                ),
                Op::sys(0, sigreturn, [0; 6]).sp(HOLE + 0x4000).compat(),
            ],
        );
        assert_eq!(compat.exited, Some(KILLED_BY_SIGSEGV), "{compat:?}");
    }
}

/// A `timespec`, `timeval` or `rlimit` there is EFAULT. Its two words were
/// read at `ptr` and at `ptr + 8`, and the sum overflowed (`clock_settime`,
/// `nanosleep`, `futex`, `timer_settime`, `semtimedop`, `utimensat`,
/// `utime`, `select`: twelve places the fuzzer came upon one by one).
#[test]
fn a_time_at_the_top_of_the_address_space_is_efault() {
    for p in TOP {
        for (name, args) in [
            ("ClockSettime", [0, p, 0, 0, 0, 0]),
            ("Nanosleep", [p, 0, 0, 0, 0, 0]),
            // CLOCK_MONOTONIC, and a CPU clock's own path.
            ("ClockNanosleep", [1, 0, p, 0, 0, 0]),
            ("ClockNanosleep", [2, 0, p, 0, 0, 0]),
            // FUTEX_WAIT on a readable word.
            ("Futex", [SCRATCH, 0, 0, p, 0, 0]),
            ("TimerSettime", [0, 0, p, 0, 0, 0]),
            // (Its `it_value`, 16 bytes in, is what doesn't fit.)
            ("TimerSettime", [0, 0, p - 16, 0, 0, 0]),
            ("Semtimedop", [0, SCRATCH, 1, p, 0, 0]),
            ("RtSigtimedwait", [SCRATCH, 0, p, 8, 0, 0]),
            ("Ppoll", [0, 0, p, 0, 0, 0]),
            ("Pselect6", [0, 0, 0, 0, p, 0]),
            ("EpollPwait2", [0, SCRATCH, 1, p, 0, 0]),
            ("Utimensat", [0, 0, p, 0, 0, 0]),
            // RLIMIT_NOFILE.
            ("Prlimit64", [0, 7, p, 0, 0, 0]),
        ] {
            for cfg in [X64, A64] {
                assert_eq!(one(cfg, name, args), EFAULT, "{name} {args:x?}");
            }
        }
        for (name, args) in [
            ("Select", [0, 0, 0, 0, p, 0]),
            ("Utime", [0, p, 0, 0, 0, 0]),
            ("Utimes", [0, p, 0, 0, 0, 0]),
            ("Futimesat", [0, 0, p, 0, 0, 0]),
            ("Setrlimit", [7, p, 0, 0, 0, 0]),
        ] {
            assert_eq!(one(X64, name, args), EFAULT, "{name} {args:x?}");
        }
    }
    // And the range `cachestat` is asked about, on a file.
    for cfg in [X64, A64] {
        let r = took(
            cfg,
            &[
                sys(cfg, "Openat", [AT_FDCWD, SCRATCH, 0x42, 0o600, 0, 0])
                    .poke(SCRATCH, b"/tmp/f\0"),
                sys(
                    cfg,
                    "Cachestat",
                    [3, 0xffff_ffff_ffff_fff8, SCRATCH, 0, 0, 0],
                ),
            ],
        );
        assert_eq!(r, [3, EFAULT]);
    }
}

/// A `struct msghdr` at `at`: its `msg_iov` and `msg_iovlen`, nothing else.
fn msghdr(op: Op, at: u64, iov: u64, iovlen: u64) -> Op {
    let mut hdr = [0u8; 56];
    hdr[16..24].copy_from_slice(&iov.to_le_bytes());
    hdr[24..32].copy_from_slice(&iovlen.to_le_bytes());
    op.poke(at, &hdr)
}

/// The vector of a message at the top of the address space is EFAULT
/// (`sendmsg` and `recvmsg` read each entry's two words at once), lengths
/// that are negative are EINVAL where their sum overflowed (`recvmsg`), and
/// the walk of a `sendmmsg` array that can't be read, for the names its
/// messages go to, stops there.
#[test]
fn a_message_takes_a_wild_vector_and_lengths_that_overflow() {
    for cfg in [X64, A64] {
        // socketpair(AF_UNIX, SOCK_DGRAM): descriptors 3 and 4.
        let pair = || sys(cfg, "Socketpair", [1, 2, 0, SCRATCH + 0x800, 0, 0]);
        let at = SCRATCH + 0x100;
        for iov in [0xffff_ffff_ffff_fffe, HUGE, WILD] {
            for name in ["Sendmsg", "Recvmsg"] {
                let r = took(
                    cfg,
                    &[
                        pair(),
                        msghdr(sys(cfg, name, [3, at, 0x40, 0, 0, 0]), at, iov, 2),
                    ],
                );
                assert_eq!(r, [0, EFAULT], "{name} {iov:#x}");
            }
        }
        // Two entries of 2^63 and more bytes each.
        let lens = [SCRATCH, HUGE, SCRATCH, HUGE]
            .map(u64::to_le_bytes)
            .concat();
        let r = took(
            cfg,
            &[
                pair(),
                msghdr(
                    sys(cfg, "Recvmsg", [3, at, 0x40, 0, 0, 0]),
                    at,
                    SCRATCH + 0x200,
                    2,
                )
                .poke(SCRATCH + 0x200, &lens),
            ],
        );
        assert_eq!(r, [0, EINVAL]);
        // The fuzzer's: an array of five, 63 bytes from the top.
        assert_eq!(
            took(
                cfg,
                &[
                    pair(),
                    sys(cfg, "Sendmmsg", [3, 0xffff_ffff_ffff_ffc1, 5, 0, 0, 0])
                ]
            ),
            [0, EFAULT]
        );
        // And the vectors of `process_vm_readv`.
        assert_eq!(one(cfg, "ProcessVmReadv", [0, WILD, 6, 0, 0, 0]), EFAULT);
    }
}

/// Small structures whose second field was read at an address computed
/// whether or not the first could be: EFAULT at the top of the address
/// space, each of them.
#[test]
fn a_structure_at_the_top_of_the_address_space_is_efault() {
    for cfg in [X64, A64] {
        // capset's header: { version, pid }.
        assert_eq!(one(cfg, "Capset", [HUGE, 0, 0, 0, 0, 0]), EFAULT);
        assert_eq!(one(cfg, "Capget", [HUGE - 2, 0, 0, 0, 0, 0]), EFAULT);
        // F_SETOWN_EX's { type, pid }.
        assert_eq!(one(cfg, "Fcntl", [0, 15, HUGE - 3, 0, 0, 0]), EFAULT);
        // A seccomp filter program's { len, filter }.
        assert_eq!(one(cfg, "Seccomp", [1, 0, WILD, 0, 0, 0]), EFAULT);
        // mq_open's attributes, with O_CREAT.
        let r = took(
            cfg,
            &[sys(cfg, "MqOpen", [SCRATCH, 0x40, 0o600, WILD, 0, 0]).poke(SCRATCH, b"q\0")],
        );
        assert_eq!(r, [EFAULT]);
        // SIOCGIFCONF's { len, buf }, on a socket (descriptor 3).
        let r = took(
            cfg,
            &[
                sys(cfg, "Socket", [2, 2, 0, 0, 0, 0]),
                sys(cfg, "Ioctl", [3, 0x8912, WILD, 0, 0, 0]),
            ],
        );
        assert_eq!(r, [3, EFAULT]);
        // The siginfo pidfd_send_signal is given, on a pidfd of the caller.
        let r = took(
            cfg,
            &[
                sys(cfg, "PidfdOpen", [1, 0, 0, 0, 0, 0]),
                sys(cfg, "PidfdSendSignal", [3, 0, WILD, 0, 0, 0]),
            ],
        );
        assert_eq!(r, [3, EFAULT]);
        // move_pages: the pages asked about, and the nodes they should go to
        // (which read as "node 0" when they couldn't be read).
        assert_eq!(one(cfg, "MovePages", [0, 4, WILD, 0, SCRATCH, 0]), EFAULT);
        assert_eq!(
            one(
                cfg,
                "MovePages",
                [0, 4, SCRATCH, 0xffff_ffff_ffff_fff8, SCRATCH, 0]
            ),
            EFAULT
        );
    }
}

/// OPEN: what the kernel keeps for each page of an address space (five
/// tables, in chunks of 16 MiB of address space, shared while a whole chunk
/// is alike) is host memory charged to no limit. A page mapped in every
/// 16 MiB makes every chunk its own: 20 KiB of host memory for each 4 KiB
/// mapping that costs the guest nothing until it is touched, about 1.3 GiB
/// for a whole address space, and for each process that makes one. It
/// should stop at the VM's kernel-memory limit (64 MiB on this machine)
/// with ENOMEM, as Linux's page tables stop at a memory cgroup's; here
/// every one of them is mapped (and there is no `vm.max_map_count` to stop
/// at 65530 of them either).
#[test]
#[ignore = "per-page tables are charged to no limit"]
fn a_page_in_every_chunk_of_the_address_space_stops_at_the_kernel_memory_limit() {
    const ENOMEM: i64 = -12;
    let cfg = X64;
    // MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED | MAP_NORESERVE, 40000 times.
    let ops: Vec<Op> = (0..40_000u64)
        .map(|i| {
            sys(
                cfg,
                "Mmap",
                [RESERVED + (i << 24), 0x1000, 3, 0x4032, HUGE, 0],
            )
        })
        .collect();
    let rets = took(cfg, &ops);
    assert!(rets.contains(&ENOMEM), "every one of them was mapped");
}

/// `fcntl(F_SETOWN)` with the one process group that has no number is
/// `EINVAL` (`f_setown`: "avoid overflow below"), on every table
/// (`syscalls_i386` seed 0x18f400b7acc98518: negating it overflowed).
#[test]
fn f_setown_refuses_the_group_that_has_no_number() {
    const F_SETOWN: u64 = 8;
    for cfg in [X64, A64] {
        let r = one(cfg, "Fcntl", [0, F_SETOWN, 0x8000_0000, 0, 0, 0]);
        assert_eq!(r, EINVAL, "{cfg:?}");
        let r = one(cfg, "Fcntl", [0, F_SETOWN, 0xffff_fffe, 0, 0, 0]);
        assert_eq!(r, 0, "{cfg:?}");
    }
    // i386's fcntl, and ARM's.
    for (cfg, nr) in [(I386, 55), (ARM32, 55)] {
        let op = Op::sys(0, nr, [0, F_SETOWN, 0x8000_0000, 0, 0, 0]);
        let op = if cfg.arch == Arch::X86_64 {
            op.compat()
        } else {
            op
        };
        assert_eq!(took(cfg, &[op]), [EINVAL], "{cfg:?}");
    }
}

/// A multicast group named by a `group_req` in the last bytes of the
/// address space is `EFAULT` (`syscalls_with_devices` seed
/// 0x18f400b7acf05b0c: the address of its family, eight bytes in, overflowed).
#[test]
fn a_group_request_at_the_top_of_the_address_space_is_efault() {
    const MCAST_JOIN_GROUP: u64 = 42;
    for cfg in [X64, A64] {
        for (domain, level) in [(2, 0), (10, 41)] {
            for at in TOP {
                let rets = took(
                    cfg,
                    &[
                        sys(cfg, "Socket", [domain, 2, 0, 0, 0, 0]),
                        sys(cfg, "Setsockopt", [3, level, MCAST_JOIN_GROUP, at, 136, 0]),
                    ],
                );
                assert_eq!(rets, [3, EFAULT], "{cfg:?} {domain} {at:#x}");
            }
        }
    }
}

/// `getrandom` answers what it wrote before a page it can't write, `EFAULT`
/// only with nothing written or a buffer outside the address space
/// (`get_random_bytes_user`: `ret ? ret : -EFAULT`). All of it was made in
/// host memory first, 32 MiB a call, and a fault part-way was `EFAULT`.
#[test]
fn getrandom_answers_what_it_wrote_before_a_hole() {
    for cfg in [X64, A64] {
        // One page of its own, with nothing after it.
        let page = 0x6000_0000u64;
        let map = sys(cfg, "Mmap", [page, 0x2000, 3, 0x32, HUGE, 0]);
        let cut = sys(cfg, "Munmap", [page + 0x1000, 0x1000, 0, 0, 0, 0]);
        let rets = took(
            cfg,
            &[
                map,
                cut,
                sys(cfg, "Getrandom", [page + 0x1000 - 100, 300, 0, 0, 0, 0]),
                sys(cfg, "Getrandom", [page + 0x1000, 16, 0, 0, 0, 0]),
                sys(cfg, "Getrandom", [WILD, 16, 0, 0, 0, 0]),
                sys(cfg, "Getrandom", [page, 0, 0, 0, 0, 0]),
                // More than a piece of it, over the scratch pages and on
                // into what follows them or not: what was written.
                sys(cfg, "Getrandom", [SCRATCH, SCRATCH_LEN, 0, 0, 0, 0]),
            ],
        );
        assert_eq!(rets[0], page as i64, "{cfg:?}");
        assert_eq!(rets[1..6], [0, 100, EFAULT, EFAULT, 0], "{cfg:?}");
        assert_eq!(rets[6], SCRATCH_LEN as i64, "{cfg:?}");
    }
}

/// `process_vm_readv` and `process_vm_writev` move at most `MAX_RW_COUNT`
/// a call, the local vector being imported as any I/O's is (`import_iovec`
/// in mm/process_vm_access.c): a length below zero is `EINVAL`, a segment
/// outside the address space `EFAULT`. A call copied what its vectors
/// said, a page at a time: of a reservation, as long as the guest cared
/// to make it.
#[test]
fn process_vm_calls_move_no_more_than_a_read_does() {
    const MAX_RW_COUNT: i64 = 0x7fff_f000;
    for cfg in [X64, A64] {
        // A reservation to read zeros from, nothing of it touched, and two
        // megabytes to read them into, 1024 times over: 2 GiB in all.
        let (from, len) = (RESERVED, 64 * GIGABYTE);
        let (to, piece) = (0x6000_0000u64, 2u64 << 20);
        let local: Vec<u8> = (0..1024)
            .flat_map(|_| [to, piece])
            .flat_map(u64::to_le_bytes)
            .collect();
        let remote = [from, len].map(u64::to_le_bytes).concat();
        let (lv, rv) = (SCRATCH + 0x1000, SCRATCH);
        let rets = took(
            cfg,
            &[
                sys(cfg, "Mmap", [from, len, 3, 0x4032, HUGE, 0]),
                sys(cfg, "Mmap", [to, piece, 3, 0x32, HUGE, 0]),
                sys(cfg, "ProcessVmReadv", [1, lv, 1024, rv, 1, 0])
                    .poke(rv, &remote)
                    .poke(lv, &local),
                sys(cfg, "ProcessVmReadv", [1, lv, 1, rv, 1, 0])
                    .poke(lv, &[WILD, 16].map(u64::to_le_bytes).concat()),
                sys(cfg, "ProcessVmWritev", [1, lv, 1, rv, 1, 0])
                    .poke(lv, &[to, HUGE].map(u64::to_le_bytes).concat()),
            ],
        );
        assert_eq!(rets[2..], [MAX_RW_COUNT, EFAULT, EINVAL], "{cfg:?}");
    }
}

/// `rt_sigreturn` with a stack pointer whose frame can't be read: one that
/// wraps round the top of the address space, one in a hole, one off its
/// alignment. The frame was taken for zeros, and the task went on from
/// address 0 with every register cleared; Linux forces `SIGSEGV`
/// (`signal_fault`, `arm64_notify_segfault`), which neither ignoring nor
/// blocking survives.
#[test]
fn rt_sigreturn_without_a_frame_is_a_forced_sigsegv() {
    for cfg in [X64, A64] {
        for sp in [HUGE, HUGE - 0x80, HUGE - 0x130, HUGE - 0x1100, 8, HOLE] {
            let r = ran(cfg, &[sys(cfg, "RtSigreturn", [0; 6]).sp(sp)]);
            assert_eq!(r.exited, Some(KILLED_BY_SIGSEGV), "{sp:#x}");
        }
        // Ignored: rt_sigaction(SIGSEGV, {SIG_IGN}).
        let ignore = sys(cfg, "RtSigaction", [11, SCRATCH, 0, 8, 0, 0]).poke(
            SCRATCH,
            &[1u64.to_le_bytes(), [0; 8], [0; 8], [0; 8]].concat(),
        );
        let r = ran(cfg, &[ignore, sys(cfg, "RtSigreturn", [0; 6]).sp(HOLE)]);
        assert_eq!(r.exited, Some(KILLED_BY_SIGSEGV), "ignored: {r:?}");
        // Blocked: rt_sigprocmask(SIG_BLOCK, {SIGSEGV}).
        let block = sys(cfg, "RtSigprocmask", [0, SCRATCH, 0, 8, 0, 0])
            .poke(SCRATCH, &(1u64 << 10).to_le_bytes());
        let r = ran(cfg, &[block, sys(cfg, "RtSigreturn", [0; 6]).sp(HOLE)]);
        assert_eq!(r.exited, Some(KILLED_BY_SIGSEGV), "blocked: {r:?}");
        // A frame that can be read and holds nothing: zeros are registers
        // like any others on x86-64 (the return is taken, to address 0),
        // and on arm64 a frame with no `fpsimd_context` is no frame
        // (`restore_sigframe`'s EINVAL).
        let zeros = ran(cfg, &[sys(cfg, "RtSigreturn", [0; 6]).sp(SCRATCH + 0x1000)]);
        let want = if cfg.arch == Arch::Aarch64 {
            KILLED_BY_SIGSEGV
        } else {
            0
        };
        assert_eq!(zeros.exited, Some(want), "{zeros:?}");
    }
    // An arm64 stack pointer is 16-aligned, or it is no frame's.
    let r = ran(A64, &[sys(A64, "RtSigreturn", [0; 6]).sp(SCRATCH + 0x1008)]);
    assert_eq!(r.exited, Some(KILLED_BY_SIGSEGV), "{r:?}");
}

const E2BIG: i64 = -7;

/// `clone3` read its arguments field by field and took what it couldn't read
/// for zeros: with an unreadable `clone_args` it was a `fork` (and at the top
/// of the address space the field addresses overflowed). EFAULT, and E2BIG
/// for a size over a page, as `copy_clone_args_from_user` answers.
#[test]
fn clone3_answers_efault_for_arguments_it_cannot_read() {
    for cfg in [X64, A64] {
        for at in [0xffff_ffff_ffff_fff7, WILD, HOLE, 0] {
            assert_eq!(one(cfg, "Clone3", [at, 64, 0, 0, 0, 0]), EFAULT, "{at:#x}");
        }
        assert_eq!(one(cfg, "Clone3", [SCRATCH, 4097, 0, 0, 0, 0]), E2BIG);
        assert_eq!(one(cfg, "Clone3", [SCRATCH, 63, 0, 0, 0, 0]), EINVAL);
        // (And it still forks: the child is task 1, PID 2.)
        let r = took(
            cfg,
            &[sys(cfg, "Clone3", [SCRATCH, 64, 0, 0, 0, 0]).poke(SCRATCH, &[0; 88])],
        );
        assert!(r.contains(&2), "{r:?}");
    }
}

/// `setitimer` with the largest `tv_sec` there is: the time saturates, as
/// Linux's does (`timeval_valid` allows it), where adding the microseconds
/// overflowed.
#[test]
fn setitimer_takes_the_largest_time() {
    for cfg in [X64, A64] {
        // { it_interval, it_value }: a second value of i64::MAX seconds and
        // 999999 microseconds.
        let it = [0, 0, i64::MAX as u64, 999_999]
            .map(u64::to_le_bytes)
            .concat();
        for which in 0..3 {
            let r = took(
                cfg,
                &[
                    sys(cfg, "Setitimer", [which, SCRATCH, 0, 0, 0, 0]).poke(SCRATCH, &it),
                    sys(cfg, "Getitimer", [which, SCRATCH + 0x100, 0, 0, 0, 0]),
                ],
            );
            assert_eq!(r, [0, 0], "which {which}");
        }
    }
}

/// A lock whose negative length runs to before `i64::MIN` from its start:
/// EINVAL (`flock64_to_posix_lock`: a start below 0), where the sum
/// overflowed.
#[test]
fn a_lock_range_that_starts_before_the_file_is_einval() {
    for cfg in [X64, A64] {
        // struct flock { l_type = F_WRLCK, l_whence = SEEK_SET, l_start,
        // l_len, l_pid }.
        let flock = |start: i64, len: i64| {
            let mut b = vec![1, 0, 0, 0, 0, 0, 0, 0];
            b.extend_from_slice(&start.to_le_bytes());
            b.extend_from_slice(&len.to_le_bytes());
            b.extend_from_slice(&[0; 8]);
            b
        };
        let open = || {
            sys(cfg, "Openat", [AT_FDCWD, SCRATCH, 0x42, 0o600, 0, 0]).poke(SCRATCH, b"/tmp/f\0")
        };
        for (start, len) in [(-2, i64::MIN), (0, i64::MIN), (5, -6), (-1, 1)] {
            for cmd in [5, 6, 37] {
                // F_GETLK, F_SETLK, F_OFD_SETLK.
                let r = took(
                    cfg,
                    &[
                        open(),
                        sys(cfg, "Fcntl", [3, cmd, SCRATCH + 0x100, 0, 0, 0])
                            .poke(SCRATCH + 0x100, &flock(start, len)),
                    ],
                );
                assert_eq!(r, [3, EINVAL], "{start} {len} cmd {cmd}");
            }
        }
        // (One that ends where it starts from is fine: the 5 bytes before 5.)
        let r = took(
            cfg,
            &[
                open(),
                sys(cfg, "Fcntl", [3, 6, SCRATCH + 0x100, 0, 0, 0])
                    .poke(SCRATCH + 0x100, &flock(5, -5)),
            ],
        );
        assert_eq!(r, [3, 0]);
    }
}

/// `lseek` from the end of a file, or from a position, to past `i64::MAX`:
/// EINVAL (Linux's `vfs_setpos`), where the sum overflowed.
#[test]
fn lseek_answers_einval_for_a_position_that_overflows() {
    for cfg in [X64, A64] {
        // A file of 16 bytes (descriptor 3) and a directory (4).
        let r = took(
            cfg,
            &[
                sys(cfg, "Openat", [AT_FDCWD, SCRATCH, 0x42, 0o600, 0, 0])
                    .poke(SCRATCH, b"/tmp/f\0"),
                sys(
                    cfg,
                    "Openat",
                    [AT_FDCWD, SCRATCH + 0x40, 0o200_000, 0, 0, 0],
                )
                .poke(SCRATCH + 0x40, b"/tmp\0"),
                sys(cfg, "Write", [3, SCRATCH + 0x100, 16, 0, 0, 0]),
                // SEEK_END, SEEK_CUR (the position is 16), SEEK_SET.
                sys(cfg, "Lseek", [3, 0x7fff_ffff_ffff_fff0, 2, 0, 0, 0]),
                sys(cfg, "Lseek", [3, i64::MAX as u64, 1, 0, 0, 0]),
                sys(cfg, "Lseek", [3, i64::MAX as u64, 0, 0, 0, 0]),
                sys(cfg, "Lseek", [3, 1, 1, 0, 0, 0]),
                sys(cfg, "Lseek", [3, 0, 0, 0, 0, 0]),
                // The directory's cursor.
                sys(cfg, "Lseek", [4, 1, 0, 0, 0, 0]),
                sys(cfg, "Lseek", [4, i64::MAX as u64, 1, 0, 0, 0]),
            ],
        );
        assert_eq!(
            r,
            [3, 4, 16, EINVAL, EINVAL, i64::MAX, EINVAL, 0, 1, EINVAL]
        );
    }
}

/// `munmap` of nearly all of the address space, which is one call a guest
/// may make. It took the host a page of the range at a time (most of a
/// minute in a debug build, with the kernel's lock held) and a gigabyte of
/// page tables' bookkeeping that no limit counts; it costs what is mapped.
/// (The memory is checked where it can be measured alone, in
/// `vcpu::mem`'s `unmap_of_the_whole_address_space_writes_no_tables`.)
#[test]
fn munmap_of_the_whole_address_space_is_quick() {
    for cfg in [X64, A64] {
        // (The time this thread waited for a CPU left out, as in every
        // bound of this kind here: on the clock alone it is the host's
        // load that is measured.)
        let t0 = fuzz_common::Awake::start();
        // The fuzzer's call (x86_64, seed 0x6e6978766d30).
        assert_eq!(one(cfg, "Munmap", [0, 0xff_ff6f_f000, 0, 0, 0, 0]), 0);
        let took = t0.elapsed();
        assert!(took < std::time::Duration::from_secs(5), "{took:?}");
    }
}

/// `Kernel::pump` has no time budget, and a vcpu may have no timer to
/// interrupt it (these don't; neither does one on wasm32 or with
/// `NIXVM_QUANTUM_MS=0`). What ends a task's slice then is the kernel's own
/// count, which took system calls only: a task that did nothing but fault,
/// its handler run each time, kept the slice for good, and the VM's time
/// limit, which the scheduler enforces between slices, never came.
#[test]
fn a_wall_time_limit_ends_a_guest_that_spins_without_a_timer() {
    use nixvm::kernel::Pumped;
    use nixvm::vcpu::Exit;
    use std::time::{Duration, Instant};
    /// What a task killed by the limit (`SIGKILL`) exits with.
    const KILLED: i32 = 128 + 9;
    for cfg in [X64, A64] {
        let getpid = if cfg.arch == Arch::X86_64 { 39 } else { 172 };
        // SIGSEGV's handler: SA_SIGINFO | SA_NODEFER (and SA_RESTORER).
        let (handler, restorer) = (0x40_0800u64, 0x40_0a00u64);
        let act = match cfg.arch {
            Arch::X86_64 => [handler, 0x4400_0004, restorer, 0]
                .map(u64::to_le_bytes)
                .concat(),
            Arch::Aarch64 => [handler, 0x4000_0004, 0].map(u64::to_le_bytes).concat(),
        };
        let fault = Exit::MemFault {
            addr: HOLE,
            write: true,
        };
        let spins = [
            (None, Op::sys(0, getpid, [0; 6])),
            (None, Op::leave(0, Exit::Interrupted)),
            (
                Some(sys(cfg, "RtSigaction", [11, SCRATCH, 0, 8, 0, 0]).poke(SCRATCH, &act)),
                Op::leave(0, fault).sp(SCRATCH + 0x1_0000),
            ),
        ];
        for (i, (first, spin)) in spins.into_iter().enumerate() {
            // On a thread of its own, and without the watchdog: a pump that
            // doesn't return fails this test, not the whole run.
            let (tx, rx) = std::sync::mpsc::channel();
            std::thread::spawn(move || {
                let cfg = Config {
                    budget: u64::MAX,
                    ..cfg
                };
                let tick = Arc::new(AtomicU64::new(0));
                let mut m = Machine::new(cfg, Box::new(Spin(first, spin)), tick);
                m.kernel.set_limits(nixvm::limits::Limits {
                    kernel_memory: 64 << 20,
                    tasks: 48,
                    open_files: 512,
                    disk_bytes: 16 << 20,
                    cpu_time: None,
                    wall_time: Some(Duration::from_millis(200)),
                });
                let t0 = Instant::now();
                let r = m.kernel.pump();
                let _ = tx.send((r.ok(), t0.elapsed()));
            });
            // (Long enough for a host with more to run than CPUs: what
            // fails here doesn't return at all.)
            let (r, took) = rx
                .recv_timeout(Duration::from_secs(300))
                .unwrap_or_else(|_| panic!("{cfg:?}, spin {i}: pump didn't return"));
            assert_eq!(r, Some(Pumped::Exited(KILLED)), "{cfg:?}, spin {i}");
            assert!(
                took >= Duration::from_millis(200),
                "{cfg:?}, spin {i}: {took:?}"
            );
        }
    }
}

/// A signal for a 32-bit task whose stack pointer is below the size of a
/// frame subtracted past zero (`syscalls_i386` seed 0x18f3f2af5294b82e).
/// The pointer is 32 bits wide and wraps to the top of the 4 GiB: the
/// frame goes there if that is the task's to write (the top of its stack
/// is, here; on Linux the last pages are nobody's), or the task dies of
/// `SIGSEGV`.
#[test]
fn a_32_bit_signal_frame_under_a_stack_pointer_near_zero_wraps() {
    // i386: 174 rt_sigaction, 37 kill. The handler of SIGUSR1, with
    // SA_SIGINFO and without.
    for flags in [4u32, 0] {
        let act = [0x40_0800, flags, 0, 0, 0].map(u32::to_le_bytes).concat();
        for sp in [0, 8, 0x200] {
            let r = ran(
                I386,
                &[
                    Op::sys(0, 174, [10, SCRATCH, 0, 8, 0, 0]).poke(SCRATCH, &act),
                    Op::sys(0, 37, [0, 10, 0, 0, 0, 0]).sp(sp),
                ],
            );
            assert_eq!(r.rets, [0, 0], "{sp:#x}");
            assert!(
                matches!(r.exited, Some(0 | KILLED_BY_SIGSEGV)),
                "{sp:#x}: {r:?}"
            );
        }
    }
}

/// A control message whose length runs past the buffer, after one that
/// doesn't, was added to its offset (`syscalls_aarch64` seed
/// 0x18f3f2af52948808).
#[test]
fn a_control_message_longer_than_its_buffer_ends_the_parse() {
    let ctl = [16u64, 0, u64::MAX, 0].map(u64::to_le_bytes).concat();
    let hdr = [0, 0, 0, 0, SCRATCH + 0x100, 32, 0]
        .map(u64::to_le_bytes)
        .concat();
    for cfg in [X64, A64] {
        let call = sys(cfg, "Sendmsg", [0, SCRATCH, 0, 0, 0, 0])
            .poke(SCRATCH, &hdr)
            .poke(SCRATCH + 0x100, &ctl);
        let rets = took(cfg, &[call]);
        assert!(rets[0] < 0, "{rets:?}");
    }
}

/// `posix_fadvise(POSIX_FADV_DONTNEED)` added the length to the offset
/// (`syscalls_aarch64` seed 0x18f3f2af5294b8c1). Linux refuses a length
/// below zero, and takes a range that wraps as one to the end of the file.
#[test]
fn fadvise_refuses_a_negative_length_and_takes_a_range_that_wraps() {
    for cfg in [X64, A64] {
        let rets = took(
            cfg,
            &[
                sys(cfg, "Openat", [AT_FDCWD, SCRATCH, 0x42, 0o600, 0, 0])
                    .poke(SCRATCH, b"/tmp/f\0"),
                sys(
                    cfg,
                    "Fadvise64",
                    [3, 0x10b9, 0xffff_ffff_ffff_f000, 4, 0, 0],
                ),
                sys(
                    cfg,
                    "Fadvise64",
                    [3, 0xffff_ffff_ffff_f000, 0x2000, 4, 0, 0],
                ),
                sys(cfg, "Fadvise64", [3, 0, 0x7fff_ffff_ffff_ffff, 4, 0, 0]),
            ],
        );
        assert_eq!(rets, [3, EINVAL, 0, 0]);
    }
}

/// An executable file `path` holding `image`, written by the task and run.
fn exec_of(cfg: Config, image: &[u8], len: Option<u64>) -> Vec<Op> {
    let mut ops = vec![
        sys(cfg, "Openat", [AT_FDCWD, SCRATCH, 0x241, 0o755, 0, 0]).poke(SCRATCH, b"/tmp/e\0"),
        sys(
            cfg,
            "Write",
            [3, SCRATCH + 0x1000, image.len() as u64, 0, 0, 0],
        )
        .poke(SCRATCH + 0x1000, image),
    ];
    if let Some(len) = len {
        ops.push(sys(cfg, "Ftruncate", [3, len, 0, 0, 0, 0]));
    }
    ops.push(sys(cfg, "Close", [3, 0, 0, 0, 0, 0]));
    ops.push(sys(cfg, "Execve", [SCRATCH, 0, 0, 0, 0, 0]));
    ops
}

/// A 32-bit image whose segment runs on past where its stack goes
/// (`p_memsz` of 4 GiB) left less than no room between its break and the
/// stack, which `execve` halved for the heap (`syscalls_aarch64` seed
/// 0x18f3f2af5294c2a1). Such an image has no room for a heap to grow.
#[test]
fn an_image_that_runs_past_its_stack_is_run_with_no_room_for_a_heap() {
    for cfg in [X64, A64] {
        let mut image = fuzz_common::machine::elf(cfg.arch, true);
        // The second segment's `p_memsz`.
        image[52 + 32 + 20..][..4].copy_from_slice(&u32::MAX.to_le_bytes());
        let rets = took(cfg, &exec_of(cfg, &image, None));
        assert_eq!(rets[..3], [3, 0x400, 0], "{cfg:?}");
    }
}

/// More than the fuzzers' VM has of memory, and than a case may allocate.
const GIGABYTE: u64 = 1 << 30;

/// `execve` reads the image into host memory, as much of it as the file
/// says it has, and a sparse file says what its maker likes for nothing: a
/// gigabyte here, 8 EiB in the fuzzer's case (`syscalls_x86_64` seed
/// 0x18f3f2af526d29e4), which the host was asked for. An image larger than
/// the VM's memory couldn't be loaded into it, and isn't read.
#[test]
fn an_image_larger_than_the_vms_memory_is_not_read() {
    for cfg in [X64, A64] {
        let image = fuzz_common::machine::elf(cfg.arch, false);
        let rets = took(cfg, &exec_of(cfg, &image, Some(GIGABYTE)));
        assert_eq!(rets, [3, 0x400, 0, 0, ENOMEM], "{cfg:?}");
    }
}

/// Where the tests below reserve a gigabyte of address space that nothing
/// backs: a guest pays nothing for it, and a call that copies all it is
/// told of it into the host makes the host pay.
const RESERVED: u64 = 0x1_0000_0000;

/// `mmap(RESERVED, 1 GiB, PROT_READ, MAP_PRIVATE | MAP_ANONYMOUS |
/// MAP_NORESERVE | MAP_FIXED)`.
fn reserve(cfg: Config) -> Op {
    sys(cfg, "Mmap", [RESERVED, GIGABYTE, 1, 0x4032, u64::MAX, 0])
}

/// A write to an eventfd read as many bytes as the call's count, of which
/// the counter is eight: with a count of all of a reservation, the host
/// allocated and filled as much, whatever the guest's limits.
#[test]
fn an_eventfd_write_reads_the_counter_and_no_more() {
    for cfg in [X64, A64] {
        let rets = took(
            cfg,
            &[
                reserve(cfg),
                sys(cfg, "Eventfd2", [0; 6]),
                sys(cfg, "Write", [3, RESERVED, GIGABYTE, 0, 0, 0]),
                sys(cfg, "Write", [3, RESERVED, 7, 0, 0, 0]),
            ],
        );
        assert_eq!(rets, [RESERVED as i64, 3, 8, EINVAL], "{cfg:?}");
    }
}

const ENOBUFS: i64 = -105;

/// `sendmsg` on a socket that isn't a Unix one read a control buffer of
/// any length (a Unix one's was checked). Linux copies no more than
/// `net.core.optmem_max` of it: `ENOBUFS`.
#[test]
fn a_control_buffer_over_the_limit_is_enobufs() {
    let hdr = [0, 0, 0, 0, RESERVED, GIGABYTE, 0]
        .map(u64::to_le_bytes)
        .concat();
    for cfg in [X64, A64] {
        let rets = took(
            cfg,
            &[
                reserve(cfg),
                // socket(AF_INET, SOCK_DGRAM, 0)
                sys(cfg, "Socket", [2, 2, 0, 0, 0, 0]),
                sys(cfg, "Sendmsg", [3, SCRATCH, 0, 0, 0, 0]).poke(SCRATCH, &hdr),
            ],
        );
        assert_eq!(rets, [RESERVED as i64, 3, ENOBUFS], "{cfg:?}");
    }
}

const EMSGSIZE: i64 = -90;
const EAGAIN: i64 = -11;

/// A write to a socket or to standard output, `sendto` and `sendmsg` copied
/// the whole buffer into host memory, up to the 2 GiB one call transfers,
/// before the socket or the stream took any of it; `writev` to a pipe or to
/// standard output and `sendmsg` gathered the whole vector first, the same
/// 2 GiB and as much again while the buffer grew. From a reservation that
/// costs the guest nothing, the host allocated and filled that much for the
/// length of the call, for each task that made it, outside every limit of
/// the guest's (`syscalls_with_devices` seed 0x18f3f2af52820b8f, and
/// `syscalls_x86_64` and `syscalls_aarch64` in every run of some minutes).
/// The bytes now stay in guest memory until the destination takes them: a
/// datagram socket refuses one longer than its largest before it copies any
/// (`EMSGSIZE`, as `unix_dgram_sendmsg`, `udp_sendmsg` and `netlink_sendmsg`
/// do), a stream socket and a pipe take what they have room for, standard
/// output what its buffer holds at a time.
#[test]
fn a_send_from_a_reservation_copies_what_the_socket_takes() {
    // msghdr { iov = SCRATCH + 0x100, iovlen = 2 } and its two segments.
    let hdr = [0, 0, SCRATCH + 0x100, 2, 0, 0, 0]
        .map(u64::to_le_bytes)
        .concat();
    let iov = [RESERVED, GIGABYTE, RESERVED, GIGABYTE]
        .map(u64::to_le_bytes)
        .concat();
    for cfg in [X64, A64] {
        let rets = took(
            cfg,
            &[
                reserve(cfg),
                // socket(AF_UNIX, SOCK_DGRAM, 0): not connected.
                sys(cfg, "Socket", [1, 2, 0, 0, 0, 0]),
                sys(cfg, "Sendto", [3, RESERVED, GIGABYTE, 0x40, 0, 0]),
                // socket(AF_INET, SOCK_DGRAM, 0), a vector of two gigabytes.
                sys(cfg, "Socket", [2, 2, 0, 0, 0, 0]),
                sys(cfg, "Sendmsg", [4, SCRATCH, 0x40, 0, 0, 0])
                    .poke(SCRATCH, &hdr)
                    .poke(SCRATCH + 0x100, &iov),
                // socketpair(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK): what the
                // send buffer holds goes, and then nothing does.
                sys(cfg, "Socketpair", [1, 0x801, 0, SCRATCH + 0x200, 0, 0]),
                sys(cfg, "Sendto", [5, RESERVED, GIGABYTE, 0, 0, 0]),
                sys(cfg, "Write", [5, RESERVED, GIGABYTE, 0, 0, 0]),
                sys(cfg, "Sendmsg", [5, SCRATCH, 0, 0, 0, 0]),
                sys(cfg, "Writev", [5, SCRATCH + 0x100, 2, 0, 0, 0]),
                // pipe2(O_NONBLOCK): a pipe's worth of the vector.
                sys(cfg, "Pipe2", [SCRATCH + 0x200, 0x800, 0, 0, 0, 0]),
                sys(cfg, "Writev", [8, SCRATCH + 0x100, 2, 0, 0, 0]),
                sys(cfg, "Writev", [8, SCRATCH + 0x100, 2, 0, 0, 0]),
                // socket(AF_NETLINK, SOCK_RAW, NETLINK_ROUTE).
                sys(cfg, "Socket", [16, 3, 0, 0, 0, 0]),
                sys(cfg, "Sendto", [9, RESERVED, GIGABYTE, 0, 0, 0]),
                sys(cfg, "Writev", [9, SCRATCH + 0x100, 2, 0, 0, 0]),
                // socketpair(AF_UNIX, SOCK_SEQPACKET): one message or none.
                sys(cfg, "Socketpair", [1, 5, 0, SCRATCH + 0x200, 0, 0]),
                sys(cfg, "Sendto", [10, RESERVED, GIGABYTE, 0, 0, 0]),
                // Standard error with O_NONBLOCK (fcntl(2, F_SETFL)): what
                // its buffer has room for, at least once.
                sys(cfg, "Fcntl", [2, 4, 0x800, 0, 0, 0]),
                sys(cfg, "Writev", [2, SCRATCH + 0x100, 2, 0, 0, 0]),
                // And standard output, which takes all of it in time: the
                // machine here stops looking once the task waits for that.
                sys(cfg, "Write", [1, RESERVED, GIGABYTE, 0, 0, 0]),
            ],
        );
        let sndbuf = 212_992;
        let n = rets.len();
        assert!(n >= 20, "{rets:?}");
        assert!(
            (65536..=0x7fff_f000).contains(&rets[19]),
            "{cfg:?} {rets:?}"
        );
        assert_eq!(
            rets[..18],
            [
                RESERVED as i64,
                3,
                EMSGSIZE,
                4,
                EMSGSIZE,
                0,
                sndbuf,
                EAGAIN,
                EAGAIN,
                EAGAIN,
                0,
                65536,
                EAGAIN,
                9,
                EMSGSIZE,
                EMSGSIZE,
                0,
                EMSGSIZE,
            ],
            "{cfg:?}"
        );
    }
}

const ENOTSOCK: i64 = -88;

/// `sendmsg` and `recvmsg` read the header before they looked at the
/// descriptor: on one that is no socket, a header that can't be read was
/// `EFAULT`. Linux looks the socket up first (`__sys_sendmsg`,
/// `sockfd_lookup_light`): `ENOTSOCK`, and `EBADF` for one that isn't open.
#[test]
fn sendmsg_looks_at_the_descriptor_before_the_header() {
    for cfg in [X64, A64] {
        for name in ["Sendmsg", "Recvmsg", "Sendmmsg", "Recvmmsg"] {
            let rets = took(
                cfg,
                &[
                    sys(cfg, name, [1, WILD, 1, 0, 0, 0]),
                    sys(cfg, name, [99, WILD, 1, 0, 0, 0]),
                    sys(cfg, "Socket", [1, 1, 0, 0, 0, 0]),
                    sys(cfg, name, [3, WILD, 1, 0x40, 0, 0]),
                ],
            );
            assert_eq!(rets, [ENOTSOCK, EBADF, 3, EFAULT], "{cfg:?} {name}");
        }
    }
    // The 32-bit calls: sendmsg and recvmsg are 370 and 372 on i386, 296
    // and 297 on Arm.
    for (cfg, calls) in [(I386, [370, 372]), (ARM32, [296, 297])] {
        for nr in calls {
            let rets = took(
                cfg,
                &[
                    Op::sys(0, nr, [1, 0xffff_fff9, 0, 0, 0, 0]),
                    Op::sys(0, nr, [99, 0xffff_fff9, 0, 0, 0, 0]),
                ],
            );
            assert_eq!(rets, [ENOTSOCK, EBADF], "{cfg:?} {nr}");
        }
    }
}

/// A vector entry with a length below zero was taken for a very long one
/// and cut to what one call transfers; `sendmsg` wrote what came before it.
/// Linux refuses the vector before it looks at any buffer
/// (`copy_iovec_from_user`, and `copy_compat_iovec_from_user` for a 32-bit
/// task's, whose lengths are 32 bits): `EINVAL`, and nothing is written.
#[test]
fn a_vector_length_below_zero_is_einval() {
    let msg = [0, 0, SCRATCH + 0x100, 2, 0, 0, 0]
        .map(u64::to_le_bytes)
        .concat();
    let iov = [SCRATCH + 0x800, 4, SCRATCH + 0x800, 1 << 63]
        .map(u64::to_le_bytes)
        .concat();
    for cfg in [X64, A64] {
        let rets = took(
            cfg,
            &[
                // socketpair(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK) and a pipe.
                sys(cfg, "Socketpair", [1, 0x801, 0, SCRATCH + 0x200, 0, 0])
                    .poke(SCRATCH, &msg)
                    .poke(SCRATCH + 0x100, &iov),
                sys(cfg, "Pipe2", [SCRATCH + 0x200, 0x800, 0, 0, 0, 0]),
                sys(cfg, "Writev", [4, SCRATCH + 0x100, 2, 0, 0, 0]),
                sys(cfg, "Writev", [6, SCRATCH + 0x100, 2, 0, 0, 0]),
                sys(cfg, "Writev", [1, SCRATCH + 0x100, 2, 0, 0, 0]),
                sys(cfg, "Sendmsg", [4, SCRATCH, 0, 0, 0, 0]),
                sys(cfg, "Readv", [3, SCRATCH + 0x100, 2, 0, 0, 0]),
                sys(cfg, "Recvmsg", [3, SCRATCH, 0, 0, 0, 0]),
                // Nothing went: both are empty.
                sys(cfg, "Read", [3, SCRATCH + 0x800, 8, 0, 0, 0]),
                sys(cfg, "Read", [5, SCRATCH + 0x800, 8, 0, 0, 0]),
            ],
        );
        let refused = [EINVAL; 6];
        assert_eq!(rets[2..8], refused, "{cfg:?} {rets:?}");
        assert_eq!(rets[8..], [EAGAIN, EAGAIN], "{cfg:?} {rets:?}");
    }
    // A 32-bit vector: { base, 4 }, { base, 0x8000_0000 }. writev and readv
    // are 146 and 145 in both tables.
    let base = SCRATCH as u32 + 0x800;
    let iov32 = [base, 4, base, 0x8000_0000].map(u32::to_le_bytes).concat();
    for cfg in [I386, ARM32] {
        let rets = took(
            cfg,
            &[
                // pipe2 is 331 on i386, 359 on Arm.
                Op::sys(
                    0,
                    if cfg.arch == Arch::X86_64 { 331 } else { 359 },
                    [SCRATCH + 0x200, 0x800, 0, 0, 0, 0],
                )
                .poke(SCRATCH + 0x100, &iov32),
                // (A stack to widen the vector below.)
                Op::sys(0, 146, [4, SCRATCH + 0x100, 2, 0, 0, 0]).sp(SCRATCH + 0x1_0000),
                Op::sys(0, 145, [3, SCRATCH + 0x100, 2, 0, 0, 0]),
                Op::sys(0, 146, [4, SCRATCH + 0x100, 1, 0, 0, 0]),
            ],
        );
        assert_eq!(rets, [0, EINVAL, EINVAL, 4], "{cfg:?}");
    }
}

const ETOOMANYREFS: i64 = -109;

/// Descriptors sent over a Unix socket are open for as long as they are
/// queued, in no table and so counted by no limit: each `sendmsg` put 253
/// more in flight, and a guest that never received them held as many as it
/// cared to send, each a queue entry in the host. No more are in flight
/// across the VM than it may have open (512 on this machine): the send that
/// would pass that is `ETOOMANYREFS`, Linux's answer to a user with more in
/// flight than `RLIMIT_NOFILE` (`too_many_unix_fds`), and receiving them
/// makes room again. A stream send of no bytes carries none at all.
#[test]
fn descriptors_in_flight_are_bounded_by_the_open_file_limit() {
    // msghdr { iov = { SCRATCH + 0x800, 1 }, control = SCM_RIGHTS of 253 }.
    let fds = 253usize;
    let clen = 16 + 4 * fds as u64;
    let msg = [0, 0, SCRATCH + 0x100, 1, SCRATCH + 0x1000, clen, 0]
        .map(u64::to_le_bytes)
        .concat();
    let mut control = clen.to_le_bytes().to_vec();
    control.extend([1u32, 1].iter().flat_map(|v| v.to_le_bytes()));
    control.extend(std::iter::repeat_n(3u32.to_le_bytes(), fds).flatten());
    for cfg in [X64, A64] {
        let send = |len: u64| {
            sys(cfg, "Sendmsg", [4, SCRATCH, 0x40, 0, 0, 0])
                .poke(SCRATCH, &msg)
                .poke(SCRATCH + 0x1000, &control)
                .poke(
                    SCRATCH + 0x100,
                    &[SCRATCH + 0x800, len].map(u64::to_le_bytes).concat(),
                )
        };
        let rets = took(
            cfg,
            &[
                sys(cfg, "Socketpair", [1, 1, 0, SCRATCH + 0x200, 0, 0]),
                // No bytes: nothing is queued, however often.
                send(0),
                send(0),
                send(0),
                send(1),
                send(1),
                send(1),
                // One message received (its descriptors don't fit a buffer
                // of no room and are closed): room for one more.
                sys(cfg, "Read", [3, SCRATCH + 0x800, 1, 0, 0, 0]),
                send(1),
                send(1),
            ],
        );
        assert_eq!(
            rets,
            [0, 0, 0, 0, 1, 1, ETOOMANYREFS, 1, 1, ETOOMANYREFS],
            "{cfg:?}"
        );
    }
}

/// A fork looked at every page of the shared mappings, touched or not: of
/// 512 GiB of one, which costs a guest one `mmap`, a hundred million pages
/// that had nothing to hand on, for 22 seconds of a debug build's each
/// fork (`syscalls_x86_64` seed 0x18f3f2af526d10e1). It costs the pages
/// that are there.
#[test]
fn a_fork_with_a_shared_reservation_is_quick() {
    for cfg in [X64, A64] {
        let t0 = fuzz_common::Awake::start();
        // MAP_SHARED | MAP_FIXED | MAP_ANONYMOUS, PROT_NONE; clone(SIGCHLD).
        let rets = took(
            cfg,
            &[
                sys(cfg, "Mmap", [RESERVED, 512 << 30, 0, 0x31, u64::MAX, 0]),
                sys(cfg, "Clone", [0x11, 0, 0, 0, 0, 0]),
            ],
        );
        let took = t0.elapsed();
        assert_eq!(rets[0], RESERVED as i64, "{rets:?}");
        assert!(rets[1..].iter().any(|pid| *pid > 0), "{rets:?}");
        assert!(took < std::time::Duration::from_secs(5), "{took:?}");
    }
}

/// What a task may ask about a reservation that cost it one `mmap`, here
/// a quarter of a terabyte with three pages touched: a new protection,
/// advice (to drop the pages, on what a fork does with them), locks, a
/// policy, which pages are resident, a fork, a move, a seal. Each walked
/// the range a page at a time, 67 million of them, for seconds to a minute
/// of a debug build with the kernel's locks held; `MADV_DONTFORK` kept an
/// entry a page and the move a record of each, gigabytes of host memory,
/// and `mincore` answered a byte for each before it found there was no
/// vector to write them to. They cost what is mapped: the range's 16 MiB
/// slots, and the pages there are. (`vcpu::mem`'s
/// `range_operations_on_a_reservation_cost_what_is_there` checks what
/// each does, and the tables.)
#[test]
fn calls_over_a_reservation_cost_what_is_there() {
    const LEN: u64 = 256 << 30;
    const TO: u64 = 512 << 30;
    const EPERM: i64 = -1;
    for cfg in [X64, A64] {
        let all = |name: &str, a: u64, b: u64| sys(cfg, name, [RESERVED, LEN, a, b, 0, 0]);
        let touch = |at: u64| sys(cfg, "Getrandom", [at, 1, 0, 0, 0, 0]);
        let t0 = fuzz_common::Awake::start();
        let rets = took(
            cfg,
            &[
                // MAP_PRIVATE | MAP_FIXED | MAP_ANONYMOUS | MAP_NORESERVE.
                sys(cfg, "Mmap", [RESERVED, LEN, 1, 0x4032, u64::MAX, 0]),
                all("Mprotect", 3, 0),
                touch(RESERVED),
                touch(RESERVED + (100 << 30) + 0x5000),
                touch(RESERVED + LEN - 1),
                all("Mprotect", 1, 0),
                all("Mprotect", 3, 0),
                // MADV_DONTNEED, MADV_FREE, MADV_DONTFORK, MADV_DOFORK,
                // MADV_WIPEONFORK, MADV_POPULATE_READ.
                all("Madvise", 4, 0),
                all("Madvise", 8, 0),
                all("Madvise", 10, 0),
                all("Madvise", 11, 0),
                all("Madvise", 18, 0),
                all("Madvise", 22, 0),
                all("Mlock", 0, 0),
                all("Munlock", 0, 0),
                // MS_SYNC.
                all("Msync", 4, 0),
                // MPOL_DEFAULT.
                all("Mbind", 0, 0),
                // (No vector there, and one at the top of the address space.)
                all("Mincore", HOLE, 0),
                all("Mincore", WILD, 0),
                // clone(SIGCHLD): the child has the range, wiped.
                sys(cfg, "Clone", [0x11, 0, 0, 0, 0, 0]),
                // MREMAP_MAYMOVE | MREMAP_FIXED, and back leaving it mapped
                // (MREMAP_DONTUNMAP too).
                sys(cfg, "Mremap", [RESERVED, LEN, LEN, 3, TO, 0]),
                sys(cfg, "Mremap", [TO, LEN, LEN, 7, RESERVED, 0]),
                all("Mseal", 0, 0),
                all("Mprotect", 1, 0),
                sys(cfg, "Munmap", [TO, LEN, 0, 0, 0, 0]),
            ],
        );
        let took = t0.elapsed();
        assert_eq!(rets[0], RESERVED as i64, "{rets:?}");
        assert_eq!(rets[1..9], [0, 1, 1, 1, 0, 0, 0, 0], "{rets:?}");
        assert_eq!(rets[9..17], [0; 8], "{rets:?}");
        assert_eq!(rets[17..19], [EFAULT, EFAULT], "{rets:?}");
        // (The child's return from clone is in there too.)
        let rest: Vec<i64> = rets[19..].iter().copied().filter(|r| *r != 0).collect();
        assert!(rest[0] > 0, "{rets:?}");
        assert_eq!(rest[1..], [TO as i64, RESERVED as i64, EPERM], "{rets:?}");
        assert!(took < std::time::Duration::from_secs(10), "{took:?}");
    }
}

/// `pread64`, `pwrite64`, `preadv` and `pwritev` at a position below zero,
/// which Linux refuses before it looks at the descriptor. A device took it
/// (`/dev/urandom` gave bytes, `/dev/zero` took them) and the vectored
/// calls then added what was transferred to the position
/// (`syscalls_aarch64` seed 0x18f3f46cf4415a30, `syscalls_with_devices`
/// seed 0x18f3f46cf4498e9d).
#[test]
fn a_positioned_read_or_write_below_zero_is_einval() {
    let iov = [SCRATCH + 0x100, 0x400].map(u64::to_le_bytes).concat();
    for cfg in [X64, A64] {
        for at in [0xffff_ffff_ffff_fff1, 0xffff_ffff_ffff_8001, 1 << 63] {
            let rets = took(
                cfg,
                &[
                    sys(cfg, "Openat", [AT_FDCWD, SCRATCH, 0, 0, 0, 0])
                        .poke(SCRATCH, b"/dev/urandom\0"),
                    sys(cfg, "Openat", [AT_FDCWD, SCRATCH, 2, 0, 0, 0])
                        .poke(SCRATCH, b"/dev/zero\0"),
                    sys(cfg, "Pread64", [3, SCRATCH, 0x400, at, 0, 0]),
                    sys(cfg, "Pwrite64", [4, SCRATCH, 0x400, at, 0, 0]),
                    sys(cfg, "Preadv", [3, SCRATCH, 1, at, 0, 0]).poke(SCRATCH, &iov),
                    sys(cfg, "Pwritev", [4, SCRATCH, 1, at, 0, 0]).poke(SCRATCH, &iov),
                    // And of a descriptor that isn't there.
                    sys(cfg, "Preadv", [99, SCRATCH, 1, at, 0, 0]).poke(SCRATCH, &iov),
                ],
            );
            assert_eq!(
                rets,
                [3, 4, EINVAL, EINVAL, EINVAL, EINVAL, EINVAL],
                "{at:#x}"
            );
        }
    }
}

/// `process_madvise` answered the sum of its vector's lengths, which
/// overflowed (`syscalls_aarch64` seed 0x18f3f46cf4417416). What Linux
/// advises of a vector is cut at the most one call transfers.
#[test]
fn process_madvise_cuts_a_vector_at_the_most_one_call_transfers() {
    let iov = [SCRATCH, 0, SCRATCH, i64::MAX as u64, SCRATCH, 0xbe]
        .map(u64::to_le_bytes)
        .concat();
    for cfg in [X64, A64] {
        let rets = took(
            cfg,
            &[
                // pidfd_open(1, 0); process_madvise(.., MADV_WILLNEED, 0).
                sys(cfg, "PidfdOpen", [1, 0, 0, 0, 0, 0]),
                sys(cfg, "ProcessMadvise", [3, SCRATCH, 3, 3, 0, 0]).poke(SCRATCH, &iov),
            ],
        );
        assert_eq!(rets, [3, 0x7fff_f000], "{cfg:?}");
    }
}

/// `SIOCGIFNAME` with a request at the top of the address space, where the
/// address of its index overflowed (`syscalls_with_devices` seed
/// 0x18f3f46cf4497c3a).
#[test]
fn an_interface_request_at_the_top_of_the_address_space_is_efault() {
    for cfg in [X64, A64] {
        for at in TOP {
            let rets = took(
                cfg,
                &[
                    sys(cfg, "Socket", [2, 2, 0, 0, 0, 0]),
                    sys(cfg, "Ioctl", [3, 0x8910, at, 0, 0, 0]),
                ],
            );
            assert_eq!(rets, [3, EFAULT], "{at:#x}");
        }
    }
}

/// A blocking `writev` to a full pipe parks partway and carries on from
/// where it got to when there is room. Its vector is read again then, and
/// a sibling thread may have shortened it to less than was already written:
/// the kernel sliced the shorter data at the old offset, out of range (in a
/// release build too: `syscalls_x86_64` seed 0x18f3f5389a3ac9ac). What was
/// written is what the call answers.
#[test]
fn a_parked_writev_whose_vector_shrinks_answers_what_it_wrote() {
    for cfg in [X64, A64] {
        let (iov, buf) = (SCRATCH + 0x100, SCRATCH + 0x1000);
        // CLONE_VM | CLONE_FS | CLONE_FILES | CLONE_SIGHAND | CLONE_THREAD.
        let thread = sys(cfg, "Clone", [0x1_0f00, SCRATCH + 0x1_8000, 0, 0, 0, 0]);
        let mut read = sys(cfg, "Read", [3, SCRATCH + 0x800, 1, 0, 0, 0]);
        read.task = 1;
        // (And sleeps, for the writer to carry on before the thread exits.)
        let mut sleep = sys(cfg, "Nanosleep", [SCRATCH + 0x900, 0, 0, 0, 0, 0]).poke(
            SCRATCH + 0x900,
            &[0u64, 20_000_000].map(u64::to_le_bytes).concat(),
        );
        sleep.task = 1;
        let r = ran(
            cfg,
            &[
                sys(cfg, "Pipe2", [SCRATCH, 0, 0, 0, 0, 0]),
                thread,
                // Half as much again as the pipe holds.
                sys(cfg, "Writev", [4, iov, 1, 0, 0, 0])
                    .poke(iov, &[buf, 0x1_8000].map(u64::to_le_bytes).concat()),
                // The thread waits for the first of it, then shortens the
                // vector to nothing and makes room again.
                read.clone(),
                read.poke(iov + 8, &0u64.to_le_bytes()),
                sleep,
            ],
        );
        assert!(
            r.rets.iter().any(|n| (0x1_0000..0x1_8000).contains(n)),
            "{r:?}"
        );
    }
}

/// `cgroup.subtree_control` split each word after its first byte, which is
/// inside the first character of one that doesn't start with ASCII
/// (`syscalls_aarch64` seed 0x18f3f543d6ba41d7; a panic in a release build
/// too).
#[test]
fn a_subtree_control_word_may_start_with_any_character() {
    for cfg in [X64, A64] {
        let rets = took(
            cfg,
            &[
                sys(cfg, "Openat", [AT_FDCWD, SCRATCH, 2, 0, 0, 0])
                    .poke(SCRATCH, b"/sys/fs/cgroup/cgroup.subtree_control\0"),
                sys(cfg, "Write", [3, SCRATCH + 0x100, 2, 0, 0, 0])
                    .poke(SCRATCH + 0x100, "\u{56e}".as_bytes()),
            ],
        );
        assert_eq!(rets, [3, EINVAL], "{cfg:?}");
    }
}

/// `sendfile` and `copy_file_range` staged in host memory as much as was
/// asked of what the source holds, and a sparse file holds what its maker
/// says for nothing: 2 GiB a call (`syscalls_aarch64`, a release run that
/// ended in "memory allocation of 2147479552 bytes failed"). They move 16
/// MiB a call, a short count their callers go on from.
#[test]
fn a_copy_from_a_sparse_file_stages_a_bounded_piece() {
    for cfg in [X64, A64] {
        let rets = took(
            cfg,
            &[
                sys(cfg, "Openat", [AT_FDCWD, SCRATCH, 0x42, 0o600, 0, 0])
                    .poke(SCRATCH, b"/tmp/sparse\0"),
                sys(cfg, "Ftruncate", [3, GIGABYTE, 0, 0, 0, 0]),
                sys(cfg, "Openat", [AT_FDCWD, SCRATCH, 0x42, 0o600, 0, 0])
                    .poke(SCRATCH, b"/tmp/copy\0"),
                sys(cfg, "Sendfile", [4, 3, 0, GIGABYTE, 0, 0]),
                sys(cfg, "CopyFileRange", [3, 0, 4, 0, GIGABYTE, 0]),
                // What fits in one piece is still moved whole.
                sys(cfg, "Ftruncate", [3, (32 << 20) + 5, 0, 0, 0, 0]),
                sys(cfg, "Sendfile", [4, 3, 0, GIGABYTE, 0, 0]),
            ],
        );
        assert_eq!(rets, [3, 0, 4, 16 << 20, 16 << 20, 0, 5], "{cfg:?}");
    }
}

const EOVERFLOW: i64 = -75;

/// `copy_file_range` added what it wrote to the destination's offset, which
/// is the guest's when it passes a pointer to one: an offset at the top of
/// 64 bits and a destination that takes a write anywhere (`/dev/null`)
/// overflowed (`syscalls_x86_64`, three minutes on the tree with inotify).
/// As Linux: offsets that wrap with the length are EOVERFLOW
/// (`generic_copy_file_checks`), one below zero or a destination that would
/// end past the largest offset is EINVAL (`rw_verify_area`), and one that
/// can't be read is EFAULT, where the file's position was used.
#[test]
fn copy_file_range_refuses_offsets_that_wrap_or_are_below_zero() {
    let at = SCRATCH + 0x100;
    let offsets = |a: u64, b: u64| [a.to_le_bytes(), b.to_le_bytes()].concat();
    for cfg in [X64, A64] {
        // What the fuzzer found: /proc/self/maps to the end of /dev/null.
        took(
            cfg,
            &[
                sys(cfg, "Openat", [AT_FDCWD, SCRATCH, 2, 0, 0, 0]).poke(SCRATCH, b"/dev/null\0"),
                sys(cfg, "Openat", [AT_FDCWD, SCRATCH, 0, 0, 0, 0])
                    .poke(SCRATCH, b"/proc/self/maps\0"),
                sys(cfg, "CopyFileRange", [4, 0, 3, at, 0x80, 0]).poke(at, &offsets(u64::MAX, 0)),
            ],
        );
        let copy = |from: u64, to: u64, a: u64, b: u64| {
            sys(cfg, "CopyFileRange", [3, from, 4, to, 0x80, 0]).poke(at, &offsets(a, b))
        };
        let rets = took(
            cfg,
            &[
                sys(cfg, "Openat", [AT_FDCWD, SCRATCH, 0x42, 0o600, 0, 0])
                    .poke(SCRATCH, b"/tmp/from\0"),
                sys(cfg, "Write", [3, SCRATCH, 8, 0, 0, 0]).poke(SCRATCH, b"abcdefgh"),
                sys(cfg, "Openat", [AT_FDCWD, SCRATCH, 0x42, 0o600, 0, 0])
                    .poke(SCRATCH, b"/tmp/to\0"),
                // Either offset wraps with the length.
                copy(0, at, u64::MAX, 0),
                copy(at, 0, u64::MAX, 0),
                // Either is below zero.
                copy(0, at, 1 << 63, 0),
                copy(at, 0, 1 << 63, 0),
                // The eight bytes there are would end past the largest offset.
                copy(at, at + 8, 0, i64::MAX as u64 - 3),
                // Either can't be read.
                copy(WILD, 0, 0, 0),
                copy(0, WILD, 0, 0),
                // And offsets it takes.
                copy(at, at + 8, 0, 1 << 20),
            ],
        );
        assert_eq!(
            rets,
            [
                3, 8, 4, EOVERFLOW, EOVERFLOW, EINVAL, EINVAL, EINVAL, EFAULT, EFAULT, 8
            ],
            "{cfg:?}"
        );
    }
}

const EPERM: i64 = -1;
const EOPNOTSUPP: i64 = -95;

/// The inode-flag requests and the calls that set and read a file's times,
/// given what a hostile guest gives them: a word or a structure it can't
/// read or write is EFAULT, flags a tmpfs doesn't keep are EOPNOTSUPP as on
/// Linux (`shmem_fileattr_set`), an immutable file refuses to be touched or
/// removed until the flag is cleared (`notify_change`, `may_delete`), and
/// `utimensat` takes the largest time there is, refuses nanoseconds out of
/// range and flags it doesn't know (`vfs_utimes`).
#[test]
fn inode_flags_and_file_times_take_hostile_arguments() {
    const GETFLAGS: u64 = 0x8008_6601;
    const SETFLAGS: u64 = 0x4008_6602;
    const FSGETXATTR: u64 = 0x801c_581f;
    const FSSETXATTR: u64 = 0x401c_5820;
    let (path, word) = (SCRATCH, SCRATCH + 0x100);
    let times = |a: (u64, u64), m: (u64, u64)| {
        [a.0, a.1, m.0, m.1]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<u8>>()
    };
    for cfg in [X64, A64] {
        let ioctl = |req: u64, arg: u64| sys(cfg, "Ioctl", [3, req, arg, 0, 0, 0]);
        let flags = |f: u64| ioctl(SETFLAGS, word).poke(word, &f.to_le_bytes());
        let utimens = |at: u64, how: u64| sys(cfg, "Utimensat", [AT_FDCWD, path, at, how, 0, 0]);
        let stamp = |a: (u64, u64), m: (u64, u64)| utimens(word, 0).poke(word, &times(a, m));
        let rets = took(
            cfg,
            &[
                sys(cfg, "Openat", [AT_FDCWD, path, 0x42, 0o600, 0, 0]).poke(path, b"/tmp/f\0"),
                // Nowhere to read the flags from or write them to.
                ioctl(GETFLAGS, WILD),
                ioctl(SETFLAGS, WILD),
                ioctl(FSGETXATTR, WILD),
                ioctl(FSSETXATTR, WILD),
                // Every flag there is: tmpfs keeps four of them.
                flags(u64::from(u32::MAX)),
                // Immutable: not touched, not removed, until it is cleared.
                flags(0x10),
                utimens(0, 0),
                sys(cfg, "Unlinkat", [AT_FDCWD, path, 0, 0, 0, 0]),
                flags(0),
                utimens(0, 0),
                // Times: nanoseconds out of range, the largest and the
                // smallest seconds, UTIME_NOW with UTIME_OMIT, a block that
                // can't be read, a flag it doesn't have.
                stamp((0, 1_000_000_000), (0, 0)),
                stamp((0, 0), (0, u64::MAX)),
                stamp((i64::MAX as u64, 999_999_999), (i64::MIN as u64, 0)),
                stamp((0, 0x3fff_ffff), (0, 0x3fff_fffe)),
                utimens(WILD, 0),
                utimens(0, 0x8000),
                // And read back, to somewhere and to nowhere.
                sys(cfg, "Statx", [AT_FDCWD, path, 0, 0xfff, word, 0]),
                sys(cfg, "Statx", [AT_FDCWD, path, 0, 0xfff, WILD, 0]),
                sys(cfg, "Unlinkat", [AT_FDCWD, path, 0, 0, 0, 0]),
            ],
        );
        assert_eq!(
            rets,
            [
                3, EFAULT, EFAULT, EFAULT, EFAULT, EOPNOTSUPP, 0, EPERM, EPERM, 0, 0, EINVAL,
                EINVAL, 0, 0, EFAULT, EINVAL, 0, EFAULT, 0
            ],
            "{cfg:?}"
        );
    }
}
