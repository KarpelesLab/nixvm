//! Fuzz the Wayland compositor with clients a guest runs.
//!
//! The compositor (`src/display/`) is a service of the kernel that a
//! guest's programs connect to at `/tmp/wayland-0`: every byte they write
//! there is parsed on the host, and what they say decides what the host
//! keeps (objects, pixels, queued events) and draws. Here the guest is a
//! script (the scripted vCPU of `tests/fuzz_common/machine.rs`: system
//! calls and nothing else) that plays one to four clients: each binds the
//! globals, makes windows, popups and subsurfaces of buffers in pools of
//! its files of memory, sets cursors and selections, and sends requests
//! on the objects it has with their arguments shaped (`wlgen.rs`) — most
//! of them ones the compositor takes, since a protocol error ends the
//! client, some with a number that is none a program would send, and now
//! and then bytes that are no message. Between the guest's calls the
//! host's side does what a frontend does (`devgen::host`): reads frames,
//! resizes the screen, moves the pointer, presses keys, sets the
//! clipboard.
//!
//! Two machines: one with the compositor alone, which draws the frames
//! itself, and (with `--features gpu`) one with every device, where it
//! draws on a GPU that draws nowhere and offers the GPU's buffers.
//!
//! ```text
//! cargo test --test fuzz_display -- --nocapture             # a few seconds
//! cargo test --features gpu --test fuzz_display -- --nocapture
//! NIXVM_FUZZ_SECS=300 cargo test --features gpu --test fuzz_display -- --nocapture
//! ```
//!
//! The environment is `tests/fuzz_syscalls.rs`'s.
//!
//! Not reached from here: Xwayland's side (the X window manager in
//! `xwm.rs` reads what an X server the guest runs says, on a connection
//! made for it at start), buffers of the GPU with pixels in them (a
//! client here has no GPU memory to make one of), and the pixels a GPU
//! that draws would show.

#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

mod fuzz_common;

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex};

use fuzz_common::devgen::{self, HOST, LAST, ORIG, case, machine, replay};
use fuzz_common::machine::{Config, Op, SCRATCH, Script, What, numbers};
use fuzz_common::wlgen;
use fuzz_common::{Rng, drive};
use nixvm::abi::Arch;
use nixvm::vcpu::GuestMemory;

#[global_allocator]
static ALLOC: fuzz_common::CapAlloc = fuzz_common::CapAlloc;

/// Something of the host's side (see [`devgen::host`]).
fn host(what: u64, console: u64, a: u64, b: u64) -> Op {
    Op::sys(0, HOST, [what, console, a, b, 0, 0])
}

// ---- the guest: Wayland clients ------------------------------------------------------------

/// Where a Wayland guest's descriptors are: its files of memory, then
/// its connections.
const FILE_FD: u64 = 200;
const CONN_FD: u64 = 210;

/// Where in the scratch page it keeps a message's header, its vector, its
/// control data, an address, what it sends and what it receives.
const HDR: u64 = SCRATCH;
const IOV: u64 = SCRATCH + 0x40;
const CTL: u64 = SCRATCH + 0x80;
const ADDR: u64 = SCRATCH + 0x400;
const OUT: u64 = SCRATCH + 0x1000;
const IN: u64 = SCRATCH + 0x1_0000;
const IN_LEN: u64 = 0x8000;

/// How far a run's clients got.
#[derive(Default, Debug)]
struct Reach {
    /// Writes of requests, the requests' bytes, and the connections the
    /// compositor ended with a protocol error.
    batches: u64,
    bytes: u64,
    refused: u64,
    /// What it said was wrong, and how often.
    errors: BTreeMap<String, u64>,
}

/// The guest: a few Wayland clients of the compositor, each with windows,
/// while the host's side shows frames and sends input.
struct Wayland {
    rng: Rng,
    nr: BTreeMap<String, u64>,
    plans: VecDeque<Op>,
    last: u64,
    opened: u64,
    started: bool,
    clients: Vec<wlgen::Client>,
    /// The connection the last call read events of, and what it returned.
    read: Option<(usize, u64)>,
    /// Connections that are closed at the other end.
    dead: Vec<usize>,
    /// Whether the machine has a GPU (and the compositor draws on it).
    gpu: bool,
    reach: Arc<Mutex<Reach>>,
}

impl Wayland {
    fn new(seed: u64, gpu: bool, reach: Arc<Mutex<Reach>>) -> Self {
        let mut rng = Rng::new(seed);
        let n = rng.range(1, 4);
        Self {
            rng,
            nr: numbers(Arch::X86_64),
            plans: VecDeque::new(),
            last: 0,
            opened: ORIG,
            started: false,
            clients: (0..n).map(|_| wlgen::Client::new(false)).collect(),
            read: None,
            dead: Vec::new(),
            gpu,
            reach,
        }
    }

    fn plan(&mut self, name: &str, args: [u64; 6], pokes: Vec<(u64, Vec<u8>)>) {
        let mut op = Op::sys(0, self.nr[name], args);
        op.pokes = pokes;
        self.plans.push_back(op);
    }

    /// The descriptor made by the last call, kept at `fd` only.
    fn keep(&mut self, fd: u64) {
        self.plan("Dup3", [LAST, fd, 0, 0, 0, 0], Vec::new());
        self.plan("Close", [ORIG, 0, 0, 0, 0, 0], Vec::new());
    }

    /// `sendmsg` or `recvmsg` on connection `i`: the header, and what it
    /// points at.
    fn message(&mut self, name: &str, i: usize, data: (u64, u64), ctl: Vec<u8>, space: u64) {
        let ctl_len = ctl.len() as u64 + space;
        let at = if ctl_len == 0 { 0 } else { CTL };
        let hdr = [0, 0, IOV, 1, at, ctl_len, 0];
        let bytes = |w: &[u64]| w.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
        // MSG_DONTWAIT | MSG_NOSIGNAL.
        self.plan(
            name,
            [CONN_FD + i as u64, HDR, 0x4040, 0, 0, 0],
            vec![
                (HDR, bytes(&hdr)),
                (IOV, bytes(&[data.0, data.1])),
                (CTL, ctl),
            ],
        );
    }

    /// `bytes` written to connection `i`, with descriptors `fds`.
    fn send(&mut self, i: usize, bytes: &[u8], fds: &[u64]) {
        let bytes = &bytes[..bytes.len().min(0x8000)];
        let mut ctl = Vec::new();
        if !fds.is_empty() {
            // A `cmsghdr`: SOL_SOCKET, SCM_RIGHTS.
            ctl.extend_from_slice(&(16 + 4 * fds.len() as u64).to_le_bytes());
            ctl.extend_from_slice(&[1, 0, 0, 0, 1, 0, 0, 0]);
            for fd in fds.iter().take(48) {
                ctl.extend_from_slice(&(*fd as u32).to_le_bytes());
            }
            ctl.resize(ctl.len().next_multiple_of(8), 0);
        }
        self.message("Sendmsg", i, (OUT, bytes.len() as u64), ctl, 0);
        self.plans
            .back_mut()
            .unwrap()
            .pokes
            .push((OUT, bytes.to_vec()));
        // (The compositor has its turn when the guest gives up its own.)
        self.plan("SchedYield", [0; 6], Vec::new());
        let mut reach = self.reach.lock().unwrap();
        reach.batches += 1;
        reach.bytes += bytes.len() as u64;
    }

    /// The files of memory the clients make their pools of, with pixels
    /// in them that are not the background's.
    fn files(&mut self) {
        for (k, size) in wlgen::FILES.iter().enumerate() {
            let fd = FILE_FD + k as u64;
            self.plan(
                "MemfdCreate",
                [ADDR, 0, 0, 0, 0, 0],
                vec![(ADDR, b"pool\0".to_vec())],
            );
            self.keep(fd);
            self.plan("Ftruncate", [fd, *size, 0, 0, 0, 0], Vec::new());
            self.plan(
                "Write",
                [fd, OUT, 0x8000, 0, 0, 0],
                vec![(OUT, vec![devgen::PAINT; 0x8000])],
            );
        }
    }

    /// Connection `i` made anew, and the client's first words on it.
    fn connect(&mut self, i: usize) {
        self.clients[i] = wlgen::Client::new(self.gpu);
        let mut addr = vec![1u8, 0];
        addr.extend_from_slice(b"/tmp/wayland-0\0");
        self.plan("Socket", [1, 1, 0, 0, 0, 0], Vec::new());
        self.keep(CONN_FD + i as u64);
        let len = addr.len() as u64;
        self.plan(
            "Connect",
            [CONN_FD + i as u64, ADDR, len, 0, 0, 0],
            vec![(ADDR, addr)],
        );
        let hello = self.clients[i].hello();
        self.send(i, &hello, &[]);
    }

    /// What the compositor said to connection `i` in the `n` bytes just
    /// read: whether it ended it.
    fn ended(&self, n: u64, mem: &GuestMemory) -> bool {
        if n == 0 {
            return true;
        }
        let Ok(b) = mem.read_vec(IN, n.min(IN_LEN) as usize) else {
            return false;
        };
        if n > IN_LEN {
            return false;
        }
        let mut at = 0;
        while at + 8 <= b.len() {
            let word = |at: usize| u32::from_le_bytes(b[at..at + 4].try_into().unwrap());
            let (obj, head) = (word(at), word(at + 4));
            // `wl_display.error`.
            if obj == 1 && head & 0xffff == 0 {
                let end = (at + (head >> 16) as usize).min(b.len());
                let text = String::from_utf8_lossy(&b[(at + 20).min(end)..end]);
                let text: String = text
                    .trim_end_matches('\0')
                    .chars()
                    .filter(|c| !c.is_ascii_digit())
                    .collect();
                *self.reach.lock().unwrap().errors.entry(text).or_default() += 1;
                return true;
            }
            if (head >> 16) < 8 {
                break;
            }
            at += (head >> 16) as usize;
        }
        false
    }
}

impl Script for Wayland {
    fn next(&mut self, task: u32, _mode32: bool, mem: &mut GuestMemory) -> Option<Op> {
        if self.rng.exhausted() || task != 0 {
            return None;
        }
        if !self.started {
            self.started = true;
            self.files();
            for i in 0..self.clients.len() {
                self.connect(i);
            }
        }
        if let Some((i, n)) = self.read.take() {
            if (n as i64) >= 0 && self.ended(n, mem) && !self.dead.contains(&i) {
                self.dead.push(i);
            }
        }
        if self.plans.is_empty() {
            let i = self.rng.below(self.clients.len() as u64) as usize;
            if let Some(i) = self.dead.pop() {
                self.reach.lock().unwrap().refused += 1;
                self.connect(i);
            } else if self.rng.chance(1, 6) {
                // The host's side: of the compositor's screen mostly.
                let mut args = devgen::host(&mut self.rng);
                if self.rng.chance(3, 4) {
                    args[1] = 1;
                }
                // A screen no larger than a small one: a frame of the
                // largest is a long time drawing where the compositor
                // draws.
                // (The pixels its surfaces may hold are counted in
                // screens, and a case may allocate so much.)
                if args[0] == 5 {
                    (args[2], args[3]) = (args[2] % 1025, args[3] % 769);
                } else if (6..=8).contains(&args[0]) && args[2] >= 10 {
                    args[3] = (args[3] & 0x3ff) | ((args[3] >> 32) % 769) << 32;
                }
                self.plans.push_back(Op::sys(0, HOST, args));
            } else if self.rng.chance(1, 4) {
                let space = if self.rng.chance(1, 4) { 0x100 } else { 0 };
                self.message("Recvmsg", i, (IN, IN_LEN), Vec::new(), space);
            } else if self.rng.chance(1, 60) {
                self.connect(i);
            } else if self.rng.chance(1, 40) {
                // A pool's file made another size under the compositor.
                let k = self.rng.below(wlgen::FILES.len() as u64);
                let size = self.rng.pick(&[0, 1, 4096, wlgen::FILES[k as usize]]);
                self.plan("Ftruncate", [FILE_FD + k, size, 0, 0, 0, 0], Vec::new());
            } else {
                let batch = self.clients[i].batch(&mut self.rng);
                let fds: Vec<u64> = batch
                    .fds
                    .iter()
                    .map(|&k| {
                        if k < wlgen::FILES.len() {
                            FILE_FD + k as u64
                        } else {
                            // (One that is open: a call with one that
                            // isn't sends nothing.)
                            self.rng.pick(&[0, 1, 2, CONN_FD])
                        }
                    })
                    .collect();
                self.send(i, &batch.bytes, &fds);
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
        let What::Sys { nr, args, .. } = &op.what else {
            return;
        };
        let conn = args[0].wrapping_sub(CONN_FD) as usize;
        if *nr == self.nr["Socket"] || *nr == self.nr["MemfdCreate"] {
            self.opened = ret;
        } else if *nr == self.nr["Recvmsg"] && conn < self.clients.len() {
            self.read = Some((conn, ret));
        } else if *nr == self.nr["Sendmsg"]
            && conn < self.clients.len()
            && matches!(ret as i64, -32 | -104 | -107)
            && !self.dead.contains(&conn)
        {
            // EPIPE, ECONNRESET, ENOTCONN: the compositor closed it.
            self.dead.push(conn);
        }
    }
}

/// The machine of the Wayland fuzzers: with the compositor alone, which
/// then draws the frames itself; or with every device, a GPU among them
/// (one that draws nowhere), which the compositor then draws on and
/// whose buffers its clients may show.
const fn wayland(gpu: bool) -> Config {
    Config {
        arch: Arch::X86_64,
        mode32: false,
        devices: gpu,
        budget: 320,
    }
}

#[test]
fn wayland_clients() {
    let cfg = wayland(false);
    drive("wayland_clients", 60, |seed| {
        let reach = Arc::new(Mutex::new(Reach::default()));
        case(
            "wayland_clients",
            cfg,
            seed,
            Wayland::new(seed, false, reach),
        )
    });
}

#[cfg(feature = "gpu")]
#[test]
fn wayland_clients_gpu() {
    let cfg = wayland(true);
    drive("wayland_clients_gpu", 40, |seed| {
        let reach = Arc::new(Mutex::new(Reach::default()));
        case(
            "wayland_clients_gpu",
            cfg,
            seed,
            Wayland::new(seed, true, reach),
        )
    });
}

/// The clients the generator makes are ones the compositor serves: most
/// of what they write is taken (a protocol error ends a connection, and
/// one refused at its first words shows nothing), and their windows are
/// on the screen.
#[test]
fn the_requests_made_reach_the_compositor() {
    let cfg = wayland(false);
    let reach = Arc::new(Mutex::new(Reach::default()));
    let (mut shown, cases) = (0, 16);
    for seed in 0..cases {
        let guest = Wayland::new(0x5eed + seed, false, Arc::clone(&reach));
        let (m, host) = machine(cfg, guest, Arc::new(AtomicU64::new(0)));
        let before = devgen::PAINTED.get();
        m.run();
        assert!(host.lock().unwrap().is_none());
        // A frame the host's side read had something of a client's.
        shown += u64::from(devgen::PAINTED.get() != before);
    }
    let reach = reach.lock().unwrap();
    eprintln!(
        "fuzz wayland: {} writes of {} bytes, {} connections ended, a window in a frame \
         of {shown} of {cases} cases",
        reach.batches, reach.bytes, reach.refused
    );
    let mut errors: Vec<(&String, &u64)> = reach.errors.iter().collect();
    errors.sort_by_key(|e| std::cmp::Reverse(*e.1));
    for (text, n) in errors.iter().take(12) {
        eprintln!("fuzz wayland: {n} of {text:?}");
    }
    assert!(reach.batches > 1000, "{reach:?}");
    assert!(reach.refused * 12 < reach.batches, "{reach:?}");
    assert!(shown * 3 >= cases, "{shown} of {cases}");
}

// ---- what the fuzzer found ------------------------------------------------------------
//
// One test for each finding: the requests that made the host panic or
// keep what it shouldn't, which it must now answer.

/// What `w` has planned, as moves to replay: on a machine where
/// descriptor 3 is free, which is what each new descriptor then is until
/// it is moved to its own number.
fn planned(w: &mut Wayland) -> Vec<Op> {
    let mut ops: Vec<Op> = w.plans.drain(..).collect();
    for op in &mut ops {
        if let What::Sys { args, .. } = &mut op.what {
            for a in args.iter_mut().filter(|a| **a == LAST || **a == ORIG) {
                *a = 3;
            }
        }
    }
    ops
}

/// A Wayland guest with one client and its window on the screen (of the
/// compositor that draws its frames itself): the guest, and the window's
/// surface, xdg_surface, toplevel and buffer.
fn windowed() -> (Wayland, [u32; 4]) {
    let mut w = Wayland::new(1, false, Arc::default());
    w.clients.truncate(1);
    w.started = true;
    w.files();
    w.connect(0);
    let mut b = wlgen::Batch {
        bytes: Vec::new(),
        fds: Vec::new(),
    };
    let ids = w.clients[0].window(&mut Rng::new(7), &mut b).unwrap();
    let fds: Vec<u64> = b.fds.iter().map(|&k| FILE_FD + k as u64).collect();
    w.send(0, &b.bytes, &fds);
    (w, ids)
}

/// The globals' ids in a client that said [`wlgen::Client::hello`], and
/// the first id that is free after its window.
const COMPOSITOR: u32 = 3;
const SUBCOMPOSITOR: u32 = 4;
const SEAT: u32 = 6;
const WM_BASE: u32 = 8;
const FREE: u32 = 40;

/// What `w`'s client says next, then the frame read by the host, and the
/// client reading what it was told: all of it answered, the client still
/// served.
fn said(w: Wayland, requests: &[(u32, u16, &[u32])]) {
    assert!(told(w, requests), "no window in the frames");
}

/// [`said`], and whether a frame had the window in it.
fn told(mut w: Wayland, requests: &[(u32, u16, &[u32])]) -> bool {
    let mut bytes = Vec::new();
    for (obj, op, args) in requests {
        wlgen::msg(&mut bytes, *obj, *op, &wlgen::words(args));
    }
    w.send(0, &bytes, &[]);
    // The pointer over the window, a frame, and another after it.
    w.plans.push_back(host(7, 0, 2, 2));
    w.plans.push_back(host(0, 0, 0, 0));
    w.plan("SchedYield", [0; 6], Vec::new());
    w.plans.push_back(host(0, 0, 0, 0));
    w.send(0, &[], &[]);
    w.message("Recvmsg", 0, (IN, IN_LEN), Vec::new(), 0);
    let ops = planned(&mut w);
    let before = devgen::PAINTED.get();
    let ran = replay(wayland(false), &ops);
    // (The last write went to a client that is still there, and what it
    // then read was no end of file.)
    let n = ran.rets.len();
    assert_eq!(ran.rets[n - 3], 0, "{:?}", ran.rets);
    assert!(ran.rets[n - 1] > 0, "{:?}", ran.rets);
    devgen::PAINTED.get() != before
}

const MIN: u32 = 0x8000_0000;
const MAX: u32 = 0x7fff_ffff;

/// A window's geometry is the client's to say, and where the window is
/// drawn was the display's origin less the geometry's: less the least
/// number there is.
#[test]
fn a_window_whose_geometry_starts_at_the_least_number_is_drawn() {
    let (w, [s, x, _, _]) = windowed();
    // (Its pixels are then as far off the screen as that.)
    assert!(!told(w, &[(x, 3, &[MIN, MIN, MAX, MAX]), (s, 6, &[])]));
    let (w, [s, x, _, _]) = windowed();
    said(w, &[(x, 3, &[0, 0, MAX, MAX]), (s, 6, &[])]);
}

/// A subsurface is where its parent is plus where the client put it, and
/// so is one of its own: the largest number, twice.
#[test]
fn subsurfaces_placed_at_the_largest_number_are_drawn() {
    let (w, [s, _, _, buf]) = windowed();
    let (a, b) = (FREE, FREE + 2);
    said(
        w,
        &[
            (COMPOSITOR, 0, &[a]),
            (SUBCOMPOSITOR, 1, &[a + 1, a, s]),
            (a + 1, 1, &[MAX, MAX]),
            (a, 1, &[buf, 0, 0]),
            (a, 6, &[]),
            (COMPOSITOR, 0, &[b]),
            (SUBCOMPOSITOR, 1, &[b + 1, b, a]),
            (b + 1, 1, &[MAX, MAX]),
            (b, 1, &[buf, 0, 0]),
            (b, 6, &[]),
            (a, 6, &[]),
            (s, 6, &[]),
        ],
    );
}

/// A cursor's hot spot moves by the offset of each buffer attached to
/// it: as far as the client says, as often as it commits.
#[test]
fn a_cursor_moved_by_every_commit_stays_a_cursor() {
    let (mut w, [_, _, _, buf]) = windowed();
    // (The pointer is over the window when the cursor is set.)
    w.plans.push_back(host(7, 0, 2, 2));
    w.plan("SchedYield", [0; 6], Vec::new());
    let (pointer, cursor) = (FREE, FREE + 1);
    let (attach, commit): ([u32; 3], [u32; 0]) = ([buf, MAX, MAX], []);
    said(
        w,
        &[
            (SEAT, 0, &[pointer]),
            (COMPOSITOR, 0, &[cursor]),
            (pointer, 0, &[0, cursor, MIN, MIN]),
            (cursor, 1, &attach),
            (cursor, 6, &commit),
            (cursor, 1, &attach),
            (cursor, 6, &commit),
            (cursor, 1, &attach),
            (cursor, 6, &commit),
        ],
    );
}

/// A popup is placed by its positioner, whose rectangle, size and offset
/// are the client's: added up as they came.
#[test]
fn a_popup_positioned_by_the_largest_numbers_is_placed() {
    let (p, s, xs) = (FREE, FREE + 1, FREE + 2);
    // Without adjustment, and with every one (slid, flipped, resized).
    for constraint in [0, 63] {
        let (w, [_, x, _, buf]) = windowed();
        said(
            w,
            &[
                (WM_BASE, 1, &[p]),
                (p, 1, &[MAX, MAX]),
                (p, 2, &[MIN, MIN, MAX, MAX]),
                (p, 3, &[8]),
                (p, 4, &[8]),
                (p, 5, &[constraint]),
                (p, 6, &[MAX, MAX]),
                (COMPOSITOR, 0, &[s]),
                (WM_BASE, 2, &[xs, s]),
                (xs, 2, &[xs + 1, x, p]),
                (s, 6, &[]),
                (s, 1, &[buf, 0, 0]),
                (s, 6, &[]),
            ],
        );
    }
}

/// The other globals' ids.
const SHM: u32 = 5;
const DDM: u32 = 9;

/// Whether the compositor hung up on `w`'s client, after what `w` has
/// planned: the client reads all it was told, and then the end.
fn hung_up(mut w: Wayland) -> bool {
    w.plan("SchedYield", [0; 6], Vec::new());
    // (All it may have been told and not read, and once more.)
    for _ in 0..200 {
        w.message("Recvmsg", 0, (IN, IN_LEN), Vec::new(), 0);
    }
    let ops = planned(&mut w);
    let ran = replay(wayland(false), &ops);
    let last = *ran.rets.last().unwrap();
    // The end of the file, or nothing to read yet on a connection that
    // goes on.
    assert!(last == 0 || last == -11, "{last}");
    last == 0
}

fn requests(list: &[(u32, u16, &[u32])]) -> Vec<u8> {
    let mut bytes = Vec::new();
    for (obj, op, args) in list {
        wlgen::msg(&mut bytes, *obj, *op, &wlgen::words(args));
    }
    bytes
}

/// A surface's contents are a copy on the host, of a buffer the client
/// says is in its pool: a pool said to be two gigabytes over a file of a
/// page, and buffers of sixty-four megabytes on as many surfaces as the
/// client likes.
#[test]
fn surfaces_hold_no_more_pixels_than_there_may_be() {
    let (pool, buf, a, b) = (FREE, FREE + 1, FREE + 2, FREE + 3);
    let setup: &[(u32, u16, &[u32])] = &[
        (SHM, 0, &[pool, 0x7fff_ffff]),
        (pool, 0, &[buf, 0, 4096, 4096, 4096 * 4, 1]),
        (COMPOSITOR, 0, &[a]),
        (COMPOSITOR, 0, &[b]),
        (a, 1, &[buf, 0, 0]),
        (a, 6, &[]),
    ];
    // One such surface there may be, and it may show the buffer again.
    let (mut w, _) = windowed();
    w.send(0, &requests(setup), &[FILE_FD]);
    w.send(0, &requests(&[(a, 1, &[buf, 0, 0]), (a, 6, &[])]), &[]);
    assert!(!hung_up(w));
    // A second is more than a screen of this size is worth.
    let (mut w, _) = windowed();
    w.send(0, &requests(setup), &[FILE_FD]);
    w.send(0, &requests(&[(b, 1, &[buf, 0, 0]), (b, 6, &[])]), &[]);
    assert!(hung_up(w));
    // Unless the first shows nothing any more.
    let (mut w, _) = windowed();
    w.send(0, &requests(setup), &[FILE_FD]);
    let then: &[(u32, u16, &[u32])] = &[
        (a, 1, &[0, 0, 0]),
        (a, 6, &[]),
        (b, 1, &[buf, 0, 0]),
        (b, 6, &[]),
        (b, 0, &[]),
        (a, 1, &[buf, 0, 0]),
        (a, 6, &[]),
    ];
    w.send(0, &requests(then), &[]);
    assert!(!hung_up(w));
}

/// A selection is offered to each data device of the client that has the
/// keyboard, with an object made for each offer: a client with hundreds
/// of devices that sets a selection hundreds of times had as many objects
/// as their product, past the most a client may make itself, and as many
/// events queued.
#[test]
fn offers_of_a_selection_are_objects_like_the_others() {
    let (mut w, _) = windowed();
    let (source, device) = (FREE, FREE + 1);
    let mut bytes = requests(&[(DDM, 0, &[source])]);
    let mut mime = Vec::new();
    mime.extend_from_slice(&11u32.to_le_bytes());
    mime.extend_from_slice(b"text/plain\0\0");
    wlgen::msg(&mut bytes, source, 0, &mime);
    for d in 0..512 {
        wlgen::msg(&mut bytes, DDM, 1, &wlgen::words(&[device + d, SEAT]));
    }
    w.send(0, &bytes, &[]);
    let mut bytes = Vec::new();
    for _ in 0..300 {
        wlgen::msg(&mut bytes, device, 1, &wlgen::words(&[source, 0]));
    }
    w.send(0, &bytes, &[]);
    assert!(hung_up(w));
    // (A client with one device that sets one as often is served.)
    let (mut w, _) = windowed();
    let mut bytes = requests(&[(DDM, 0, &[source]), (DDM, 1, &[device, SEAT])]);
    for _ in 0..300 {
        wlgen::msg(&mut bytes, device, 1, &wlgen::words(&[source, 0]));
    }
    w.send(0, &bytes, &[]);
    assert!(!hung_up(w));
}

/// What a client is told waits in host memory until it reads it, and a
/// request is answered with more than it is long (the registry's globals
/// for twelve bytes): megabytes for a client that writes and never reads.
#[test]
fn a_client_that_reads_nothing_is_hung_up_on() {
    let (mut w, _) = windowed();
    for write in 0..6 {
        let mut bytes = Vec::new();
        for i in 0..2700 {
            wlgen::msg(&mut bytes, 1, 1, &wlgen::words(&[FREE + write * 2700 + i]));
        }
        w.send(0, &bytes, &[]);
    }
    assert!(hung_up(w));
    // (One that asks once is not.)
    let (mut w, _) = windowed();
    w.send(0, &requests(&[(1, 1, &[FREE])]), &[]);
    assert!(!hung_up(w));
}

/// Descriptors sent with requests that take none were kept for the
/// client: files held open by the host, as many as it sends.
#[test]
fn descriptors_no_request_takes_are_not_kept_without_end() {
    let (mut w, _) = windowed();
    for _ in 0..24 {
        w.send(0, &requests(&[(1, 0, &[FREE])]), &[FILE_FD; 48]);
    }
    assert!(hung_up(w));
    let (mut w, _) = windowed();
    for _ in 0..4 {
        w.send(0, &requests(&[(1, 0, &[FREE])]), &[FILE_FD; 48]);
    }
    assert!(!hung_up(w));
}
