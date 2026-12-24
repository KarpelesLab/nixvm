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
//! Three machines: one with the compositor alone, which draws the frames
//! itself; (with `--features gpu`) one with every device, where it draws
//! on a GPU that draws nowhere and offers the GPU's buffers; and one where
//! the guest is also the X server of the compositor's X window manager
//! (`xwm.rs`, which reads what an X server the guest runs says: the
//! setup, replies to what it asked in their order or not, events about
//! windows there are and aren't, properties of any length) and Xwayland
//! as a Wayland client, which may say which of its surfaces is which X
//! window.
//!
//! ```text
//! cargo test --test fuzz_display -- --nocapture             # a few seconds
//! cargo test --features gpu --test fuzz_display -- --nocapture
//! NIXVM_FUZZ_SECS=300 cargo test --features gpu --test fuzz_display -- --nocapture
//! ```
//!
//! The environment is `tests/fuzz_syscalls.rs`'s.
//!
//! Not reached from here: X selections carried through to the end (the
//! X server played answers what the manager asks about them with numbers
//! rather than a conversation), buffers of the GPU with pixels in them
//! (a client here has no GPU memory to make one of), and the pixels a
//! GPU that draws would show.

#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

mod fuzz_common;

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex};

use fuzz_common::devgen::{self, HOST, LAST, ORIG, case, machine};
use fuzz_common::machine::{Config, Devices, Op, Ran, SCRATCH, Script, What, numbers};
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
    /// Bytes the X server said, and bytes of requests it read.
    x_bytes: u64,
    x_asked: u64,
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
    /// The X server the guest is too, where it is one: its first client
    /// is then Xwayland's connection to the compositor.
    x: Option<XServer>,
    x_conn: XConn,
    reach: Arc<Mutex<Reach>>,
}

/// Xwayland's connection to the compositor: not made yet, made, or ended
/// by the compositor.
#[derive(Clone, Copy, PartialEq, Eq)]
enum XConn {
    Unmade,
    Made,
    Gone,
}

/// Where a guest that is an Xwayland has the X server's end of the window
/// manager's connection, and its own connection to the compositor.
const X_WM: u64 = 4;
const X_WAYLAND: u64 = 5;

/// What an X server says to its window manager: the connection's setup,
/// replies to the requests it was sent (in their order at first: the
/// manager starts by asking for its atoms' numbers and goes on when it
/// has them all), and events about windows.
#[derive(Default)]
struct XServer {
    started: bool,
    /// The sequence number of the request the next reply answers.
    seq: u16,
    replies: u32,
}

impl XServer {
    const ROOT: u32 = 0x100;
    /// How many replies come in the requests' order: more than the
    /// manager has atoms to ask for.
    const ORDERED: u32 = 96;

    /// The atom the `i`th reply names. (To a question about an extension
    /// the same bytes say it is there, and that its events start at 87.)
    fn atom(i: u32) -> u32 {
        0x0057_0001 | (i % 64 + 1) << 8
    }

    fn window(rng: &mut Rng) -> u32 {
        rng.pick(&[
            Self::ROOT,
            0x20_0001,
            0x20_0002,
            0x20_0003,
            0x40_0001,
            0x40_0002,
            0,
            u32::MAX,
        ])
    }

    /// A word of an event or of a property: a window, an atom, a place or
    /// a size, a serial, or any number.
    fn word(rng: &mut Rng) -> u32 {
        match rng.below(8) {
            0 | 1 => Self::window(rng),
            2 | 3 => Self::atom(rng.below(64) as u32),
            4 => rng.below(5) as u32,
            5 => rng.pick(&[0u32, 1, 100, 320, 0x7fff, 0x8000, 0xffff, 0x0064_0064]),
            6 => rng.below(70) as u32,
            _ => rng.interesting() as u32,
        }
    }

    fn setup(rng: &mut Rng) -> Vec<u8> {
        let words = rng.pick(&[9u16, 9, 9, 10, 24, 2, 0]);
        let mut b = vec![0u8; 8 + 4 * usize::from(words)];
        b[0] = if rng.chance(1, 24) {
            rng.below(3) as u8
        } else {
            1
        };
        b[6..8].copy_from_slice(&words.to_le_bytes());
        let mut put = |at: usize, v: u32| {
            if let Some(s) = b.get_mut(at..at + 4) {
                s.copy_from_slice(&v.to_le_bytes());
            }
        };
        let odd = rng.chance(1, 6);
        put(
            12,
            if odd {
                rng.interesting() as u32
            } else {
                0x60_0000
            },
        );
        let masks = [0u32, u32::MAX, 0x8000_0000, 1, 0x001f_fffe];
        put(16, if odd { rng.pick(&masks) } else { 0x001f_ffff });
        if rng.chance(1, 12) {
            put(24, rng.interesting() as u32 & 0xffff);
            put(28, rng.interesting() as u32);
        }
        put(40, Self::ROOT);
        b
    }

    /// The next few messages.
    fn say(&mut self, rng: &mut Rng) -> Vec<u8> {
        let mut out = Vec::new();
        if !self.started {
            // The setup alone: replies answer what the manager asks when
            // it has read this.
            self.started = true;
            self.seq = 1;
            return Self::setup(rng);
        }
        for _ in 0..rng.range(1, 10) {
            let mut m = vec![0u8; 32];
            // Replies first, and now and then later.
            if self.replies < Self::ORDERED || rng.chance(1, 3) {
                m[0] = u8::from(!rng.chance(1, 12));
                m[1] = rng.pick(&[0u8, 8, 8, 16, 32, 32, 3]);
                m[2..4].copy_from_slice(&self.seq.to_le_bytes());
                // (In order while the manager starts; then some are
                // skipped and some answered twice.)
                let step = if self.replies < 48 {
                    1
                } else {
                    rng.below(3) as u16
                };
                self.seq = self.seq.wrapping_add(step);
                let first = if self.replies < Self::ORDERED || rng.flip() {
                    Self::atom(self.replies)
                } else {
                    Self::word(rng)
                };
                self.replies += 1;
                m[8..12].copy_from_slice(&first.to_le_bytes());
                if m[0] == 1 && self.replies > Self::ORDERED {
                    // A property: what follows it, and how long it is.
                    let extra = rng.pick(&[0u32, 0, 1, 2, 8, 64, 1024]);
                    let extra = if rng.chance(1, 200) {
                        rng.interesting() as u32
                    } else {
                        extra
                    };
                    let after = rng.pick(&[0u32, 0, 0, 1, 0x1_0000, u32::MAX]);
                    let len = rng.pick(&[
                        0u32,
                        1,
                        4,
                        extra,
                        extra.wrapping_mul(4),
                        extra.wrapping_mul(2),
                        u32::MAX,
                    ]);
                    m[4..8].copy_from_slice(&extra.to_le_bytes());
                    m[12..16].copy_from_slice(&after.to_le_bytes());
                    m[16..20].copy_from_slice(&len.to_le_bytes());
                    for _ in 0..extra.min(1024) {
                        let w = if rng.flip() {
                            Self::word(rng)
                        } else {
                            0x6162_0041
                        };
                        m.extend_from_slice(&w.to_le_bytes());
                    }
                }
            } else {
                let codes = [
                    16u8, 17, 18, 19, 20, 20, 21, 22, 23, 28, 30, 31, 33, 33, 87, 35, 2,
                ];
                m[0] = rng.pick(&codes) | if rng.chance(1, 16) { 0x80 } else { 0 };
                m[1] = rng.pick(&[0u8, 8, 16, 32, 32]);
                m[4..8].copy_from_slice(&Self::window(rng).to_le_bytes());
                let second = if rng.flip() {
                    Self::window(rng)
                } else {
                    Self::word(rng)
                };
                m[8..12].copy_from_slice(&second.to_le_bytes());
                for at in (12..32).step_by(4) {
                    m[at..at + 4].copy_from_slice(&Self::word(rng).to_le_bytes());
                }
            }
            out.extend_from_slice(&m);
        }
        out
    }
}

impl Wayland {
    fn new(seed: u64, devices: Devices, reach: Arc<Mutex<Reach>>) -> Self {
        let mut rng = Rng::new(seed);
        let n = rng.range(1, 4);
        let gpu = devices == Devices::All && cfg!(feature = "gpu");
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
            x: (devices == Devices::X11).then(XServer::default),
            x_conn: XConn::Unmade,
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
        if i == 0 && self.x.is_some() {
            // Xwayland's: the connection it was started with, which is
            // not made again.
            self.clients[0].xwl = true;
            if self.x_conn == XConn::Unmade {
                self.x_conn = XConn::Made;
                self.plan("Dup3", [X_WAYLAND, CONN_FD, 0, 0, 0, 0], Vec::new());
                let hello = self.clients[0].hello();
                self.send(0, &hello, &[]);
            }
            return;
        }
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
        if let Some((i, n)) = self.read.take()
            && (n as i64) >= 0
            && self.ended(n, mem)
            && !self.dead.contains(&i)
        {
            self.dead.push(i);
        }
        // (Until something is planned: Xwayland's connection, once the
        // compositor has ended it, is not made again.)
        while self.plans.is_empty() {
            let i = self.rng.below(self.clients.len() as u64) as usize;
            if let Some(i) = self.dead.pop() {
                self.reach.lock().unwrap().refused += 1;
                if i == 0 && self.x.is_some() {
                    self.x_conn = XConn::Gone;
                }
                self.connect(i);
            } else if i == 0 && self.x_conn == XConn::Gone && !self.rng.chance(1, 8) {
                // (Mostly nothing more on a connection that is gone.)
            } else if self.x.is_some() && self.rng.chance(1, 3) {
                // The X server: says something to the window manager, or
                // reads what it was asked (MSG_DONTWAIT | MSG_NOSIGNAL).
                if self.rng.chance(1, 6) {
                    self.plan("Recvfrom", [X_WM, IN, IN_LEN, 0x40, 0, 0], Vec::new());
                } else {
                    let mut bytes = self.x.as_mut().unwrap().say(&mut self.rng);
                    bytes.truncate(0x8000);
                    let len = bytes.len() as u64;
                    self.plan("Sendto", [X_WM, OUT, len, 0x4040, 0, 0], vec![(OUT, bytes)]);
                    self.plan("SchedYield", [0; 6], Vec::new());
                    self.reach.lock().unwrap().x_bytes += len;
                }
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
        if *nr == self.nr["Recvfrom"] && (ret as i64) > 0 {
            self.reach.lock().unwrap().x_asked += ret;
        }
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

/// The machines' configuration. Which devices one has is said beside it:
/// the compositor alone ([`Devices::Display`]), which then draws the
/// frames itself; every device ([`Devices::All`]), a GPU among them (one
/// that draws nowhere), which the compositor then draws on and whose
/// buffers its clients may show; or the compositor as an Xwayland's
/// window manager too ([`Devices::X11`]).
const CFG: Config = Config {
    arch: Arch::X86_64,
    mode32: false,
    devices: true,
    budget: 320,
};

/// `ops` on a fresh machine with the compositor alone.
fn replay(ops: &[Op]) -> Ran {
    devgen::replay(CFG, Devices::Display, ops)
}

fn fuzz(name: &'static str, cases: u64, devices: Devices) {
    drive(name, cases, |seed| {
        let reach = Arc::new(Mutex::new(Reach::default()));
        case(name, CFG, devices, seed, Wayland::new(seed, devices, reach))
    });
}

#[test]
fn wayland_clients() {
    fuzz("wayland_clients", 60, Devices::Display);
}

#[cfg(feature = "gpu")]
#[test]
fn wayland_clients_gpu() {
    fuzz("wayland_clients_gpu", 40, Devices::All);
}

/// The guest is Xwayland as well: what an X server says to its window
/// manager, and its own connection to the compositor.
#[test]
fn wayland_x11() {
    fuzz("wayland_x11", 60, Devices::X11);
}

/// The X server the generator plays is one the window manager goes on
/// with: it is asked for the atoms, and then (having been told them all)
/// for more, which a manager that never started would not ask.
#[test]
fn the_x_server_played_is_one_the_window_manager_talks_to() {
    let mut w = Wayland::new(1, Devices::X11, Arc::default());
    let mut x = XServer::default();
    let mut rng = Rng::new(1);
    let ask = |w: &mut Wayland| w.plan("Recvfrom", [X_WM, IN, IN_LEN, 0x40, 0, 0], Vec::new());
    let mut asked = Vec::new();
    while x.replies < XServer::ORDERED {
        let bytes = x.say(&mut rng);
        let len = bytes.len() as u64;
        w.plan("Sendto", [X_WM, OUT, len, 0x4040, 0, 0], vec![(OUT, bytes)]);
        w.plan("SchedYield", [0; 6], Vec::new());
        asked.push(w.plans.len());
        ask(&mut w);
    }
    let ops = planned(&mut w);
    let ran = devgen::replay(CFG, Devices::X11, &ops);
    let asked: Vec<i64> = asked.iter().map(|&i| ran.rets[i]).collect();
    eprintln!("fuzz x11: the window manager asked {asked:?}");
    // For its atoms after the setup, and when it had them all for the
    // rest: to be the window manager, and what the extensions are.
    assert!(asked[0] > 500, "{asked:?}");
    assert!(asked[1..].iter().any(|n| *n > 200), "{asked:?}");
}

#[test]
fn the_requests_made_reach_the_compositor() {
    let reach = Arc::new(Mutex::new(Reach::default()));
    let (mut shown, cases) = (0, 16);
    for seed in 0..cases {
        let guest = Wayland::new(0x5eed + seed, Devices::Display, Arc::clone(&reach));
        let (m, host) = machine(CFG, Devices::Display, guest, Arc::new(AtomicU64::new(0)));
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
    let mut w = Wayland::new(1, Devices::Display, Arc::default());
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
    let ran = replay(&ops);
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
    let ran = replay(&ops);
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

/// What part of a buffer a surface shows is the client's to say (a
/// viewport's source), in units the surface's scale multiplies: the
/// largest of each, and the blit added them up in 32 bits.
#[test]
fn a_viewport_at_the_end_of_the_numbers_times_the_largest_scale_is_drawn() {
    const VIEWPORTER: u32 = 11;
    let far = 0x7fff_ff00;
    for (source, scale) in [([far, far, 100 << 8, 100 << 8], MAX), ([0, 0, far, far], 3)] {
        let (w, [s, _, _, _]) = windowed();
        told(
            w,
            &[
                (VIEWPORTER, 1, &[FREE, s]),
                (FREE, 1, &source),
                (s, 8, &[scale]),
                (s, 6, &[]),
            ],
        );
    }
}

/// An X server says which ids its clients may make: a base, and a mask
/// whose lowest bit is where they count from. A mask with no bit was a
/// shift by 32.
#[test]
fn an_x_server_whose_id_mask_is_empty_has_a_window_manager() {
    let mut w = Wayland::new(1, Devices::X11, Arc::default());
    let send = |w: &mut Wayland, bytes: Vec<u8>| {
        let len = bytes.len() as u64;
        w.plan("Sendto", [X_WM, OUT, len, 0x4040, 0, 0], vec![(OUT, bytes)]);
        w.plan("SchedYield", [0; 6], Vec::new());
    };
    // The setup: accepted, 36 bytes more, the root window at their end.
    let mut setup = vec![0u8; 44];
    setup[0] = 1;
    setup[6] = 9;
    setup[12..16].copy_from_slice(&0x60_0000u32.to_le_bytes());
    setup[40..44].copy_from_slice(&0x100u32.to_le_bytes());
    send(&mut w, setup);
    // What the manager asks first, answered in order: it then makes its
    // window, with an id.
    let mut replies = Vec::new();
    for seq in 1..=64u16 {
        let mut m = vec![0u8; 32];
        m[0] = 1;
        m[2..4].copy_from_slice(&seq.to_le_bytes());
        m[8..12].copy_from_slice(&XServer::atom(u32::from(seq)).to_le_bytes());
        replies.extend_from_slice(&m);
    }
    send(&mut w, replies);
    w.plan("Recvfrom", [X_WM, IN, IN_LEN, 0x40, 0, 0], Vec::new());
    let ops = planned(&mut w);
    let ran = devgen::replay(CFG, Devices::X11, &ops);
    assert!(*ran.rets.last().unwrap() > 1200, "{:?}", ran.rets);
}
