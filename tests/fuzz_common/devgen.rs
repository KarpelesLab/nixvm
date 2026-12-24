//! Calls on the device nodes with their arguments shaped: the `ioctl`
//! structures of the KMS card and the virtio-gpu render node, the sound
//! card's PCM, control and timer devices, the input devices, the virtual
//! terminal and a pty pair, with the object ids, handles, counts, lengths
//! and pointers in the places the kernel reads them from. A call that is
//! shaped gets past the first check and into the code a random argument
//! block never reaches.
//!
//! [`call`] makes one call on one device; `tests/fuzz_devices.rs` is the
//! fuzzer made of nothing else, and the syscall fuzzer's guest
//! (`sysgen.rs`) makes one now and then when its machine has devices.

#![allow(clippy::too_many_lines, clippy::unreadable_literal)]

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use nixvm::console::{Console, Input};
use nixvm::vcpu::GuestMemory;

use super::machine::{
    Config, Devices, HOLE, Machine, Op, PUMPS, RO, Ran, Replay, Script, What, mounts_with,
    reproducer,
};
use super::{Failure, Rng, arm, minimize, panics, panics_quietly, place, seen};

/// A system call by name, its arguments, and what to write first.
pub type Call = (&'static str, [u64; 6], Vec<(u64, Vec<u8>)>);

/// An argument that stands for what the task's last call returned.
pub const LAST: u64 = 0x1a57_ca11_1a57_ca11;

/// The device nodes, and the descriptor each is kept at.
pub const DEVS: [(&str, u64); 12] = [
    ("/dev/dri/card0", 220),
    ("/dev/dri/card0", 221),
    ("/dev/dri/renderD128", 222),
    ("/dev/input/event0", 223),
    ("/dev/input/event1", 224),
    ("/dev/snd/controlC0", 225),
    ("/dev/snd/pcmC0D0p", 226),
    ("/dev/snd/pcmC0D0c", 227),
    ("/dev/snd/timer", 228),
    ("/dev/tty0", 229),
    ("/dev/ptmx", 230),
    ("/dev/pts/0", 231),
];

/// The calls that open device `dev` at its descriptor (the argument block
/// at `base`).
pub fn open(rng: &mut Rng, dev: usize, base: u64) -> Vec<Call> {
    const CWD: u64 = 0xffff_ffff_ffff_ff9c;
    let (path, fd) = DEVS[dev % DEVS.len()];
    let mut p = path.as_bytes().to_vec();
    // (A pty opened again is the next one.)
    if path == "/dev/pts/0" {
        *p.last_mut().unwrap() = rng.pick(b"00000000000012");
    }
    p.push(0);
    // (Mostly without blocking: a wait for a device that nothing feeds
    // ends the case.)
    let flags = 2 | if rng.chance(7, 8) { 0o4000 } else { 0 };
    let mut calls: Vec<Call> = vec![
        ("Openat", [CWD, base, flags, 0, 0, 0], vec![(base, p)]),
        ("Dup3", [LAST, fd, 0, 0, 0, 0], Vec::new()),
    ];
    if path == "/dev/ptmx" {
        // Unlocked, so that its other end opens.
        calls.push((
            "Ioctl",
            [fd, 0x4004_5431, base + 0x100, 0, 0, 0],
            vec![(base + 0x100, vec![0; 4])],
        ));
    }
    calls
}

/// A 32-bit number of the kind that goes wrong.
fn odd(rng: &mut Rng) -> u32 {
    match rng.below(10) {
        0 => 0,
        1 => 1,
        2 => rng.below(64) as u32,
        3 => u32::MAX,
        4 => 0x7fff_ffff,
        5 => 0x8000_0000,
        6 => 0xffff_fff0 + rng.below(16) as u32,
        7 => 1 << rng.below(32),
        _ => rng.interesting() as u32,
    }
}

/// A width or height.
fn dim(rng: &mut Rng) -> u32 {
    let of = [
        0,
        1,
        16,
        64,
        320,
        480,
        640,
        1024,
        4096,
        8192,
        8193,
        0xffff,
        0x1_0000,
        0x7fff_ffff,
        u32::MAX,
    ];
    if rng.chance(1, 8) {
        odd(rng)
    } else {
        rng.pick(&of)
    }
}

/// An id a DRM file knows: the fixed objects, properties, the first blobs
/// and framebuffers, the first handles.
fn id(rng: &mut Rng) -> u32 {
    match rng.below(12) {
        0 => 0,
        1 => 31,
        2 => 32,
        3 => 33,
        4 => 34,
        5 => 35,
        6 => rng.pick(&[
            1, 2, 3, 4, 5, 10, 11, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32,
        ]),
        7 | 8 => 100 + rng.below(16) as u32,
        9 | 10 => 1 + rng.below(8) as u32,
        _ => odd(rng),
    }
}

/// An argument block being filled in.
struct Arg {
    at: u64,
    b: Vec<u8>,
    /// Where what it points to goes, and what has been put there.
    pool: u64,
    more: Vec<(u64, Vec<u8>)>,
}

impl Arg {
    fn new(base: u64, size: usize) -> Self {
        Self {
            at: base,
            b: vec![0; size],
            pool: base + 0x800,
            more: Vec::new(),
        }
    }

    fn w(&mut self, off: usize, v: u32) {
        if let Some(d) = self.b.get_mut(off..off + 4) {
            d.copy_from_slice(&v.to_le_bytes());
        }
    }

    fn h(&mut self, off: usize, v: u16) {
        if let Some(d) = self.b.get_mut(off..off + 2) {
            d.copy_from_slice(&v.to_le_bytes());
        }
    }

    fn q(&mut self, off: usize, v: u64) {
        if let Some(d) = self.b.get_mut(off..off + 8) {
            d.copy_from_slice(&v.to_le_bytes());
        }
    }

    /// A pointer at `off` to `data`, or now and then to nowhere.
    fn p(&mut self, rng: &mut Rng, off: usize, data: Vec<u8>) {
        let at = match rng.below(24) {
            0 => 0,
            1 => HOLE,
            2 => RO,
            3 => u64::MAX - 7,
            _ => self.pool,
        };
        if at == self.pool {
            self.pool += (data.len() as u64 + 15) & !7;
            self.more.push((at, data));
        }
        self.q(off, at);
    }

    /// A pointer at `off` to room for `n` bytes of answer.
    fn out(&mut self, rng: &mut Rng, off: usize, n: usize) {
        self.p(rng, off, vec![0; n.min(0x400)]);
    }

    fn done(mut self) -> Vec<(u64, Vec<u8>)> {
        self.more.insert(0, (self.at, self.b));
        self.more
    }
}

fn words(w: &[u32]) -> Vec<u8> {
    w.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// `n` ids, as an array of them.
fn ids(rng: &mut Rng, n: usize) -> Vec<u8> {
    let v: Vec<u32> = (0..n).map(|_| id(rng)).collect();
    words(&v)
}

/// A count: of what is there, or of far more.
fn count(rng: &mut Rng) -> u32 {
    match rng.below(8) {
        0 => 0,
        1..=4 => rng.range(1, 8) as u32,
        5 => rng.pick(&[16, 17, 255, 256, 257, 1024, 1025]),
        _ => odd(rng),
    }
}

/// A DRM `ioctl` number: read and written, of `size` bytes.
fn drm(nr: u32, size: usize) -> u64 {
    0xc000_0000 | ((size as u64) << 16) | 0x6400 | u64::from(nr)
}

/// A `drm_mode_modeinfo`, of a display mode or of nothing like one.
fn mode(rng: &mut Rng, a: &mut Arg, at: usize) {
    let (w, h) = if rng.chance(3, 4) {
        rng.pick(&[
            (640u32, 480u32),
            (320, 200),
            (1024, 768),
            (8192, 8192),
            (1, 1),
        ])
    } else {
        (dim(rng), dim(rng))
    };
    a.w(at, 25175);
    for (off, v) in [
        (4, w),
        (6, w.wrapping_add(16)),
        (8, w.wrapping_add(48)),
        (10, w.wrapping_add(160)),
    ] {
        a.h(at + off, v as u16);
    }
    for (off, v) in [
        (14, h),
        (16, h.wrapping_add(3)),
        (18, h.wrapping_add(6)),
        (20, h.wrapping_add(30)),
    ] {
        a.h(at + off, v as u16);
    }
    a.w(at + 24, rng.pick(&[60, 0, 1, u32::MAX]));
    if rng.chance(1, 6) {
        let o = at + 4 * rng.below(9) as usize;
        a.w(o, odd(rng));
    }
}

const FOURCC: [u32; 6] = [
    0x3432_5258,
    0x3432_5241,
    0x3631_4752,
    0x3432_4258,
    0x3231_564e,
    0x2020_2020,
];

/// A call on the KMS card at `fd`.
fn card(rng: &mut Rng, fd: u64, base: u64) -> Call {
    let pick = rng.below(46);
    let (nr, size) = match pick {
        0 => (0x00, 64),
        1 => (0x01, 16),
        2 => (0x0c, 16),
        3 | 4 => (0x0d, 16),
        5 => (0x1e, 0),
        6 => (0x1f, 0),
        7 => (0x09, 8),
        8 => (0x2d, 12),
        9 => (0x2e, 12),
        10 | 11 => (0x3a, 24),
        12 => (0x3b, 24),
        13 => (0xa0, 64),
        14 => (0xa1, 104),
        15 | 16 => (0xa2, 104),
        17 => (0xa3, 28),
        18 => (0xbb, 36),
        19 => (0xa4, 32),
        20 => (0xa5, 32),
        21 => (0xa6, 20),
        22 => (0xa7, 80),
        23 => (0xaa, 64),
        24 => (0xab, 16),
        25 => (0xac, 16),
        26 => (0xad, 28),
        27 | 28 => (0xae, 28),
        29 => (0xaf, 4),
        30 => (0xd0, 8),
        31 | 32 => (0xb0, 24),
        33 => (0xb1, 24),
        34 | 35 => (0xb2, 32),
        36 => (0xb3, 16),
        37 => (0xb4, 4),
        38 => (0xb5, 16),
        39 => (0xb6, 32),
        40 => (0xb7, 48),
        41 => (0xb8, 104),
        42 => (0xce, 104),
        43 => (0xb9, 32),
        44 => (0xba, 24),
        _ => (0xbe, 4),
    };
    let mut a = Arg::new(base, size.max(8));
    match nr {
        0x00 => {
            for (len, ptr) in [(16, 24), (32, 40), (48, 56)] {
                a.q(len, u64::from(count(rng)));
                a.out(rng, ptr, 64);
            }
        }
        0x01 => {
            a.q(0, u64::from(count(rng)));
            a.out(rng, 8, 64);
        }
        0x0c => a.q(0, rng.below(0x18)),
        0x0d => {
            a.q(0, rng.range(1, 7));
            a.q(8, rng.below(3));
        }
        0x09 => a.w(0, id(rng)),
        0x2d => {
            a.w(0, id(rng));
            a.w(4, rng.pick(&[0, 2, 0o2000000, 0o2000002, u32::MAX]));
        }
        0x2e => a.w(8, rng.pick(&[220, 221, 222, 3, 4, 5, 6, 7, 8, u32::MAX])),
        0x3a => {
            let ty = [
                0,
                1,
                0x0400_0000,
                0x0400_0001,
                0x2000_0000,
                0x4000_0000,
                0x3e,
            ];
            a.w(
                0,
                rng.pick(&ty) | if rng.chance(1, 8) { odd(rng) } else { 0 },
            );
            a.w(4, odd(rng));
            a.q(8, rng.interesting());
        }
        0x3b => a.w(0, id(rng)),
        0xa0 => {
            for (ptr, n) in [(0, 32), (8, 36), (16, 40), (24, 44)] {
                a.out(rng, ptr, 64);
                a.w(n, count(rng));
            }
        }
        0xa1 | 0xa2 => {
            let n = rng.pick(&[1, 1, 1, 0, 2, 17, u32::MAX]);
            let conns = if rng.chance(3, 4) {
                words(&[33, 33])
            } else {
                ids(rng, 2)
            };
            a.p(rng, 0, conns);
            a.w(8, n);
            a.w(12, if rng.chance(5, 6) { 31 } else { id(rng) });
            a.w(16, if rng.chance(1, 5) { u32::MAX } else { id(rng) });
            a.w(20, if rng.chance(2, 3) { 0 } else { odd(rng) });
            a.w(24, if rng.chance(2, 3) { 0 } else { odd(rng) });
            a.w(32, rng.below(4) as u32);
            mode(rng, &mut a, 36);
        }
        0xa3 | 0xbb => {
            a.w(0, rng.below(4) as u32);
            a.w(4, if rng.chance(5, 6) { 31 } else { id(rng) });
            a.w(8, odd(rng));
            a.w(12, odd(rng));
            a.w(16, if rng.chance(2, 3) { 64 } else { dim(rng) });
            a.w(20, if rng.chance(2, 3) { 64 } else { dim(rng) });
            a.w(24, id(rng));
            a.w(28, odd(rng));
            a.w(32, odd(rng));
        }
        0xa4 | 0xa5 => {
            a.w(0, if rng.chance(5, 6) { 31 } else { id(rng) });
            a.w(4, rng.pick(&[256, 256, 0, 1, 255, 257, 1024, u32::MAX]));
            for ptr in [8, 16, 24] {
                let table = rng.bytes(512);
                a.p(rng, ptr, table);
            }
        }
        0xa6 => a.w(0, id(rng)),
        0xa7 => {
            for ptr in [0, 8, 16, 24] {
                a.out(rng, ptr, 0x200);
            }
            a.w(32, count(rng));
            a.w(36, count(rng));
            a.w(40, count(rng));
            a.w(48, if rng.chance(3, 4) { 33 } else { id(rng) });
        }
        0xaa => {
            a.out(rng, 0, 0x100);
            a.out(rng, 8, 0x200);
            a.w(16, id(rng));
            a.w(56, count(rng));
            a.w(60, count(rng));
        }
        0xab => {
            a.q(0, u64::from(id(rng)));
            a.w(8, id(rng));
            a.w(12, id(rng));
        }
        0xac => {
            a.w(0, id(rng));
            a.w(4, count(rng).wrapping_mul(16));
            a.out(rng, 8, 0x400);
        }
        0xad | 0xae => {
            a.w(0, id(rng));
            a.w(4, dim(rng));
            a.w(8, dim(rng));
            a.w(12, if rng.chance(1, 2) { 2560 } else { odd(rng) });
            a.w(16, rng.pick(&[32, 32, 16, 24, 8, 0, 33, u32::MAX]));
            a.w(20, rng.pick(&[24, 32, 16, 15, 0, u32::MAX]));
            a.w(24, id(rng));
        }
        0xaf | 0xb4 | 0xbe => a.w(0, id(rng)),
        0xd0 => a.w(0, id(rng)),
        0xb0 => {
            a.w(0, if rng.chance(5, 6) { 31 } else { id(rng) });
            a.w(4, id(rng));
            a.w(8, rng.pick(&[0, 1, 1, 2, 3, 4, 8, 0x10, u32::MAX]));
            a.w(12, if rng.chance(5, 6) { 0 } else { odd(rng) });
            a.q(16, rng.interesting());
        }
        0xb1 => {
            let n = count(rng);
            a.w(0, id(rng));
            a.w(4, rng.pick(&[0, 1, 2, 3]));
            a.w(12, n);
            let clips: Vec<u8> = (0..(n as usize).min(64) * 4)
                .flat_map(|_| (odd(rng) as u16).to_le_bytes())
                .collect();
            a.p(rng, 16, clips);
        }
        0xb2 => {
            let big = rng.chance(1, 4);
            a.w(
                0,
                if big {
                    dim(rng)
                } else {
                    rng.pick(&[64, 480, 200, 1])
                },
            );
            a.w(
                4,
                if big {
                    dim(rng)
                } else {
                    rng.pick(&[64, 640, 320, 1])
                },
            );
            a.w(8, rng.pick(&[32, 32, 32, 16, 24, 8, 0, 64, u32::MAX]));
            a.w(12, if rng.chance(7, 8) { 0 } else { odd(rng) });
        }
        0xb3 => a.w(0, id(rng)),
        0xb5 => {
            a.out(rng, 0, 64);
            a.w(8, count(rng));
        }
        0xb6 => {
            a.w(
                0,
                if rng.chance(3, 4) {
                    rng.pick(&[34, 35])
                } else {
                    id(rng)
                },
            );
            a.w(20, count(rng));
            a.out(rng, 24, 0x100);
        }
        0xb7 => {
            a.w(
                0,
                if rng.chance(3, 4) {
                    rng.pick(&[34, 35])
                } else {
                    id(rng)
                },
            );
            a.w(4, if rng.chance(5, 6) { 31 } else { id(rng) });
            a.w(8, id(rng));
            a.w(12, if rng.chance(7, 8) { 0 } else { odd(rng) });
            for off in [16, 20, 24, 28, 32, 36, 40, 44] {
                a.w(
                    off,
                    if rng.chance(1, 2) {
                        dim(rng) << 16
                    } else {
                        odd(rng)
                    },
                );
            }
        }
        0xb8 | 0xce => {
            a.w(0, id(rng));
            a.w(4, dim(rng));
            a.w(8, dim(rng));
            a.w(
                12,
                if rng.chance(5, 6) {
                    rng.pick(&FOURCC)
                } else {
                    odd(rng)
                },
            );
            a.w(16, rng.pick(&[0, 0, 0, 2, 1, u32::MAX]));
            let planes = rng.pick(&[1, 1, 1, 2, 4]);
            for i in 0..planes {
                a.w(20 + 4 * i, id(rng));
                a.w(36 + 4 * i, if rng.chance(1, 2) { 2560 } else { odd(rng) });
                a.w(52 + 4 * i, if rng.chance(3, 4) { 0 } else { odd(rng) });
                if rng.chance(1, 6) {
                    a.q(72 + 8 * i, rng.interesting());
                }
            }
        }
        0xb9 => {
            a.out(rng, 0, 0x100);
            a.out(rng, 8, 0x200);
            a.w(16, count(rng));
            a.w(20, id(rng));
            let ty = [
                0,
                0xcccc_cccc,
                0xc0c0_c0c0,
                0xe0e0_e0e0,
                0xfbfb_fbfb,
                0xeeee_eeee,
            ];
            a.w(24, rng.pick(&ty));
        }
        0xba => {
            a.q(
                0,
                if rng.chance(1, 2) {
                    u64::from(id(rng))
                } else {
                    rng.interesting()
                },
            );
            a.w(8, id(rng));
            a.w(12, id(rng));
            let ty = [
                0,
                0xcccc_cccc,
                0xc0c0_c0c0,
                0xe0e0_e0e0,
                0xfbfb_fbfb,
                0xeeee_eeee,
            ];
            a.w(16, rng.pick(&ty));
        }
        _ => {}
    }
    // Now and then the size is not the structure's.
    let size = if rng.chance(1, 30) {
        rng.pick(&[0, 4, 8, 0x3fff, size + 8])
    } else {
        size
    };
    let arg = if size == 0 && rng.chance(1, 2) {
        0
    } else {
        base
    };
    ("Ioctl", [fd, drm(nr, size), arg, 0, 0, 0], a.done())
}

/// A property blob made on the card at `fd`: a mode, damage rectangles, or
/// anything of a length.
fn blob(rng: &mut Rng, fd: u64, base: u64) -> Call {
    let mut a = Arg::new(base, 16);
    let data = match rng.below(4) {
        0 => {
            let mut m = Arg::new(0, 68);
            mode(rng, &mut m, 0);
            m.b
        }
        1 | 2 => {
            // Rectangles: x1, y1, x2, y2.
            let n = rng.range(1, 5) as usize;
            let v: Vec<u32> = (0..n * 4)
                .map(|_| {
                    if rng.chance(1, 2) {
                        rng.below(700) as u32
                    } else {
                        odd(rng)
                    }
                })
                .collect();
            words(&v)
        }
        _ => {
            let n = rng.below(96) as usize;
            rng.bytes(n)
        }
    };
    let len = if rng.chance(1, 10) {
        rng.pick(&[0, 1 << 20, (1 << 20) + 1, 0x7fff_ffff, u32::MAX])
    } else {
        data.len() as u32
    };
    a.p(rng, 0, data);
    a.w(8, len);
    ("Ioctl", [fd, drm(0xbd, 16), base, 0, 0, 0], a.done())
}

/// An atomic commit on the card at `fd`: a few objects, each with a few
/// properties, each with a value of the kind it takes or of another.
fn atomic(rng: &mut Rng, fd: u64, base: u64) -> Call {
    let mut a = Arg::new(base, 56);
    let mut nobj = rng.pick(&[1usize, 1, 2, 2, 3, 4]);
    let (mut objs, mut counts, mut props, mut values) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    // Half of them a page flip as a compositor makes one: another
    // framebuffer on the primary plane, with the rectangles that changed.
    if rng.chance(1, 2) {
        nobj = 1;
        objs.push(34);
        props.push(21);
        values.push(rng.pick(&[103u64, 104, 104, 105]));
        if rng.chance(2, 3) {
            props.push(32);
            values.push(rng.pick(&[105, 105, 106, 106, 107, 108]));
        }
        if rng.chance(1, 4) {
            props.push(rng.pick(&[23, 24, 27, 28]));
            values.push(rng.pick(&[0, 1, 0x1_0000, 0xffff_ffff]));
        }
        counts.push(props.len() as u32);
    }
    for _ in objs.len()..nobj {
        let obj = rng.pick(&[34u32, 34, 34, 35, 31, 31, 33, 0, 100]);
        let of: &[u32] = match obj {
            31 => &[10, 11],
            33 => &[5, 2],
            _ => &[21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 32, 20],
        };
        let n = rng.range(1, 7) as usize;
        objs.push(obj);
        counts.push(n as u32);
        for _ in 0..n {
            let prop = if rng.chance(9, 10) {
                rng.pick(of)
            } else {
                id(rng)
            };
            let value = match prop {
                10 => rng.below(2),
                11 | 32 | 21 => 100 + rng.below(12),
                22 | 5 => rng.pick(&[31, 31, 31, 0]),
                25 | 26 => u64::from(dim(rng)) << 16,
                23 | 24 => u64::from(dim(rng)) << rng.pick(&[0, 16]),
                29 | 30 => u64::from(dim(rng)),
                27 | 28 => rng.pick(&[0, 0, 1, 0xffff_ffff, 0x7fff_ffff, 0x8000_0000]),
                _ => rng.interesting(),
            };
            let value = if rng.chance(1, 10) {
                rng.interesting()
            } else {
                value
            };
            props.push(prop);
            values.push(value);
        }
    }
    let flags = [
        0,
        0,
        0,
        0x400,
        0x400,
        0x100,
        0x200,
        0x200,
        0x201,
        0x401,
        0x1,
        0x500,
        0x2,
        u32::MAX,
    ];
    a.w(0, rng.pick(&flags));
    a.w(
        4,
        if rng.chance(9, 10) {
            nobj as u32
        } else {
            count(rng)
        },
    );
    if rng.chance(1, 12) {
        counts[0] = count(rng);
    }
    a.p(rng, 8, words(&objs));
    a.p(rng, 16, words(&counts));
    a.p(rng, 24, words(&props));
    let v: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    a.p(rng, 32, v);
    a.q(48, rng.interesting());
    ("Ioctl", [fd, drm(0xbc, 56), base, 0, 0, 0], a.done())
}

/// A call on the virtio-gpu render node at `fd`.
fn render(rng: &mut Rng, fd: u64, base: u64) -> Call {
    let (nr, size) = match rng.below(24) {
        0 | 1 => (0x41, 16),
        2..=6 => (0x42, 32),
        7 => (0x43, 16),
        8..=11 => (0x44, 56),
        12 => (0x45, 16),
        13 | 14 => (0x46, 44),
        15 | 16 => (0x47, 44),
        17 => (0x48, 8),
        18 => (0x49, 24),
        19 => (0x4b, 16),
        20 => (0x4a, 56),
        21 => (0x09, 8),
        22 => (0x2d, 12),
        _ => (0x2e, 12),
    };
    let mut a = Arg::new(base, size);
    match nr {
        0x41 => a.w(8, id(rng)),
        0x42 => {
            // A few commands: a header (command, object type, length in
            // words) and words of anything.
            let mut c = Vec::new();
            for _ in 0..rng.below(6) {
                let n = rng.below(14) as u32;
                let cmd = rng.below(56) as u32;
                let obj = rng.below(12) as u32;
                c.push(cmd | (obj << 8) | (n << 16));
                for _ in 0..n {
                    c.push(if rng.chance(1, 2) { id(rng) } else { odd(rng) });
                }
            }
            let said = match rng.below(10) {
                0 => odd(rng),
                1 => (c.len() as u32 * 4).wrapping_add(rng.pick(&[1, 2, 3, 4, 0x1000])),
                _ => c.len() as u32 * 4,
            };
            a.w(0, rng.pick(&[0, 0, 0, 1, 2, 3, 4, u32::MAX]));
            a.w(4, said);
            a.p(rng, 8, words(&c));
            let n = rng.pick(&[0, 0, 0, 1, 4, u32::MAX]);
            let handles = ids(rng, 4);
            a.p(rng, 16, handles);
            a.w(24, n);
            a.w(28, rng.pick(&[u32::MAX, 220, 222, 3, 4, 5]));
        }
        0x43 => {
            a.q(0, rng.below(12));
            a.out(rng, 8, 8);
        }
        0x44 => {
            let buffer = rng.chance(1, 3);
            a.w(0, if buffer { 0 } else { rng.below(10) as u32 });
            a.w(4, rng.pick(&[1, 2, 3, 64, 67, 100, 134, 0, 500]));
            a.w(8, rng.pick(&[1, 2, 8, 16, 0x40, 0x0a, 0x4000, u32::MAX]));
            a.w(
                12,
                if buffer {
                    rng.pick(&[64, 4096, 1 << 20, 0])
                } else {
                    dim(rng)
                },
            );
            for off in [16, 20, 24] {
                a.w(off, if rng.chance(3, 4) { 1 } else { dim(rng) });
            }
            a.w(28, rng.pick(&[0, 0, 0, 1, 12, 13, u32::MAX]));
            a.w(32, rng.pick(&[0, 0, 0, 1, 4, 64, u32::MAX]));
            a.w(36, if rng.chance(7, 8) { 0 } else { odd(rng) });
            a.w(48, if rng.chance(1, 2) { 4096 } else { odd(rng) });
            // (A buffer may be 256 MiB, and the device keeps a copy of
            // each up to a gigabyte of them: by design, and more than a
            // case may allocate at once.)
            let width = u32::from_le_bytes(a.b[12..16].try_into().unwrap());
            if a.b[..4] == [0; 4] && width > 64 << 20 {
                a.w(12, 64 << 20);
            }
        }
        0x45 | 0x48 | 0x09 | 0x2d => {
            a.w(0, id(rng));
            a.w(4, rng.pick(&[0, 1, 2, 0o2000000, u32::MAX]));
        }
        0x46 | 0x47 => {
            a.w(0, id(rng));
            for off in [4, 8, 12] {
                a.w(
                    off,
                    if rng.chance(3, 4) {
                        rng.below(8) as u32
                    } else {
                        odd(rng)
                    },
                );
            }
            for off in [16, 20, 24] {
                a.w(
                    off,
                    if rng.chance(3, 4) {
                        rng.range(1, 64) as u32
                    } else {
                        dim(rng)
                    },
                );
            }
            a.w(28, rng.pick(&[0, 0, 0, 1, 12, 40, u32::MAX]));
            a.w(32, if rng.chance(3, 4) { 0 } else { odd(rng) });
            a.w(36, if rng.chance(3, 4) { 0 } else { odd(rng) });
            a.w(40, if rng.chance(3, 4) { 0 } else { odd(rng) });
        }
        0x49 => {
            a.w(0, rng.pick(&[1, 2, 2, 0, 3, u32::MAX]));
            a.w(4, rng.below(3) as u32);
            let n = rng.pick(&[0, 8, 308, 1024, 1 << 20, u32::MAX]);
            a.out(rng, 8, 0x400);
            a.w(16, n);
        }
        0x4b => {
            let n = rng.pick(&[0, 1, 1, 2, 3, 17, u32::MAX]);
            a.w(0, n);
            let params: Vec<u8> = (0..4)
                .flat_map(|_| [rng.range(1, 4), rng.below(4)])
                .flat_map(u64::to_le_bytes)
                .collect();
            a.p(rng, 8, params);
        }
        0x2e => a.w(8, rng.pick(&[220, 221, 222, 3, 4, 5, 6, 7, 8, u32::MAX])),
        _ => {
            for off in (0..size).step_by(4) {
                a.w(off, if rng.chance(1, 2) { id(rng) } else { odd(rng) });
            }
        }
    }
    ("Ioctl", [fd, drm(nr, size), base, 0, 0, 0], a.done())
}

/// `snd_pcm_hw_params`: the masks and intervals as a program that asks for
/// stereo at 48 kHz would have them, and then one or two that no program
/// would.
fn hw_params(rng: &mut Rng, a: &mut Arg) {
    for off in (4..100).step_by(4) {
        a.w(off, u32::MAX);
    }
    // An interval is its ends and its flags: open ends (1, 2), integer (4),
    // empty (8).
    let iv = |k: usize| 260 + (k - 8) * 12;
    for k in 8..20 {
        a.w(iv(k), 0);
        a.w(iv(k) + 4, u32::MAX);
    }
    let exact: [(usize, u32); 5] = [(8, 16), (10, 2), (11, 48000), (13, 1024), (17, 4096)];
    for (k, v) in exact {
        if rng.chance(2, 3) {
            a.w(iv(k), v);
            a.w(iv(k) + 4, v);
            a.w(iv(k) + 8, 4);
        }
    }
    for _ in 0..rng.below(3) {
        let k = rng.range(8, 20) as usize;
        let (lo, hi) = (odd(rng), odd(rng));
        a.w(iv(k), lo);
        a.w(iv(k) + 4, hi);
        a.w(iv(k) + 8, rng.below(16) as u32);
    }
    if rng.chance(1, 5) {
        let off = 4 + 32 * rng.below(3) as usize;
        a.w(off, odd(rng));
        a.w(off + 4, 0);
    }
    a.w(0, rng.pick(&[0, 0, 1, 2, 4, u32::MAX]));
    let one = 1 << rng.below(20);
    a.w(512, rng.pick(&[u32::MAX, u32::MAX, 0, 0xfff00, 0x7, one]));
}

/// A call on a PCM device at `fd`.
fn pcm(rng: &mut Rng, fd: u64, base: u64) -> Call {
    let frames = |rng: &mut Rng| match rng.below(6) {
        0 => rng.interesting(),
        1 => 0,
        _ => rng.range(1, 5000),
    };
    let req: u64 = match rng.below(40) {
        0..=3 => 0xc260_4110,
        4..=8 => 0xc260_4111,
        9 => 0x4112,
        10..=12 => 0xc088_4113,
        13 => 0x8098_4120,
        14 => 0x8008_4121,
        15 => 0x4122,
        16..=18 => 0xc088_4123,
        19 => 0x8018_4132,
        20..=22 => 0x4140,
        23 => 0x4141,
        24 | 25 => 0x4142,
        26 => 0x4143,
        27 => 0x4144,
        28 => 0x4004_4145,
        29 | 30 => 0x4008_4146,
        31 => 0x4008_4149,
        32 => 0x4148,
        33..=35 => 0x4018_4150,
        36 | 37 => 0x8018_4151,
        38 => rng.pick(&[
            0x8004_4100,
            0x8120_4101,
            0x4004_4103,
            0x4147,
            0x4160,
            0x4161,
        ]),
        _ => rng.pick(&[
            0x4018_4152,
            0x8018_4153,
            0xc098_4124,
            0x4004_4102,
            0x4004_4104,
        ]),
    };
    let size = ((req >> 16) & 0x3fff) as usize;
    let mut a = Arg::new(base, size.max(8));
    match req & 0xff {
        0x10 | 0x11 => hw_params(rng, &mut a),
        0x13 => {
            a.w(0, rng.below(3) as u32);
            for off in [16, 32, 40, 48, 56, 64] {
                let v = match rng.below(4) {
                    0 => rng.interesting(),
                    1 => 0,
                    _ => rng.pick(&[1, 1024, 4096, 0x4000_0000_0000_0000]),
                };
                a.q(off, v);
            }
        }
        0x23 => {
            a.w(0, rng.below(8) as u32);
            a.q(72, frames(rng));
            a.q(80, frames(rng));
        }
        0x46 | 0x49 => a.q(0, frames(rng)),
        0x50..=0x53 => {
            let n = frames(rng);
            let data = rng.bytes((n as usize).min(256) * 4);
            a.p(rng, 8, data);
            a.q(16, n);
        }
        0x32 => a.w(0, rng.below(4) as u32),
        _ => a.w(0, odd(rng)),
    }
    let arg = if req == 0x4004_4145 {
        rng.below(3)
    } else {
        base
    };
    ("Ioctl", [fd, req, arg, 0, 0, 0], a.done())
}

/// A call on the sound card's control device at `fd`.
fn control(rng: &mut Rng, fd: u64, base: u64) -> Call {
    let reqs = [
        0x8004_5500u64,
        0x8178_5501,
        0xc050_5510,
        0xc110_5511,
        0xc4c8_5512,
        0xc4c8_5513,
        0x4040_5514,
        0x4040_5515,
        0xc004_5516,
        0xc008_551a,
        0xc008_551b,
        0xc008_551c,
        0x8004_5530,
        0xc120_5531,
        0x4004_5532,
        0xc004_5520,
        0x8004_55d1,
    ];
    let req = rng.pick(&reqs);
    let size = ((req >> 16) & 0x3fff) as usize;
    let mut a = Arg::new(base, size.max(8));
    match req & 0xff {
        0x10 => {
            a.w(0, rng.pick(&[0, 0, 1, 4, 5, u32::MAX]));
            a.w(4, count(rng));
            a.out(rng, 16, 0x400);
        }
        0x11..=0x15 => {
            a.w(0, rng.pick(&[1, 2, 3, 4, 0, 5, u32::MAX]));
            a.w(4, rng.pick(&[2, 2, 2, 0, 3, u32::MAX]));
            if rng.chance(1, 3) {
                a.b[16..16 + 14].copy_from_slice(b"Master Playbac");
            }
            a.w(60, rng.pick(&[0, 0, 1, u32::MAX]));
            for off in (72..72 + 64).step_by(8) {
                a.q(
                    off,
                    if rng.chance(1, 2) {
                        rng.below(70000)
                    } else {
                        rng.interesting()
                    },
                );
            }
        }
        0x1a..=0x1c => {
            a.w(0, rng.pick(&[1, 2, 3, 4, 0, u32::MAX]));
            a.w(4, count(rng).wrapping_mul(4));
        }
        0x31 => {
            a.w(0, rng.pick(&[0, 0, 1, u32::MAX]));
            a.w(4, rng.pick(&[0, 0, 1, u32::MAX]));
            a.w(8, rng.pick(&[0, 1, 2, u32::MAX]));
        }
        _ => a.w(0, odd(rng)),
    }
    ("Ioctl", [fd, req, base, 0, 0, 0], a.done())
}

/// A call on the sound timer at `fd`.
fn timer(rng: &mut Rng, fd: u64, base: u64) -> Call {
    let reqs = [
        0x8004_5400u64,
        0xc014_5401,
        0x4004_5402,
        0xc0f8_5403,
        0x4048_5404,
        0xc050_5405,
        0x4034_5410,
        0x4034_5410,
        0x80e8_5411,
        0x4050_5412,
        0x4050_5412,
        0x8060_5414,
        0x54a0,
        0x54a0,
        0x54a1,
        0x54a2,
        0x54a3,
        0x4004_54a4,
    ];
    let req = rng.pick(&reqs);
    let size = ((req >> 16) & 0x3fff) as usize;
    let mut a = Arg::new(base, size.max(8));
    match req & 0xff {
        0x10 | 0x01 | 0x03 | 0x04 | 0x05 => {
            // A timer's id: class, subclass, card, device, subdevice.
            // (The PCM streams' timers are the ones there are.)
            let class = rng.pick(&[3u32, 3, 3, 3, 1, 2, 0, 4, u32::MAX]);
            a.w(0, class);
            a.w(4, rng.pick(&[0, 0, 0, 1, u32::MAX]));
            a.w(8, rng.pick(&[0, 0, 0, 0, u32::MAX, 1]));
            a.w(12, rng.pick(&[0, 0, 0, 0, 1, u32::MAX]));
            a.w(16, rng.pick(&[0, 0, 1, 1, 2, u32::MAX]));
        }
        0x12 => {
            a.w(0, rng.below(8) as u32);
            a.w(4, rng.pick(&[1, 1, 0, 2, 1000, u32::MAX, 0x7fff_ffff]));
            a.w(8, rng.pick(&[0, 32, 1, 1024, 1025, u32::MAX]));
            a.w(16, odd(rng));
        }
        _ => a.w(0, rng.below(3) as u32),
    }
    ("Ioctl", [fd, req, base, 0, 0, 0], a.done())
}

/// A call on an input device at `fd`.
fn evdev(rng: &mut Rng, fd: u64, base: u64) -> Call {
    let len = u64::from(rng.pick(&[0u32, 1, 4, 8, 64, 96, 256, 0x3ff, 0x3fff]));
    let read = |nr: u64| 0x8000_4500 | (len << 16) | nr;
    let req = match rng.below(24) {
        0 => 0x8004_4501,
        1 => 0x8008_4502,
        2 => 0x8008_4503,
        3 => 0x4008_4503,
        4 => 0x8008_4504,
        5 => 0x4008_4504,
        6 => read(rng.range(6, 10)),
        7 => read(0x0a),
        8 => read(rng.range(0x18, 0x1c)),
        9..=11 => read(0x20 + rng.below(0x20)),
        12 | 13 => 0x8018_4540 + rng.below(0x40),
        14 | 15 => 0x4018_45c0 + rng.below(0x40),
        16 => 0x4004_4590,
        // (Revoked, a descriptor takes nothing more.)
        17 if rng.chance(1, 4) => 0x4004_4591,
        17 => 0x8004_4501,
        18 => 0x4004_45a0,
        19 => 0x4030_4580,
        20 => 0x4004_4581,
        21 => 0x8004_4584,
        22 => 0x8010_4592 | (len << 16),
        _ => 0x4010_4593,
    };
    let mut a = Arg::new(base, 0x400);
    for off in (0..48).step_by(4) {
        a.w(
            off,
            if rng.chance(1, 2) {
                rng.below(4) as u32
            } else {
                odd(rng)
            },
        );
    }
    // (Grab and revoke take their argument by value.)
    let arg = if matches!(req, 0x4004_4590 | 0x4004_4591) && rng.chance(1, 2) {
        rng.below(2)
    } else {
        base
    };
    ("Ioctl", [fd, req, arg, 0, 0, 0], a.done())
}

/// A call on the virtual terminal at `fd`.
fn vt(rng: &mut Rng, fd: u64, base: u64) -> Call {
    let by_value = [
        (0x5605u64, 3u64),
        (0x5606, 8),
        (0x5608, 8),
        (0x4b3a, 3),
        (0x4b45, 6),
        (0x4b32, 9),
        (0x4b2f, 3000),
        (0x4b30, 3000),
        (0x4b4e, 70),
        (0x560c, 3),
    ];
    if rng.chance(1, 2) {
        let (req, n) = rng.pick(&by_value);
        let v = if rng.chance(1, 8) {
            rng.interesting()
        } else {
            rng.below(n)
        };
        return ("Ioctl", [fd, req, v, 0, 0, 0], Vec::new());
    }
    let reqs = [
        0x5600u64, 0x5601, 0x5602, 0x5602, 0x5603, 0x5604, 0x5609, 0x560a, 0x560f, 0x4b31, 0x4b33,
        0x4b3b, 0x4b44, 0x4b46, 0x4b47, 0x4b48, 0x4b49, 0x4b4b, 0x4b4d, 0x4b51, 0x4b62, 0x4b63,
        0x4b64, 0x4b66, 0x4b67, 0x4b72, 0x4b52, 0x4b53, 0x4b40, 0x4b41, 0x4b60, 0x4b61, 0x4b70,
        0x4b71, 0x4b6b, 0x4b6c, 0x4b6d,
    ];
    let mut a = Arg::new(base, 64);
    // `vt_mode`: mode, waitv, and three signals.
    a.b[0] = rng.pick(&[0, 1, 1, 2, 255]);
    a.b[1] = rng.below(2) as u8;
    for off in [2, 4, 6] {
        a.h(off, rng.pick(&[0, 10, 12, 64, 65, 0xffff]));
    }
    if rng.chance(1, 2) {
        for off in (0..32).step_by(4) {
            a.w(off, odd(rng));
        }
    }
    a.out(rng, 8, 0x200);
    a.out(rng, 16, 0x200);
    ("Ioctl", [fd, rng.pick(&reqs), base, 0, 0, 0], a.done())
}

/// A call on one end of a pty at `fd`.
fn pty(rng: &mut Rng, fd: u64, base: u64) -> Call {
    let by_value = [
        (0x5409u64, 3u64),
        (0x540a, 5),
        (0x540b, 4),
        (0x540e, 2),
        (0x5425, 3),
        (0x5441, 0o4000003),
        (0x4004_5436, 66),
        (0x5422, 1),
        (0x5437, 1),
        (0x540c, 1),
        (0x540d, 1),
        (0x5427, 1),
        (0x5428, 1),
    ];
    if rng.chance(1, 3) {
        let (req, n) = rng.pick(&by_value);
        let v = if rng.chance(1, 8) {
            rng.interesting()
        } else {
            rng.below(n)
        };
        return ("Ioctl", [fd, req, v, 0, 0, 0], Vec::new());
    }
    let reqs = [
        0x5401u64,
        0x5402,
        0x5402,
        0x5403,
        0x5404,
        0x5405,
        0x5406,
        0x5407,
        0x5408,
        0x540f,
        0x5410,
        0x5411,
        0x5412,
        0x5413,
        0x5414,
        0x5414,
        0x541b,
        0x5420,
        0x5423,
        0x5424,
        0x5429,
        0x8004_5430,
        0x4004_5431,
        0x8004_5432,
        0x8004_5438,
        0x8004_5439,
        0x8004_5440,
        0x802c_542a,
        0x402c_542b,
        0x402c_542c,
        0x402c_542d,
        0x541c,
        0x541d,
        0x5415,
        0x5418,
    ];
    let req = rng.pick(&reqs);
    let mut a = Arg::new(base, 64);
    match req {
        // `termios`: the four flag words, the line discipline, the
        // control characters.
        0x5402..=0x5408 | 0x402c_542b..=0x402c_542d => {
            let flags = [
                [0x500u32, 0, 0x2d02, 0x1c00, 0xffff_ffff],
                [5, 0, 1, 4, 0xffff_ffff],
                [0xbf, 0, 0x30, 0x1000, 0xffff_ffff],
                [0x8a3b, 0, 0x8a31, 2, 0xffff_ffff],
            ];
            for (i, of) in flags.iter().enumerate() {
                a.w(4 * i, rng.pick(of));
            }
            a.b[16] = rng.pick(&[0, 0, 1, 255]);
            for b in &mut a.b[17..36] {
                *b = rng.pick(&[0, 1, 3, 4, 0x7f, 0x15, 0x11, 0x13, 255]);
            }
            a.w(36, odd(rng));
            a.w(40, odd(rng));
        }
        0x5414 => {
            for off in [0, 2, 4, 6] {
                a.h(off, rng.pick(&[0, 1, 24, 80, 0xffff]));
            }
        }
        _ => a.w(
            0,
            if rng.chance(1, 2) {
                rng.below(70) as u32
            } else {
                odd(rng)
            },
        ),
    }
    ("Ioctl", [fd, req, base, 0, 0, 0], a.done())
}

/// What a device takes by `write`: input events, PCM frames, what a
/// terminal reads as keys and control characters.
fn written(rng: &mut Rng, dev: usize) -> Vec<u8> {
    match dev {
        3 | 4 => {
            // `input_event`s: a time, a type, a code, a value.
            let mut b = Vec::new();
            for _ in 0..rng.range(1, 4) {
                b.extend_from_slice(&[0; 16]);
                b.extend_from_slice(
                    &(rng.pick(&[0u16, 1, 2, 3, 4, 0x11, 0x14, 0x15, 0xffff])).to_le_bytes(),
                );
                b.extend_from_slice(&(odd(rng) as u16).to_le_bytes());
                b.extend_from_slice(&odd(rng).to_le_bytes());
            }
            if rng.chance(1, 6) {
                b.truncate(rng.below(24) as usize);
            }
            b
        }
        9..=11 => {
            let keys: [&[u8]; 10] = [
                b"a", b"\n", b"\r", b"\x03", b"\x04", b"\x7f", b"\x15", b"\x1b[A", b"\x1a", b"\x1c",
            ];
            let mut b = Vec::new();
            for _ in 0..rng.range(1, 12) {
                b.extend_from_slice(rng.pick(&keys));
            }
            if rng.chance(1, 8) {
                b = rng.bytes(4096);
            }
            b
        }
        _ => {
            let n = rng.pick(&[0usize, 1, 4, 64, 1024, 4096, 16384]);
            rng.bytes(n)
        }
    }
}

/// One call on device `dev` of [`DEVS`], its argument block at `base`
/// (which has 0x2000 bytes to itself).
pub fn call(rng: &mut Rng, dev: usize, base: u64) -> Call {
    let dev = dev % DEVS.len();
    let fd = DEVS[dev].1;
    // What any descriptor takes, on a device.
    match rng.below(24) {
        0 | 1 => {
            let data = written(rng, dev);
            let n = if rng.chance(1, 12) {
                rng.interesting()
            } else {
                data.len() as u64
            };
            return ("Write", [fd, base, n, 0, 0, 0], vec![(base, data)]);
        }
        2 | 3 => {
            let n = rng.pick(&[0u64, 1, 8, 24, 64, 4096, 0x1_0000]);
            return ("Read", [fd, base, n, 0, 0, 0], Vec::new());
        }
        4 => {
            // Mapped: a dumb buffer or a resource by the offset its map
            // call gave (the handle in the high word; the sound card's
            // are fixed), or by any.
            let off = match rng.below(6) {
                0 => 0,
                1 => 0x8000_0000,
                2 => 0x8100_0000,
                3 => rng.interesting() & !0xfff,
                _ => (rng.range(1, 6) << 32) + 0x1000 * rng.pick(&[0, 0, 0, 1, 0x100]),
            };
            let len = rng.pick(&[0x1000u64, 0x4000, 0x10_0000, 0x4b_0000, 1 << 32]);
            let prot = rng.pick(&[1u64, 3, 3]);
            return (
                "Mmap",
                [0, len, prot, rng.pick(&[1, 1, 2]), fd, off],
                Vec::new(),
            );
        }
        5 => {
            // What the mapping holds, read by the kernel.
            return ("Write", [1, LAST, 0x2000, 0, 0, 0], Vec::new());
        }
        6 => {
            let mut b = (fd as u32).to_le_bytes().to_vec();
            b.extend_from_slice(&rng.pick(&[1u16, 4, 0x45, 0xffff]).to_le_bytes());
            b.extend_from_slice(&[0; 2]);
            return (
                "Ppoll",
                [base, 1, base + 16, 0, 8, 0],
                vec![(base, b), (base + 16, vec![0; 16])],
            );
        }
        7 if rng.chance(1, 12) => return ("Close", [fd, 0, 0, 0, 0, 0], Vec::new()),
        _ => {}
    }
    match dev {
        0 | 1 => match rng.below(8) {
            0 | 1 => atomic(rng, fd, base),
            2 => blob(rng, fd, base),
            _ => card(rng, fd, base),
        },
        2 => render(rng, fd, base),
        3 | 4 => evdev(rng, fd, base),
        5 => control(rng, fd, base),
        6 | 7 => pcm(rng, fd, base),
        8 => timer(rng, fd, base),
        9 => vt(rng, fd, base),
        _ => pty(rng, fd, base),
    }
}

/// Calls that set a device up as a program would before it does anything
/// else with it: a KMS client with a framebuffer on the screen, a PCM
/// stream configured and prepared. What follows starts from there.
pub fn setup(rng: &mut Rng, dev: usize, base: u64) -> Vec<Call> {
    let dev = dev % DEVS.len();
    let fd = DEVS[dev].1;
    let io = |req: u64, a: Arg| -> Call { ("Ioctl", [fd, req, a.at, 0, 0, 0], a.done()) };
    match dev {
        0 | 1 => {
            let mut calls = Vec::new();
            for cap in [2u64, 3] {
                let mut a = Arg::new(base, 16);
                a.q(0, cap);
                a.q(8, 1);
                calls.push(io(drm(0x0d, 16), a));
            }
            // A dumb buffer (handle 1), two framebuffers of it (the first
            // ids made: 103 and 104), and one of them on the CRTC.
            let mut a = Arg::new(base, 32);
            a.w(0, 480);
            a.w(4, 640);
            a.w(8, 32);
            calls.push(io(drm(0xb2, 32), a));
            for _ in 0..2 {
                let mut a = Arg::new(base, 104);
                a.w(4, 640);
                a.w(8, 480);
                a.w(12, 0x3432_5258);
                a.w(20, 1);
                a.w(36, 2560);
                calls.push(io(drm(0xb8, 104), a));
            }
            let mut a = Arg::new(base, 104);
            a.q(0, base + 0x800);
            a.w(8, 1);
            a.w(12, 31);
            a.w(16, 103);
            a.w(32, 1);
            a.w(36, 25175);
            for (off, v) in [(4u16, 640u16), (6, 656), (8, 752), (10, 800)] {
                a.h(36 + off as usize, v);
            }
            for (off, v) in [(14u16, 480u16), (16, 490), (18, 492), (20, 525)] {
                a.h(36 + off as usize, v);
            }
            a.w(60, 60);
            a.more.push((base + 0x800, words(&[33])));
            calls.push(io(drm(0xa2, 104), a));
            // Two blobs of damage (105 and 106): a rectangle of the
            // screen, and one of nowhere.
            for rect in [[8u32, 8, 72, 40], [odd(rng), odd(rng), odd(rng), odd(rng)]] {
                let mut a = Arg::new(base, 16);
                a.q(0, base + 0x800);
                a.w(8, 16);
                a.more.push((base + 0x800, words(&rect)));
                calls.push(io(drm(0xbd, 16), a));
            }
            calls
        }
        6 | 7 => {
            let mut a = Arg::new(base, 608);
            let mut plain = Rng::new(0);
            hw_params(&mut plain, &mut a);
            let iv = |k: usize| 260 + (k - 8) * 12;
            for (k, v) in [(8, 16), (10, 2), (11, 48000), (13, 1024), (17, 4096)] {
                a.w(iv(k), v);
                a.w(iv(k) + 4, v);
                a.w(iv(k) + 8, 4);
            }
            a.w(0, 0);
            a.w(512, u32::MAX);
            let mut calls = vec![io(0xc260_4111, a)];
            if rng.chance(3, 4) {
                calls.push(("Ioctl", [fd, 0x4140, 0, 0, 0, 0], Vec::new()));
            }
            calls
        }
        8 => {
            // A PCM stream's timer, selected.
            let mut a = Arg::new(base, 52);
            a.w(0, 3);
            a.w(16, rng.below(2) as u32);
            vec![io(0x4034_5410, a)]
        }
        _ => Vec::new(),
    }
}

// ---- the host's side -----------------------------------------------------------------

/// A system call number no table has, which stands for the host's side of
/// a device doing something between two of the guest's calls: a frontend
/// reading the frame, sending input, taking or giving sound. The kernel
/// answers it `ENOSYS`; [`Hosted`] does what it says first, so that the
/// moves of a case hold the host's part too and replay with it.
pub const HOST: u64 = 0x0f05_0000;

/// Something the host's side does: the arguments of a [`HOST`] call.
pub fn host(rng: &mut Rng) -> [u64; 6] {
    let size = [
        0u64,
        1,
        200,
        320,
        480,
        640,
        1024,
        2160,
        4096,
        u64::from(u32::MAX),
    ];
    let what = rng.below(12);
    let (a, b) = match what {
        // The frame, since a generation.
        0..=4 => (rng.pick(&[u64::MAX, 0, 1, 2, 3]), 0),
        // The frontend's size (a side is 8192 pixels at most, and a
        // frame of that square is more than a case may allocate at once).
        5 => {
            let (w, h) = (rng.pick(&size), rng.pick(&size));
            (w, if w > 2160 && h > 2160 { 200 } else { h })
        }
        // Input: a kind, and two numbers (floats by their bits).
        6..=8 => {
            let f = [
                0.0,
                1.0,
                -1.0,
                319.5,
                1e9,
                -1e9,
                f64::NAN,
                f64::INFINITY,
                f64::MAX,
            ];
            let n = match rng.below(3) {
                0 => rng.pick(&f).to_bits(),
                1 => rng.below(0x300),
                _ => rng.interesting(),
            };
            (rng.below(12), n)
        }
        // Sound out of the guest and into it, so many bytes.
        _ => (rng.pick(&[0u64, 1, 3, 4, 1024, 19200, 65536]), rng.next()),
    };
    [what, rng.below(2), a, b, 0, 0]
}

/// The byte a guest that wants its pixels counted paints with.
pub const PAINT: u8 = 0xc5;

thread_local! {
    /// Frames this thread's [`host_act`] read that had [`PAINT`] in them.
    pub static PAINTED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Do what a [`HOST`] call says on `consoles`, as a frontend would and
/// holding the devices to what they promise one.
pub fn host_act(consoles: &[Console], args: [u64; 6]) {
    let Some(c) = consoles.get(args[1] as usize % consoles.len().max(1)) else {
        return;
    };
    let (a, b) = (args[2], args[3]);
    match args[0] {
        0..=4 => {
            let Some(screen) = &c.screen else { return };
            let (w, h) = screen.size();
            let before = screen.generation();
            let shown = screen.frame(a, &mut |f| {
                // What a frontend relies on: the pixels are all there,
                // and what changed is inside the frame.
                let (fw, fh, stride) = (f.width as usize, f.height as usize, f.stride as usize);
                assert!(stride >= fw * 4, "a stride of {stride} for {fw} pixels");
                assert!(
                    fh == 0 || f.data.len() >= stride * (fh - 1) + fw * 4,
                    "{} bytes for a frame of {fw} x {fh}",
                    f.data.len()
                );
                for &(x, y, dw, dh) in f.damage {
                    assert!(
                        u64::from(x) + u64::from(dw) <= fw as u64
                            && u64::from(y) + u64::from(dh) <= fh as u64,
                        "damage ({x}, {y}, {dw}, {dh}) outside a frame of {fw} x {fh}"
                    );
                }
                // (Read, as an encoder reads it; and told from an empty
                // screen where a client painted with `PAINT`.)
                let painted = f.data.iter().step_by(257).filter(|&&p| p == PAINT).count();
                if painted >= 2 {
                    PAINTED.with(|n| n.set(n.get() + 1));
                }
            });
            std::hint::black_box((w, h, before, shown));
            // (A picture of a small screen: one of the largest is
            // several copies of 256 MiB, which is the frontend's to ask
            // for and more than a case may hold.)
            if a == 3 && u64::from(w) * u64::from(h) <= 1 << 20 {
                std::hint::black_box(screen.capture_png());
            }
        }
        5 => {
            if let Some(screen) = &c.screen {
                screen.request_size(a as u32, b as u32);
            }
        }
        6..=8 => {
            let Some(controls) = &c.controls else { return };
            let f = f64::from_bits(b);
            let ev = match a {
                0 | 1 => Input::PointerMove { x: f, y: b as f64 },
                2 => Input::PointerMove {
                    x: (b & 0x3ff) as f64,
                    y: (b >> 10 & 0x3ff) as f64,
                },
                3 | 4 => Input::PointerButton {
                    button: if a == 3 {
                        0x110 + (b % 3) as u32
                    } else {
                        b as u32
                    },
                    pressed: b & 8 == 0,
                },
                5 => Input::Scroll { dx: f, dy: -f },
                6 => Input::PointerLeave,
                7..=9 => Input::Key {
                    code: if a == 9 { b as u32 } else { (b % 250) as u32 },
                    pressed: b & 0x100 == 0,
                },
                // (Of a size whose frame a case may allocate.)
                _ => Input::Resize {
                    width: b as u32,
                    height: ((b >> 32) as u32) % 2161,
                },
            };
            controls.input(ev);
        }
        _ => {
            let n = (a as usize).min(1 << 16);
            if args[0].is_multiple_of(2) {
                if let Some(out) = &c.audio_out {
                    let mut buf = vec![0u8; n];
                    let got = out.read(&mut buf);
                    assert!(got <= n, "{got} bytes of sound read into {n}");
                    std::hint::black_box(out.format());
                }
            } else if let Some(input) = &c.audio_in {
                let data: Vec<u8> = (0..n).map(|i| (b >> (i % 8 * 8)) as u8).collect();
                let took = input.write(&data);
                assert!(took <= n, "{took} bytes of sound taken of {n}");
                std::hint::black_box(input.format());
            }
            if let Some(clip) = &c.clipboard {
                if b & 1 == 0 {
                    std::hint::black_box((clip.generation(), clip.get()));
                } else {
                    clip.set(&"clip ".repeat(n % 64));
                }
            }
        }
    }
}

/// A script with the host's side in it: what `inner` plays, with each
/// [`HOST`] call of it acted on. A host's side that panics ends the
/// script, with what it said and the move that did it (which is then not
/// made) in [`Hosted::failed`].
pub struct Hosted<S> {
    pub inner: S,
    /// The machine's consoles, once it is made.
    pub consoles: Arc<OnceLock<Vec<Console>>>,
    pub failed: Failed,
}

/// Where a [`Hosted`] script leaves its host side's panic.
pub type Failed = Arc<Mutex<Option<(String, Op)>>>;

impl<S: Script> Script for Hosted<S> {
    fn next(&mut self, task: u32, mode32: bool, mem: &mut GuestMemory) -> Option<Op> {
        let op = self.inner.next(task, mode32, mem)?;
        if let What::Sys { nr: HOST, args, .. } = op.what
            && let Some(consoles) = self.consoles.get()
            && let Some(msg) = super::panics_quietly(|| host_act(consoles, args))
        {
            *self.failed.lock().unwrap() = Some((msg, op));
            return None;
        }
        Some(op)
    }

    fn result(&mut self, task: u32, op: &Op, ret: u64) {
        self.inner.result(task, op, ret);
    }

    fn forked(&mut self, parent: u32, child: u32) {
        self.inner.forked(parent, child);
    }
}

// ---- a machine with its host's side ------------------------------------------------------

/// An argument that stands for the descriptor the last `open` (or the
/// last call that made one) returned, where a script substitutes it.
pub const ORIG: u64 = 0x0419_0419_0419_0419;

type Tracer = Box<dyn Fn() -> Vec<Op> + Send + Sync>;

/// A machine that plays `script`, with the host's side of its devices
/// acted on as the script says; and where that side's panic is left.
pub fn machine<S: Script + 'static>(
    cfg: Config,
    devices: Devices,
    script: S,
    tick: Arc<AtomicU64>,
) -> (Machine, Failed) {
    let consoles = Arc::new(OnceLock::new());
    let failed = Arc::new(Mutex::new(None));
    let hosted = Hosted {
        inner: script,
        consoles: Arc::clone(&consoles),
        failed: Arc::clone(&failed),
    };
    // (With the directory an X display's socket is made in.)
    let mut mounts = mounts_with(&cfg, &[]);
    let _ = mounts.mkdir("/tmp/.X11-unix", 0o1777);
    let m = Machine::with_devices(cfg, mounts, devices, Box::new(hosted), tick);
    let _ = consoles.set(m.consoles.clone());
    (m, failed)
}

/// Run `ops` on a fresh machine: the panic's message if the host panicked.
pub fn replay_fails(name: &str, cfg: Config, devices: Devices, ops: &[Op]) -> Option<String> {
    let cfg = Config {
        budget: ops.len() as u64 + 1,
        ..cfg
    };
    let shown = ops.to_vec();
    let armed = arm(name, move || reproducer(&cfg, &shown));
    let (m, host) = machine(cfg, devices, Replay::new(ops), armed.ticker());
    let failed = panics_quietly(|| {
        m.run();
    });
    let dropped = panics_quietly(move || drop(m));
    let host = host.lock().unwrap().take().map(|(msg, _)| msg);
    failed.or(host).or(dropped)
}

/// Run `ops` on a fresh machine: what a regression test calls with a
/// minimized reproducer.
pub fn replay(cfg: Config, devices: Devices, ops: &[Op]) -> Ran {
    let cfg = Config {
        budget: ops.len() as u64 + 1,
        ..cfg
    };
    let shown = ops.to_vec();
    let armed = arm("devices", move || reproducer(&cfg, &shown));
    let (m, host) = machine(cfg, devices, Replay::new(ops), armed.ticker());
    let ran = m.finish();
    if let Some((msg, _)) = host.lock().unwrap().take() {
        panic!("the host's side: {msg}");
    }
    ran
}

/// A failing list of moves with less in each: without the memory a move
/// writes and the arguments it passes, as far as it still fails.
pub fn simplify(mut ops: Vec<Op>, same: &mut dyn FnMut(&[Op]) -> bool) -> Vec<Op> {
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
pub fn case<S: Script + 'static>(
    name: &str,
    cfg: Config,
    devices: Devices,
    seed: u64,
    guest: S,
) -> Result<u64, Failure> {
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
    let (m, host) = machine(cfg, devices, guest, armed.ticker());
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
    let mut same =
        |ops: &[Op]| replay_fails(name, cfg, devices, ops).is_some_and(|m| place(&m) == want);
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
             NIXVM_FUZZ_CASES=1\n  reproducer ({} moves, on a machine with Devices::{devices:?}):\n{}",
            min.len(),
            reproducer(&cfg, &min)
        ),
    })
}
