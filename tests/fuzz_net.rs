//! Fuzzes what a network peer says to nixvm: the bytes of whoever
//! connects to, or answers, something nixvm serves or asks. None of it
//! uses the network: every peer is a socket pair or a state machine fed
//! from here.
//!
//! - `vnc_viewer` (feature `vnc`): a viewer of the VNC server
//!   ([`nixvm::vnc::serve_stream`]) over a socket pair, on a console made
//!   here (a screen with a picture, a clipboard, sound to play): the
//!   handshake, then client messages by the protocol's layouts (pixel
//!   formats of every depth and shift, encodings, update requests, keys
//!   and pointers, cut text short and extended, sizes asked for, the QEMU
//!   extensions), cut short, or changed as bytes. Everything the server
//!   sends is read and thrown away.
//!
//! ```text
//! cargo test --features vnc,tunnel,fetch,darwin --test fuzz_net -- --nocapture
//! NIXVM_FUZZ_SECS=300 cargo test --features vnc --test fuzz_net vnc_viewer -- --nocapture
//! ```
//!
//! The knobs are `tests/fuzz_syscalls.rs`'s.

#![cfg(all(target_os = "linux", target_arch = "x86_64"))]
#![allow(dead_code, unused_imports)]

mod fuzz_common;

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use fuzz_common::{Rng, check_bytes, drive, mutate};

#[global_allocator]
static ALLOC: fuzz_common::CapAlloc = fuzz_common::CapAlloc;

// ---- a console made here ---------------------------------------------------------------

/// A console whose every part is this test's: a screen with a picture
/// that changes each time it is looked at, a clipboard, sound to play,
/// and controls that count what they are sent.
#[cfg(feature = "vnc")]
mod fake {
    use super::*;
    use nixvm::console::{
        AudioFormat, AudioOut, Clipboard, Console, Controls, Frame, Input, PixelFormat, Screen,
    };

    pub struct Fake {
        size: Mutex<(u32, u32)>,
        generation: AtomicU64,
        pub inputs: AtomicU64,
        clip: Mutex<(u64, Option<String>)>,
    }

    impl Screen for Fake {
        fn size(&self) -> (u32, u32) {
            *self.size.lock().unwrap()
        }

        fn generation(&self) -> u64 {
            self.generation.load(Ordering::Relaxed)
        }

        fn frame(&self, since: u64, show: &mut dyn FnMut(Frame<'_>)) -> Option<u64> {
            // Another picture each time it is asked for: every request is
            // answered with pixels.
            let generation = self.generation.fetch_add(1, Ordering::Relaxed) + 1;
            if generation == since {
                return None;
            }
            let (w, h) = self.size();
            let stride = w * 4 + 8;
            let mut data = vec![0u8; (stride * h) as usize];
            for (i, b) in data.iter_mut().enumerate() {
                *b = (i as u64).wrapping_mul(generation + 7).to_le_bytes()[1];
            }
            // A band of one colour, which the encoders treat as its own.
            for b in data.iter_mut().take((stride * (h / 2)) as usize) {
                *b = 0x40;
            }
            let damage = [(0, 0, w / 2, h / 2), (w / 2, h / 2, w - w / 2, h - h / 2)];
            show(Frame {
                data: &data,
                width: w,
                height: h,
                stride,
                format: if generation % 2 == 0 {
                    PixelFormat::Rgba8888
                } else {
                    PixelFormat::Bgrx8888
                },
                damage: if generation % 3 == 0 { &[] } else { &damage },
            });
            Some(generation)
        }

        fn request_size(&self, width: u32, height: u32) {
            // (A frontend may ask for 8192 a side. One of these is as
            // large as a case may allocate.)
            *self.size.lock().unwrap() = (width.clamp(1, 512), height.clamp(1, 512));
            self.generation.fetch_add(1, Ordering::Relaxed);
        }
    }

    impl Controls for Fake {
        fn input(&self, ev: Input) {
            std::hint::black_box(ev);
            self.inputs.fetch_add(1, Ordering::Relaxed);
        }
    }

    impl AudioOut for Fake {
        fn format(&self) -> Option<AudioFormat> {
            Some(AudioFormat {
                rate: 48000,
                channels: 2,
            })
        }

        fn read(&self, buf: &mut [u8]) -> usize {
            let n = buf.len().min(960);
            buf[..n].fill(0x11);
            n
        }
    }

    impl Clipboard for Fake {
        fn generation(&self) -> u64 {
            self.clip.lock().unwrap().0
        }

        fn get(&self) -> Option<String> {
            self.clip.lock().unwrap().1.clone()
        }

        fn set(&self, text: &str) {
            let mut c = self.clip.lock().unwrap();
            c.0 += 1;
            c.1 = Some(text.to_string());
        }
    }

    /// The console, and the thing itself to ask what it was sent.
    pub fn console(w: u32, h: u32) -> (Console, Arc<Fake>) {
        let f = Arc::new(Fake {
            size: Mutex::new((w, h)),
            generation: AtomicU64::new(1),
            inputs: AtomicU64::new(0),
            clip: Mutex::new((1, Some("from the guest".to_string()))),
        });
        let console = Console {
            screen: Some(f.clone()),
            controls: Some(f.clone()),
            audio_out: Some(f.clone()),
            clipboard: Some(f.clone()),
            ..Console::default()
        };
        (console, f)
    }
}

// ---- the VNC server's viewer -----------------------------------------------------------

/// One RFB session with a viewer that says `input`, in four pieces with
/// the server given a moment to answer each (it handles what has arrived
/// together, and one update is the answer to all of it), and then hangs
/// up: how many input events it made.
#[cfg(feature = "vnc")]
fn vnc_session(input: &[u8]) -> u64 {
    use std::io::{Read, Write};
    use std::net::Shutdown;
    use std::os::unix::net::UnixStream;

    /// Hangs the viewer up when the server is done, however it ended.
    struct HangUp<'a>(&'a UnixStream);
    impl Drop for HangUp<'_> {
        fn drop(&mut self) {
            let _ = self.0.shutdown(Shutdown::Both);
        }
    }

    let (console, fake) = fake::console(96, 64);
    let (ours, theirs) = UnixStream::pair().unwrap();
    let heard = AtomicU64::new(0);
    std::thread::scope(|s| {
        // What the server says is read to its end, so that it never waits
        // for the viewer to.
        let mut rd = ours.try_clone().unwrap();
        let heard = &heard;
        s.spawn(move || {
            let mut buf = vec![0u8; 1 << 16];
            while let Ok(n) = rd.read(&mut buf) {
                if n == 0 {
                    break;
                }
                heard.fetch_add(n as u64, Ordering::Relaxed);
            }
        });
        let wr = &ours;
        s.spawn(move || {
            let mut wr = wr;
            for piece in input.chunks(input.len().div_ceil(4).max(1)) {
                let before = heard.load(Ordering::Relaxed);
                if wr.write_all(piece).is_err() {
                    break;
                }
                // (Until it has said something more, or for 20 ms: a
                // piece may be one nothing answers.)
                for _ in 0..20 {
                    if heard.load(Ordering::Relaxed) != before {
                        break;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
            }
            let _ = wr.shutdown(Shutdown::Write);
        });
        let _hang_up = HangUp(&ours);
        let _ = nixvm::vnc::serve_stream(console, theirs);
    });
    // The server reads on a thread of its own: a panic there is one here.
    if let Some(msg) = fuzz_common::panicked_elsewhere("vnc-") {
        fuzz_common::rethrow(msg);
    }
    fake.inputs.load(Ordering::Relaxed)
}

#[cfg(feature = "vnc")]
pub fn vnc_viewer_target(input: &[u8]) {
    vnc_session(input);
}

/// What a viewer says: the handshake, then messages.
#[cfg(feature = "vnc")]
fn viewer(rng: &mut Rng) -> Vec<u8> {
    let mut out = Vec::new();
    let version = rng.pick(&[
        "RFB 003.008\n",
        "RFB 003.008\n",
        "RFB 003.008\n",
        "RFB 003.007\n",
        "RFB 003.003\n",
        "RFB 003.889\n",
        "RFB 004.000\n",
        "RFB 00x.008\n",
    ]);
    out.extend_from_slice(version.as_bytes());
    // The security type (none), where the version has the viewer choose,
    // and the shared flag.
    if !version.contains("003.003") {
        out.push(if rng.chance(1, 24) {
            rng.below(4) as u8
        } else {
            1
        });
    }
    out.push(rng.below(2) as u8);
    let encodings: [i32; 14] = [
        0,
        1,
        2,
        5,
        16,
        -223,
        -224,
        -239,
        -258,
        -259,
        -308,
        -312,
        0x574d_5601,
        0x4d45,
    ];
    for _ in 0..rng.range(1, 40) {
        match rng.below(16) {
            // SetPixelFormat: bits, depth, endianness, true colour, the
            // maxima and the shifts.
            0 | 1 => {
                out.extend_from_slice(&[0, 0, 0, 0]);
                let bpp = rng.pick(&[8u8, 16, 32, 32, 24, 0, 1, 64]);
                let depth = rng.pick(&[8u8, 15, 16, 24, 32, 0, 255]);
                out.extend_from_slice(&[bpp, depth, rng.below(2) as u8, rng.below(8).min(1) as u8]);
                for _ in 0..3 {
                    let max = rng.pick(&[255u16, 31, 63, 7, 3, 1, 0, 1023, 0xffff]);
                    out.extend_from_slice(&max.to_be_bytes());
                }
                for _ in 0..3 {
                    out.push(rng.pick(&[0u8, 8, 16, 24, 5, 11, 10, 3, 6, 31, 32, 63, 255]));
                }
                out.extend_from_slice(&[0, 0, 0]);
            }
            // SetEncodings.
            2 | 3 => {
                let n = rng.below(12) as u16;
                let said = if rng.chance(1, 24) {
                    rng.interesting() as u16
                } else {
                    n
                };
                out.extend_from_slice(&[2, 0]);
                out.extend_from_slice(&said.to_be_bytes());
                for _ in 0..n {
                    let e = if rng.chance(1, 8) {
                        rng.interesting() as i32
                    } else {
                        rng.pick(&encodings)
                    };
                    out.extend_from_slice(&e.to_be_bytes());
                }
            }
            // FramebufferUpdateRequest.
            4..=6 => {
                out.extend_from_slice(&[3, rng.below(2) as u8]);
                for _ in 0..4 {
                    let v = rng.pick(&[0u16, 1, 16, 64, 96, 0xffff]);
                    out.extend_from_slice(&v.to_be_bytes());
                }
            }
            // KeyEvent.
            7 | 8 => {
                out.extend_from_slice(&[4, rng.below(2) as u8, 0, 0]);
                let sym = match rng.below(4) {
                    0 => 0x20 + rng.below(0x60) as u32,
                    1 => 0xff00 + rng.below(0x100) as u32,
                    2 => rng.pick(&[0xffe1u32, 0xffe2, 0xffe3, 0xffe9, 0xfe03]),
                    _ => rng.interesting() as u32,
                };
                out.extend_from_slice(&sym.to_be_bytes());
            }
            // PointerEvent.
            9 | 10 => {
                out.extend_from_slice(&[5, rng.next() as u8]);
                for _ in 0..2 {
                    let v = rng.pick(&[0u16, 1, 50, 95, 96, 1000, 0xffff]);
                    out.extend_from_slice(&v.to_be_bytes());
                }
            }
            // ClientCutText: Latin-1, or (a negative length) extended.
            11 | 12 => {
                out.extend_from_slice(&[6, 0, 0, 0]);
                let mut body = Vec::new();
                let extended = rng.flip();
                if extended {
                    let flags = rng.pick(&[
                        0x1000_0001u32,
                        0x0100_0001,
                        0x0200_0001,
                        0x0400_0000,
                        0x0800_0001,
                        0x1000_0000,
                        0,
                        u32::MAX,
                    ]);
                    body.extend_from_slice(&flags.to_be_bytes());
                }
                match rng.below(4) {
                    0 => {}
                    // (What an extended one carries: a length, then the
                    // text deflated.)
                    1 => body.extend_from_slice(&[0, 0, 0, 5, 0x78, 0x9c, 0x4b, 0xcc, 0x04, 0, 0]),
                    2 => body.extend_from_slice(b"some text\r\nand more\r\n"),
                    _ => {
                        let n = rng.range(1, 600) as usize;
                        body.extend_from_slice(&rng.bytes(n));
                    }
                }
                let len = body.len() as i32;
                let len = if extended { -len } else { len };
                let len = if rng.chance(1, 24) {
                    rng.interesting() as i32
                } else {
                    len
                };
                out.extend_from_slice(&len.to_be_bytes());
                out.extend_from_slice(&body);
            }
            // SetDesktopSize: a size, and screens.
            13 => {
                out.extend_from_slice(&[251, 0]);
                for _ in 0..2 {
                    let v = rng.pick(&[0u16, 1, 64, 200, 512, 8192, 8193, 0xffff]);
                    out.extend_from_slice(&v.to_be_bytes());
                }
                let n = rng.below(3) as u8;
                out.extend_from_slice(&[n, 0]);
                out.extend_from_slice(&rng.bytes(usize::from(n) * 16));
            }
            // The QEMU extensions: keys by scancode, and sound.
            14 => {
                out.extend_from_slice(&[255, 0, 0, rng.below(2) as u8]);
                out.extend_from_slice(&(rng.interesting() as u32).to_be_bytes());
                let code = if rng.flip() {
                    rng.below(0x200) as u32
                } else {
                    rng.interesting() as u32
                };
                out.extend_from_slice(&code.to_be_bytes());
            }
            _ => match rng.below(5) {
                0 => out.extend_from_slice(&[255, 1, 0, 0]),
                1 => out.extend_from_slice(&[255, 1, 0, 1]),
                2 => {
                    out.extend_from_slice(&[255, 1, 0, 2]);
                    out.extend_from_slice(&[rng.below(8) as u8, rng.below(10) as u8]);
                    let rate = rng.pick(&[0u32, 1, 8000, 44100, 48000, 384_000, 384_001, u32::MAX]);
                    out.extend_from_slice(&rate.to_be_bytes());
                }
                // Fence, and continuous updates: not offered, and skipped.
                3 => {
                    out.extend_from_slice(&[248, 0, 0, 0]);
                    out.extend_from_slice(&(rng.interesting() as u32).to_be_bytes());
                    let n = rng.below(65) as u8;
                    out.push(n);
                    out.extend_from_slice(&rng.bytes(usize::from(n)));
                }
                _ => {
                    out.push(150);
                    out.extend_from_slice(&rng.bytes(9));
                }
            },
        }
    }
    out
}

#[cfg(feature = "vnc")]
#[test]
fn vnc_viewer() {
    let name = "vnc_viewer";
    drive(name, 300, |seed| {
        let mut rng = Rng::new(seed);
        let mut input = viewer(&mut rng);
        if rng.chance(1, 4) {
            mutate(&mut rng, &mut input);
        }
        check_bytes(name, seed, &input, &vnc_viewer_target).map(|()| 1)
    });
}

/// The viewers made are ones the server serves: of a few, most get past
/// the handshake and are heard (their keys and pointer moves arrive).
#[cfg(feature = "vnc")]
#[test]
fn the_viewers_made_are_served() {
    let mut heard = 0;
    for seed in 0..40 {
        heard += u64::from(vnc_session(&viewer(&mut Rng::new(0x5eed + seed))) > 0);
    }
    assert!(heard >= 20, "{heard} of 40 viewers were heard");
}

/// A viewer that asks for pixels of a colour map (eight bits, not true
/// colour) is sent the map: its 256 entries were scaled to sixteen bits
/// in sixteen.
#[cfg(feature = "vnc")]
#[test]
fn a_viewer_that_asks_for_a_colour_map_is_sent_one() {
    let mut v = b"RFB 003.008\n\x01\x00".to_vec();
    // SetPixelFormat: 8 bits a pixel, depth 8, and no true colour.
    v.extend_from_slice(&[0, 0, 0, 0, 8, 8, 0, 0]);
    v.extend_from_slice(&[0; 12]);
    // And a key, to know it was served after.
    v.extend_from_slice(&[4, 1, 0, 0, 0, 0, 0, 0x61]);
    // (The key, and its release when the viewer went.)
    assert!(vnc_session(&v) >= 1);
}

/// A fence (which nixvm doesn't offer, and skips) is three bytes of
/// padding, flags, and a payload with its length: one byte more was
/// skipped, the payload's first byte taken for its length, and what
/// came after read from the wrong place.
#[cfg(feature = "vnc")]
#[test]
fn a_fence_is_skipped_whole() {
    let mut v = b"RFB 003.008\n\x01\x00".to_vec();
    v.extend_from_slice(&[248, 0, 0, 0, 0, 0, 0, 1, 4, 9, 9, 9, 9]);
    // A key after it: `a`, pressed.
    v.extend_from_slice(&[4, 1, 0, 0, 0, 0, 0, 0x61]);
    assert!(vnc_session(&v) >= 1);
}

// ---- bytes with a readable form --------------------------------------------------------

/// Bytes that print as the literal a regression test holds them as.
#[derive(Clone, PartialEq, Eq)]
pub struct B(pub Vec<u8>);

impl std::fmt::Debug for B {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "B({}.to_vec())", fuzz_common::literal(&self.0))
    }
}

/// Up to `max` bytes of anything.
fn some(rng: &mut Rng, max: u64) -> Vec<u8> {
    let n = rng.below(max) as usize;
    rng.bytes(n)
}

/// Steps, one a line, as a regression test's list.
fn show<T: std::fmt::Debug>(steps: &[T]) -> String {
    steps.iter().map(|s| format!("        {s:?},\n")).collect()
}

// ---- the control socket ----------------------------------------------------------------

/// One control connection (`docs/control.md`) that says `input` and
/// hangs up, to a sandbox that isn't running: how many bytes it was
/// answered.
fn control_session(input: &[u8]) -> u64 {
    use std::io::{Read, Write};
    use std::net::Shutdown;
    use std::os::unix::net::UnixStream;
    let sandbox = nixvm::sandbox::Sandbox::builder().build();
    let (ours, theirs) = UnixStream::pair().unwrap();
    let served =
        nixvm::sandbox::control::ControlConnection::serve(theirs, sandbox.controller()).unwrap();
    let mut heard = 0u64;
    std::thread::scope(|s| {
        let wr = &ours;
        s.spawn(move || {
            let mut wr = wr;
            let _ = wr.write_all(input);
            let _ = wr.shutdown(Shutdown::Write);
        });
        // To its end: the server hangs up when it has read ours, or at
        // the first thing it doesn't take.
        let mut rd = &ours;
        let mut buf = vec![0u8; 1 << 16];
        while let Ok(n) = rd.read(&mut buf) {
            if n == 0 {
                break;
            }
            heard += n as u64;
        }
    });
    drop(served);
    if let Some(msg) = fuzz_common::panicked_elsewhere("nixvm-control") {
        fuzz_common::rethrow(msg);
    }
    heard
}

pub fn control_peer_target(input: &[u8]) {
    control_session(input);
}

/// A number as a controller may write one.
fn number(rng: &mut Rng) -> String {
    match rng.below(8) {
        0 => rng.below(4).to_string(),
        1 => rng.below(70).to_string(),
        2 => rng.interesting().to_string(),
        3 => (rng.interesting() as i64).to_string(),
        4 => format!(
            "{}{}",
            rng.below(1 << 20),
            rng.pick(&["k", "K", "m", "M", "g", "G", "t"])
        ),
        5 => rng
            .pick(&["1e308", "-1e308", "nan", "inf", "-0", "0.5", "1e-320", "+7"])
            .to_string(),
        6 => "9".repeat(rng.range(1, 40) as usize),
        _ => rng.pick(&["", "x", "-", "0x10", "١"]).to_string(),
    }
}

/// A command of the control protocol: its words, and its parameters.
fn command(rng: &mut Rng) -> (String, Vec<String>) {
    let n = |rng: &mut Rng| number(rng);
    let mut params = Vec::new();
    let words = match rng.below(26) {
        0 => "status".to_string(),
        1 => "capabilities".to_string(),
        2 => rng
            .pick(&["pause", "freeze", "resume", "thaw", "stop"])
            .to_string(),
        3 => format!("set-cpus {}", n(rng)),
        4 => format!("set-memory {}", n(rng)),
        5 => format!(
            "snapshot {}",
            rng.pick(&[
                "",
                "stop",
                "zstd",
                "digest",
                "image-digests",
                "zstd digest",
                "x"
            ])
        ),
        6 => "snapshot-status".to_string(),
        7 => rng
            .pick(&["processes", "ps", "sessions", "disks"])
            .to_string(),
        8 => format!("signal {} {}", n(rng), n(rng)),
        9 => format!(
            "network {}",
            rng.pick(&[
                "",
                "status",
                "none",
                "host",
                "allow a.test",
                "allow *",
                "dns 127.0.0.1",
                "link",
                "x"
            ])
        ),
        10 => format!("network {} {}", rng.pick(&["allow", "dns", "link"]), n(rng)),
        11 => format!(
            "console {}",
            rng.pick(&[
                "",
                "status",
                "clipboard",
                "clipboard get",
                "leave",
                "frame",
                "x"
            ])
        ),
        12 => format!("console resize {} {}", n(rng), n(rng)),
        13 => {
            params.push("text for the clipboard".repeat(rng.below(3) as usize));
            "console clipboard set".to_string()
        }
        14 => format!(
            "console {} {} {}",
            rng.pick(&["key", "button"]),
            n(rng),
            rng.pick(&["down", "up", "x"])
        ),
        15 => format!(
            "console {} {} {}",
            rng.pick(&["move", "scroll"]),
            n(rng),
            n(rng)
        ),
        16 => {
            for _ in 0..rng.below(4) {
                params.push(
                    rng.pick(&["/bin/sh", "-c", "", "echo hi", "\u{0}"])
                        .to_string(),
                );
            }
            if rng.flip() {
                format!("exec tty {} {}", n(rng), n(rng))
            } else {
                "exec".to_string()
            }
        }
        17 => format!("attach {}", n(rng)),
        18 => rng.pick(&["subscribe", "unsubscribe"]).to_string(),
        19 => format!("update {}", rng.pick(&["", "check", "restart", "x"])),
        20 => "vnc".to_string(),
        21 => format!("disk-snapshot {}", rng.pick(&["/", "/mnt", "", "x y"])),
        22 => "hello 1".to_string(),
        23 => String::new(),
        24 => " \t ".repeat(rng.below(30) as usize),
        _ => "unknown words here".to_string(),
    };
    (words, params)
}

/// What a controller says: a line of the old protocol, or `hello 1` and
/// frames (requests with their numbers rising or not, and frames of
/// streams that are open or not).
fn controller(rng: &mut Rng) -> Vec<u8> {
    let mut out = Vec::new();
    if rng.chance(1, 4) {
        let (words, _) = command(rng);
        out.extend_from_slice(words.as_bytes());
        if !rng.chance(1, 16) {
            out.push(b'\n');
        }
        return out;
    }
    out.extend_from_slice(b"hello 1\n");
    let mut id = 0u64;
    for _ in 0..rng.range(1, 24) {
        id = match rng.below(12) {
            0 => id,
            1 => rng.interesting(),
            2 => 0,
            _ => id.wrapping_add(1 + rng.below(3)),
        };
        let (kind, payload): (String, Vec<u8>) = match rng.below(12) {
            0 => ("data".into(), some(rng, 64)),
            1 => ("eof".into(), Vec::new()),
            2 => (
                "resize".into(),
                format!("{} {}", number(rng), number(rng)).into_bytes(),
            ),
            3 => (
                rng.pick(&["ok", "error", "event", "x", "REQUEST", "request-"])
                    .into(),
                Vec::new(),
            ),
            _ => {
                let (words, params) = command(rng);
                let mut p = words.into_bytes();
                for q in params {
                    p.push(0);
                    p.extend_from_slice(q.as_bytes());
                }
                if rng.chance(1, 24) {
                    p.extend_from_slice(&[0xff, 0xfe]);
                }
                ("request".into(), p)
            }
        };
        let len = match rng.below(24) {
            0 => rng.interesting().to_string(),
            1 => (payload.len() + 1).to_string(),
            2 => "65536".to_string(),
            3 => "65537".to_string(),
            _ => payload.len().to_string(),
        };
        out.extend_from_slice(format!("{id} {kind} {len}\n").as_bytes());
        out.extend_from_slice(&payload);
    }
    out
}

#[test]
fn control_peer() {
    let name = "control_peer";
    drive(name, 1500, |seed| {
        let mut rng = Rng::new(seed);
        let mut input = controller(&mut rng);
        if rng.chance(1, 4) {
            mutate(&mut rng, &mut input);
        }
        check_bytes(name, seed, &input, &control_peer_target).map(|()| 1)
    });
}

/// The controllers made are ones the server answers.
#[test]
fn the_controllers_made_are_answered() {
    let mut answered = 0;
    for seed in 0..40 {
        answered += u64::from(control_session(&controller(&mut Rng::new(0xc0de + seed))) > 8);
    }
    assert!(answered >= 20, "{answered} of 40 controllers were answered");
    let hello = b"hello 1\n1 request 12\ncapabilities2 request 6\nstatus";
    assert!(control_session(hello) > 200);
}

// ---- names: the egress policy's parsers ------------------------------------------------

mod names {
    use super::*;
    use nixvm::kernel::egress::{Datagram, Egress, HostConn, HostDgram, NameAllowlist, Resolution};
    use std::collections::VecDeque;
    use std::io;
    use std::net::IpAddr;

    /// What the other side of everything says next, as the case wrote it.
    #[derive(Debug, Default)]
    pub struct Script {
        /// Bytes a server (or a resolver over TCP) sends, and datagrams a
        /// resolver does.
        upstream: VecDeque<Vec<u8>>,
        /// What the backend's own resolver answers.
        backend: VecDeque<Resolution>,
        /// How much of the next send a connection takes (0: all of it).
        takes: usize,
    }

    type Shared = Arc<Mutex<Script>>;

    #[derive(Debug)]
    struct Conn(Shared);

    impl HostConn for Conn {
        fn recv(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            let mut s = self.0.lock().unwrap();
            let Some(mut next) = s.upstream.pop_front() else {
                return Err(io::ErrorKind::WouldBlock.into());
            };
            if next.is_empty() {
                return Ok(0);
            }
            let n = next.len().min(buf.len());
            buf[..n].copy_from_slice(&next[..n]);
            if n < next.len() {
                next.drain(..n);
                s.upstream.push_front(next);
            }
            Ok(n)
        }

        fn send(&mut self, buf: &[u8]) -> io::Result<usize> {
            let takes = self.0.lock().unwrap().takes;
            match takes {
                0 => Ok(buf.len()),
                1 => Err(io::ErrorKind::WouldBlock.into()),
                2 => Err(io::ErrorKind::ConnectionReset.into()),
                n => Ok(buf.len().min(n - 2)),
            }
        }

        fn shutdown_write(&mut self) {}

        fn poll_readable(&mut self) -> bool {
            !self.0.lock().unwrap().upstream.is_empty()
        }
    }

    #[derive(Debug)]
    struct Dgram(Shared);

    impl HostDgram for Dgram {
        fn send_to(&mut self, buf: &[u8], _: [u8; 16], _: bool, _: u16) -> io::Result<usize> {
            Ok(buf.len())
        }

        fn recv_from(&mut self) -> io::Result<Option<Datagram>> {
            let next = self.0.lock().unwrap().upstream.pop_front();
            Ok(next.map(|m| ([1; 16], false, 53, m)))
        }
    }

    #[derive(Debug)]
    struct Backend(Shared);

    impl Egress for Backend {
        fn connect_tcp(&self, _: [u8; 16], _: bool, _: u16) -> io::Result<Box<dyn HostConn>> {
            Ok(Box::new(Conn(self.0.clone())))
        }

        fn open_udp(&self) -> io::Result<Box<dyn HostDgram>> {
            Ok(Box::new(Dgram(self.0.clone())))
        }

        fn resolve(&self, _: &str, _: u16) -> Resolution {
            let next = self.0.lock().unwrap().backend.pop_front();
            next.unwrap_or(Resolution::Pass)
        }
    }

    #[derive(Clone, Debug)]
    pub enum Step {
        /// The guest's resolver library asks the policy.
        Resolve(String, u16),
        Connect {
            host: u8,
            v6: bool,
            port: u16,
        },
        Send {
            conn: u8,
            data: B,
        },
        Recv {
            conn: u8,
        },
        Shut {
            conn: u8,
        },
        Close {
            conn: u8,
        },
        /// A datagram of the guest's, to a port.
        Ask {
            data: B,
            port: u16,
        },
        Hear,
        /// What a server or a resolver says next.
        Upstream(B),
        /// What the backend's resolver says next: of `kind`, with `data`.
        Backend {
            kind: u8,
            data: B,
        },
        Takes(usize),
        Save,
    }

    const NAMES: [&str; 12] = [
        "a.test",
        "b.test",
        "x.up.test",
        "deep.er.up.test",
        "evil.test",
        "A.Test.",
        "up.test",
        "",
        "xn--nxasmq6b.test",
        "a.test.evil.test",
        "_dns.a.test",
        "with space.test",
    ];

    fn host(n: u8, v6: bool) -> [u8; 16] {
        let mut ip = [0u8; 16];
        if v6 {
            ip[..4].copy_from_slice(&[0x20, 0x01, 0x0d, 0xb8]);
            ip[15] = n;
        } else {
            ip[..4].copy_from_slice(&[203, 0, 113, n]);
        }
        ip
    }

    /// A name as DNS writes one: labels, the last empty; or a pointer.
    fn wire_name(rng: &mut Rng, name: &str, out: &mut Vec<u8>) {
        if rng.chance(1, 16) {
            // A pointer: to the question, to itself, or anywhere.
            let to = rng.pick(&[0xc00cu16, 0xc000, 0xffff, 0xc0ff]);
            let at = out.len() as u16;
            out.extend_from_slice(&if rng.flip() { to } else { 0xc000 | at }.to_be_bytes());
            return;
        }
        for label in name
            .trim_end_matches('.')
            .split('.')
            .filter(|l| !l.is_empty())
        {
            let len = if rng.chance(1, 32) {
                rng.below(256) as u8
            } else {
                label.len() as u8
            };
            out.push(len);
            out.extend_from_slice(label.as_bytes());
        }
        if rng.chance(1, 32) {
            out.extend(
                std::iter::repeat_n(&[1u8, b'a'][..], rng.range(60, 200) as usize).flatten(),
            );
        }
        out.push(0);
    }

    /// A DNS message: a question, and (an answer) records about it.
    pub fn dns(rng: &mut Rng, answer: bool) -> Vec<u8> {
        let name = rng.pick(&NAMES);
        let qtype = rng.pick(&[1u16, 28, 5, 65, 64, 255, 16, 0, 41]);
        let mut m = Vec::new();
        m.extend_from_slice(&(rng.below(4) as u16).to_be_bytes());
        let flags: u16 = if answer {
            rng.pick(&[0x8180, 0x8183, 0x8580, 0x8380, 0x0100, 0x8182])
        } else {
            rng.pick(&[0x0100, 0x0000, 0x0120, 0x8180, 0x2800])
        };
        m.extend_from_slice(&flags.to_be_bytes());
        let records = if answer { rng.below(5) as u16 } else { 0 };
        let extra = u16::from(rng.chance(1, 3));
        let counts = [1, records, 0, extra];
        for c in counts {
            let c = if rng.chance(1, 32) {
                rng.interesting() as u16
            } else {
                c
            };
            m.extend_from_slice(&c.to_be_bytes());
        }
        wire_name(rng, name, &mut m);
        m.extend_from_slice(&qtype.to_be_bytes());
        m.extend_from_slice(&1u16.to_be_bytes());
        for _ in 0..records {
            if rng.flip() {
                m.extend_from_slice(&[0xc0, 0x0c]);
            } else {
                {
                    let name = rng.pick(&NAMES);
                    wire_name(rng, name, &mut m)
                };
            }
            let rtype = if rng.chance(1, 2) {
                qtype
            } else {
                rng.pick(&[1u16, 28, 5, 65, 64, 39])
            };
            m.extend_from_slice(&rtype.to_be_bytes());
            m.extend_from_slice(&1u16.to_be_bytes());
            m.extend_from_slice(&rng.pick(&[0u32, 1, 60, 86400, u32::MAX]).to_be_bytes());
            let mut data = Vec::new();
            match rtype {
                1 => data.extend_from_slice(&[203, 0, 113, rng.below(8) as u8]),
                28 => data.extend_from_slice(&host(rng.below(8) as u8, true)),
                5 | 39 => {
                    let name = rng.pick(&NAMES);
                    wire_name(rng, name, &mut data)
                }
                64 | 65 => {
                    data.extend_from_slice(&(rng.below(3) as u16).to_be_bytes());
                    {
                        let name = rng.pick(&["", "cdn.test", "a.test", "evil.test"]);
                        wire_name(rng, name, &mut data)
                    };
                    for _ in 0..rng.below(4) {
                        let key = rng.pick(&[1u16, 3, 4, 6, 0, 5, 65535]);
                        let mut value = match key {
                            4 => [203, 0, 113, rng.below(8) as u8].repeat(rng.below(3) as usize),
                            6 => host(rng.below(8) as u8, true).repeat(rng.below(3) as usize),
                            _ => some(rng, 12),
                        };
                        if rng.chance(1, 16) {
                            value.pop();
                        }
                        let len = if rng.chance(1, 16) {
                            rng.interesting() as u16
                        } else {
                            value.len() as u16
                        };
                        data.extend_from_slice(&key.to_be_bytes());
                        data.extend_from_slice(&len.to_be_bytes());
                        data.extend_from_slice(&value);
                    }
                }
                _ => data = some(rng, 24),
            }
            let len = if rng.chance(1, 16) {
                rng.interesting() as u16
            } else {
                data.len() as u16
            };
            m.extend_from_slice(&len.to_be_bytes());
            m.extend_from_slice(&data);
        }
        if extra != 0 {
            // EDNS: the root, OPT, a payload size, and options.
            m.extend_from_slice(&[0, 0, 41]);
            m.extend_from_slice(&rng.pick(&[512u16, 1232, 4096, 0, 65535]).to_be_bytes());
            m.extend_from_slice(&[0, 0, 0, 0, 0, 0]);
        }
        if rng.chance(1, 16) {
            let cut = rng.below(m.len() as u64 + 1) as usize;
            m.truncate(cut);
        }
        m
    }

    /// A DNS message as a stream carries it.
    fn framed(rng: &mut Rng, m: &[u8]) -> Vec<u8> {
        let len = if rng.chance(1, 24) {
            rng.interesting() as u16
        } else {
            m.len() as u16
        };
        let mut f = len.to_be_bytes().to_vec();
        f.extend_from_slice(m);
        f
    }

    /// A TLS ClientHello naming hosts, in records.
    fn client_hello(rng: &mut Rng) -> Vec<u8> {
        let lie16 = |rng: &mut Rng, n: usize| -> [u8; 2] {
            let n = if rng.chance(1, 24) {
                rng.interesting() as u16
            } else {
                n as u16
            };
            n.to_be_bytes()
        };
        let mut exts = Vec::new();
        for _ in 0..rng.below(5) {
            match rng.below(4) {
                0 | 1 => {
                    let mut list = Vec::new();
                    for _ in 0..rng.range(1, 2) {
                        let name = rng.pick(&NAMES);
                        list.push(if rng.chance(1, 16) { 1 } else { 0 });
                        list.extend_from_slice(&lie16(rng, name.len()));
                        list.extend_from_slice(name.as_bytes());
                    }
                    let mut body = lie16(rng, list.len()).to_vec();
                    body.extend_from_slice(&list);
                    exts.extend_from_slice(&[0, 0]);
                    exts.extend_from_slice(&lie16(rng, body.len()));
                    exts.extend_from_slice(&body);
                }
                // Encrypted ClientHello, ALPN, and whatever.
                _ => {
                    let ty = rng.pick(&[0xfe0du16, 16, 43, 0xffff, 10]);
                    let body = some(rng, 20);
                    exts.extend_from_slice(&ty.to_be_bytes());
                    exts.extend_from_slice(&lie16(rng, body.len()));
                    exts.extend_from_slice(&body);
                }
            }
        }
        let mut hello = vec![3, 3];
        hello.extend_from_slice(&rng.bytes(32));
        let session = {
            let n = rng.pick(&[0usize, 32, 32, 8]);
            rng.bytes(n)
        };
        hello.push(if rng.chance(1, 24) {
            rng.next() as u8
        } else {
            session.len() as u8
        });
        hello.extend_from_slice(&session);
        let suites = {
            let n = 2 * rng.range(1, 8) as usize;
            rng.bytes(n)
        };
        hello.extend_from_slice(&lie16(rng, suites.len()));
        hello.extend_from_slice(&suites);
        hello.extend_from_slice(&[1, 0]);
        hello.extend_from_slice(&lie16(rng, exts.len()));
        hello.extend_from_slice(&exts);
        let mut shake = vec![rng.pick(&[1u8, 1, 1, 2, 0])];
        let len = if rng.chance(1, 24) {
            rng.interesting() as u32
        } else {
            hello.len() as u32
        };
        shake.extend_from_slice(&len.to_be_bytes()[1..]);
        shake.extend_from_slice(&hello);
        // In one record, or several.
        let mut out = Vec::new();
        let piece = if rng.chance(1, 4) {
            rng.range(1, 40) as usize
        } else {
            shake.len().max(1)
        };
        for part in shake.chunks(piece) {
            out.extend_from_slice(&[
                rng.pick(&[0x16u8, 0x16, 0x16, 0x17, 0x15]),
                3,
                rng.below(4) as u8,
            ]);
            out.extend_from_slice(&lie16(rng, part.len()));
            out.extend_from_slice(part);
        }
        out
    }

    /// HTTP/1.x requests, one after another on a connection.
    fn http(rng: &mut Rng) -> Vec<u8> {
        let mut out = Vec::new();
        for _ in 0..rng.range(1, 3) {
            let host = rng.pick(&NAMES);
            let method = rng.pick(&["GET", "POST", "CONNECT", "OPTIONS", "get", "G\0T", "PRI"]);
            let target = match rng.below(6) {
                0 => format!("http://{}/x", rng.pick(&NAMES)),
                1 => format!("{}:443", rng.pick(&NAMES)),
                2 => "*".to_string(),
                3 => "/".repeat(rng.range(1, 3000) as usize),
                _ => "/index.html?q=1".to_string(),
            };
            let version = rng.pick(&[
                "HTTP/1.1",
                "HTTP/1.1",
                "HTTP/1.0",
                "HTTP/2.0",
                "HTTP/1.15",
                "",
            ]);
            let end = rng.pick(&["\r\n", "\r\n", "\r\n", "\n", "\r"]);
            out.extend_from_slice(format!("{method} {target} {version}{end}").as_bytes());
            let mut body = Vec::new();
            for _ in 0..rng.below(6) {
                let line = match rng.below(12) {
                    0..=3 => format!("Host: {host}"),
                    4 => format!("Host: {}", rng.pick(&NAMES)),
                    5 => format!("host:{host}:{}", rng.pick(&["80", "443", "x", "99999"])),
                    6 => {
                        body = some(rng, 40);
                        let n = if rng.chance(1, 8) {
                            rng.pick(&["-1", "18446744073709551616", "1, 2", "0x10", " 7 "])
                                .to_string()
                        } else {
                            body.len().to_string()
                        };
                        format!("Content-Length: {n}")
                    }
                    7 => {
                        body = Vec::new();
                        for _ in 0..rng.below(4) {
                            let chunk = some(rng, 20);
                            let size = if rng.chance(1, 8) {
                                rng.pick(&["ffffffffffffffff", "-1", "1;x=y", "g", "0000000001"])
                                    .to_string()
                            } else {
                                format!("{:x}", chunk.len())
                            };
                            body.extend_from_slice(format!("{size}\r\n").as_bytes());
                            body.extend_from_slice(&chunk);
                            body.extend_from_slice(b"\r\n");
                        }
                        body.extend_from_slice(b"0\r\n\r\n");
                        format!(
                            "Transfer-Encoding: {}",
                            rng.pick(&["chunked", "gzip, chunked", "chunked, x", "Chunked"])
                        )
                    }
                    8 => "Expect: 100-continue".to_string(),
                    9 => rng
                        .pick(&[
                            "Upgrade: websocket",
                            "Connection: Upgrade",
                            "Connection: close",
                        ])
                        .to_string(),
                    10 => format!(" folded: {host}"),
                    _ => format!("X-Long: {}", "v".repeat(rng.range(1, 9000) as usize)),
                };
                out.extend_from_slice(line.as_bytes());
                out.extend_from_slice(end.as_bytes());
            }
            out.extend_from_slice(end.as_bytes());
            out.extend_from_slice(&body);
        }
        out
    }

    pub fn steps(rng: &mut Rng) -> Vec<Step> {
        let mut steps = Vec::new();
        let mut conns = 0u8;
        // Mostly a guest that first does what lets it out: asks for an
        // allowed name, which the backend answers with addresses, and
        // connects to one of them.
        if !rng.chance(1, 4) {
            let first = rng.below(8) as u8;
            steps.push(Step::Backend {
                kind: 3,
                data: B(vec![first, first + 1, first + 2]),
            });
            steps.push(Step::Resolve(
                rng.pick(&["a.test", "x.up.test", "A.Test."]).to_string(),
                1,
            ));
            for _ in 0..rng.range(1, 3) {
                conns += 1;
                steps.push(Step::Connect {
                    host: (first + rng.below(3) as u8) % 8,
                    v6: false,
                    port: rng.pick(&[443u16, 80]),
                });
            }
        }
        for _ in 0..rng.range(4, 40) {
            let conn = rng.below(u64::from(conns.max(1))) as u8;
            let step = match rng.below(22) {
                0..=2 => Step::Resolve(
                    rng.pick(&NAMES).to_string(),
                    rng.pick(&[1u16, 28, 65, 64, 5, 255, 0]),
                ),
                3..=5 => {
                    conns = (conns + 1).min(8);
                    Step::Connect {
                        host: rng.below(8) as u8,
                        v6: rng.chance(1, 4),
                        port: rng.pick(&[443u16, 443, 80, 80, 53, 53, 22, 0]),
                    }
                }
                6..=10 => {
                    let mut data = match rng.below(4) {
                        0 => client_hello(rng),
                        1 => http(rng),
                        2 => {
                            let m = dns(rng, false);
                            framed(rng, &m)
                        }
                        _ => some(rng, 64),
                    };
                    if rng.chance(1, 5) {
                        mutate(rng, &mut data);
                    }
                    // Whole, or a piece of it.
                    if rng.chance(1, 3) && data.len() > 1 {
                        let at = rng.range(1, data.len() as u64 - 1) as usize;
                        let rest = data.split_off(at);
                        steps.push(Step::Send {
                            conn,
                            data: B(data),
                        });
                        data = rest;
                    }
                    Step::Send {
                        conn,
                        data: B(data),
                    }
                }
                11 | 12 => Step::Recv { conn },
                13 => Step::Shut { conn },
                14 => Step::Close { conn },
                15 | 16 => {
                    let mut data = dns(rng, false);
                    if rng.chance(1, 5) {
                        mutate(rng, &mut data);
                    }
                    Step::Ask {
                        data: B(data),
                        port: rng.pick(&[53u16, 53, 53, 443, 5353]),
                    }
                }
                17 => Step::Hear,
                18 | 19 => {
                    let mut data = dns(rng, true);
                    if rng.chance(1, 5) {
                        mutate(rng, &mut data);
                    }
                    if rng.flip() {
                        data = framed(rng, &data);
                    }
                    if rng.chance(1, 8) {
                        data = some(rng, 600);
                    }
                    Step::Upstream(B(data))
                }
                20 => {
                    let mut data = dns(rng, true);
                    if rng.chance(1, 5) {
                        mutate(rng, &mut data);
                    }
                    Step::Backend {
                        kind: rng.below(5) as u8,
                        data: B(data),
                    }
                }
                _ => {
                    if rng.flip() {
                        Step::Takes(rng.pick(&[0usize, 0, 1, 2, 3, 9, 300]))
                    } else {
                        Step::Save
                    }
                }
            };
            steps.push(step);
        }
        steps
    }

    /// Run `steps`: how many connections were let through (to other
    /// ports than DNS's), sends taken on them, and datagrams heard.
    pub fn run(steps: &[Step]) -> [u64; 3] {
        let mut reach = [0u64; 3];
        let script = Shared::default();
        let list = NameAllowlist::new()
            .allow("a.test")
            .unwrap()
            .allow("*.up.test")
            .unwrap()
            .allow_by_address(steps.len() % 2 == 0);
        let egress = list.wrap(Box::new(Backend(script.clone())));
        let mut conns: Vec<Option<Box<dyn HostConn>>> = Vec::new();
        let mut udp = egress.open_udp().ok();
        let mut buf = vec![0u8; 4096];
        let conn = |conns: &mut Vec<Option<Box<dyn HostConn>>>, i: u8| -> Option<usize> {
            let n = conns.len();
            (n > 0)
                .then(|| usize::from(i) % n)
                .filter(|i| conns[*i].is_some())
        };
        for step in steps {
            match step {
                Step::Resolve(name, qtype) => {
                    std::hint::black_box(egress.resolve(name, *qtype));
                }
                Step::Connect { host: h, v6, port } => {
                    if conns.len() < 16 {
                        let c = egress.connect_tcp(host(*h, *v6), *v6, *port).ok();
                        reach[0] += u64::from(c.is_some() && *port != 53);
                        conns.push(c);
                    }
                }
                Step::Send { conn: i, data } => {
                    if let Some(i) = conn(&mut conns, *i) {
                        let c = conns[i].as_mut().unwrap();
                        if let Ok(n) = c.send(&data.0) {
                            assert!(n <= data.0.len(), "more was sent than there was");
                            reach[1] += 1;
                        }
                    }
                }
                Step::Recv { conn: i } => {
                    if let Some(i) = conn(&mut conns, *i) {
                        let c = conns[i].as_mut().unwrap();
                        let _ = c.poll_readable();
                        let _ = c.readable_len();
                        if let Ok(n) = c.recv(&mut buf) {
                            assert!(n <= buf.len(), "more was read than fits");
                        }
                    }
                }
                Step::Shut { conn: i } => {
                    if let Some(i) = conn(&mut conns, *i) {
                        conns[i].as_mut().unwrap().shutdown_write();
                    }
                }
                Step::Close { conn: i } => {
                    if let Some(i) = conn(&mut conns, *i) {
                        conns[i] = None;
                    }
                }
                Step::Ask { data, port } => {
                    if let Some(u) = &mut udp {
                        let _ = egress.udp_allowed([1; 16], false, *port);
                        let _ = u.send_to(&data.0, [1; 16], false, *port);
                    }
                }
                Step::Hear => {
                    if let Some(u) = &mut udp {
                        reach[2] += u64::from(matches!(u.recv_from(), Ok(Some(_))));
                    }
                }
                Step::Upstream(data) => {
                    let mut s = script.lock().unwrap();
                    if s.upstream.len() < 64 {
                        s.upstream.push_back(data.0.clone());
                    }
                }
                Step::Backend { kind, data } => {
                    let r = match kind {
                        0 => Resolution::Pass,
                        1 => Resolution::NxDomain,
                        2 => Resolution::Refused,
                        3 => Resolution::Addresses(
                            data.0
                                .iter()
                                .take(3)
                                .map(|b| IpAddr::from([203, 0, 113, b % 8]))
                                .collect(),
                        ),
                        _ => Resolution::Response(data.0.clone()),
                    };
                    let mut s = script.lock().unwrap();
                    if s.backend.len() < 64 {
                        s.backend.push_back(r);
                    }
                }
                Step::Takes(n) => script.lock().unwrap().takes = *n,
                Step::Save => {
                    let state = egress.save_state();
                    egress.load_state(&state);
                }
            }
        }
        reach
    }
}

pub fn egress_names_target(steps: &[names::Step]) {
    names::run(steps);
}

/// The steps made get past the policy: addresses are learnt (from the
/// backend's answers and a resolver's), connections to them let through,
/// and what a guest sends on them taken.
#[test]
fn the_names_asked_reach_past_the_policy() {
    let mut reach = [0u64; 3];
    for seed in 0..400 {
        let r = names::run(&names::steps(&mut Rng::new(0xd15 + seed)));
        for (total, n) in reach.iter_mut().zip(r) {
            *total += n;
        }
    }
    println!(
        "fuzz egress_names: 400 cases connected {}, sent {}, heard {}",
        reach[0], reach[1], reach[2]
    );
    assert!(
        reach[0] >= 40 && reach[1] >= 200 && reach[2] >= 40,
        "{reach:?}"
    );
}

#[test]
fn egress_names() {
    let name = "egress_names";
    drive(name, 6000, |seed| {
        let mut rng = Rng::new(seed);
        let steps = names::steps(&mut rng);
        fuzz_common::check_steps(
            name,
            seed,
            &steps,
            &egress_names_target,
            show::<names::Step>,
        )
        .map(|()| steps.len() as u64)
    });
}
