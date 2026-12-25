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
//! - `control_peer`: a controller on the control socket
//!   (`docs/control.md`, [`nixvm::sandbox::control::ControlConnection`])
//!   over a socket pair: lines of the old protocol, and `hello 1` with
//!   frames (requests of every command with numbers of every shape,
//!   stream frames for streams open or not, lengths that lie), to a
//!   sandbox that isn't running.
//! - `egress_names`: the network policy's parsers
//!   ([`nixvm::kernel::egress::NameAllowlist`] around a backend made
//!   here): what a guest sends on a connection (TLS ClientHellos with
//!   server names, HTTP/1.x requests one after another with bodies by
//!   length and in chunks, DNS over TCP) and in datagrams (DNS queries),
//!   and what comes back (a resolver's answers with compressed names,
//!   HTTPS records and hints, the backend's own answers).
//! - `tunnel_packets` (feature `tunnel`): IP packets from a tunnel's
//!   other end ([`nixvm::tunnel::Tunnel::inject`]) into the TCP/IP stack
//!   a guest's connections end in (`pktkit`): answers to the packets the
//!   tunnel sent, as a peer makes them (handshakes with options, data,
//!   resets, numbers out of the window, ICMP about them with the sizes a
//!   link may have) or doesn't (fragments, IP options and extension
//!   headers, checksums and lengths that lie), and packets about nothing.
//! - `url_responses` (feature `fetch`): HTTP responses to the reader of
//!   files of URLs ([`nixvm::fs::UrlClient`]) from a listener on loopback:
//!   statuses, ranges that lie about where and how much, lengths, chunks,
//!   validators that change, dates, redirects (by address only), and
//!   bodies shorter and longer than was said.
//!
//! ```text
//! cargo test --features vnc,tunnel,fetch --test fuzz_net -- --nocapture
//! NIXVM_FUZZ_SECS=300 cargo test --features vnc --test fuzz_net vnc_viewer -- --nocapture
//! ```
//!
//! The knobs are `tests/fuzz_syscalls.rs`'s. Not reached from here: the
//! control socket's commands on a machine that runs (and its streams to a
//! guest's programs), the kernel's own interception of a guest's DNS
//! (`egress::intercept`, unit-tested) and a Darwin guest's resolver, both
//! of which sit behind a guest's sockets, TLS to a URL, and a real
//! network.

#![cfg(all(target_os = "linux", target_arch = "x86_64"))]
#![allow(dead_code, unused_imports)]

mod fuzz_common;

use std::fmt::Write as _;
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
                format: if generation.is_multiple_of(2) {
                    PixelFormat::Rgba8888
                } else {
                    PixelFormat::Bgrx8888
                },
                damage: if generation.is_multiple_of(3) {
                    &[]
                } else {
                    &damage
                },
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
    steps.iter().fold(String::new(), |mut out, s| {
        let _ = writeln!(out, "        {s:?},");
        out
    })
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
            // The resolver answers what it was asked (the question echoed as
            // a response) before any datagram the script has it send: the
            // policy lets in only answers to queries it sent.
            if buf.len() >= 12 {
                let mut answer = buf.to_vec();
                answer[2] |= 0x80;
                let mut s = self.0.lock().unwrap();
                if s.upstream.len() < 64 {
                    s.upstream.push_front(answer);
                }
            }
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
                    wire_name(rng, name, &mut m);
                }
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
                    wire_name(rng, name, &mut data);
                }
                64 | 65 => {
                    data.extend_from_slice(&(rng.below(3) as u16).to_be_bytes());
                    {
                        let name = rng.pick(&["", "cdn.test", "a.test", "evil.test"]);
                        wire_name(rng, name, &mut data);
                    }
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
                        list.push(u8::from(rng.chance(1, 16)));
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
            .allow_by_address(steps.len().is_multiple_of(2));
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
    // A datagram is heard only as the answer to a query for an allowed name
    // sent to a resolver nixvm named, and only at a Hear after that Ask: rarer
    // than the connections and sends.
    assert!(
        reach[0] >= 40 && reach[1] >= 200 && reach[2] >= 10,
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

// ---- packets into the tunnel -----------------------------------------------------------

/// The packet tunnel (feature `tunnel`): a guest's connections end in a
/// TCP/IP stack on the host (`pktkit`), and the packets that come back
/// are whatever the other end of the tunnel sent.
#[cfg(feature = "tunnel")]
mod packets {
    use super::*;
    use nixvm::kernel::egress::{Egress, HostConn, HostDgram};
    use nixvm::tunnel::{Lease, Tunnel};
    use std::net::{Ipv4Addr, Ipv6Addr};

    const OURS4: [u8; 4] = [10, 9, 0, 2];
    const OURS6: [u8; 16] = [0xfd, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2];

    #[derive(Clone, Debug)]
    pub enum Step {
        Up {
            v4: bool,
            v6: bool,
            mtu: u16,
        },
        Down,
        Dial {
            v6: bool,
            host: u8,
            port: u16,
        },
        Send {
            conn: u8,
            len: u16,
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
        Udp {
            v6: bool,
            host: u8,
            port: u16,
            len: u16,
        },
        UdpRecv,
        Ping {
            v6: bool,
            len: u8,
        },
        PingRecv,
        Tick,
        /// What the tunnel has to send is taken, and each packet of it
        /// answered as a peer of kind `how` would, with `salt` for the
        /// numbers a peer chooses.
        Answer {
            how: u8,
            salt: u32,
        },
        /// A packet from the tunnel's other end.
        Inject(B),
    }

    fn remote(host: u8, v6: bool) -> [u8; 16] {
        let mut ip = [0u8; 16];
        if v6 {
            ip[..4].copy_from_slice(&[0x20, 0x01, 0x0d, 0xb8]);
            ip[15] = host;
        } else {
            ip[..4].copy_from_slice(&[198, 51, 100, host]);
        }
        ip
    }

    fn sum(data: &[u8], mut acc: u32) -> u32 {
        for c in data.chunks(2) {
            acc += u32::from(u16::from_be_bytes([c[0], *c.get(1).unwrap_or(&0)]));
        }
        acc
    }

    fn fold(mut acc: u32) -> u16 {
        while acc >> 16 != 0 {
            acc = (acc & 0xffff) + (acc >> 16);
        }
        !(acc as u16)
    }

    /// What of a packet the tunnel sent an answer is made from.
    #[derive(Clone, Debug, Default)]
    struct Seen {
        v6: bool,
        proto: u8,
        src: Vec<u8>,
        dst: Vec<u8>,
        sport: u16,
        dport: u16,
        seq: u32,
        ack: u32,
        flags: u8,
        payload: usize,
        head: Vec<u8>,
    }

    fn seen(p: &[u8]) -> Option<Seen> {
        let v6 = p.first()? >> 4 == 6;
        let (hl, proto, src, dst) = if v6 {
            (40, *p.get(6)?, p.get(8..24)?, p.get(24..40)?)
        } else {
            (
                usize::from(p[0] & 0xf) * 4,
                *p.get(9)?,
                p.get(12..16)?,
                p.get(16..20)?,
            )
        };
        let t = p.get(hl..)?;
        let mut s = Seen {
            v6,
            proto,
            src: src.to_vec(),
            dst: dst.to_vec(),
            head: p[..p.len().min(hl + 8)].to_vec(),
            ..Seen::default()
        };
        if matches!(proto, 6 | 17) && t.len() >= 8 {
            s.sport = u16::from_be_bytes([t[0], t[1]]);
            s.dport = u16::from_be_bytes([t[2], t[3]]);
        }
        if proto == 6 && t.len() >= 20 {
            s.seq = u32::from_be_bytes(t[4..8].try_into().unwrap());
            s.ack = u32::from_be_bytes(t[8..12].try_into().unwrap());
            s.flags = t[13];
            s.payload = t.len().saturating_sub(usize::from(t[12] >> 4) * 4);
        }
        Some(s)
    }

    /// An IP packet from `src` to `dst` around `body` (a transport's
    /// header and data, its checksum at `at` filled in when `good`).
    fn ip(
        rng: &mut Rng,
        v6: bool,
        proto: u8,
        (src, dst): (&[u8], &[u8]),
        mut body: Vec<u8>,
        at: Option<usize>,
        good: bool,
    ) -> Vec<u8> {
        if let Some(at) = at.filter(|at| at + 2 <= body.len()) {
            body[at..at + 2].fill(0);
            let mut acc = sum(src, 0);
            acc = sum(dst, acc);
            acc += u32::from(proto) + body.len() as u32;
            let c = fold(sum(&body, acc));
            let c = if good { c } else { c ^ 0x5555 };
            body[at..at + 2].copy_from_slice(&c.to_be_bytes());
        }
        let mut p = Vec::new();
        if v6 {
            p.extend_from_slice(&[0x60, 0, 0, 0]);
            // Extension headers, now and then: hop-by-hop, a fragment.
            let mut next = proto;
            let mut ext = Vec::new();
            match rng.below(16) {
                0 => {
                    ext.extend_from_slice(&[next, 0, 1, 4, 0, 0, 0, 0]);
                    next = 0;
                }
                1 => {
                    let off: u16 = rng.pick(&[0, 1, 8, 0xfff9]);
                    ext.extend_from_slice(&[next, 0]);
                    ext.extend_from_slice(&off.to_be_bytes());
                    ext.extend_from_slice(&rng.bytes(4));
                    next = 44;
                }
                _ => {}
            }
            let len = if rng.chance(1, 32) {
                rng.interesting() as u16
            } else {
                (ext.len() + body.len()) as u16
            };
            p.extend_from_slice(&len.to_be_bytes());
            p.extend_from_slice(&[next, 64]);
            p.extend_from_slice(src);
            p.extend_from_slice(dst);
            p.extend_from_slice(&ext);
        } else {
            let options = if rng.chance(1, 16) {
                rng.pick(&[4usize, 8, 40])
            } else {
                0
            };
            let ihl = if rng.chance(1, 32) {
                rng.below(16) as u8
            } else {
                (5 + options / 4) as u8
            };
            let total = if rng.chance(1, 32) {
                rng.interesting() as u16
            } else {
                (20 + options + body.len()) as u16
            };
            let frag: u16 = if rng.chance(1, 16) {
                rng.pick(&[0x2000, 0x2001, 0x0001, 0x1fff, 0x4000, 0x8000])
            } else {
                0
            };
            p.extend_from_slice(&[0x40 | ihl, 0]);
            p.extend_from_slice(&total.to_be_bytes());
            p.extend_from_slice(&[0, 7]);
            p.extend_from_slice(&frag.to_be_bytes());
            p.extend_from_slice(&[64, proto, 0, 0]);
            p.extend_from_slice(src);
            p.extend_from_slice(dst);
            p.extend_from_slice(&rng.bytes(options));
            let c = fold(sum(&p, 0));
            let c = if rng.chance(1, 32) { c ^ 1 } else { c };
            p[10..12].copy_from_slice(&c.to_be_bytes());
        }
        p.extend_from_slice(&body);
        p
    }

    /// TCP options: ones a stack reads at a handshake, with lengths that
    /// may lie.
    fn options(rng: &mut Rng) -> Vec<u8> {
        let mut o = Vec::new();
        for _ in 0..rng.below(5) {
            match rng.below(8) {
                0 | 1 => {
                    o.extend_from_slice(&[2, 4]);
                    o.extend_from_slice(&rng.pick(&[1460u16, 536, 0, 1, 65535, 88]).to_be_bytes());
                }
                2 => o.extend_from_slice(&[3, 3, rng.pick(&[0u8, 7, 14, 15, 255])]),
                3 => o.extend_from_slice(&[4, 2]),
                4 => {
                    o.extend_from_slice(&[8, 10]);
                    o.extend_from_slice(&rng.bytes(8));
                }
                5 => {
                    let n = rng.range(1, 4) as u8;
                    o.extend_from_slice(&[5, 2 + 8 * n]);
                    o.extend_from_slice(&rng.bytes(usize::from(n) * 8));
                }
                6 => o.push(1),
                _ => o.extend_from_slice(&[rng.next() as u8, rng.pick(&[0u8, 1, 2, 3, 40, 255])]),
            }
        }
        o.truncate(40);
        while o.len() % 4 != 0 {
            o.push(u8::from(!rng.chance(1, 8)));
        }
        o
    }

    /// An answer to `s`, a packet of ours, from the peer it went to.
    fn answer(rng: &mut Rng, s: &Seen, how: u8) -> Vec<u8> {
        let good = !rng.chance(1, 24);
        match (s.proto, how % 8) {
            // ICMP about it: unreachable, or too big for a link whose
            // size the message names (none, tiny, huge).
            (_, 6) => {
                let mut m = if s.v6 {
                    let ty = rng.pick(&[1u8, 2, 3, 4]);
                    let mut m = vec![ty, rng.below(8) as u8, 0, 0];
                    m.extend_from_slice(
                        &rng.pick(&[0u32, 1, 68, 1280, 1500, u32::MAX]).to_be_bytes(),
                    );
                    m
                } else {
                    let (ty, code) =
                        rng.pick(&[(3u8, 4u8), (3, 1), (3, 3), (11, 0), (5, 1), (4, 0), (12, 0)]);
                    let mut m = vec![ty, code, 0, 0, 0, 0];
                    m.extend_from_slice(&rng.pick(&[0u16, 1, 68, 576, 1500, 65535]).to_be_bytes());
                    m
                };
                let mut quoted = s.head.clone();
                if rng.chance(1, 8) {
                    mutate(rng, &mut quoted);
                }
                m.extend_from_slice(&quoted);
                if s.v6 {
                    ip(rng, true, 58, (&s.dst, &s.src), m, Some(2), good)
                } else {
                    let c = fold(sum(&m, 0));
                    m[2..4].copy_from_slice(&c.to_be_bytes());
                    ip(rng, false, 1, (&s.dst, &s.src), m, None, good)
                }
            }
            (17, _) => {
                let data = some(rng, 64);
                let mut u = Vec::new();
                u.extend_from_slice(&s.dport.to_be_bytes());
                u.extend_from_slice(&s.sport.to_be_bytes());
                let len = if rng.chance(1, 16) {
                    rng.interesting() as u16
                } else {
                    (8 + data.len()) as u16
                };
                u.extend_from_slice(&len.to_be_bytes());
                u.extend_from_slice(&[0, 0]);
                u.extend_from_slice(&data);
                ip(rng, s.v6, 17, (&s.dst, &s.src), u, Some(6), good)
            }
            (6, how) => {
                let syn = s.flags & 0x02 != 0;
                let next = s
                    .seq
                    .wrapping_add(s.payload as u32)
                    .wrapping_add(u32::from(syn))
                    .wrapping_add(u32::from(s.flags & 1));
                // What a peer of this kind says: its flags, the number
                // it acknowledges, and data.
                let (flags, ack, data): (u8, u32, Vec<u8>) = match how {
                    0 | 1 if syn => (0x12, next, Vec::new()),
                    0 | 1 => (0x10, next, some(rng, 3000)),
                    2 => (0x18, next, some(rng, 200)),
                    3 => (rng.pick(&[0x11u8, 0x14, 0x04, 0x19]), next, Vec::new()),
                    4 => (rng.next() as u8, rng.interesting() as u32, some(rng, 40)),
                    5 => (
                        0x12,
                        next.wrapping_add(rng.pick(&[1u32, u32::MAX, 0x8000_0000])),
                        Vec::new(),
                    ),
                    _ => (0x10, next, Vec::new()),
                };
                // Its own numbers: where the conversation is (what we
                // acknowledged), or somewhere else.
                let seq = if syn {
                    0x1000
                } else {
                    match rng.below(12) {
                        0 => s.ack.wrapping_sub(rng.pick(&[1u32, 100, 70000])),
                        1 => s.ack.wrapping_add(rng.pick(&[1u32, 1000, 0x7fff_ffff])),
                        _ => s.ack,
                    }
                };
                let opts = if flags & 0x02 != 0 || rng.chance(1, 8) {
                    options(rng)
                } else {
                    Vec::new()
                };
                let mut t = Vec::new();
                t.extend_from_slice(&s.dport.to_be_bytes());
                t.extend_from_slice(&s.sport.to_be_bytes());
                t.extend_from_slice(&seq.to_be_bytes());
                t.extend_from_slice(&ack.to_be_bytes());
                let off = if rng.chance(1, 32) {
                    rng.below(16) as u8
                } else {
                    (5 + opts.len() / 4) as u8
                };
                t.extend_from_slice(&[off << 4, flags]);
                t.extend_from_slice(&rng.pick(&[65535u16, 65535, 8192, 1, 0]).to_be_bytes());
                t.extend_from_slice(&[0, 0, 0, 0]);
                t.extend_from_slice(&opts);
                t.extend_from_slice(&data);
                ip(rng, s.v6, 6, (&s.dst, &s.src), t, Some(16), good)
            }
            _ => {
                let mut p = s.head.clone();
                mutate(rng, &mut p);
                p
            }
        }
    }

    pub fn steps(rng: &mut Rng) -> Vec<Step> {
        let mut steps = vec![Step::Up {
            v4: !rng.chance(1, 16),
            v6: !rng.chance(1, 4),
            mtu: rng.pick(&[1500u16, 1500, 1280, 576, 0, 68, 65535]),
        }];
        let mut conns = 0u8;
        for _ in 0..rng.range(4, 60) {
            let conn = rng.below(u64::from(conns.max(1))) as u8;
            // Mostly a connection is answered as a peer answers one, so
            // that there are conversations to say something odd in.
            if rng.chance(1, 6) {
                conns = (conns + 1).min(8);
                steps.push(Step::Dial {
                    v6: rng.chance(1, 4),
                    host: rng.below(4) as u8,
                    port: 443,
                });
                for _ in 0..rng.range(1, 4) {
                    steps.push(Step::Answer {
                        how: 0,
                        salt: rng.next() as u32,
                    });
                    steps.push(Step::Recv { conn: conns - 1 });
                    steps.push(Step::Send {
                        conn: conns - 1,
                        len: rng.pick(&[1u16, 100, 1460, 3000]),
                    });
                }
                continue;
            }
            steps.push(match rng.below(40) {
                0 => Step::Up {
                    v4: rng.flip(),
                    v6: rng.flip(),
                    mtu: rng.pick(&[1500u16, 1280, 576, 0, 68, 65535]),
                },
                1 => Step::Down,
                2..=5 => {
                    conns = (conns + 1).min(8);
                    Step::Dial {
                        v6: rng.chance(1, 4),
                        host: rng.below(4) as u8,
                        port: rng.pick(&[80u16, 443, 53, 0, 65535]),
                    }
                }
                6..=9 => Step::Send {
                    conn,
                    len: rng.pick(&[1u16, 100, 1460, 3000, 65535, 0]),
                },
                10..=12 => Step::Recv { conn },
                13 => Step::Shut { conn },
                14 => Step::Close { conn },
                15 | 16 => Step::Udp {
                    v6: rng.chance(1, 4),
                    host: rng.below(4) as u8,
                    port: rng.pick(&[53u16, 123, 0, 65535]),
                    len: rng.pick(&[0u16, 12, 512, 1472, 1473, 9000, 65535]),
                },
                17 => Step::UdpRecv,
                18 => Step::Ping {
                    v6: rng.flip(),
                    len: rng.below(64) as u8,
                },
                19 => Step::PingRecv,
                20 | 21 => Step::Tick,
                22..=35 => Step::Answer {
                    how: rng.pick(&[0u8, 0, 0, 0, 1, 2, 2, 3, 4, 5, 6, 7]),
                    salt: rng.next() as u32,
                },
                _ => {
                    // A packet about nothing we sent: to us, from anyone.
                    let v6 = rng.chance(1, 3);
                    let proto = rng.pick(&[6u8, 17, 1, 58, 0, 2, 47, 255]);
                    let (src, dst) = if v6 {
                        (remote(rng.below(4) as u8, true).to_vec(), OURS6.to_vec())
                    } else {
                        (
                            remote(rng.below(4) as u8, false)[..4].to_vec(),
                            OURS4.to_vec(),
                        )
                    };
                    let body = some(rng, 80);
                    let at = match proto {
                        6 => Some(16),
                        17 => Some(6),
                        58 => Some(2),
                        _ => None,
                    };
                    let mut p = ip(rng, v6, proto, (&src, &dst), body, at, true);
                    if rng.chance(1, 4) {
                        mutate(rng, &mut p);
                    }
                    Step::Inject(B(p))
                }
            });
        }
        steps
    }

    /// Run `steps`: how many connections came up, bytes a guest read, and
    /// packets the tunnel sent.
    pub fn run(steps: &[Step]) -> [u64; 3] {
        let mut reach = [0u64; 3];
        let tunnel = Tunnel::new();
        let egress = tunnel.egress();
        let mut conns: Vec<Option<(Box<dyn HostConn>, bool)>> = Vec::new();
        let mut udp: Option<Box<dyn HostDgram>> = None;
        let mut pings: Vec<Box<dyn HostDgram>> = Vec::new();
        let mut buf = vec![0u8; 4096];
        let pick = |conns: &Vec<Option<(Box<dyn HostConn>, bool)>>, i: u8| -> Option<usize> {
            let n = conns.len();
            (n > 0)
                .then(|| usize::from(i) % n)
                .filter(|i| conns[*i].is_some())
        };
        for step in steps {
            match step {
                Step::Up { v4, v6, mtu } => tunnel.up(Lease {
                    v4: v4.then_some((Ipv4Addr::from(OURS4), 24)),
                    v6: v6.then_some((Ipv6Addr::from(OURS6), 64)),
                    mtu: *mtu,
                }),
                Step::Down => tunnel.down(),
                Step::Dial { v6, host, port } => {
                    if conns.len() < 16 {
                        let c = egress.connect_tcp(remote(*host, *v6), *v6, *port).ok();
                        conns.push(c.map(|c| (c, false)));
                    }
                }
                Step::Send { conn, len } => {
                    if let Some(i) = pick(&conns, *conn) {
                        let data = vec![0x5a; usize::from(*len)];
                        let _ = conns[i].as_mut().unwrap().0.send(&data);
                    }
                }
                Step::Recv { conn } => {
                    if let Some(i) = pick(&conns, *conn) {
                        let (c, up) = conns[i].as_mut().unwrap();
                        if !*up && matches!(c.poll_connect(), Ok(true)) {
                            *up = true;
                            reach[0] += 1;
                        }
                        let _ = c.poll_readable();
                        let _ = c.readable_len();
                        if let Ok(n) = c.recv(&mut buf) {
                            assert!(n <= buf.len(), "more was read than fits");
                            reach[1] += n as u64;
                        }
                    }
                }
                Step::Shut { conn } => {
                    if let Some(i) = pick(&conns, *conn) {
                        conns[i].as_mut().unwrap().0.shutdown_write();
                    }
                }
                Step::Close { conn } => {
                    if let Some(i) = pick(&conns, *conn) {
                        conns[i] = None;
                    }
                }
                Step::Udp {
                    v6,
                    host,
                    port,
                    len,
                } => {
                    if udp.is_none() {
                        udp = egress.open_udp().ok();
                    }
                    if let Some(u) = &mut udp {
                        let data = vec![0xa5; usize::from(*len)];
                        let _ = u.send_to(&data, remote(*host, *v6), *v6, *port);
                    }
                }
                Step::UdpRecv => {
                    if let Some(u) = &mut udp
                        && let Ok(Some(d)) = u.recv_from()
                    {
                        reach[1] += d.3.len() as u64;
                    }
                }
                Step::Ping { v6, len } => {
                    if pings.len() < 4
                        && let Ok(p) = egress.open_icmp(*v6)
                    {
                        pings.push(p);
                    }
                    if let Some(p) = pings.last_mut() {
                        let mut m = vec![if *v6 { 128 } else { 8 }, 0, 0, 0, 0, 1, 0, 1];
                        m.resize(8 + usize::from(*len), 0x33);
                        let _ = p.send_to(&m, remote(1, *v6), *v6, 0);
                    }
                }
                Step::PingRecv => {
                    for p in &mut pings {
                        if let Ok(Some(d)) = p.recv_from() {
                            reach[1] += d.3.len() as u64;
                        }
                    }
                }
                Step::Tick => tunnel.tick(),
                Step::Answer { how, salt } => {
                    let mut rng = Rng::new(u64::from(*salt));
                    let sent = tunnel.take_outbound();
                    reach[2] += sent.len() as u64;
                    for p in sent.iter().take(32) {
                        if let Some(s) = seen(p) {
                            let a = answer(&mut rng, &s, *how);
                            tunnel.inject(&a);
                        }
                    }
                }
                Step::Inject(p) => tunnel.inject(&p.0),
            }
        }
        std::hint::black_box(egress.link());
        reach
    }
}

#[cfg(feature = "tunnel")]
pub fn tunnel_packets_target(steps: &[packets::Step]) {
    packets::run(steps);
}

#[cfg(feature = "tunnel")]
#[test]
fn tunnel_packets() {
    let name = "tunnel_packets";
    drive(name, 1500, |seed| {
        let mut rng = Rng::new(seed);
        let steps = packets::steps(&mut rng);
        fuzz_common::check_steps(
            name,
            seed,
            &steps,
            &tunnel_packets_target,
            show::<packets::Step>,
        )
        .map(|()| steps.len() as u64)
    });
}

/// The peers played are ones the stack talks to: connections come up,
/// their data is read, and packets go out.
#[cfg(feature = "tunnel")]
#[test]
fn the_peers_played_are_talked_to() {
    let mut reach = [0u64; 3];
    for seed in 0..300 {
        let r = packets::run(&packets::steps(&mut Rng::new(0x7c9 + seed)));
        for (total, n) in reach.iter_mut().zip(r) {
            *total += n;
        }
    }
    println!(
        "fuzz tunnel_packets: 300 cases brought up {} connections, read {} bytes, sent {} packets",
        reach[0], reach[1], reach[2]
    );
    assert!(
        reach[0] >= 100 && reach[1] >= 10_000 && reach[2] >= 2000,
        "{reach:?}"
    );
}

// ---- HTTP responses for files of URLs --------------------------------------------------

/// Files a guest reads from URLs (feature `fetch`, [`nixvm::fs::UrlClient`]):
/// the server is whoever answers at the URL, and says anything. Here it is
/// a listener on loopback that answers each request with the next of a
/// case's responses.
#[cfg(feature = "fetch")]
mod web {
    use super::*;
    use std::collections::VecDeque;
    use std::io::{Read, Write};
    use std::net::{Shutdown, TcpListener, TcpStream};
    use std::time::Duration;

    #[derive(Clone, Debug)]
    pub enum Step {
        /// What the server says to the next request.
        Answer(B),
        /// The file is read at an offset.
        Read(u64, u32),
    }

    /// The server: one for the test, its responses the current case's.
    pub struct Server {
        pub port: u16,
        responses: Arc<Mutex<VecDeque<Vec<u8>>>>,
        pub served: Arc<AtomicU64>,
    }

    fn serve(mut conn: TcpStream, responses: &Mutex<VecDeque<Vec<u8>>>, served: &AtomicU64) {
        let _ = conn.set_read_timeout(Some(Duration::from_secs(5)));
        let mut head = Vec::new();
        let mut buf = [0u8; 2048];
        // A request's head, whole.
        while !head.windows(4).any(|w| w == b"\r\n\r\n") {
            match conn.read(&mut buf) {
                Ok(n) if n > 0 && head.len() < (1 << 16) => head.extend_from_slice(&buf[..n]),
                _ => return,
            }
            // (No request: a TLS hello, after a redirect to https.)
            if !head[0].is_ascii_uppercase() {
                return;
            }
        }
        let next = responses.lock().unwrap().pop_front();
        match next {
            // `@` and a size: what a server that does ranges says to
            // this request, about a file of that size.
            Some(response) if response.first() == Some(&b'@') => {
                served.fetch_add(1, Ordering::Relaxed);
                let total: u64 = std::str::from_utf8(&response[1..])
                    .ok()
                    .and_then(|t| t.parse().ok())
                    .unwrap_or(0);
                let head = String::from_utf8_lossy(&head).to_ascii_lowercase();
                let from: u64 = head
                    .split("range: bytes=")
                    .nth(1)
                    .and_then(|r| r.split('-').next()?.trim().parse().ok())
                    .unwrap_or(0);
                let answer = if from >= total {
                    format!("HTTP/1.1 416 no\r\nContent-Range: bytes */{total}\r\nContent-Length: 0\r\n\r\n")
                        .into_bytes()
                } else {
                    let n = (total - from).min(1 << 16);
                    let mut a = format!(
                        "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {from}-{}/{total}\r\nContent-Length: {n}\r\nETag: \"v1\"\r\n\r\n",
                        from + n - 1
                    )
                    .into_bytes();
                    a.extend((from..from + n).map(|i| (i % 251) as u8));
                    a
                };
                let _ = conn.write_all(&answer);
            }
            Some(response) => {
                served.fetch_add(1, Ordering::Relaxed);
                let _ = conn.write_all(&response);
            }
            None => {
                let _ = conn.write_all(b"HTTP/1.1 500 no more\r\nContent-Length: 0\r\n\r\n");
            }
        }
        // And the connection ends: a body that is shorter than was said
        // is then known to be, at once, and not after a wait.
        let _ = conn.shutdown(Shutdown::Both);
    }

    impl Server {
        pub fn start() -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let port = listener.local_addr().unwrap().port();
            let responses: Arc<Mutex<VecDeque<Vec<u8>>>> = Arc::default();
            let served = Arc::new(AtomicU64::new(0));
            let (r, n) = (responses.clone(), served.clone());
            std::thread::Builder::new()
                .name("fuzz-web".into())
                .spawn(move || {
                    for conn in listener.incoming().flatten() {
                        let (r, n) = (r.clone(), n.clone());
                        let _ = std::thread::Builder::new()
                            .name("fuzz-web-conn".into())
                            .spawn(move || serve(conn, &r, &n));
                    }
                })
                .unwrap();
            Self {
                port,
                responses,
                served,
            }
        }

        /// Run `steps` against this server: whether the file opened, and
        /// how many bytes of it were read.
        pub fn run(&self, steps: &[Step]) -> (bool, u64) {
            {
                let mut r = self.responses.lock().unwrap();
                r.clear();
                r.extend(steps.iter().filter_map(|s| match s {
                    Step::Answer(b) => Some(b.0.clone()),
                    Step::Read(..) => None,
                }));
            }
            let client = nixvm::fs::UrlClient::new()
                .address_policy(|ip| ip.is_loopback())
                .timeout(Duration::from_secs(2))
                .max_fetch(8 << 20)
                .max_whole(1 << 20)
                .cache_bytes(1 << 20);
            let url = format!("http://127.0.0.1:{}/dir/file.img", self.port);
            let opened = client.open(&url);
            let mut read = 0u64;
            if let Ok(file) = &opened {
                std::hint::black_box((file.size(), file.mtime(), file.ranged(), file.validators()));
                let mut buf = vec![0u8; 1 << 16];
                for s in steps {
                    if let Step::Read(off, len) = s {
                        let len = (*len as usize).min(buf.len());
                        if let Ok(n) = file.read_at(*off, &mut buf[..len]) {
                            assert!(n <= len, "more was read than asked");
                            assert!(
                                n == 0
                                    || off.checked_add(n as u64).is_some_and(|e| e <= file.size()),
                                "{n} bytes at {off} of a file of {}",
                                file.size()
                            );
                            read += n as u64;
                        }
                    }
                }
                let r = file.snapshot_ref("file.img");
                let _ = file.same_as(&r);
            }
            std::hint::black_box((client.fetched(), client.requests(), client.last_error()));
            if let Some(msg) = fuzz_common::panicked_elsewhere("nixvm-urlfs") {
                fuzz_common::rethrow(msg);
            }
            (opened.is_ok(), read)
        }
    }

    /// A header line added to `head`.
    fn header(head: &mut String, name: &str, value: impl std::fmt::Display) {
        let _ = write!(head, "{name}: {value}");
        head.push_str("\r\n");
    }

    /// A response: a status, headers that say the truth about the body or
    /// don't, and the body.
    fn response(rng: &mut Rng, port: u16, total: u64) -> Vec<u8> {
        let n = |rng: &mut Rng, right: u64| -> String {
            match rng.below(16) {
                0 => rng.interesting().to_string(),
                1 => rng
                    .pick(&["-1", "18446744073709551616", "", "x", " 7", "1e3", "0x10"])
                    .to_string(),
                2 => right.wrapping_add(1).to_string(),
                _ => right.to_string(),
            }
        };
        let status = rng.pick(&[
            206u16, 206, 206, 206, 200, 200, 416, 301, 302, 307, 308, 304, 404, 500, 429, 503, 100,
            999,
        ]);
        let from = if rng.chance(1, 8) {
            rng.below(total + 1)
        } else {
            0
        };
        let body_len = if status == 206 || status == 200 {
            (total - from).min(rng.pick(&[total, total, 64, 0, 4096]))
        } else {
            rng.below(40)
        } as usize;
        let mut head = format!(
            "{} {status} {}\r\n",
            rng.pick(&[
                "HTTP/1.1",
                "HTTP/1.1",
                "HTTP/1.1",
                "HTTP/1.0",
                "HTTP/2",
                "HTTP/1.1 "
            ]),
            rng.pick(&["OK", "Partial Content", "", "x y z"])
        );
        if status == 206 || rng.chance(1, 8) {
            let last = (from + body_len as u64).wrapping_sub(1);
            let range = match rng.below(12) {
                0 => "bytes */*".to_string(),
                1 => format!("bytes */{}", n(rng, total)),
                2 => format!("bytes {}-{}/*", n(rng, from), n(rng, last)),
                3 => format!("items {from}-{last}/{total}"),
                4 => format!("bytes {last}-{from}/{total}"),
                _ => format!("bytes {}-{}/{}", n(rng, from), n(rng, last), n(rng, total)),
            };
            header(&mut head, "Content-Range", &range);
        }
        if status == 416 {
            header(
                &mut head,
                "Content-Range",
                format_args!("bytes */{}", n(rng, 0)),
            );
        }
        let chunked = rng.chance(1, 10);
        if chunked {
            head.push_str("Transfer-Encoding: chunked\r\n");
        } else if !rng.chance(1, 8) {
            header(&mut head, "Content-Length", n(rng, body_len as u64));
        }
        if matches!(status, 301 | 302 | 307 | 308) {
            // Somewhere else: only ever by address (a name would be
            // looked up for real).
            let to = match rng.below(12) {
                0 => format!("http://127.0.0.1:{port}"),
                1 => format!("http://127.0.0.1:{port}?q"),
                2 => "other.img".to_string(),
                3 => "?again".to_string(),
                4 => "/".to_string(),
                5 => format!("//127.0.0.1:{port}/x"),
                6 => "http://10.0.0.1/secret".to_string(),
                7 => "http://169.254.169.254/latest/meta-data".to_string(),
                8 => "file:///etc/passwd".to_string(),
                9 => format!("http://user:pw@127.0.0.1:{port}/"),
                10 => format!("https://127.0.0.1:{port}/tls"),
                _ => format!("http://127.0.0.1:{port}/dir/next.img"),
            };
            header(&mut head, "Location", &to);
        }
        if matches!(status, 429 | 503) {
            // (Never a wait: this is not a test of sleeping.)
            head.push_str("Retry-After: 0\r\n");
        }
        for _ in 0..rng.below(5) {
            let line = match rng.below(12) {
                0 | 1 => format!(
                    "ETag: {}",
                    rng.pick(&["\"v1\"", "\"v1\"", "\"v2\"", "W/\"v1\"", "", "v1"])
                ),
                2 | 3 => format!(
                    "Last-Modified: {}",
                    rng.pick(&[
                        "Sun, 06 Nov 1994 08:49:37 GMT",
                        "Sun, 06 Nov 1994 08:49:37 GMT",
                        "Sun, 9223372036854775807 Nov 1994 08:49:37 GMT",
                        "Sun, 06 Nov 9223372036854775807 08:49:37 GMT",
                        "Sun, 06 Nov -9223372036854775808 08:49:37 GMT",
                        "Sun, 06 Nov 1994 9223372036854775807:49:37 GMT",
                        "Sun, 06 Jan 0 00:00:9223372036854775807 GMT",
                        "Sunday, 06-Nov-94 08:49:37 GMT",
                        "06 Nov",
                        "",
                    ])
                ),
                4 => format!(
                    "Content-Encoding: {}",
                    rng.pick(&["identity", "gzip", " Identity ", "br"])
                ),
                5 => "Accept-Ranges: bytes".to_string(),
                6 => "Connection: keep-alive".to_string(),
                7 => "Connection: close".to_string(),
                8 => format!("X-Long: {}", "v".repeat(rng.range(1, 20_000) as usize)),
                9 => format!("Content-Length: {}", n(rng, body_len as u64)),
                10 => "Retry-After: 0".to_string(),
                _ => "Set-Cookie: a=b".to_string(),
            };
            head.push_str(&line);
            head.push_str("\r\n");
        }
        head.push_str("\r\n");
        let mut out = head.into_bytes();
        // The file's bytes say where in it they are.
        let body: Vec<u8> = (0..body_len)
            .map(|i| ((from as usize + i) % 251) as u8)
            .collect();
        if chunked {
            for chunk in body.chunks(rng.range(1, 5000) as usize) {
                let size = if rng.chance(1, 16) {
                    rng.pick(&["ffffffffffffffff", "-1", "g", ""]).to_string()
                } else {
                    format!("{:x}", chunk.len())
                };
                out.extend_from_slice(format!("{size}\r\n").as_bytes());
                out.extend_from_slice(chunk);
                out.extend_from_slice(b"\r\n");
            }
            out.extend_from_slice(b"0\r\n\r\n");
        } else {
            let sent = match rng.below(12) {
                0 => body.len() / 2,
                _ => body.len(),
            };
            out.extend_from_slice(&body[..sent]);
            if rng.chance(1, 16) {
                out.extend_from_slice(b"and more than was said");
            }
        }
        // Changed as bytes, unless it sends the reader elsewhere (a
        // change to where is a name to look up) or has it wait.
        if rng.chance(1, 6) && !matches!(status, 301 | 302 | 307 | 308 | 429 | 503) {
            let mut headers = out[..out.len().min(300)].to_vec();
            mutate(rng, &mut headers);
            let lower = headers.to_ascii_lowercase();
            if !lower.windows(8).any(|w| w == b"location")
                && !lower.windows(5).any(|w| w == b"retry")
            {
                out.splice(..out.len().min(300), headers);
            }
        }
        out
    }

    pub fn steps(rng: &mut Rng, port: u16) -> Vec<Step> {
        let total = rng.pick(&[0u64, 1, 4096, 100_000, 100_000, 300_000]);
        let mut steps = Vec::new();
        // What a server that does ranges says (`@`), or anything.
        let right = |total: u64| Step::Answer(B(format!("@{total}").into_bytes()));
        for i in 0..rng.range(1, 6) {
            steps.push(if rng.chance(if i == 0 { 2 } else { 1 }, 3) {
                right(total)
            } else {
                Step::Answer(B(response(rng, port, total)))
            });
        }
        for _ in 0..rng.below(5) {
            let off = match rng.below(8) {
                0 => rng.interesting(),
                1 => total,
                2 => total.saturating_sub(1),
                _ => rng.below(total + 1),
            };
            steps.push(Step::Read(off, rng.pick(&[1u32, 512, 4096, 65536, 0])));
            match rng.below(4) {
                0 => steps.push(Step::Answer(B(response(rng, port, total)))),
                1 => steps.push(right(total)),
                _ => {}
            }
        }
        steps
    }
}

#[cfg(feature = "fetch")]
static WEB: std::sync::LazyLock<web::Server> = std::sync::LazyLock::new(web::Server::start);

/// One case at a time: the server's responses are the case's.
#[cfg(feature = "fetch")]
static WEB_CASE: Mutex<()> = Mutex::new(());

#[cfg(feature = "fetch")]
pub fn url_responses_target(steps: &[web::Step]) {
    let _one = WEB_CASE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    WEB.run(steps);
}

#[cfg(feature = "fetch")]
#[test]
fn url_responses() {
    let name = "url_responses";
    drive(name, 400, |seed| {
        let mut rng = Rng::new(seed);
        let steps = web::steps(&mut rng, WEB.port);
        fuzz_common::check_steps(name, seed, &steps, &url_responses_target, show::<web::Step>)
            .map(|()| steps.len() as u64)
    });
}

/// The servers played are ones a file is opened from and read.
#[cfg(feature = "fetch")]
#[test]
fn the_servers_played_are_read_from() {
    let (mut opened, mut read) = (0, 0);
    for seed in 0..200 {
        let steps = web::steps(&mut Rng::new(0x3eb + seed), WEB.port);
        let _one = WEB_CASE
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let (o, r) = WEB.run(&steps);
        opened += u64::from(o);
        read += r;
    }
    println!("fuzz url_responses: 200 cases opened {opened} files and read {read} bytes of them");
    assert!(
        opened >= 60 && read >= 100_000,
        "{opened} opened, {read} read"
    );
}

// ---- what a release says ----------------------------------------------------------------

/// The live update reads a release's description and its checksums from
/// where releases are published (features `fetch` and `oci`): text of
/// someone else's.
#[cfg(all(feature = "fetch", feature = "oci"))]
pub fn update_text_target(input: &[u8]) {
    use nixvm::update::{Release, Version, checksum_for};
    if let Ok(r) = Release::parse(input) {
        let name = r.archive_name("linux-x86_64");
        std::hint::black_box((r.asset(&name), r.version.to_string()));
    }
    let text = String::from_utf8_lossy(input);
    if let Some(v) = Version::parse(&text) {
        assert_eq!(Version::parse(&v.to_string()), Some(v));
    }
    std::hint::black_box(checksum_for(&text, "nixvm-v1.2.3-linux-x86_64.tar.gz"));
}

#[cfg(all(feature = "fetch", feature = "oci"))]
#[test]
fn update_text() {
    let name = "update_text";
    fuzz_common::on_small_stack(1024, || {
        drive(name, 4000, |seed| {
            let mut rng = Rng::new(seed);
            let n = |rng: &mut Rng| match rng.below(6) {
                0 => rng.interesting().to_string(),
                1 => "9".repeat(rng.range(1, 30) as usize),
                2 => String::new(),
                _ => rng.below(100).to_string(),
            };
            let tag = format!(
                "{}{}.{}.{}",
                rng.pick(&["v", "v", "", "V"]),
                n(&mut rng),
                n(&mut rng),
                n(&mut rng)
            );
            let quoted = format!("{tag:?}");
            let mut text = match rng.below(4) {
                0 => tag,
                1 => {
                    let mut sums = String::new();
                    for _ in 0..rng.below(4) {
                        let hash = rng.pick(&["ab", "AB", "zz", ""]).repeat(rng.pick(&[32usize, 32, 31, 33, 0]));
                        let sep = rng.pick(&["  ", " *", "\t", " ", ""]);
                        let file = rng.pick(&["nixvm-v1.2.3-linux-x86_64.tar.gz", "other", ""]);
                        let end = rng.pick(&["\n", "\r\n", ""]);
                        sums.push_str(&[hash.as_str(), sep, file, end].concat());
                    }
                    sums
                }
                2 => "[".repeat(rng.range(1, 3000) as usize),
                _ => format!(
                    r#"{{"tag_name":{},"assets":[{{"name":"nixvm-{tag}-linux-x86_64.tar.gz","browser_download_url":{}}},{}]}}"#,
                    rng.pick(&[quoted.as_str(), "7", "null"]),
                    rng.pick(&["\"https://127.0.0.1/x\"", "[]", "\"\""]),
                    rng.pick(&["{}", "7", "{\"name\":1}"]),
                ),
            }
            .into_bytes();
            if rng.chance(1, 3) {
                mutate(&mut rng, &mut text);
            }
            check_bytes(name, seed, &text, &update_text_target).map(|()| 1)
        });
    });
}
