//! The VNC server against a fake console, through the RFB viewer in
//! `tests/rfb`: handshakes and authentication, pixel formats, Raw and ZRLE
//! updates, keys and pointer, cut text and the extended clipboard, desktop
//! resizing, sound, and the shared flag.
#![cfg(all(feature = "vnc", unix))]

use std::io::{Read, Write};
use std::sync::{Arc, Mutex};

use nixvm::console::{
    AudioFormat, AudioOut, Clipboard, Console, Controls, Frame, Input, PixelFormat, Screen,
};
use nixvm::vnc::{self, Listener, Options};

mod rfb;
use rfb::{Client, EXT_CLIP, Got, Pf, wait_for, zlib};

// ---- the fake console ----

struct Pic {
    w: u32,
    h: u32,
    generation: u64,
    rgba: Vec<u8>,
    asked: Option<(u32, u32)>,
}

struct FakeScreen(Mutex<Pic>);

fn pattern(w: u32, h: u32, seed: u32) -> Vec<u8> {
    let mut v = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            // Solid areas, a few-colour stripe and a gradient: every ZRLE
            // subencoding gets used.
            let (r, g, b) = if y < 64 {
                (10, 20, 30)
            } else if y < 128 {
                (((x / 8) % 3 * 100) as u8, 50, 60)
            } else {
                ((x * 7 + seed) as u8, (y * 3) as u8, ((x ^ y) + seed) as u8)
            };
            v.extend_from_slice(&[r, g, b, 255]);
        }
    }
    v
}

impl FakeScreen {
    fn new(w: u32, h: u32) -> Arc<Self> {
        Arc::new(Self(Mutex::new(Pic {
            w,
            h,
            generation: 1,
            rgba: pattern(w, h, 0),
            asked: None,
        })))
    }

    fn paint(&self, x: u32, y: u32, w: u32, h: u32, rgb: [u8; 3]) {
        let mut p = self.0.lock().unwrap();
        let pw = p.w;
        for yy in y..y + h {
            for xx in x..x + w {
                let i = ((yy * pw + xx) * 4) as usize;
                p.rgba[i..i + 3].copy_from_slice(&rgb);
            }
        }
        p.generation += 1;
    }

    fn rgb(&self, x: u32, y: u32) -> [u8; 3] {
        let p = self.0.lock().unwrap();
        let i = ((y * p.w + x) * 4) as usize;
        [p.rgba[i], p.rgba[i + 1], p.rgba[i + 2]]
    }
}

impl Screen for FakeScreen {
    fn size(&self) -> (u32, u32) {
        let p = self.0.lock().unwrap();
        (p.w, p.h)
    }

    fn generation(&self) -> u64 {
        self.0.lock().unwrap().generation
    }

    fn frame(&self, since: u64, show: &mut dyn FnMut(Frame<'_>)) -> Option<u64> {
        let p = self.0.lock().unwrap();
        if p.generation == since {
            return None;
        }
        show(Frame {
            data: &p.rgba,
            width: p.w,
            height: p.h,
            stride: p.w * 4,
            format: PixelFormat::Rgba8888,
            damage: &[],
        });
        Some(p.generation)
    }

    fn request_size(&self, width: u32, height: u32) {
        let mut p = self.0.lock().unwrap();
        p.asked = Some((width, height));
        p.w = width;
        p.h = height;
        p.rgba = pattern(width, height, 5);
        p.generation += 1;
    }
}

#[derive(Default)]
struct FakeControls(Mutex<Vec<Input>>);

impl Controls for FakeControls {
    fn input(&self, ev: Input) {
        self.0.lock().unwrap().push(ev);
    }
}

#[derive(Default)]
struct FakeClipboard(Mutex<(u64, Option<String>)>);

impl FakeClipboard {
    /// The guest copies `text`.
    fn guest_copies(&self, text: &str) {
        let mut c = self.0.lock().unwrap();
        c.0 += 1;
        c.1 = Some(text.to_string());
    }
}

impl Clipboard for FakeClipboard {
    fn generation(&self) -> u64 {
        self.0.lock().unwrap().0
    }

    fn get(&self) -> Option<String> {
        self.0.lock().unwrap().1.clone()
    }

    fn set(&self, text: &str) {
        self.guest_copies(text);
    }
}

/// Plays a counting pattern of 16-bit samples, stereo 48 kHz.
#[derive(Default)]
struct FakeAudio(Mutex<u16>);

impl AudioOut for FakeAudio {
    fn format(&self) -> Option<AudioFormat> {
        Some(AudioFormat {
            rate: 48000,
            channels: 2,
        })
    }

    fn read(&self, buf: &mut [u8]) -> usize {
        let mut n = self.0.lock().unwrap();
        let k = buf.len().min(960) / 2 * 2;
        for c in buf[..k].chunks_mut(2) {
            c.copy_from_slice(&n.to_le_bytes());
            *n = n.wrapping_add(1);
        }
        k
    }
}

struct Fake {
    screen: Arc<FakeScreen>,
    controls: Arc<FakeControls>,
    clipboard: Arc<FakeClipboard>,
    server: vnc::Server,
}

fn serve(password: Option<&str>, audio: bool) -> Fake {
    let screen = FakeScreen::new(320, 200);
    let controls = Arc::new(FakeControls::default());
    let clipboard = Arc::new(FakeClipboard::default());
    let console = Console {
        screen: Some(screen.clone()),
        controls: Some(controls.clone()),
        clipboard: Some(clipboard.clone()),
        audio_out: audio.then(|| Arc::new(FakeAudio::default()) as Arc<dyn AudioOut>),
        ..Console::default()
    };
    let server = vnc::serve(
        console,
        Listener::bind("127.0.0.1:0").expect("bind"),
        Options {
            password: password.map(str::to_string),
            name: "fake".into(),
        },
    )
    .expect("serve");
    Fake {
        screen,
        controls,
        clipboard,
        server,
    }
}

// ---- the tests ----

/// Whether the viewer's picture is the screen's (within `tol` per
/// channel, for narrower pixel formats).
fn matches(c: &Client, screen: &FakeScreen, tol: u8) -> bool {
    let (w, h) = screen.size();
    if (u32::from(c.w), u32::from(c.h)) != (w, h) {
        eprintln!("size {}x{} vs {w}x{h}", c.w, c.h);
        return false;
    }
    for y in 0..h {
        for x in 0..w {
            let a = screen.rgb(x, y);
            let b = c.fb[(y * w + x) as usize];
            if (0..3).any(|i| a[i].abs_diff(b[i]) > tol) {
                eprintln!("first difference at {x},{y}: {a:?} vs {b:?}");
                return false;
            }
        }
    }
    (0..h).all(|y| {
        (0..w).all(|x| {
            let a = screen.rgb(x, y);
            let b = c.fb[(y * w + x) as usize];
            (0..3).all(|i| a[i].abs_diff(b[i]) <= tol)
        })
    })
}

#[test]
fn raw_updates_full_then_incremental() {
    let f = serve(None, false);
    let mut c = Client::open(f.server.addr(), 8, None, true).unwrap();
    assert_eq!((c.w, c.h, c.name.as_str()), (320, 200, "fake"));
    c.set_encodings(&[0]);
    c.request(false);
    let rects = c.update();
    assert_eq!(rects, vec![(0, 0, 320, 200, 0)]);
    assert!(matches(&c, &f.screen, 0), "the picture arrived whole");
    // Only what changed comes next: one tile.
    f.screen.paint(70, 70, 10, 10, [1, 2, 3]);
    c.request(true);
    let rects = c.update();
    assert_eq!(rects, vec![(64, 64, 64, 64, 0)]);
    assert!(matches(&c, &f.screen, 0));
}

#[test]
fn zrle_in_several_pixel_formats() {
    let f = serve(None, false);
    let mut c = Client::open(f.server.addr(), 8, None, true).unwrap();
    c.set_encodings(&[16, 0]);
    c.request(false);
    assert!(c.update().iter().all(|r| r.4 == 16));
    assert!(matches(&c, &f.screen, 0), "ZRLE at 32 bits");
    let rgb565be = Pf {
        bpp: 16,
        big_endian: true,
        max: [31, 63, 31],
        shift: [11, 5, 0],
    };
    c.set_pixel_format(rgb565be);
    c.request(false);
    c.update();
    assert!(matches(&c, &f.screen, 8), "ZRLE at 16 bits, big-endian");
    c.set_encodings(&[0]);
    let bgr8 = Pf {
        bpp: 8,
        big_endian: false,
        max: [7, 7, 3],
        shift: [0, 3, 6],
    };
    c.set_pixel_format(bgr8);
    c.request(false);
    c.update();
    assert!(matches(&c, &f.screen, 43), "Raw at 8 bits");
    let bgrx32be = Pf {
        bpp: 32,
        big_endian: true,
        max: [255, 255, 255],
        shift: [8, 16, 24],
    };
    c.set_pixel_format(bgrx32be);
    c.set_encodings(&[16]);
    f.screen.paint(0, 0, 320, 10, [200, 100, 50]);
    c.request(false);
    c.update();
    assert!(matches(&c, &f.screen, 0), "ZRLE at 32 bits, colours high");
}

#[test]
fn authentication() {
    let f = serve(Some("sekrit"), false);
    let c = Client::open(f.server.addr(), 8, Some("sekrit"), true);
    assert!(c.is_ok(), "the right password: {:?}", c.err());
    let c = Client::open(f.server.addr(), 3, Some("sekrit"), true);
    assert!(c.is_ok(), "an RFB 3.3 viewer");
    let e = Client::open(f.server.addr(), 8, Some("wrong"), true).err();
    assert_eq!(e.as_deref(), Some("authentication failed"));
    let f = serve(None, false);
    assert!(
        Client::open(f.server.addr(), 7, None, true).is_ok(),
        "3.7, None"
    );
    assert!(
        Client::open(f.server.addr(), 3, None, true).is_ok(),
        "3.3, None"
    );
}

#[test]
fn keys_and_pointer() {
    let f = serve(None, false);
    let mut c = Client::open(f.server.addr(), 8, None, true).unwrap();
    let key = |code, pressed| Input::Key { code, pressed };
    // 'A' with no Shift held: the server holds it around the key.
    c.key(0x41, true);
    c.key(0x41, false);
    // Shift held, then '1' (US: '!' needs Shift; '1' doesn't).
    c.key(0xffe1, true);
    c.key(0x31, true);
    c.key(0x31, false);
    c.key(0xffe1, false);
    // A scancode: 0xc8 is Up.
    c.qemu_key(0xff52, 0xc8, true);
    c.qemu_key(0xff52, 0xc8, false);
    // Move, left click, wheel down.
    c.pointer(0, 10, 20);
    c.pointer(1, 10, 20);
    c.pointer(0, 10, 20);
    c.pointer(16, 11, 20);
    c.pointer(0, 11, 20);
    let want = vec![
        key(42, true),
        key(30, true),
        key(42, false),
        key(30, false),
        key(42, true),
        key(42, false),
        key(2, true),
        key(42, true),
        key(2, false),
        key(42, false),
        key(103, true),
        key(103, false),
        Input::PointerMove { x: 10.0, y: 20.0 },
        Input::PointerButton {
            button: 0x110,
            pressed: true,
        },
        Input::PointerButton {
            button: 0x110,
            pressed: false,
        },
        Input::PointerMove { x: 11.0, y: 20.0 },
        Input::Scroll { dx: 0.0, dy: 50.0 },
    ];
    wait_for("the input", || {
        f.controls.0.lock().unwrap().len() >= want.len()
    });
    assert_eq!(*f.controls.0.lock().unwrap(), want);
}

#[test]
fn cut_text_both_ways() {
    let f = serve(None, false);
    let mut c = Client::open(f.server.addr(), 8, None, true).unwrap();
    c.cut_text(b"caf\xe9", false);
    wait_for("the clipboard", || f.clipboard.get().is_some());
    assert_eq!(f.clipboard.get().as_deref(), Some("café"));
    f.clipboard
        .guest_copies("from the guest: \u{263a} na\u{ef}ve");
    match c.until(|g| matches!(g, Got::CutText(_))) {
        Got::CutText(t) => assert_eq!(t, b"from the guest: ? na\xefve"),
        _ => unreachable!(),
    }
}

#[test]
fn extended_clipboard() {
    let f = serve(None, false);
    let mut c = Client::open(f.server.addr(), 8, None, true).unwrap();
    c.set_encodings(&[0, EXT_CLIP]);
    let Got::ExtClip(caps, _) = c.until(|g| matches!(g, Got::ExtClip(..))) else {
        unreachable!()
    };
    assert_eq!(caps & (1 << 24), 1 << 24, "caps");
    assert_eq!(caps & 1, 1, "text");
    // Our caps: text; request, notify, provide.
    let mut m = ((1u32 << 24) | (1 << 25) | (1 << 27) | (1 << 28) | 1)
        .to_be_bytes()
        .to_vec();
    m.extend_from_slice(&(1u32 << 20).to_be_bytes());
    c.cut_text(&m, true);
    // Viewer to guest: a provide (UTF-8, CRLF, NUL-terminated, zlib).
    let text = "h\u{e9}llo\r\nw\u{f6}rld \u{1f600}\0";
    let mut plain = (text.len() as u32).to_be_bytes().to_vec();
    plain.extend_from_slice(text.as_bytes());
    let mut m = ((1u32 << 28) | 1).to_be_bytes().to_vec();
    m.extend_from_slice(&zlib(&plain));
    c.cut_text(&m, true);
    wait_for("the clipboard", || f.clipboard.get().is_some());
    assert_eq!(
        f.clipboard.get().as_deref(),
        Some("h\u{e9}llo\nw\u{f6}rld \u{1f600}")
    );
    // Guest to viewer: notify, request, provide.
    f.clipboard.guest_copies("line one\nline \u{2603}");
    match c.until(|g| matches!(g, Got::ExtClip(..))) {
        Got::ExtClip(flags, _) => assert_eq!(flags, (1 << 27) | 1, "notify text"),
        _ => unreachable!(),
    }
    c.cut_text(&((1u32 << 25) | 1).to_be_bytes(), true);
    let Got::ExtClip(flags, data) = c.until(|g| matches!(g, Got::ExtClip(..))) else {
        unreachable!()
    };
    assert_eq!(flags, (1 << 28) | 1, "provide text");
    let plain = c.inflate_once(&data);
    let n = u32::from_be_bytes(plain[..4].try_into().unwrap()) as usize;
    assert_eq!(&plain[4..4 + n], "line one\r\nline \u{2603}\0".as_bytes());
}

#[test]
fn the_viewer_resizes_the_screen() {
    let f = serve(None, false);
    let mut c = Client::open(f.server.addr(), 8, None, true).unwrap();
    c.set_encodings(&[16, -308, -223]);
    c.request(false);
    // First the layout (reason 0), with the picture.
    let mut rects = c.update();
    if !rects.iter().any(|r| r.4 == 16) {
        c.request(true);
        rects.extend(c.update());
    }
    assert!(rects.contains(&(0, 0, 320, 200, -308)), "{rects:?}");
    assert!(matches(&c, &f.screen, 0));
    // SetDesktopSize 400x300, one screen.
    let mut m = vec![251u8, 0];
    m.extend_from_slice(&400u16.to_be_bytes());
    m.extend_from_slice(&300u16.to_be_bytes());
    m.extend_from_slice(&[1, 0]);
    m.extend_from_slice(&[0u8; 8]);
    m.extend_from_slice(&400u16.to_be_bytes());
    m.extend_from_slice(&300u16.to_be_bytes());
    m.extend_from_slice(&[0u8; 4]);
    c.s.write_all(&m).unwrap();
    c.request(true);
    let rects = c.update();
    assert_eq!(
        rects[0],
        (1, 0, 400, 300, -308),
        "accepted, at the new size"
    );
    assert_eq!(f.screen.0.lock().unwrap().asked, Some((400, 300)));
    if !rects.iter().any(|r| r.4 == 16) {
        c.request(true);
        c.update();
    }
    assert!(matches(&c, &f.screen, 0), "the new picture");
}

#[test]
fn sound_streams() {
    let f = serve(None, true);
    let mut c = Client::open(f.server.addr(), 8, None, true).unwrap();
    c.set_encodings(&[0, -259]);
    match c.next() {
        Got::Update(r) => assert_eq!(r, vec![(0, 0, 0, 0, -259)], "audio acknowledged"),
        g => panic!("{g:?}"),
    }
    // s16, 2 channels, 48 kHz; enable.
    let mut m = vec![255u8, 1, 0, 2, 3, 2];
    m.extend_from_slice(&48000u32.to_be_bytes());
    c.s.write_all(&m).unwrap();
    c.s.write_all(&[255, 1, 0, 0]).unwrap();
    assert!(matches!(c.next(), Got::AudioBegin));
    let mut pcm = Vec::new();
    while pcm.len() < 8192 {
        match c.next() {
            Got::AudioData(d) => pcm.extend(d),
            g => panic!("{g:?}"),
        }
    }
    // A counting stream, contiguous (nothing dropped yet).
    let s: Vec<u16> = pcm
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| u16::from_le_bytes(*b))
        .collect();
    assert!(
        s.windows(2).all(|w| w[1] == w[0].wrapping_add(1)),
        "contiguous"
    );
    c.s.write_all(&[255, 1, 0, 1]).unwrap();
    assert!(matches!(
        c.until(|g| matches!(g, Got::AudioEnd)),
        Got::AudioEnd
    ));
}

#[test]
fn shared_and_exclusive_viewers() {
    let f = serve(None, false);
    let mut a = Client::open(f.server.addr(), 8, None, true).unwrap();
    let _b = Client::open(f.server.addr(), 8, None, true).unwrap();
    wait_for("two viewers", || f.server.clients() == 2);
    let mut c = Client::open(f.server.addr(), 8, None, false).unwrap();
    wait_for("one viewer", || f.server.clients() == 1);
    let mut b = [0u8; 1];
    assert_eq!(
        a.s.read(&mut b).unwrap_or(0),
        0,
        "the first viewer was let go"
    );
    c.request(false);
    c.update();
    assert!(matches(&c, &f.screen, 0));
}

#[test]
fn a_unix_socket() {
    let path = std::env::temp_dir().join(format!("nixvm-vnc-test-{}.sock", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let screen = FakeScreen::new(64, 64);
    let server = vnc::serve(
        Console {
            screen: Some(screen),
            ..Console::default()
        },
        Listener::bind(path.to_str().unwrap()).unwrap(),
        Options::default(),
    )
    .unwrap();
    use std::os::unix::fs::PermissionsExt;
    let mode = std::fs::metadata(&path).unwrap().permissions().mode();
    assert_eq!(mode & 0o777, 0o600, "only its owner may connect");
    let mut s = std::os::unix::net::UnixStream::connect(&path).unwrap();
    let mut v = [0u8; 12];
    s.read_exact(&mut v).unwrap();
    assert_eq!(&v, b"RFB 003.008\n");
    server.stop();
    assert!(!path.exists(), "the socket is removed");
}

#[test]
fn a_replaced_unix_socket_is_left_alone() {
    let path = std::env::temp_dir().join(format!("nixvm-vnc-test-{}-r.sock", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let server = vnc::serve(
        Console {
            screen: Some(FakeScreen::new(64, 64)),
            ..Console::default()
        },
        Listener::bind(path.to_str().unwrap()).unwrap(),
        Options::default(),
    )
    .unwrap();
    std::fs::remove_file(&path).unwrap();
    std::fs::write(&path, b"someone else's").unwrap();
    server.stop();
    assert_eq!(std::fs::read(&path).unwrap(), b"someone else's");
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn handshakes_are_capped() {
    let f = serve(Some("sekrit"), false);
    // Eight viewers that say nothing hold every handshake place...
    let idle: Vec<_> = (0..8)
        .map(|_| {
            let mut s = std::net::TcpStream::connect(f.server.addr()).unwrap();
            let mut v = [0u8; 12];
            s.read_exact(&mut v).unwrap();
            s
        })
        .collect();
    // ...so a ninth is hung up on before it hears anything.
    let mut s = std::net::TcpStream::connect(f.server.addr()).unwrap();
    s.set_read_timeout(Some(std::time::Duration::from_secs(10)))
        .unwrap();
    let mut v = [0u8; 12];
    assert_eq!(s.read(&mut v).unwrap(), 0, "the ninth is refused");
    drop(idle);
    // Their places come back once they go.
    wait_for("a viewer to get in again", || {
        Client::open(f.server.addr(), 8, Some("sekrit"), true).is_ok()
    });
}
