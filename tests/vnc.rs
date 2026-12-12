//! The VNC server against a fake console, through an RFB client written
//! here: handshakes and authentication, pixel formats, Raw and ZRLE
//! updates, keys and pointer, cut text and the extended clipboard, desktop
//! resizing, sound, and the shared flag.
#![cfg(all(feature = "vnc", unix))]

use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use nixvm::console::{
    AudioFormat, AudioOut, Clipboard, Console, Controls, Frame, Input, PixelFormat, Screen,
};
use nixvm::vnc::{self, Listener, Options};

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

// ---- the RFB client ----

#[derive(Clone, Copy)]
struct Pf {
    bpp: u8,
    big_endian: bool,
    max: [u16; 3],
    shift: [u8; 3],
}

const PF32: Pf = Pf {
    bpp: 32,
    big_endian: false,
    max: [255, 255, 255],
    shift: [16, 8, 0],
};

impl Pf {
    fn bytes(&self) -> [u8; 16] {
        let mut b = [0u8; 16];
        b[0] = self.bpp;
        b[1] = if self.bpp == 32 { 24 } else { self.bpp };
        b[2] = u8::from(self.big_endian);
        b[3] = 1;
        for i in 0..3 {
            b[4 + 2 * i..6 + 2 * i].copy_from_slice(&self.max[i].to_be_bytes());
        }
        b[10..13].copy_from_slice(&self.shift);
        b
    }

    /// 8-bit RGB of pixel value `v`.
    fn rgb(&self, v: u32) -> [u8; 3] {
        let mut out = [0u8; 3];
        for i in 0..3 {
            let c = (v >> self.shift[i]) & u32::from(self.max[i]);
            out[i] = (c * 255 / u32::from(self.max[i])) as u8;
        }
        out
    }

    /// Whether the colour bits are in the top 3 bytes of 4.
    fn high(&self) -> bool {
        (0..3).all(|i| self.shift[i] >= 8)
    }

    fn cpixel(&self) -> usize {
        if self.bpp == 32 {
            3
        } else {
            usize::from(self.bpp / 8)
        }
    }

    fn pixel(&self, b: &[u8]) -> u32 {
        match (b.len(), self.big_endian) {
            (1, _) => u32::from(b[0]),
            (2, false) => u32::from(u16::from_le_bytes([b[0], b[1]])),
            (2, true) => u32::from(u16::from_be_bytes([b[0], b[1]])),
            // A CPIXEL: the 3 bytes holding the colour bits.
            (3, false) if self.high() => u32::from_le_bytes([0, b[0], b[1], b[2]]),
            (3, true) if self.high() => u32::from_be_bytes([b[0], b[1], b[2], 0]),
            (3, false) => u32::from_le_bytes([b[0], b[1], b[2], 0]),
            (3, true) => u32::from_be_bytes([0, b[0], b[1], b[2]]),
            (_, false) => u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            (_, true) => u32::from_be_bytes([b[0], b[1], b[2], b[3]]),
        }
    }
}

/// What came in a message from the server.
#[derive(Debug)]
enum Got {
    Update(Vec<(u16, u16, u16, u16, i32)>),
    ColourMap,
    Bell,
    CutText(Vec<u8>),
    ExtClip(u32, Vec<u8>),
    AudioBegin,
    AudioEnd,
    AudioData(Vec<u8>),
}

struct Client {
    s: TcpStream,
    pf: Pf,
    w: u16,
    h: u16,
    name: String,
    fb: Vec<[u8; 3]>,
    zlib: compcol::zlib::Decoder,
}

impl Client {
    fn connect(addr: &str) -> TcpStream {
        let s = TcpStream::connect(addr).expect("connect");
        s.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
        s
    }

    fn u8(&mut self) -> u8 {
        read_n::<1>(&mut self.s)[0]
    }

    fn u16(&mut self) -> u16 {
        u16::from_be_bytes(read_n(&mut self.s))
    }

    fn u32(&mut self) -> u32 {
        u32::from_be_bytes(read_n(&mut self.s))
    }

    fn bytes(&mut self, n: usize) -> Vec<u8> {
        let mut v = vec![0u8; n];
        self.s.read_exact(&mut v).expect("read");
        v
    }

    /// Handshake as an RFB 3.`minor` viewer.
    fn open(addr: &str, minor: u8, password: Option<&str>, shared: bool) -> Result<Self, String> {
        let mut s = Self::connect(addr);
        let v: [u8; 12] = read_n(&mut s);
        assert_eq!(&v, b"RFB 003.008\n");
        s.write_all(format!("RFB 003.00{minor}\n").as_bytes())
            .unwrap();
        let ty = if minor >= 7 {
            let n = read_n::<1>(&mut s)[0];
            let mut types = vec![0u8; usize::from(n)];
            s.read_exact(&mut types).unwrap();
            assert_eq!(types.len(), 1);
            s.write_all(&types).unwrap();
            types[0]
        } else {
            u32::from_be_bytes(read_n(&mut s)) as u8
        };
        if ty == 2 {
            let ch: [u8; 16] = read_n(&mut s);
            let resp = vnc::des::vnc_response(password.unwrap_or("").as_bytes(), &ch);
            s.write_all(&resp).unwrap();
        } else {
            assert_eq!(ty, 1, "security None");
        }
        if ty == 2 || minor >= 8 {
            let r = u32::from_be_bytes(read_n(&mut s));
            if r != 0 {
                if minor >= 8 {
                    let n = u32::from_be_bytes(read_n(&mut s));
                    let mut why = vec![0u8; n as usize];
                    s.read_exact(&mut why).unwrap();
                    return Err(String::from_utf8_lossy(&why).into_owned());
                }
                return Err("failed".into());
            }
        }
        s.write_all(&[u8::from(shared)]).unwrap();
        let w = u16::from_be_bytes(read_n(&mut s));
        let h = u16::from_be_bytes(read_n(&mut s));
        let pf: [u8; 16] = read_n(&mut s);
        assert_eq!(pf, PF32.bytes(), "the server's pixel format");
        let n = u32::from_be_bytes(read_n(&mut s));
        let mut name = vec![0u8; n as usize];
        s.read_exact(&mut name).unwrap();
        Ok(Self {
            s,
            pf: PF32,
            w,
            h,
            name: String::from_utf8(name).unwrap(),
            fb: vec![[0; 3]; usize::from(w) * usize::from(h)],
            zlib: compcol::zlib::Decoder::new(),
        })
    }

    fn set_pixel_format(&mut self, pf: Pf) {
        let mut m = vec![0u8, 0, 0, 0];
        m.extend_from_slice(&pf.bytes());
        self.s.write_all(&m).unwrap();
        self.pf = pf;
    }

    fn set_encodings(&mut self, encs: &[i32]) {
        let mut m = vec![2u8, 0];
        m.extend_from_slice(&(encs.len() as u16).to_be_bytes());
        for e in encs {
            m.extend_from_slice(&e.to_be_bytes());
        }
        self.s.write_all(&m).unwrap();
    }

    fn request(&mut self, incremental: bool) {
        let mut m = vec![3u8, u8::from(incremental), 0, 0, 0, 0];
        m.extend_from_slice(&self.w.to_be_bytes());
        m.extend_from_slice(&self.h.to_be_bytes());
        self.s.write_all(&m).unwrap();
    }

    fn key(&mut self, sym: u32, down: bool) {
        let mut m = vec![4u8, u8::from(down), 0, 0];
        m.extend_from_slice(&sym.to_be_bytes());
        self.s.write_all(&m).unwrap();
    }

    fn qemu_key(&mut self, sym: u32, code: u32, down: bool) {
        let mut m = vec![255u8, 0];
        m.extend_from_slice(&u16::from(down).to_be_bytes());
        m.extend_from_slice(&sym.to_be_bytes());
        m.extend_from_slice(&code.to_be_bytes());
        self.s.write_all(&m).unwrap();
    }

    fn pointer(&mut self, mask: u8, x: u16, y: u16) {
        let mut m = vec![5u8, mask];
        m.extend_from_slice(&x.to_be_bytes());
        m.extend_from_slice(&y.to_be_bytes());
        self.s.write_all(&m).unwrap();
    }

    fn cut_text(&mut self, data: &[u8], extended: bool) {
        let mut m = vec![6u8, 0, 0, 0];
        let n = data.len() as i32;
        m.extend_from_slice(&(if extended { -n } else { n }).to_be_bytes());
        m.extend_from_slice(data);
        self.s.write_all(&m).unwrap();
    }

    fn next(&mut self) -> Got {
        match self.u8() {
            0 => {
                self.u8();
                let n = self.u16();
                let mut rects = Vec::new();
                for _ in 0..n {
                    let (x, y, w, h) = (self.u16(), self.u16(), self.u16(), self.u16());
                    let enc = self.u32() as i32;
                    match enc {
                        0 => self.raw(x, y, w, h),
                        16 => self.zrle(x, y, w, h),
                        -223 => self.resize(w, h),
                        -308 => {
                            let screens = self.u8();
                            self.bytes(3 + 16 * usize::from(screens));
                            self.resize(w, h);
                        }
                        -258 | -259 => {}
                        e => panic!("unexpected encoding {e}"),
                    }
                    rects.push((x, y, w, h, enc));
                }
                Got::Update(rects)
            }
            1 => {
                self.u8();
                self.u16();
                let n = self.u16();
                self.bytes(usize::from(n) * 6);
                Got::ColourMap
            }
            2 => Got::Bell,
            3 => {
                self.bytes(3);
                let n = self.u32() as i32;
                let data = self.bytes(n.unsigned_abs() as usize);
                if n < 0 {
                    let flags = u32::from_be_bytes(data[..4].try_into().unwrap());
                    Got::ExtClip(flags, data[4..].to_vec())
                } else {
                    Got::CutText(data)
                }
            }
            255 => {
                assert_eq!(self.u8(), 1, "QEMU audio");
                match self.u16() {
                    0 => Got::AudioEnd,
                    1 => Got::AudioBegin,
                    2 => {
                        let n = self.u32();
                        Got::AudioData(self.bytes(n as usize))
                    }
                    op => panic!("audio op {op}"),
                }
            }
            t => panic!("unexpected message {t}"),
        }
    }

    /// Messages until an update with real pixels (or `pred` says stop).
    fn until(&mut self, mut pred: impl FnMut(&Got) -> bool) -> Got {
        loop {
            let g = self.next();
            if pred(&g) {
                return g;
            }
        }
    }

    fn update(&mut self) -> Vec<(u16, u16, u16, u16, i32)> {
        match self.until(|g| matches!(g, Got::Update(r) if r.iter().any(|r| r.4 >= 0 || r.4 == -308 || r.4 == -223))) {
            Got::Update(r) => r,
            _ => unreachable!(),
        }
    }

    fn resize(&mut self, w: u16, h: u16) {
        self.w = w;
        self.h = h;
        self.fb = vec![[0; 3]; usize::from(w) * usize::from(h)];
    }

    fn put(&mut self, x: usize, y: usize, v: u32) {
        let w = usize::from(self.w);
        self.fb[y * w + x] = self.pf.rgb(v);
    }

    fn raw(&mut self, x: u16, y: u16, w: u16, h: u16) {
        let bpp = usize::from(self.pf.bpp / 8);
        let data = self.bytes(usize::from(w) * usize::from(h) * bpp);
        for r in 0..usize::from(h) {
            for c in 0..usize::from(w) {
                let i = (r * usize::from(w) + c) * bpp;
                let v = self.pf.pixel(&data[i..i + bpp]);
                self.put(usize::from(x) + c, usize::from(y) + r, v);
            }
        }
    }

    fn inflate(&mut self, data: &[u8]) -> Vec<u8> {
        use compcol::Decoder as _;
        let mut out = Vec::new();
        let mut buf = vec![0u8; 1 << 16];
        let mut used = 0;
        loop {
            let (p, _) = self.zlib.decode(&data[used..], &mut buf).expect("inflate");
            out.extend_from_slice(&buf[..p.written]);
            used += p.consumed;
            if p.consumed == 0 && p.written == 0 {
                break;
            }
        }
        assert_eq!(used, data.len(), "all of the zlib data is used");
        out
    }

    fn zrle(&mut self, x: u16, y: u16, w: u16, h: u16) {
        let n = self.u32();
        let data = self.bytes(n as usize);
        let plain = self.inflate(&data);
        let cp = self.pf.cpixel();
        let mut p = 0;
        let mut take = |n: usize| {
            let s = p;
            p += n;
            &plain[s..p]
        };
        for ty in (0..usize::from(h)).step_by(64) {
            for tx in (0..usize::from(w)).step_by(64) {
                let tw = (usize::from(w) - tx).min(64);
                let th = (usize::from(h) - ty).min(64);
                let sub = take(1)[0];
                let mut px = Vec::with_capacity(tw * th);
                match sub {
                    0 => {
                        for _ in 0..tw * th {
                            px.push(self.pf.pixel(take(cp)));
                        }
                    }
                    1 => {
                        let c = self.pf.pixel(take(cp));
                        px.resize(tw * th, c);
                    }
                    2..=16 => {
                        let pal: Vec<u32> = (0..sub).map(|_| self.pf.pixel(take(cp))).collect();
                        let bits = match sub {
                            2 => 1,
                            3..=4 => 2,
                            _ => 4,
                        };
                        for _ in 0..th {
                            let row = take((tw * bits).div_ceil(8));
                            for c in 0..tw {
                                let bit = c * bits;
                                let idx =
                                    (row[bit / 8] >> (8 - bits - bit % 8)) & ((1 << bits) - 1);
                                px.push(pal[usize::from(idx)]);
                            }
                        }
                    }
                    128 => {
                        while px.len() < tw * th {
                            let c = self.pf.pixel(take(cp));
                            let mut len = 1;
                            loop {
                                let b = take(1)[0];
                                len += usize::from(b);
                                if b != 255 {
                                    break;
                                }
                            }
                            px.extend(std::iter::repeat_n(c, len));
                        }
                    }
                    130..=255 => {
                        let pal: Vec<u32> =
                            (0..sub - 128).map(|_| self.pf.pixel(take(cp))).collect();
                        while px.len() < tw * th {
                            let i = take(1)[0];
                            let mut len = 1;
                            if i & 128 != 0 {
                                loop {
                                    let b = take(1)[0];
                                    len += usize::from(b);
                                    if b != 255 {
                                        break;
                                    }
                                }
                            }
                            px.extend(std::iter::repeat_n(pal[usize::from(i & 127)], len));
                        }
                    }
                    s => panic!("ZRLE subencoding {s}"),
                }
                assert_eq!(px.len(), tw * th, "tile pixel count");
                for (i, v) in px.into_iter().enumerate() {
                    self.put(
                        usize::from(x) + tx + i % tw,
                        usize::from(y) + ty + i / tw,
                        v,
                    );
                }
            }
        }
        assert_eq!(p, plain.len(), "the ZRLE data is used up");
    }

    /// Whether the client's picture is the screen's (within `tol` per
    /// channel, for narrower pixel formats).
    fn matches(&self, screen: &FakeScreen, tol: u8) -> bool {
        let (w, h) = screen.size();
        if (u32::from(self.w), u32::from(self.h)) != (w, h) {
            eprintln!("size {}x{} vs {w}x{h}", self.w, self.h);
            return false;
        }
        for y in 0..h {
            for x in 0..w {
                let a = screen.rgb(x, y);
                let b = self.fb[(y * w + x) as usize];
                if (0..3).any(|i| a[i].abs_diff(b[i]) > tol) {
                    eprintln!("first difference at {x},{y}: {a:?} vs {b:?}");
                    return false;
                }
            }
        }
        (0..h).all(|y| {
            (0..w).all(|x| {
                let a = screen.rgb(x, y);
                let b = self.fb[(y * w + x) as usize];
                (0..3).all(|i| a[i].abs_diff(b[i]) <= tol)
            })
        })
    }
}

fn read_n<const N: usize>(s: &mut TcpStream) -> [u8; N] {
    let mut b = [0u8; N];
    s.read_exact(&mut b).expect("read");
    b
}

fn wait_for(what: &str, mut f: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while !f() {
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        std::thread::sleep(Duration::from_millis(10));
    }
}

const EXT_CLIP: i32 = 0xc0a1_e5ce_u32 as i32;

// ---- the tests ----

#[test]
fn raw_updates_full_then_incremental() {
    let f = serve(None, false);
    let mut c = Client::open(f.server.addr(), 8, None, true).unwrap();
    assert_eq!((c.w, c.h, c.name.as_str()), (320, 200, "fake"));
    c.set_encodings(&[0]);
    c.request(false);
    let rects = c.update();
    assert_eq!(rects, vec![(0, 0, 320, 200, 0)]);
    assert!(c.matches(&f.screen, 0), "the picture arrived whole");
    // Only what changed comes next: one tile.
    f.screen.paint(70, 70, 10, 10, [1, 2, 3]);
    c.request(true);
    let rects = c.update();
    assert_eq!(rects, vec![(64, 64, 64, 64, 0)]);
    assert!(c.matches(&f.screen, 0));
}

#[test]
fn zrle_in_several_pixel_formats() {
    let f = serve(None, false);
    let mut c = Client::open(f.server.addr(), 8, None, true).unwrap();
    c.set_encodings(&[16, 0]);
    c.request(false);
    assert!(c.update().iter().all(|r| r.4 == 16));
    assert!(c.matches(&f.screen, 0), "ZRLE at 32 bits");
    let rgb565be = Pf {
        bpp: 16,
        big_endian: true,
        max: [31, 63, 31],
        shift: [11, 5, 0],
    };
    c.set_pixel_format(rgb565be);
    c.request(false);
    c.update();
    assert!(c.matches(&f.screen, 8), "ZRLE at 16 bits, big-endian");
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
    assert!(c.matches(&f.screen, 43), "Raw at 8 bits");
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
    assert!(c.matches(&f.screen, 0), "ZRLE at 32 bits, colours high");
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
    let caps = match c.until(|g| matches!(g, Got::ExtClip(..))) {
        Got::ExtClip(flags, _) => flags,
        _ => unreachable!(),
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
    let data = match c.until(|g| matches!(g, Got::ExtClip(..))) {
        Got::ExtClip(flags, data) => {
            assert_eq!(flags, (1 << 28) | 1, "provide text");
            data
        }
        _ => unreachable!(),
    };
    let plain = c.inflate_once(&data);
    let n = u32::from_be_bytes(plain[..4].try_into().unwrap()) as usize;
    assert_eq!(&plain[4..4 + n], "line one\r\nline \u{2603}\0".as_bytes());
}

impl Client {
    fn inflate_once(&mut self, data: &[u8]) -> Vec<u8> {
        let saved = std::mem::replace(&mut self.zlib, compcol::zlib::Decoder::new());
        let out = self.inflate(data);
        self.zlib = saved;
        out
    }
}

fn zlib(data: &[u8]) -> Vec<u8> {
    use compcol::{Encoder as _, Status};
    let mut z = compcol::zlib::Encoder::new();
    let mut buf = vec![0u8; 1 << 16];
    let (p, _) = z.encode(data, &mut buf).unwrap();
    let mut out = buf[..p.written].to_vec();
    loop {
        let (p, st) = z.finish(&mut buf).unwrap();
        out.extend_from_slice(&buf[..p.written]);
        if st == Status::StreamEnd {
            return out;
        }
    }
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
    assert!(c.matches(&f.screen, 0));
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
    assert!(c.matches(&f.screen, 0), "the new picture");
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
    assert!(c.matches(&f.screen, 0));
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
    let mut s = std::os::unix::net::UnixStream::connect(&path).unwrap();
    let mut v = [0u8; 12];
    s.read_exact(&mut v).unwrap();
    assert_eq!(&v, b"RFB 003.008\n");
    server.stop();
    assert!(!path.exists(), "the socket is removed");
}
