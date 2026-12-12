//! A VNC (RFB) viewer for tests: handshakes, the messages, and the Raw and
//! ZRLE decoders, keeping the picture as 8-bit RGB.
#![allow(dead_code)]

use std::io::{Read, Write};
use std::net::TcpStream;
use std::time::{Duration, Instant};

#[derive(Clone, Copy)]
pub struct Pf {
    pub bpp: u8,
    pub big_endian: bool,
    pub max: [u16; 3],
    pub shift: [u8; 3],
}

pub const PF32: Pf = Pf {
    bpp: 32,
    big_endian: false,
    max: [255, 255, 255],
    shift: [16, 8, 0],
};

impl Pf {
    pub fn bytes(&self) -> [u8; 16] {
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
    pub fn rgb(&self, v: u32) -> [u8; 3] {
        let mut out = [0u8; 3];
        for i in 0..3 {
            let c = (v >> self.shift[i]) & u32::from(self.max[i]);
            out[i] = (c * 255 / u32::from(self.max[i])) as u8;
        }
        out
    }

    /// Whether the colour bits are in the top 3 bytes of 4.
    pub fn high(&self) -> bool {
        (0..3).all(|i| self.shift[i] >= 8)
    }

    pub fn cpixel(&self) -> usize {
        if self.bpp == 32 {
            3
        } else {
            usize::from(self.bpp / 8)
        }
    }

    pub fn pixel(&self, b: &[u8]) -> u32 {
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
pub enum Got {
    Update(Vec<(u16, u16, u16, u16, i32)>),
    ColourMap,
    Bell,
    CutText(Vec<u8>),
    ExtClip(u32, Vec<u8>),
    AudioBegin,
    AudioEnd,
    AudioData(Vec<u8>),
}

pub struct Client {
    pub s: TcpStream,
    pub pf: Pf,
    pub w: u16,
    pub h: u16,
    pub name: String,
    pub fb: Vec<[u8; 3]>,
    pub zlib: compcol::zlib::Decoder,
}

impl Client {
    pub fn connect(addr: &str) -> TcpStream {
        let s = TcpStream::connect(addr).expect("connect");
        s.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
        s
    }

    pub fn u8(&mut self) -> u8 {
        read_n::<1>(&mut self.s)[0]
    }

    pub fn u16(&mut self) -> u16 {
        u16::from_be_bytes(read_n(&mut self.s))
    }

    pub fn u32(&mut self) -> u32 {
        u32::from_be_bytes(read_n(&mut self.s))
    }

    pub fn bytes(&mut self, n: usize) -> Vec<u8> {
        let mut v = vec![0u8; n];
        self.s.read_exact(&mut v).expect("read");
        v
    }

    /// Handshake as an RFB 3.`minor` viewer.
    pub fn open(
        addr: &str,
        minor: u8,
        password: Option<&str>,
        shared: bool,
    ) -> Result<Self, String> {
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
            let resp = nixvm::vnc::des::vnc_response(password.unwrap_or("").as_bytes(), &ch);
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

    pub fn set_pixel_format(&mut self, pf: Pf) {
        let mut m = vec![0u8, 0, 0, 0];
        m.extend_from_slice(&pf.bytes());
        self.s.write_all(&m).unwrap();
        self.pf = pf;
    }

    pub fn set_encodings(&mut self, encs: &[i32]) {
        let mut m = vec![2u8, 0];
        m.extend_from_slice(&(encs.len() as u16).to_be_bytes());
        for e in encs {
            m.extend_from_slice(&e.to_be_bytes());
        }
        self.s.write_all(&m).unwrap();
    }

    pub fn request(&mut self, incremental: bool) {
        let mut m = vec![3u8, u8::from(incremental), 0, 0, 0, 0];
        m.extend_from_slice(&self.w.to_be_bytes());
        m.extend_from_slice(&self.h.to_be_bytes());
        self.s.write_all(&m).unwrap();
    }

    pub fn key(&mut self, sym: u32, down: bool) {
        let mut m = vec![4u8, u8::from(down), 0, 0];
        m.extend_from_slice(&sym.to_be_bytes());
        self.s.write_all(&m).unwrap();
    }

    pub fn qemu_key(&mut self, sym: u32, code: u32, down: bool) {
        let mut m = vec![255u8, 0];
        m.extend_from_slice(&u16::from(down).to_be_bytes());
        m.extend_from_slice(&sym.to_be_bytes());
        m.extend_from_slice(&code.to_be_bytes());
        self.s.write_all(&m).unwrap();
    }

    pub fn pointer(&mut self, mask: u8, x: u16, y: u16) {
        let mut m = vec![5u8, mask];
        m.extend_from_slice(&x.to_be_bytes());
        m.extend_from_slice(&y.to_be_bytes());
        self.s.write_all(&m).unwrap();
    }

    pub fn cut_text(&mut self, data: &[u8], extended: bool) {
        let mut m = vec![6u8, 0, 0, 0];
        let n = data.len() as i32;
        m.extend_from_slice(&(if extended { -n } else { n }).to_be_bytes());
        m.extend_from_slice(data);
        self.s.write_all(&m).unwrap();
    }

    pub fn next(&mut self) -> Got {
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
    pub fn until(&mut self, mut pred: impl FnMut(&Got) -> bool) -> Got {
        loop {
            let g = self.next();
            if pred(&g) {
                return g;
            }
        }
    }

    pub fn update(&mut self) -> Vec<(u16, u16, u16, u16, i32)> {
        match self.until(|g| matches!(g, Got::Update(r) if r.iter().any(|r| r.4 >= 0 || r.4 == -308 || r.4 == -223))) {
            Got::Update(r) => r,
            _ => unreachable!(),
        }
    }

    pub fn resize(&mut self, w: u16, h: u16) {
        self.w = w;
        self.h = h;
        self.fb = vec![[0; 3]; usize::from(w) * usize::from(h)];
    }

    pub fn put(&mut self, x: usize, y: usize, v: u32) {
        let w = usize::from(self.w);
        self.fb[y * w + x] = self.pf.rgb(v);
    }

    pub fn raw(&mut self, x: u16, y: u16, w: u16, h: u16) {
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

    pub fn inflate(&mut self, data: &[u8]) -> Vec<u8> {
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

    pub fn zrle(&mut self, x: u16, y: u16, w: u16, h: u16) {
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
}

pub fn read_n<const N: usize>(s: &mut TcpStream) -> [u8; N] {
    let mut b = [0u8; N];
    s.read_exact(&mut b).expect("read");
    b
}

pub fn wait_for(what: &str, mut f: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while !f() {
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        std::thread::sleep(Duration::from_millis(10));
    }
}

pub const EXT_CLIP: i32 = 0xc0a1_e5ce_u32 as i32;

impl Client {
    pub fn inflate_once(&mut self, data: &[u8]) -> Vec<u8> {
        let saved = std::mem::replace(&mut self.zlib, compcol::zlib::Decoder::new());
        let out = self.inflate(data);
        self.zlib = saved;
        out
    }
}

pub fn zlib(data: &[u8]) -> Vec<u8> {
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
