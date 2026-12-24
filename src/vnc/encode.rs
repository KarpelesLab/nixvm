//! Pixels in the viewer's format, and the rectangle encodings: Raw and
//! ZRLE (zlib through compcol, one stream per connection as RFB wants).

use compcol::{Encoder as _, Flush, Status};

/// RFB's PIXEL_FORMAT: how the viewer wants pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PixelFormat {
    pub bpp: u8,
    pub depth: u8,
    pub big_endian: bool,
    pub true_colour: bool,
    pub max: [u16; 3],
    pub shift: [u8; 3],
}

impl PixelFormat {
    /// What the server offers: 32-bit little-endian `0x00RRGGBB`.
    pub const SERVER: Self = Self {
        bpp: 32,
        depth: 24,
        big_endian: false,
        true_colour: true,
        max: [255, 255, 255],
        shift: [16, 8, 0],
    };

    /// The 3-3-2 true-colour format nixvm serves a colour-map viewer in,
    /// with a colour map ([`Self::bgr233_map`]) that makes it so.
    pub const BGR233: Self = Self {
        bpp: 8,
        depth: 8,
        big_endian: false,
        true_colour: true,
        max: [7, 7, 3],
        shift: [0, 3, 6],
    };

    /// Parse the 16 bytes of a PIXEL_FORMAT; `None` if nixvm can't serve it.
    /// A colour-map format comes back as [`Self::BGR233`] with `true` (the
    /// viewer needs the colour map).
    #[must_use]
    pub fn parse(b: &[u8; 16]) -> Option<(Self, bool)> {
        let bpp = b[0];
        if !matches!(bpp, 8 | 16 | 32) {
            return None;
        }
        if b[3] == 0 {
            return (bpp == 8).then_some((Self::BGR233, true));
        }
        let max = [
            u16::from_be_bytes([b[4], b[5]]),
            u16::from_be_bytes([b[6], b[7]]),
            u16::from_be_bytes([b[8], b[9]]),
        ];
        let shift = [b[10], b[11], b[12]];
        for i in 0..3 {
            if max[i] == 0 || u32::from(shift[i]) >= u32::from(bpp) {
                return None;
            }
        }
        Some((
            Self {
                bpp,
                depth: b[1],
                big_endian: b[2] != 0,
                true_colour: true,
                max,
                shift,
            },
            false,
        ))
    }

    /// The 16 bytes of the PIXEL_FORMAT.
    #[must_use]
    pub fn to_bytes(self) -> [u8; 16] {
        let mut b = [0u8; 16];
        b[0] = self.bpp;
        b[1] = self.depth;
        b[2] = u8::from(self.big_endian);
        b[3] = u8::from(self.true_colour);
        for i in 0..3 {
            b[4 + 2 * i..6 + 2 * i].copy_from_slice(&self.max[i].to_be_bytes());
        }
        b[10..13].copy_from_slice(&self.shift);
        b
    }

    /// The colour map of [`Self::BGR233`]: entry `i` as 16-bit R, G, B.
    #[must_use]
    pub fn bgr233_map() -> Vec<[u16; 3]> {
        // (In 32 bits: seven times the largest of 16 is more than 16.)
        #[allow(clippy::cast_possible_truncation)]
        let scaled = |v: u32, max: u32| (v * 65535 / max) as u16;
        (0u32..256)
            .map(|i| [scaled(i & 7, 7), scaled((i >> 3) & 7, 7), scaled(i >> 6, 3)])
            .collect()
    }

    /// Bytes per pixel on the wire.
    #[must_use]
    pub fn bytes(&self) -> usize {
        usize::from(self.bpp / 8)
    }

    /// Bytes per ZRLE CPIXEL: 3 for a 32-bit true-colour format whose
    /// colours fit in 3 of its bytes.
    #[must_use]
    pub fn cpixel_bytes(&self) -> usize {
        if self.bpp == 32
            && self.depth <= 24
            && (self.mask() & 0xff00_0000 == 0 || self.mask() & 0xff == 0)
        {
            3
        } else {
            self.bytes()
        }
    }

    fn mask(&self) -> u32 {
        (0..3).fold(0, |m, i| m | (u32::from(self.max[i]) << self.shift[i]))
    }

    /// Write pixel value `v` as a CPIXEL of `n` bytes.
    fn put_cpixel(&self, v: u32, n: usize, out: &mut Vec<u8>) {
        if n == 3 {
            let b = if self.big_endian {
                v.to_be_bytes()
            } else {
                v.to_le_bytes()
            };
            // The 3 bytes holding the colour.
            let low = self.mask() & 0xff00_0000 == 0;
            match (low, self.big_endian) {
                (true, false) | (false, true) => out.extend_from_slice(&b[..3]),
                _ => out.extend_from_slice(&b[1..]),
            }
        } else {
            self.put(v, out);
        }
    }

    /// Write pixel value `v` as a full PIXEL.
    #[allow(clippy::cast_possible_truncation)]
    pub fn put(&self, v: u32, out: &mut Vec<u8>) {
        match (self.bpp, self.big_endian) {
            (8, _) => out.push(v as u8),
            (16, false) => out.extend_from_slice(&(v as u16).to_le_bytes()),
            (16, true) => out.extend_from_slice(&(v as u16).to_be_bytes()),
            (_, false) => out.extend_from_slice(&v.to_le_bytes()),
            (_, true) => out.extend_from_slice(&v.to_be_bytes()),
        }
    }
}

/// Converts `0x00RRGGBB` to a [`PixelFormat`]'s pixel values.
pub struct Converter {
    pub pf: PixelFormat,
    lut: [[u32; 256]; 3],
}

impl Converter {
    #[must_use]
    pub fn new(pf: PixelFormat) -> Self {
        let mut lut = [[0u32; 256]; 3];
        for (c, table) in lut.iter_mut().enumerate() {
            let max = u32::from(pf.max[c]);
            for (v, slot) in table.iter_mut().enumerate() {
                #[allow(clippy::cast_possible_truncation)]
                let v = v as u32;
                *slot = ((v * max + 127) / 255) << pf.shift[c];
            }
        }
        Self { pf, lut }
    }

    /// The pixel value of `rgb` (`0x00RRGGBB`).
    #[must_use]
    pub fn pixel(&self, rgb: u32) -> u32 {
        self.lut[0][((rgb >> 16) & 0xff) as usize]
            | self.lut[1][((rgb >> 8) & 0xff) as usize]
            | self.lut[2][(rgb & 0xff) as usize]
    }
}

/// A rectangle of a framebuffer of `0x00RRGGBB` pixels `stride` wide.
#[derive(Clone, Copy)]
pub struct Region<'a> {
    pub fb: &'a [u32],
    pub stride: usize,
    pub x: usize,
    pub y: usize,
    pub w: usize,
    pub h: usize,
}

impl Region<'_> {
    fn rows(&self) -> impl Iterator<Item = &[u32]> {
        (self.y..self.y + self.h).map(|r| &self.fb[r * self.stride + self.x..][..self.w])
    }
}

/// Raw encoding: every pixel, row by row.
pub fn raw(conv: &Converter, r: Region<'_>, out: &mut Vec<u8>) {
    out.reserve(r.w * r.h * conv.pf.bytes());
    for row in r.rows() {
        for &p in row {
            conv.pf.put(conv.pixel(p), out);
        }
    }
}

/// ZRLE: the connection's zlib stream.
pub struct Zrle {
    z: compcol::zlib::Encoder,
    buf: Vec<u8>,
    tile: Vec<u32>,
    scratch: Vec<u8>,
}

impl Default for Zrle {
    fn default() -> Self {
        Self::new()
    }
}

impl Zrle {
    #[must_use]
    pub fn new() -> Self {
        Self {
            z: compcol::zlib::Encoder::with_config(compcol::zlib::EncoderConfig { level: 1 }),
            buf: vec![0; 64 * 1024],
            tile: Vec::with_capacity(64 * 64),
            scratch: Vec::new(),
        }
    }

    /// Encode `r` as one ZRLE rectangle's data (length and zlib bytes).
    ///
    /// # Errors
    /// The compressor failed (its stream is then unusable).
    pub fn encode(
        &mut self,
        conv: &Converter,
        r: Region<'_>,
        out: &mut Vec<u8>,
    ) -> Result<(), compcol::Error> {
        let mut plain = std::mem::take(&mut self.scratch);
        plain.clear();
        for ty in (0..r.h).step_by(64) {
            for tx in (0..r.w).step_by(64) {
                let (tw, th) = ((r.w - tx).min(64), (r.h - ty).min(64));
                self.tile.clear();
                for row in 0..th {
                    let start = (r.y + ty + row) * r.stride + r.x + tx;
                    self.tile
                        .extend(r.fb[start..start + tw].iter().map(|&p| conv.pixel(p)));
                }
                tile(&conv.pf, &self.tile, tw, &mut plain);
            }
        }
        let start = out.len();
        out.extend_from_slice(&[0; 4]);
        let mut consumed = 0;
        while consumed < plain.len() {
            let (p, _) = self.z.encode(&plain[consumed..], &mut self.buf)?;
            out.extend_from_slice(&self.buf[..p.written]);
            consumed += p.consumed;
        }
        loop {
            let (p, st) = self.z.flush(&mut self.buf, Flush::Sync)?;
            out.extend_from_slice(&self.buf[..p.written]);
            if st != Status::OutputFull {
                break;
            }
        }
        let n = u32::try_from(out.len() - start - 4).unwrap_or(u32::MAX);
        out[start..start + 4].copy_from_slice(&n.to_be_bytes());
        self.scratch = plain;
        Ok(())
    }
}

/// One ZRLE tile of pixel values, `w` wide: the smallest of solid, packed
/// palette, palette RLE, plain RLE and raw that applies.
fn tile(pf: &PixelFormat, px: &[u32], w: usize, out: &mut Vec<u8>) {
    let cp = pf.cpixel_bytes();
    let mut palette: Vec<u32> = Vec::with_capacity(128);
    let mut runs = 0usize;
    let mut prev = None;
    for &p in px {
        if prev != Some(p) {
            runs += 1;
            prev = Some(p);
        }
        if palette.len() <= 127 && !palette.contains(&p) {
            palette.push(p);
        }
    }
    let n = palette.len();
    if n == 1 {
        out.push(1);
        pf.put_cpixel(palette[0], cp, out);
        return;
    }
    let raw_size = px.len() * cp;
    let plain_rle = runs * (cp + 2);
    if n <= 16 {
        let bits = match n {
            2 => 1,
            3..=4 => 2,
            _ => 4,
        };
        let packed = n * cp + px.len().div_ceil(w) * (w * bits).div_ceil(8);
        let pal_rle = n * cp + runs * 2;
        if packed <= pal_rle && packed <= raw_size {
            #[allow(clippy::cast_possible_truncation)]
            out.push(n as u8);
            for &c in &palette {
                pf.put_cpixel(c, cp, out);
            }
            for row in px.chunks(w) {
                let (mut byte, mut nbits) = (0u8, 0);
                for p in row {
                    #[allow(clippy::cast_possible_truncation)]
                    let idx = palette.iter().position(|c| c == p).unwrap_or(0) as u8;
                    byte = (byte << bits) | idx;
                    nbits += bits;
                    if nbits == 8 {
                        out.push(byte);
                        byte = 0;
                        nbits = 0;
                    }
                }
                if nbits > 0 {
                    out.push(byte << (8 - nbits));
                }
            }
            return;
        }
    }
    if n <= 127 && n * cp + runs * 2 < raw_size.min(plain_rle) {
        #[allow(clippy::cast_possible_truncation)]
        out.push(128 + n as u8);
        for &c in &palette {
            pf.put_cpixel(c, cp, out);
        }
        for_runs(px, |p, len| {
            #[allow(clippy::cast_possible_truncation)]
            let idx = palette.iter().position(|c| *c == p).unwrap_or(0) as u8;
            if len == 1 {
                out.push(idx);
            } else {
                out.push(idx | 128);
                run_length(len, out);
            }
        });
        return;
    }
    if plain_rle < raw_size {
        out.push(128);
        for_runs(px, |p, len| {
            pf.put_cpixel(p, cp, out);
            run_length(len, out);
        });
        return;
    }
    out.push(0);
    for &p in px {
        pf.put_cpixel(p, cp, out);
    }
}

fn for_runs(px: &[u32], mut f: impl FnMut(u32, usize)) {
    let mut i = 0;
    while i < px.len() {
        let p = px[i];
        let mut j = i + 1;
        while j < px.len() && px[j] == p {
            j += 1;
        }
        f(p, j - i);
        i = j;
    }
}

/// A ZRLE run length: `len - 1` as 255s and a remainder.
fn run_length(len: usize, out: &mut Vec<u8>) {
    let mut r = len - 1;
    while r >= 255 {
        out.push(255);
        r -= 255;
    }
    #[allow(clippy::cast_possible_truncation)]
    out.push(r as u8);
}

/// zlib-compress `data` as one complete stream (the extended clipboard's
/// payloads).
#[must_use]
pub fn zlib(data: &[u8]) -> Vec<u8> {
    let mut z = compcol::zlib::Encoder::new();
    let mut buf = vec![0u8; 64 * 1024];
    let mut out = Vec::new();
    let mut consumed = 0;
    while consumed < data.len() {
        let Ok((p, _)) = z.encode(&data[consumed..], &mut buf) else {
            return Vec::new();
        };
        out.extend_from_slice(&buf[..p.written]);
        consumed += p.consumed;
    }
    loop {
        let Ok((p, st)) = z.finish(&mut buf) else {
            return Vec::new();
        };
        out.extend_from_slice(&buf[..p.written]);
        if st == Status::StreamEnd {
            break;
        }
    }
    out
}

/// Inflate a zlib stream (complete, or sync-flushed and cut short), at most
/// `max` bytes of it. `None` if it is corrupt or longer.
#[must_use]
pub fn unzlib(data: &[u8], max: usize) -> Option<Vec<u8>> {
    use compcol::Decoder as _;
    let mut z = compcol::zlib::Decoder::new();
    let mut buf = vec![0u8; 64 * 1024];
    let mut out = Vec::new();
    let mut consumed = 0;
    loop {
        let (p, st) = z.decode(&data[consumed..], &mut buf).ok()?;
        out.extend_from_slice(&buf[..p.written]);
        consumed += p.consumed;
        if out.len() > max {
            return None;
        }
        if st == Status::StreamEnd || (p.consumed == 0 && p.written == 0) {
            return Some(out);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pixel_formats_convert() {
        let c = Converter::new(PixelFormat::SERVER);
        assert_eq!(c.pixel(0x0012_3456), 0x0012_3456);
        let rgb565 = PixelFormat {
            bpp: 16,
            depth: 16,
            big_endian: false,
            true_colour: true,
            max: [31, 63, 31],
            shift: [11, 5, 0],
        };
        let c = Converter::new(rgb565);
        assert_eq!(c.pixel(0x00ff_ffff), 0xffff);
        assert_eq!(c.pixel(0x00ff_0000), 0xf800);
        let mut out = Vec::new();
        rgb565.put(0xf800, &mut out);
        assert_eq!(out, [0x00, 0xf8]);
        assert_eq!(PixelFormat::SERVER.cpixel_bytes(), 3);
        assert_eq!(
            PixelFormat::parse(&PixelFormat::SERVER.to_bytes()),
            Some((PixelFormat::SERVER, false))
        );
    }

    #[test]
    fn zlib_round_trips() {
        let data = b"hello hello hello clipboard".repeat(100);
        assert_eq!(unzlib(&zlib(&data), 1 << 20).as_deref(), Some(&data[..]));
    }
}
