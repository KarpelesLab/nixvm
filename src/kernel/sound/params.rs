//! `struct snd_pcm_hw_params` and its refinement: the kernel's
//! configuration-space engine (`sound/core/pcm_native.c`, `pcm_lib.c`)
//! ported rule for rule, because alsa-lib's own refinement leans on the
//! driver narrowing every interval exactly as Linux does.
//!
//! A parameter is a mask (access, format, subformat) or an interval of
//! unsigned integers with open/closed ends (sample bits, frame bits,
//! channels, rate, period time/size/bytes, periods, buffer time/size/bytes,
//! tick time). [`refine`] intersects what the caller asked with what the
//! device can do ([`Hardware`]) and then applies the rules tying the
//! parameters together (frame bits = sample bits × channels, period size =
//! period bytes × 8 / frame bits, …) until nothing changes; [`choose`]
//! then picks one value of each, as `HW_PARAMS` does.

/// Parameter numbers (`SNDRV_PCM_HW_PARAM_*`).
pub const ACCESS: usize = 0;
pub const FORMAT: usize = 1;
pub const SUBFORMAT: usize = 2;
pub const SAMPLE_BITS: usize = 8;
pub const FRAME_BITS: usize = 9;
pub const CHANNELS: usize = 10;
pub const RATE: usize = 11;
pub const PERIOD_TIME: usize = 12;
pub const PERIOD_SIZE: usize = 13;
pub const PERIOD_BYTES: usize = 14;
pub const PERIODS: usize = 15;
pub const BUFFER_TIME: usize = 16;
pub const BUFFER_SIZE: usize = 17;
pub const BUFFER_BYTES: usize = 18;
pub const TICK_TIME: usize = 19;
const FIRST_INTERVAL: usize = SAMPLE_BITS;
const LAST_INTERVAL: usize = TICK_TIME;
const INTERVALS: usize = LAST_INTERVAL - FIRST_INTERVAL + 1;

/// Access types (`SNDRV_PCM_ACCESS_*`).
pub const ACCESS_MMAP_INTERLEAVED: u32 = 0;
pub const ACCESS_MMAP_NONINTERLEAVED: u32 = 1;
pub const ACCESS_RW_INTERLEAVED: u32 = 3;
pub const ACCESS_RW_NONINTERLEAVED: u32 = 4;

/// Subformats.
const SUBFORMAT_STD: u32 = 0;
const SUBFORMAT_MSBITS_MAX: u32 = 1;

/// Sample formats the device takes (`SNDRV_PCM_FORMAT_*`).
pub const FORMAT_S8: u32 = 0;
pub const FORMAT_U8: u32 = 1;
pub const FORMAT_S16_LE: u32 = 2;
pub const FORMAT_S24_LE: u32 = 6;
pub const FORMAT_S32_LE: u32 = 10;
pub const FORMAT_FLOAT_LE: u32 = 14;
pub const FORMAT_S24_3LE: u32 = 32;

/// The bits a sample of `format` takes in memory, `None` for one this
/// device doesn't know (the kernel's `snd_pcm_format_physical_width`).
#[must_use]
pub const fn physical_width(format: u32) -> Option<u32> {
    match format {
        FORMAT_S8 | FORMAT_U8 => Some(8),
        FORMAT_S16_LE => Some(16),
        FORMAT_S24_3LE => Some(24),
        FORMAT_S24_LE | FORMAT_S32_LE | FORMAT_FLOAT_LE => Some(32),
        _ => None,
    }
}

/// The bits of a sample that carry it (`snd_pcm_format_width`).
#[must_use]
pub const fn width(format: u32) -> u32 {
    match format {
        FORMAT_S8 | FORMAT_U8 => 8,
        FORMAT_S16_LE => 16,
        FORMAT_S24_LE | FORMAT_S24_3LE => 24,
        _ => 32,
    }
}

/// Whether `format` is linear PCM (floats aren't).
const fn linear(format: u32) -> bool {
    !matches!(format, FORMAT_FLOAT_LE)
}

/// `SNDRV_PCM_INFO_*`: what the device says of itself.
pub const INFO_MMAP: u32 = 0x1;
pub const INFO_MMAP_VALID: u32 = 0x2;
pub const INFO_INTERLEAVED: u32 = 0x100;
pub const INFO_NONINTERLEAVED: u32 = 0x200;
pub const INFO_BLOCK_TRANSFER: u32 = 0x1_0000;
pub const INFO_PAUSE: u32 = 0x8_0000;

/// An interval of `u32`s (`struct snd_interval`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)] // the kernel's bitfield
pub struct Interval {
    pub min: u32,
    pub max: u32,
    pub openmin: bool,
    pub openmax: bool,
    pub integer: bool,
    pub empty: bool,
}

impl Interval {
    /// Everything.
    #[must_use]
    pub const fn any() -> Self {
        Self {
            min: 0,
            max: u32::MAX,
            openmin: false,
            openmax: false,
            integer: false,
            empty: false,
        }
    }

    const fn none() -> Self {
        Self {
            empty: true,
            ..Self::any()
        }
    }

    /// `[min, max]`.
    #[must_use]
    pub const fn range(min: u32, max: u32) -> Self {
        Self {
            min,
            max,
            ..Self::any()
        }
    }

    const fn integer(mut self) -> Self {
        self.integer = true;
        self
    }

    const fn checkempty(&self) -> bool {
        self.min > self.max || (self.min == self.max && (self.openmin || self.openmax))
    }

    /// Whether only one value is left.
    #[must_use]
    pub const fn single(&self) -> bool {
        self.min == self.max
            || (self.min.wrapping_add(1) == self.max && (self.openmin || self.openmax))
    }

    /// The value of a single interval.
    #[must_use]
    pub const fn value(&self) -> u32 {
        if self.openmin && !self.openmax {
            self.max
        } else {
            self.min
        }
    }

    /// `snd_interval_refine`: narrow to what `v` allows too. `Ok(changed)`.
    fn refine(&mut self, v: &Self) -> Result<bool, i32> {
        if self.empty {
            return Err(EINVAL);
        }
        let mut changed = false;
        if self.min < v.min {
            self.min = v.min;
            self.openmin = v.openmin;
            changed = true;
        } else if self.min == v.min && !self.openmin && v.openmin {
            self.openmin = true;
            changed = true;
        }
        if self.max > v.max {
            self.max = v.max;
            self.openmax = v.openmax;
            changed = true;
        } else if self.max == v.max && !self.openmax && v.openmax {
            self.openmax = true;
            changed = true;
        }
        if !self.integer && v.integer {
            self.integer = true;
            changed = true;
        }
        if self.integer {
            if self.openmin {
                self.min = self.min.wrapping_add(1);
                self.openmin = false;
            }
            if self.openmax {
                self.max = self.max.wrapping_sub(1);
                self.openmax = false;
            }
        } else if !self.openmin && !self.openmax && self.min == self.max {
            self.integer = true;
        }
        if self.checkempty() {
            *self = Self::none();
            return Err(EINVAL);
        }
        Ok(changed)
    }

    fn refine_first(&mut self) -> Result<bool, i32> {
        if self.empty {
            return Err(EINVAL);
        }
        if self.single() {
            return Ok(false);
        }
        let last_max = self.max;
        self.max = self.min;
        if self.openmin {
            self.max = self.max.wrapping_add(1);
        }
        self.openmax = self.openmax && self.max >= last_max;
        Ok(true)
    }

    fn refine_last(&mut self) -> Result<bool, i32> {
        if self.empty {
            return Err(EINVAL);
        }
        if self.single() {
            return Ok(false);
        }
        let last_min = self.min;
        self.min = self.max;
        if self.openmax {
            self.min = self.min.wrapping_sub(1);
        }
        self.openmin = self.openmin && self.min <= last_min;
        Ok(true)
    }

    fn from_bytes(b: &[u8]) -> Self {
        let bits = le32(b, 8);
        Self {
            min: le32(b, 0),
            max: le32(b, 4),
            openmin: bits & 1 != 0,
            openmax: bits & 2 != 0,
            integer: bits & 4 != 0,
            empty: bits & 8 != 0,
        }
    }

    fn to_bytes(self, b: &mut [u8]) {
        b[0..4].copy_from_slice(&self.min.to_le_bytes());
        b[4..8].copy_from_slice(&self.max.to_le_bytes());
        let bits = u32::from(self.openmin)
            | u32::from(self.openmax) << 1
            | u32::from(self.integer) << 2
            | u32::from(self.empty) << 3;
        // The bitfield shares its word with nothing else.
        b[8..12].copy_from_slice(&bits.to_le_bytes());
    }
}

const EINVAL: i32 = 22;

fn div32(a: u32, b: u32) -> (u32, u32) {
    match (a.checked_div(b), a.checked_rem(b)) {
        (Some(q), Some(r)) => (q, r),
        _ => (u32::MAX, 0),
    }
}

fn mul(a: u32, b: u32) -> u32 {
    a.saturating_mul(b)
}

fn muldiv32(a: u32, b: u32, c: u32) -> (u32, u32) {
    if c == 0 {
        return (u32::MAX, 0);
    }
    let n = u64::from(a) * u64::from(b);
    let (q, r) = (n / u64::from(c), (n % u64::from(c)) as u32);
    if q >= u64::from(u32::MAX) {
        (u32::MAX, 0)
    } else {
        (q as u32, r)
    }
}

fn i_mul(a: &Interval, b: &Interval) -> Interval {
    if a.empty || b.empty {
        return Interval::none();
    }
    Interval {
        min: mul(a.min, b.min),
        openmin: a.openmin || b.openmin,
        max: mul(a.max, b.max),
        openmax: a.openmax || b.openmax,
        integer: a.integer && b.integer,
        empty: false,
    }
}

fn i_div(a: &Interval, b: &Interval) -> Interval {
    if a.empty || b.empty {
        return Interval::none();
    }
    let (min, r) = div32(a.min, b.max);
    let mut c = Interval {
        min,
        openmin: r != 0 || a.openmin || b.openmax,
        ..Interval::any()
    };
    if b.min > 0 {
        let (q, r) = div32(a.max, b.min);
        if r != 0 {
            c.max = q.saturating_add(1);
            c.openmax = true;
        } else {
            c.max = q;
            c.openmax = a.openmax || b.openmin;
        }
    } else {
        c.max = u32::MAX;
        c.openmax = false;
    }
    c
}

fn i_muldivk(a: &Interval, b: &Interval, k: u32) -> Interval {
    if a.empty || b.empty {
        return Interval::none();
    }
    let (min, r) = muldiv32(a.min, b.min, k);
    let mut c = Interval {
        min,
        openmin: r != 0 || a.openmin || b.openmin,
        ..Interval::any()
    };
    let (q, r) = muldiv32(a.max, b.max, k);
    if r != 0 {
        c.max = q.saturating_add(1);
        c.openmax = true;
    } else {
        c.max = q;
        c.openmax = a.openmax || b.openmax;
    }
    c
}

fn i_mulkdiv(a: &Interval, k: u32, b: &Interval) -> Interval {
    if a.empty || b.empty {
        return Interval::none();
    }
    let (min, r) = muldiv32(a.min, k, b.max);
    let mut c = Interval {
        min,
        openmin: r != 0 || a.openmin || b.openmax,
        ..Interval::any()
    };
    if b.min > 0 {
        let (q, r) = muldiv32(a.max, k, b.min);
        if r != 0 {
            c.max = q.saturating_add(1);
            c.openmax = true;
        } else {
            c.max = q;
            c.openmax = a.openmax || b.openmin;
        }
    } else {
        c.max = u32::MAX;
        c.openmax = false;
    }
    c
}

/// A 256-bit mask (`struct snd_mask`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mask(pub [u32; 8]);

impl Mask {
    const fn all() -> Self {
        Self([u32::MAX; 8])
    }

    /// Just the bits in `bits`.
    #[must_use]
    pub fn of(bits: &[u32]) -> Self {
        let mut m = Self([0; 8]);
        for &b in bits {
            m.set(b);
        }
        m
    }

    fn set(&mut self, b: u32) {
        self.0[(b / 32) as usize] |= 1 << (b % 32);
    }

    /// Whether bit `b` is set.
    #[must_use]
    pub const fn test(&self, b: u32) -> bool {
        b < 256 && self.0[(b / 32) as usize] & (1 << (b % 32)) != 0
    }

    fn empty(&self) -> bool {
        self.0.iter().all(|&w| w == 0)
    }

    /// The lowest bit set.
    #[must_use]
    pub fn min(&self) -> u32 {
        (0..256).find(|&b| self.test(b)).unwrap_or(0)
    }

    /// Whether exactly one bit is set.
    #[must_use]
    pub fn single(&self) -> bool {
        self.0.iter().map(|w| w.count_ones()).sum::<u32>() == 1
    }

    fn refine(&mut self, v: &Self) -> Result<bool, i32> {
        let old = *self;
        for (a, b) in self.0.iter_mut().zip(v.0) {
            *a &= b;
        }
        if self.empty() {
            return Err(EINVAL);
        }
        Ok(*self != old)
    }

    fn leave(&mut self, b: u32) {
        *self = Self::of(&[b]);
    }

    fn refine_first(&mut self) -> bool {
        if self.single() {
            return false;
        }
        self.leave(self.min());
        true
    }
}

/// What the hardware can do (`struct snd_pcm_hardware`, the part that
/// constrains).
#[derive(Debug, Clone, Copy)]
pub struct Hardware {
    pub info: u32,
    pub formats: &'static [u32],
    pub channels: (u32, u32),
    pub rates: (u32, u32),
    pub period_bytes: (u32, u32),
    pub periods: (u32, u32),
    pub buffer_bytes_max: u32,
}

/// A `struct snd_pcm_hw_params`, as far as the kernel looks at it.
#[derive(Debug, Clone)]
pub struct HwParams {
    pub flags: u32,
    pub masks: [Mask; 3],
    pub intervals: [Interval; INTERVALS],
    pub rmask: u32,
    pub cmask: u32,
    pub info: u32,
    pub msbits: u32,
    pub rate_num: u32,
    pub rate_den: u32,
    pub fifo_size: u64,
}

/// Bytes up to `fifo_size`, the same in every ABI; then 8 (or 4 for a
/// 32-bit task) of `fifo_size` and the reserved rest.
pub const FIXED_LEN: usize = 536;
/// The whole struct: 64-bit, and a 32-bit task's.
pub const LEN: usize = 608;
pub const LEN32: usize = 604;

fn le32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}

impl HwParams {
    /// Read it from a caller's bytes (at least [`FIXED_LEN`]).
    #[must_use]
    pub fn parse(b: &[u8]) -> Self {
        let mut masks = [Mask([0; 8]); 3];
        for (k, m) in masks.iter_mut().enumerate() {
            for (w, word) in m.0.iter_mut().enumerate() {
                *word = le32(b, 4 + k * 32 + w * 4);
            }
        }
        let mut intervals = [Interval::any(); INTERVALS];
        for (k, i) in intervals.iter_mut().enumerate() {
            *i = Interval::from_bytes(&b[260 + k * 12..272 + k * 12]);
        }
        Self {
            flags: le32(b, 0),
            masks,
            intervals,
            rmask: le32(b, 512),
            cmask: le32(b, 516),
            info: le32(b, 520),
            msbits: le32(b, 524),
            rate_num: le32(b, 528),
            rate_den: le32(b, 532),
            fifo_size: 0,
        }
    }

    /// Write it back over the caller's bytes (`b.len()` says which ABI).
    pub fn store(&self, b: &mut [u8]) {
        b[0..4].copy_from_slice(&self.flags.to_le_bytes());
        for (k, m) in self.masks.iter().enumerate() {
            for (w, word) in m.0.iter().enumerate() {
                let o = 4 + k * 32 + w * 4;
                b[o..o + 4].copy_from_slice(&word.to_le_bytes());
            }
        }
        for (k, i) in self.intervals.iter().enumerate() {
            i.to_bytes(&mut b[260 + k * 12..272 + k * 12]);
        }
        for (o, v) in [
            (512, self.rmask),
            (516, self.cmask),
            (520, self.info),
            (524, self.msbits),
            (528, self.rate_num),
            (532, self.rate_den),
        ] {
            b[o..o + 4].copy_from_slice(&v.to_le_bytes());
        }
        if b.len() >= LEN {
            b[536..544].copy_from_slice(&self.fifo_size.to_le_bytes());
        } else {
            b[536..540].copy_from_slice(&(self.fifo_size as u32).to_le_bytes());
        }
    }

    /// Parameter `k`'s interval.
    #[must_use]
    pub fn interval(&self, k: usize) -> &Interval {
        &self.intervals[k - FIRST_INTERVAL]
    }

    fn interval_mut(&mut self, k: usize) -> &mut Interval {
        &mut self.intervals[k - FIRST_INTERVAL]
    }

    /// Parameter `k`'s mask.
    #[must_use]
    pub fn mask(&self, k: usize) -> &Mask {
        &self.masks[k]
    }

    /// The value of a parameter narrowed to one.
    #[must_use]
    pub fn value(&self, k: usize) -> u32 {
        if k <= SUBFORMAT {
            self.masks[k].min()
        } else {
            self.interval(k).value()
        }
    }
}

/// The device's own limits on each parameter (`runtime->hw_constraints`).
struct Constraints {
    masks: [Mask; 3],
    intervals: [Interval; INTERVALS],
}

impl Constraints {
    fn new(hw: &Hardware) -> Self {
        let mut c = Self {
            masks: [Mask::all(); 3],
            intervals: [Interval::any(); INTERVALS],
        };
        for k in [CHANNELS, BUFFER_SIZE, BUFFER_BYTES, SAMPLE_BITS, FRAME_BITS] {
            c.intervals[k - FIRST_INTERVAL].integer = true;
        }
        let mut access = Vec::new();
        if hw.info & INFO_INTERLEAVED != 0 {
            access.push(ACCESS_RW_INTERLEAVED);
        }
        if hw.info & INFO_NONINTERLEAVED != 0 {
            access.push(ACCESS_RW_NONINTERLEAVED);
        }
        if hw.info & INFO_MMAP != 0 {
            if hw.info & INFO_INTERLEAVED != 0 {
                access.push(ACCESS_MMAP_INTERLEAVED);
            }
            if hw.info & INFO_NONINTERLEAVED != 0 {
                access.push(ACCESS_MMAP_NONINTERLEAVED);
            }
        }
        c.masks[ACCESS] = Mask::of(&access);
        c.masks[FORMAT] = Mask::of(hw.formats);
        let mut minmax = |k: usize, (lo, hi): (u32, u32)| {
            let _ = c.intervals[k - FIRST_INTERVAL].refine(&Interval::range(lo, hi));
        };
        minmax(CHANNELS, hw.channels);
        minmax(RATE, hw.rates);
        minmax(PERIOD_BYTES, hw.period_bytes);
        minmax(PERIODS, hw.periods);
        minmax(BUFFER_BYTES, (hw.period_bytes.0, hw.buffer_bytes_max));
        c.intervals[PERIOD_SIZE - FIRST_INTERVAL].integer = true;
        c
    }
}

/// How a rule computes its parameter.
#[derive(Clone, Copy)]
enum Func {
    Format,
    SampleBits,
    Mul,
    Div,
    MulDivK(u32),
    MulKDiv(u32),
    Subformats,
    BufferBytesMax(u32),
}

struct Rule {
    var: usize,
    func: Func,
    deps: &'static [usize],
}

/// The rules, in the order the kernel adds them.
fn rules(hw: &Hardware) -> Vec<Rule> {
    use Func::{BufferBytesMax, Div, Format, Mul, MulDivK, MulKDiv, SampleBits, Subformats};
    let r = |var, func, deps| Rule { var, func, deps };
    vec![
        r(FORMAT, Format, &[SAMPLE_BITS]),
        r(SAMPLE_BITS, SampleBits, &[FORMAT, SAMPLE_BITS]),
        r(SAMPLE_BITS, Div, &[FRAME_BITS, CHANNELS]),
        r(FRAME_BITS, Mul, &[SAMPLE_BITS, CHANNELS]),
        r(FRAME_BITS, MulKDiv(8), &[PERIOD_BYTES, PERIOD_SIZE]),
        r(FRAME_BITS, MulKDiv(8), &[BUFFER_BYTES, BUFFER_SIZE]),
        r(CHANNELS, Div, &[FRAME_BITS, SAMPLE_BITS]),
        r(RATE, MulKDiv(1_000_000), &[PERIOD_SIZE, PERIOD_TIME]),
        r(RATE, MulKDiv(1_000_000), &[BUFFER_SIZE, BUFFER_TIME]),
        r(PERIODS, Div, &[BUFFER_SIZE, PERIOD_SIZE]),
        r(PERIOD_SIZE, Div, &[BUFFER_SIZE, PERIODS]),
        r(PERIOD_SIZE, MulKDiv(8), &[PERIOD_BYTES, FRAME_BITS]),
        r(PERIOD_SIZE, MulDivK(1_000_000), &[PERIOD_TIME, RATE]),
        r(BUFFER_SIZE, Mul, &[PERIOD_SIZE, PERIODS]),
        r(BUFFER_SIZE, MulKDiv(8), &[BUFFER_BYTES, FRAME_BITS]),
        r(BUFFER_SIZE, MulDivK(1_000_000), &[BUFFER_TIME, RATE]),
        r(PERIOD_BYTES, MulDivK(8), &[PERIOD_SIZE, FRAME_BITS]),
        r(BUFFER_BYTES, MulDivK(8), &[BUFFER_SIZE, FRAME_BITS]),
        r(PERIOD_TIME, MulKDiv(1_000_000), &[PERIOD_SIZE, RATE]),
        r(BUFFER_TIME, MulKDiv(1_000_000), &[BUFFER_SIZE, RATE]),
        r(SUBFORMAT, Subformats, &[FORMAT]),
        r(
            BUFFER_BYTES,
            BufferBytesMax(hw.buffer_bytes_max),
            &[BUFFER_BYTES],
        ),
    ]
}

fn apply(p: &mut HwParams, rule: &Rule) -> Result<bool, i32> {
    let d = rule.deps;
    match rule.func {
        Func::Format => {
            let i = *p.interval(d[0]);
            let mut m = Mask::all();
            let mask = p.masks[FORMAT];
            for k in 0..256 {
                if !mask.test(k) {
                    continue;
                }
                let Some(bits) = physical_width(k) else {
                    continue;
                };
                if bits < i.min || bits > i.max {
                    m.0[(k / 32) as usize] &= !(1 << (k % 32));
                }
            }
            p.masks[FORMAT].refine(&m)
        }
        Func::SampleBits => {
            let mut t = Interval {
                min: u32::MAX,
                max: 0,
                ..Interval::any()
            };
            for k in 0..256 {
                if !p.masks[FORMAT].test(k) {
                    continue;
                }
                let Some(bits) = physical_width(k) else {
                    continue;
                };
                t.min = t.min.min(bits);
                t.max = t.max.max(bits);
            }
            p.interval_mut(rule.var).refine(&t.integer())
        }
        Func::Mul => {
            let t = i_mul(p.interval(d[0]), p.interval(d[1]));
            p.interval_mut(rule.var).refine(&t)
        }
        Func::Div => {
            let t = i_div(p.interval(d[0]), p.interval(d[1]));
            p.interval_mut(rule.var).refine(&t)
        }
        Func::MulDivK(k) => {
            let t = i_muldivk(p.interval(d[0]), p.interval(d[1]), k);
            p.interval_mut(rule.var).refine(&t)
        }
        Func::MulKDiv(k) => {
            let t = i_mulkdiv(p.interval(d[0]), k, p.interval(d[1]));
            p.interval_mut(rule.var).refine(&t)
        }
        Func::Subformats => {
            let mut m = Mask::of(&[SUBFORMAT_STD]);
            let f = p.masks[FORMAT];
            if (0..256).any(|k| f.test(k) && physical_width(k).is_some() && linear(k)) {
                m.set(SUBFORMAT_MSBITS_MAX);
            }
            p.masks[SUBFORMAT].refine(&m)
        }
        Func::BufferBytesMax(max) => {
            let t = Interval::range(0, max).integer();
            p.interval_mut(rule.var).refine(&t)
        }
    }
}

/// `snd_pcm_hw_refine`: narrow `p` to what the device can do.
///
/// # Errors
/// `EINVAL` when nothing is left of some parameter.
pub fn refine(hw: &Hardware, p: &mut HwParams) -> Result<(), i32> {
    let c = Constraints::new(hw);
    p.info = 0;
    p.fifo_size = 0;
    if p.rmask & (1 << SAMPLE_BITS) != 0 {
        p.msbits = 0;
    }
    if p.rmask & (1 << RATE) != 0 {
        p.rate_num = 0;
        p.rate_den = 0;
    }
    for k in ACCESS..=SUBFORMAT {
        if p.masks[k].empty() {
            return Err(EINVAL);
        }
        if p.rmask & (1 << k) == 0 {
            continue;
        }
        if p.masks[k].refine(&c.masks[k])? {
            p.cmask |= 1 << k;
        }
    }
    for k in FIRST_INTERVAL..=LAST_INTERVAL {
        if p.interval(k).empty {
            return Err(EINVAL);
        }
        if p.rmask & (1 << k) == 0 {
            continue;
        }
        if p.interval_mut(k).refine(&c.intervals[k - FIRST_INTERVAL])? {
            p.cmask |= 1 << k;
        }
    }
    let rules = rules(hw);
    let mut rstamps = vec![0u32; rules.len()];
    let mut vstamps = [0u32; LAST_INTERVAL + 1];
    for (k, v) in vstamps.iter_mut().enumerate() {
        *v = u32::from(p.rmask & (1 << k) != 0);
    }
    let mut stamp = 2u32;
    loop {
        let mut again = false;
        for (k, r) in rules.iter().enumerate() {
            if !r.deps.iter().any(|&d| vstamps[d] > rstamps[k]) {
                continue;
            }
            if apply(p, r)? {
                p.cmask |= 1 << r.var;
                vstamps[r.var] = stamp;
                again = true;
            }
            rstamps[k] = stamp;
            stamp += 1;
        }
        if !again {
            break;
        }
    }
    p.rmask = 0;
    Ok(())
}

/// `fixup_unreferenced_params`: what a refined (or chosen) set implies.
pub fn fixup(hw: &Hardware, p: &mut HwParams) {
    if p.msbits == 0 {
        let i = p.interval(SAMPLE_BITS);
        if i.single() {
            p.msbits = i.value();
        }
        if p.masks[FORMAT].single() {
            p.msbits = width(p.masks[FORMAT].min());
        }
    }
    if p.rate_den == 0 && p.interval(RATE).single() {
        p.rate_num = p.interval(RATE).value();
        p.rate_den = 1;
    }
    if p.info == 0 {
        p.info = hw.info;
    }
}

/// `snd_pcm_hw_params_choose`: one value of each parameter — the least,
/// but the largest buffer.
///
/// # Errors
/// `EINVAL` if narrowing to it leaves nothing.
pub fn choose(hw: &Hardware, p: &mut HwParams) -> Result<(), i32> {
    for v in [
        ACCESS,
        FORMAT,
        SUBFORMAT,
        CHANNELS,
        RATE,
        PERIOD_TIME,
        BUFFER_SIZE,
        TICK_TIME,
    ] {
        let changed = if v <= SUBFORMAT {
            if p.masks[v].empty() {
                return Err(EINVAL);
            }
            p.masks[v].refine_first()
        } else if v == BUFFER_SIZE {
            p.interval_mut(v).refine_last()?
        } else {
            p.interval_mut(v).refine_first()?
        };
        if changed {
            p.cmask |= 1 << v;
            p.rmask |= 1 << v;
        }
        if p.rmask != 0 {
            refine(hw, p)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const HW: Hardware = Hardware {
        info: INFO_MMAP | INFO_MMAP_VALID | INFO_INTERLEAVED | INFO_NONINTERLEAVED,
        formats: &[FORMAT_U8, FORMAT_S16_LE, FORMAT_S32_LE, FORMAT_FLOAT_LE],
        channels: (1, 8),
        rates: (8000, 192_000),
        period_bytes: (64, 1 << 20),
        periods: (1, 1024),
        buffer_bytes_max: 1 << 20,
    };

    fn any() -> HwParams {
        HwParams {
            flags: 0,
            masks: [Mask::all(); 3],
            intervals: [Interval::any(); INTERVALS],
            rmask: u32::MAX,
            cmask: 0,
            info: 0,
            msbits: 0,
            rate_num: 0,
            rate_den: 0,
            fifo_size: 0,
        }
    }

    #[test]
    fn refining_everything_gives_the_device_s_space() {
        let mut p = any();
        refine(&HW, &mut p).unwrap();
        assert_eq!(p.masks[FORMAT], Mask::of(HW.formats));
        assert_eq!(
            p.masks[ACCESS],
            Mask::of(&[0, 1, 3, 4]),
            "rw and mmap, (non)interleaved"
        );
        assert_eq!(
            (p.interval(SAMPLE_BITS).min, p.interval(SAMPLE_BITS).max),
            (8, 32)
        );
        assert_eq!((p.interval(CHANNELS).min, p.interval(CHANNELS).max), (1, 8));
        assert_eq!(
            (p.interval(FRAME_BITS).min, p.interval(FRAME_BITS).max),
            (8, 256)
        );
        assert_eq!(p.interval(RATE).min, 8000);
        // Buffer bytes at most 1 MiB, at least 64: a frame is 1 to 32 bytes.
        assert_eq!(p.interval(BUFFER_SIZE).max, 1 << 20);
        assert_eq!(p.interval(BUFFER_SIZE).min, 2);
        assert!(p.interval(BUFFER_SIZE).integer);
    }

    #[test]
    fn a_full_choice_lands_on_one_setup() {
        let mut p = any();
        p.masks[FORMAT] = Mask::of(&[FORMAT_S16_LE]);
        p.intervals[CHANNELS - FIRST_INTERVAL] = Interval::range(2, 2);
        p.intervals[RATE - FIRST_INTERVAL] = Interval::range(48000, 48000);
        p.intervals[PERIOD_SIZE - FIRST_INTERVAL] = Interval::range(1024, 1024);
        p.intervals[PERIODS - FIRST_INTERVAL] = Interval::range(4, 4);
        refine(&HW, &mut p).unwrap();
        p.rmask = u32::MAX;
        refine(&HW, &mut p).unwrap();
        choose(&HW, &mut p).unwrap();
        fixup(&HW, &mut p);
        assert_eq!(p.value(ACCESS), ACCESS_MMAP_INTERLEAVED);
        assert_eq!(p.value(FRAME_BITS), 32);
        assert_eq!(p.value(BUFFER_SIZE), 4096);
        assert_eq!(p.value(BUFFER_BYTES), 16384);
        assert_eq!(p.value(PERIOD_BYTES), 4096);
        assert!(
            p.interval(PERIOD_TIME).single(),
            "{:?}",
            p.interval(PERIOD_TIME)
        );
        assert_eq!(p.msbits, 16);
        assert_eq!((p.rate_num, p.rate_den), (48000, 1));
    }

    #[test]
    fn impossible_asks_are_einval() {
        let mut p = any();
        p.intervals[CHANNELS - FIRST_INTERVAL] = Interval::range(9, 12);
        assert_eq!(refine(&HW, &mut p), Err(EINVAL));
        let mut p = any();
        p.masks[FORMAT] = Mask::of(&[3]); // S16_BE
        assert_eq!(refine(&HW, &mut p), Err(EINVAL));
    }

    #[test]
    fn round_trips_through_bytes() {
        let mut p = any();
        refine(&HW, &mut p).unwrap();
        for len in [LEN, LEN32] {
            let mut b = vec![0u8; len];
            p.store(&mut b);
            let q = HwParams::parse(&b);
            assert_eq!(q.masks, p.masks);
            assert_eq!(q.intervals, p.intervals);
        }
    }
}
