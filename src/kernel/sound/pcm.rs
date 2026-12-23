//! The PCM devices, `/dev/snd/pcmC0D0p` (playback) and `pcmC0D0c`
//! (capture): one substream each, and the ioctl ABI alsa-lib's `hw` plugin
//! speaks (`sound/core/pcm_native.c`), with the 32-bit layouts of i386 and
//! armhf tasks (both their `time_t`s).
//!
//! The "hardware" is a clock: a running stream's hardware pointer moves at
//! the configured rate on the host's monotonic clock, whether or not
//! anything reads the sound. Playback hands the frames it passes over to
//! the console ([`super::Sound`]'s ring, the latest ~500 ms), frames the
//! application never wrote as silence; capture fills its frames from what
//! the console sent ([`crate::console::AudioIn`]), else silence. The pointer
//! moves whenever the stream is looked at (an ioctl, `poll`) and on the
//! scheduler's every turn (the sound service), which wakes waiters as room
//! or data appears; the stop threshold gives underruns and overruns (the
//! `XRUN` state, `EPIPE`).
//!
//! The status and control records can't be mapped (`mmap` of their
//! offsets fails), so alsa-lib keeps them in step with `SYNC_PTR`, as it
//! does on a 32-bit kernel; the data buffer maps (`MMAP_INTERLEAVED` and
//! `MMAP_NONINTERLEAVED` access, what PipeWire and PulseAudio use).

#![allow(clippy::match_same_arms)] // ioctl tables: one arm per request

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use super::convert;
use super::params::{
    self, ACCESS, ACCESS_MMAP_INTERLEAVED, ACCESS_RW_INTERLEAVED, ACCESS_RW_NONINTERLEAVED,
    BUFFER_SIZE, CHANNELS, FORMAT, Hardware, HwParams, PERIOD_SIZE, RATE,
};
use super::{Sound, State};
use crate::console::AudioFormat;
use crate::vcpu::GuestMemory;
use crate::vcpu::filemap::FileObj;

/// Stream directions, and the index of each in [`State::streams`].
pub const PLAYBACK: usize = 0;
pub const CAPTURE: usize = 1;

/// `SNDRV_PCM_STATE_*`.
pub const OPEN: u32 = 0;
pub const SETUP: u32 = 1;
pub const PREPARED: u32 = 2;
pub const RUNNING: u32 = 3;
pub const XRUN: u32 = 4;
pub const DRAINING: u32 = 5;
pub const PAUSED: u32 = 6;

const EAGAIN: i32 = 11;
const ENOMEM: i32 = 12;
const EFAULT: i32 = 14;
const EBUSY: i32 = 16;
const EINVAL: i32 = 22;
const ENOTTY: i32 = 25;
const EPIPE: i32 = 32;
const ENOSYS: i32 = 38;
const EBADFD: i32 = 77;
const EALREADY: i32 = 114;
/// Not an errno: the call waits (and runs again when woken).
pub(super) const BLOCK: i32 = -1;

/// `SNDRV_PCM_VERSION`, 2.0.18.
const PCM_VERSION: u32 = 0x0002_0012;

/// What the device can do.
pub const HARDWARE: Hardware = Hardware {
    info: params::INFO_MMAP
        | params::INFO_MMAP_VALID
        | params::INFO_INTERLEAVED
        | params::INFO_NONINTERLEAVED
        | params::INFO_BLOCK_TRANSFER
        | params::INFO_PAUSE,
    formats: &[
        params::FORMAT_S8,
        params::FORMAT_U8,
        params::FORMAT_S16_LE,
        params::FORMAT_S24_LE,
        params::FORMAT_S32_LE,
        params::FORMAT_FLOAT_LE,
        params::FORMAT_S24_3LE,
    ],
    channels: (1, 8),
    rates: (8000, 192_000),
    period_bytes: (64, 2 << 20),
    periods: (1, 1024),
    buffer_bytes_max: 4 << 20,
};

/// A configured stream: its parameters, buffer and pointers.
#[derive(Debug)]
pub(super) struct Runtime {
    pub access: u32,
    pub format: u32,
    pub channels: u32,
    pub rate: u32,
    pub period_size: u64,
    pub buffer_size: u64,
    /// Bytes of one sample, and of a frame.
    pub sample_bytes: usize,
    pub frame_bytes: usize,
    /// The buffer (what a `mmap` of offset 0 maps).
    pub buf: Arc<FileObj>,
    pub memcg: u16,
    /// Where the pointers wrap, as the caller sees them.
    pub boundary: u64,
    // Software parameters.
    pub tstamp_mode: u32,
    pub avail_min: u64,
    pub start_threshold: u64,
    pub stop_threshold: u64,
    pub silence_threshold: u64,
    pub silence_size: u64,
    pub period_step: u32,
    /// The pointers, in frames since the stream was set up (never wrapped:
    /// the caller sees them modulo [`Self::boundary`]).
    pub hw_ptr: u64,
    pub appl_ptr: u64,
    /// The hardware pointer was `base_pos` at host time `base_ns`.
    pub base_ns: u64,
    pub base_pos: u64,
    /// Host monotonic time of the last pointer update, and of the last
    /// start, stop or pause.
    pub tstamp_ns: u64,
    pub trigger_ns: u64,
    pub avail_max: u64,
}

impl Runtime {
    fn interleaved(&self) -> bool {
        matches!(self.access, ACCESS_MMAP_INTERLEAVED | ACCESS_RW_INTERLEAVED)
    }

    /// Playback: frames the application may write; capture: may read.
    pub fn avail(&self, dir: usize) -> u64 {
        if dir == PLAYBACK {
            (self.hw_ptr + self.buffer_size).saturating_sub(self.appl_ptr)
        } else {
            self.hw_ptr.saturating_sub(self.appl_ptr)
        }
    }

    /// Frames queued for the hardware (playback) or free in the buffer
    /// (capture).
    fn hw_avail(&self, dir: usize) -> u64 {
        self.buffer_size.saturating_sub(self.avail(dir))
    }

    /// Where frame `f` of channel `ch` sits in the buffer, and how many
    /// bytes from there belong to the same channel run (interleaved: whole
    /// frames to the end of the buffer).
    fn offset(&self, f: u64, ch: usize) -> u64 {
        let i = f % self.buffer_size;
        if self.interleaved() {
            i * self.frame_bytes as u64 + (ch * self.sample_bytes) as u64
        } else {
            (ch as u64 * self.buffer_size + i) * self.sample_bytes as u64
        }
    }

    /// The pointer `p` as a caller sees it.
    pub fn wrap(&self, p: u64) -> u64 {
        p % self.boundary
    }

    /// A pointer the caller gave (`v`, modulo the boundary) as ours: the
    /// nearest to `near`.
    fn unwrap(&self, v: u64, near: u64) -> u64 {
        let b = self.boundary;
        let cur = near % b;
        let v = v % b;
        let fwd = (v + b - cur) % b;
        if fwd <= b / 2 {
            near.saturating_add(fwd)
        } else {
            near.saturating_sub(b - fwd)
        }
    }

    /// Copy `frames` frames of the buffer from frame `from` as 16-bit
    /// samples, frames the application didn't write (at or past
    /// `appl_ptr`) as silence.
    fn read_s16(&self, from: u64, frames: u64) -> Vec<i16> {
        let ch = self.channels as usize;
        let mut out = vec![0i16; frames as usize * ch];
        let written = self.appl_ptr.saturating_sub(from).min(frames);
        let sb = self.sample_bytes;
        let mut f = 0u64;
        let mut raw = Vec::new();
        while f < written {
            let at = from + f;
            let run = (self.buffer_size - at % self.buffer_size).min(written - f);
            if self.interleaved() {
                raw.resize(run as usize * self.frame_bytes, 0);
                self.buf.read(self.offset(at, 0), &mut raw);
                for (i, s) in raw.chunks_exact(sb).enumerate() {
                    out[f as usize * ch + i] = convert::sample_to_s16(self.format, s);
                }
            } else {
                raw.resize(run as usize * sb, 0);
                for c in 0..ch {
                    self.buf.read(self.offset(at, c), &mut raw);
                    for (i, s) in raw.chunks_exact(sb).enumerate() {
                        out[(f as usize + i) * ch + c] = convert::sample_to_s16(self.format, s);
                    }
                }
            }
            f += run;
        }
        out
    }

    /// Store `samples` (16-bit, `channels` to a frame) as frames from
    /// frame `from` on.
    fn write_s16(&self, from: u64, samples: &[i16]) {
        let ch = self.channels as usize;
        let frames = (samples.len() / ch) as u64;
        let sb = self.sample_bytes;
        let mut f = 0u64;
        let mut raw = Vec::new();
        while f < frames {
            let at = from + f;
            let run = (self.buffer_size - at % self.buffer_size).min(frames - f);
            let part = &samples[f as usize * ch..(f + run) as usize * ch];
            if self.interleaved() {
                raw.resize(run as usize * self.frame_bytes, 0);
                for (s, b) in part.iter().zip(raw.chunks_exact_mut(sb)) {
                    convert::s16_to_sample(self.format, *s, b);
                }
                let _ = self.buf.write(self.offset(at, 0), &raw, self.memcg);
            } else {
                raw.resize(run as usize * sb, 0);
                for c in 0..ch {
                    for (i, b) in raw.chunks_exact_mut(sb).enumerate() {
                        convert::s16_to_sample(self.format, part[i * ch + c], b);
                    }
                    let _ = self.buf.write(self.offset(at, c), &raw, self.memcg);
                }
            }
            f += run;
        }
    }

    /// The console's format for this stream.
    pub fn console_format(&self) -> AudioFormat {
        AudioFormat {
            rate: self.rate,
            channels: convert::console_channels(self.channels),
        }
    }
}

/// One direction's substream.
#[derive(Debug, Default)]
pub(super) struct Stream {
    /// The file that has it open.
    pub owner: Option<u64>,
    pub state: u32,
    pub rt: Option<Runtime>,
    /// `TTSTAMP`: the clock of the timestamps (0 realtime, else
    /// monotonic).
    pub tstamp_type: u32,
    /// What the last service turn saw: the state, and whether the
    /// application's wait was over.
    pub seen_state: u32,
    pub seen_ready: bool,
}

impl Stream {
    fn running(&self, dir: usize) -> bool {
        self.state == RUNNING || (self.state == DRAINING && dir == PLAYBACK)
    }

    /// Whether a waiter on the stream (`poll`, a blocking transfer) may go
    /// on.
    pub fn ready(&self, dir: usize) -> bool {
        let Some(rt) = &self.rt else { return true };
        match self.state {
            RUNNING | PREPARED | PAUSED => rt.avail(dir) >= rt.avail_min,
            DRAINING => dir == CAPTURE,
            _ => true,
        }
    }

    fn start(&mut self, now: u64) {
        let Some(rt) = &mut self.rt else { return };
        rt.base_ns = now;
        rt.base_pos = rt.hw_ptr;
        rt.trigger_ns = now;
        rt.tstamp_ns = now;
        self.state = RUNNING;
    }

    fn stop(&mut self, state: u32, now: u64) {
        if let Some(rt) = &mut self.rt {
            rt.trigger_ns = now;
        }
        self.state = state;
    }
}

/// How many frames past `start` the clock says a running stream is at.
fn clock_frames(rt: &Runtime, now: u64) -> u64 {
    let ns = u128::from(now.saturating_sub(rt.base_ns));
    rt.base_pos + (ns * u128::from(rt.rate) / 1_000_000_000) as u64
}

impl State {
    /// Move stream `dir`'s hardware pointer up to host time `now`, handing
    /// what it passes to the console (playback) or taking it from there
    /// (capture).
    /// Whether a timer ([`super::timer`]) ticked.
    pub(super) fn advance(&mut self, sound: &Sound, dir: usize, now: u64) -> bool {
        let gain = self.mixer.gain(dir);
        let s = &mut self.streams[dir];
        if !s.running(dir) {
            return false;
        }
        let Some(rt) = &mut s.rt else { return false };
        let mut to = clock_frames(rt, now).max(rt.hw_ptr);
        let mut next = s.state;
        if dir == PLAYBACK {
            if s.state == DRAINING && to >= rt.appl_ptr {
                to = rt.appl_ptr.max(rt.hw_ptr);
                next = SETUP;
            } else if (to + rt.buffer_size).saturating_sub(rt.appl_ptr) >= rt.stop_threshold {
                to = (rt.appl_ptr + rt.stop_threshold)
                    .saturating_sub(rt.buffer_size)
                    .max(rt.hw_ptr);
                next = XRUN;
            }
        } else if to.saturating_sub(rt.appl_ptr) >= rt.stop_threshold {
            to = (rt.appl_ptr + rt.stop_threshold).max(rt.hw_ptr);
            next = XRUN;
        }
        let from = rt.hw_ptr;
        if to > from {
            // Only what the console keeps is worth converting.
            let keep = u64::from(rt.rate) / 2 + 1;
            let skip = (to - from).saturating_sub(keep);
            let fmt = rt.console_format();
            if dir == PLAYBACK {
                let samples = rt.read_s16(from + skip, to - from - skip);
                let mut out = Vec::with_capacity(samples.len() * 2);
                for frame in samples.chunks_exact(rt.channels as usize) {
                    convert::fold(frame, gain, &mut out);
                }
                sound.played(fmt, &out);
            } else {
                // What the console sent (silence past it), of which only
                // the last buffer's worth stays, and only that much is
                // taken out of its queue into a buffer: the frames of all
                // the time since the stream was last looked at were, which
                // with a stop threshold that never stops it is as long as
                // the guest cares to wait.
                let n = to - from;
                let tail = n.min(rt.buffer_size) as usize;
                let cch = usize::from(fmt.channels);
                let input = sound.recorded(fmt, n - tail as u64, tail);
                let ch = rt.channels as usize;
                let mut samples = vec![0i16; tail * ch];
                for (i, frame) in input.chunks_exact(cch).enumerate() {
                    let o = i * ch;
                    for (c, &v) in frame.iter().enumerate().take(ch) {
                        samples[o + c] = (i32::from(v) * gain[c.min(1)] as i32 / 100) as i16;
                    }
                }
                rt.write_s16(to - tail as u64, &samples);
            }
            rt.hw_ptr = to;
        }
        rt.tstamp_ns = now;
        rt.avail_max = rt.avail_max.max(rt.avail(dir));
        let periods = to / rt.period_size - from / rt.period_size;
        let mut ticked = false;
        if periods > 0 && !self.timers.is_empty() {
            let resolution =
                (u128::from(rt.period_size) * 1_000_000_000 / u128::from(rt.rate.max(1))) as u32;
            let at = sound.guest_ns(now, 1);
            for t in self.timers.iter().filter_map(std::sync::Weak::upgrade) {
                ticked |= t.periods(dir, periods, at, resolution);
            }
        }
        if next != s.state {
            s.stop(next, now);
        }
        ticked
    }
}

impl Runtime {
    /// As a snapshot records it: `buf` is its buffer among the snapshot's
    /// memory objects; its times as the guest's monotonic clock has them
    /// (`sound`'s).
    pub(super) fn image(&self, sound: &Sound, buf: u32) -> crate::snapshot::image::SndRuntimeImage {
        let guest = |host_ns: u64| sound.guest_ns(host_ns, 1);
        crate::snapshot::image::SndRuntimeImage {
            access: self.access,
            format: self.format,
            channels: self.channels,
            rate: self.rate,
            period_size: self.period_size,
            buffer_size: self.buffer_size,
            buf,
            boundary: self.boundary,
            tstamp_mode: self.tstamp_mode,
            avail_min: self.avail_min,
            start_threshold: self.start_threshold,
            stop_threshold: self.stop_threshold,
            silence_threshold: self.silence_threshold,
            silence_size: self.silence_size,
            period_step: self.period_step,
            hw_ptr: self.hw_ptr,
            appl_ptr: self.appl_ptr,
            base_ns: guest(self.base_ns),
            base_pos: self.base_pos,
            tstamp_ns: guest(self.tstamp_ns),
            trigger_ns: (self.trigger_ns != 0).then(|| guest(self.trigger_ns)),
            avail_max: self.avail_max,
        }
    }

    /// From a snapshot's record, over its restored buffer `buf`, its times
    /// put on `sound`'s clock (the restored machine's monotonic clock
    /// carries on, and with it a running stream, from where it was).
    /// Checked as `HW_PARAMS` checks what it sets up.
    pub(super) fn from_image(
        i: &crate::snapshot::image::SndRuntimeImage,
        buf: Arc<FileObj>,
        sound: &Sound,
    ) -> Result<Self, String> {
        /// Past any pointer a stream gets to.
        const FAR: u64 = 1 << 62;
        let sample_bytes = params::physical_width(i.format)
            .filter(|_| HARDWARE.formats.contains(&i.format))
            .ok_or("a sound stream of an unknown sample format")?
            as usize
            / 8;
        let (lo, hi) = HARDWARE.channels;
        let (slow, fast) = HARDWARE.rates;
        if !(lo..=hi).contains(&i.channels) || !(slow..=fast).contains(&i.rate) {
            return Err("a sound stream the card can't have".into());
        }
        if i.access > ACCESS_RW_NONINTERLEAVED || i.tstamp_mode > 1 {
            return Err("a sound stream of an unknown access or timestamp mode".into());
        }
        let frame_bytes = sample_bytes * i.channels as usize;
        let bytes = i.buffer_size.checked_mul(frame_bytes as u64);
        if i.buffer_size == 0
            || i.period_size == 0
            || i.boundary < i.buffer_size
            || i.boundary > i64::MAX as u64
            || bytes.is_none_or(|b| b > buf.size() || b > u64::from(HARDWARE.buffer_bytes_max))
        {
            return Err("a sound stream whose buffer doesn't hold it".into());
        }
        if i.hw_ptr > FAR || i.appl_ptr > FAR || i.base_pos > FAR {
            return Err("a sound stream's pointers out of range".into());
        }
        Ok(Self {
            access: i.access,
            format: i.format,
            channels: i.channels,
            rate: i.rate,
            period_size: i.period_size,
            buffer_size: i.buffer_size,
            sample_bytes,
            frame_bytes,
            buf,
            // (Restored pages are the root's.)
            memcg: 0,
            boundary: i.boundary,
            tstamp_mode: i.tstamp_mode,
            avail_min: i.avail_min.max(1),
            start_threshold: i.start_threshold,
            stop_threshold: i.stop_threshold,
            silence_threshold: i.silence_threshold,
            silence_size: i.silence_size,
            period_step: i.period_step,
            hw_ptr: i.hw_ptr,
            appl_ptr: i.appl_ptr,
            base_ns: sound.host_ns(i.base_ns),
            base_pos: i.base_pos,
            tstamp_ns: sound.host_ns(i.tstamp_ns),
            trigger_ns: i.trigger_ns.map_or(0, |t| sound.host_ns(t).max(1)),
            avail_max: i.avail_max,
        })
    }
}

/// A descriptor on a PCM device. Closing the last one stops and frees the
/// stream.
#[derive(Debug, Clone)]
pub struct PcmFile(Arc<PcmInner>);

#[derive(Debug)]
struct PcmInner {
    sound: Sound,
    dir: usize,
    id: u64,
    nonblock: AtomicBool,
}

impl Drop for PcmInner {
    fn drop(&mut self) {
        let mut st = self.sound.0.st.lock().unwrap();
        let s = &mut st.streams[self.dir];
        if s.owner == Some(self.id) {
            *s = Stream::default();
        }
        drop(st);
        if self.dir == PLAYBACK {
            self.sound.set_playing(false);
        }
    }
}

/// Bytes of a 64-bit or a 32-bit task's word.
fn word(compat: bool) -> usize {
    if compat { 4 } else { 8 }
}

fn put(b: &mut [u8], off: usize, v: u64, width: usize) {
    b[off..off + width].copy_from_slice(&v.to_le_bytes()[..width]);
}

fn get(b: &[u8], off: usize, width: usize) -> u64 {
    let mut w = [0u8; 8];
    w[..width].copy_from_slice(&b[off..off + width]);
    u64::from_le_bytes(w)
}

/// A timespec of `ns` at `off`, each half `width` bytes.
fn put_ts(b: &mut [u8], off: usize, ns: u64, width: usize) {
    put(b, off, ns / 1_000_000_000, width);
    put(b, off + width, ns % 1_000_000_000, width);
}

impl Sound {
    /// Open the PCM device of direction `dir`.
    pub(super) fn open_pcm(&self, dir: usize) -> Result<PcmFile, i32> {
        let mut st = self.0.st.lock().unwrap();
        let s = &mut st.streams[dir];
        if s.owner.is_some() {
            return Err(EBUSY);
        }
        let id = self.next_id();
        *s = Stream {
            owner: Some(id),
            tstamp_type: 0,
            ..Stream::default()
        };
        drop(st);
        Ok(PcmFile(Arc::new(PcmInner {
            sound: self.clone(),
            dir,
            id,
            nonblock: AtomicBool::new(false),
        })))
    }
}

/// `struct snd_pcm_info` for `dir`.
pub(super) fn pcm_info(dir: usize, avail: u32) -> Vec<u8> {
    let mut b = vec![0u8; 288];
    put(&mut b, 8, dir as u64, 4);
    let mut text = |off: usize, s: &str| b[off..off + s.len()].copy_from_slice(s.as_bytes());
    text(16, "nixvm PCM");
    text(80, "nixvm PCM");
    text(160, "subdevice #0");
    put(&mut b, 200, 1, 4);
    put(&mut b, 204, u64::from(avail), 4);
    b
}

impl PcmFile {
    /// Which way it goes.
    pub(super) fn dir(&self) -> usize {
        self.0.dir
    }

    /// Whether `other` is the same open file.
    pub(super) fn same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    /// As a snapshot records it.
    pub(super) fn image(&self) -> crate::snapshot::image::SndPcmFileImage {
        crate::snapshot::image::SndPcmFileImage {
            capture: self.0.dir == CAPTURE,
            id: self.0.id,
            nonblock: self.nonblock(),
        }
    }

    /// The open file a snapshot recorded, on the restored card `sound`
    /// (whose stream its id owns).
    pub(super) fn restored(sound: &Sound, i: &crate::snapshot::image::SndPcmFileImage) -> Self {
        Self(Arc::new(PcmInner {
            sound: sound.clone(),
            dir: if i.capture { CAPTURE } else { PLAYBACK },
            id: i.id,
            nonblock: AtomicBool::new(i.nonblock),
        }))
    }

    pub(super) fn set_nonblock(&self, nb: bool) {
        self.0.nonblock.store(nb, Ordering::Relaxed);
    }

    pub(super) fn nonblock(&self) -> bool {
        self.0.nonblock.load(Ordering::Relaxed)
    }

    fn sound(&self) -> &Sound {
        &self.0.sound
    }

    /// Lock the state with this file's stream up to date.
    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        let sound = self.sound();
        let mut st = sound.0.st.lock().unwrap();
        if st.advance(sound, self.0.dir, super::host_now()) {
            sound.wake();
        }
        st
    }

    /// `poll`.
    pub(super) fn poll(&self) -> u32 {
        let st = self.lock();
        let s = &st.streams[self.0.dir];
        let ok = if self.0.dir == PLAYBACK {
            0x4 | 0x100
        } else {
            0x1 | 0x40
        };
        match s.state {
            RUNNING | PREPARED | PAUSED | DRAINING if s.ready(self.0.dir) => ok,
            RUNNING | PREPARED | PAUSED | DRAINING => 0,
            _ => ok | 0x8,
        }
    }

    /// The buffer, for a `mmap` at `offset` (the status and control
    /// records don't map: alsa-lib uses `SYNC_PTR` instead).
    pub(super) fn mapping(&self, offset: u64, len: u64) -> Option<(Arc<FileObj>, u64)> {
        if offset != 0 {
            return None;
        }
        let st = self.sound().0.st.lock().unwrap();
        let rt = st.streams[self.0.dir].rt.as_ref()?;
        (len <= rt.buf.size()).then(|| (Arc::clone(&rt.buf), 0))
    }

    /// `read` (capture) and `write` (playback): whole frames of an
    /// interleaved stream; `BLOCK` to wait.
    pub(super) fn rw(
        &self,
        write: bool,
        buf: u64,
        count: u64,
        mem: &mut Mem<'_>,
    ) -> Result<u64, i32> {
        if write != (self.0.dir == PLAYBACK) {
            return Err(EINVAL);
        }
        let fb = {
            let st = self.sound().0.st.lock().unwrap();
            let s = &st.streams[self.0.dir];
            match &s.rt {
                Some(rt) if s.state != OPEN => {
                    if rt.access != ACCESS_RW_INTERLEAVED {
                        return Err(EINVAL);
                    }
                    rt.frame_bytes as u64
                }
                _ => return Err(EBADFD),
            }
        };
        if !count.is_multiple_of(fb) {
            return Err(EINVAL);
        }
        let n = self.xfer(&Xfer::Interleaved(buf), count / fb, mem)?;
        Ok(n * fb)
    }

    /// Move up to `frames` frames between the caller and the buffer.
    fn xfer(&self, at: &Xfer, frames: u64, mem: &mut Mem<'_>) -> Result<u64, i32> {
        let dir = self.0.dir;
        let now = super::host_now();
        let mut st = self.lock();
        let s = &mut st.streams[dir];
        let Some(rt) = &s.rt else { return Err(EBADFD) };
        match s.state {
            PREPARED | RUNNING | PAUSED => {}
            DRAINING if dir == CAPTURE => {}
            XRUN => return Err(EPIPE),
            _ => return Err(EBADFD),
        }
        match at {
            Xfer::Interleaved(_) if rt.access != ACCESS_RW_INTERLEAVED && rt.channels > 1 => {
                return Err(EINVAL);
            }
            Xfer::Split(_) if rt.access != ACCESS_RW_NONINTERLEAVED => return Err(EINVAL),
            _ => {}
        }
        if frames == 0 {
            return Ok(0);
        }
        if dir == CAPTURE && s.state == PREPARED && frames >= rt.start_threshold {
            s.start(now);
        }
        let rt = s.rt.as_ref().unwrap();
        let avail = rt.avail(dir);
        if dir == CAPTURE && s.state == DRAINING && avail == 0 {
            s.state = SETUP;
            return Err(EPIPE);
        }
        if avail == 0 || (s.running(dir) && avail < rt.avail_min && frames > avail) {
            return Err(if self.nonblock() { EAGAIN } else { BLOCK });
        }
        let n = avail.min(frames);
        let (sb, fb, ch) = (rt.sample_bytes, rt.frame_bytes, rt.channels as usize);
        let appl = rt.appl_ptr;
        let mut done = 0u64;
        while done < n {
            let pos = appl + done;
            let run = (rt.buffer_size - pos % rt.buffer_size).min(n - done);
            match at {
                Xfer::Interleaved(addr) => {
                    let user = addr + done * fb as u64;
                    let off = rt.offset(pos, 0);
                    let len = run as usize * fb;
                    if dir == PLAYBACK {
                        let data = mem.read(user, len)?;
                        rt.buf.write(off, &data, rt.memcg).map_err(|_| ENOMEM)?;
                    } else {
                        let mut data = vec![0u8; len];
                        rt.buf.read(off, &mut data);
                        mem.write(user, &data)?;
                    }
                }
                Xfer::Split(ptrs) => {
                    for (c, &p) in ptrs.iter().enumerate().take(ch) {
                        if p == 0 {
                            continue;
                        }
                        let user = p + done * sb as u64;
                        let off = rt.offset(pos, c);
                        let len = run as usize * sb;
                        if dir == PLAYBACK {
                            let data = mem.read(user, len)?;
                            rt.buf.write(off, &data, rt.memcg).map_err(|_| ENOMEM)?;
                        } else {
                            let mut data = vec![0u8; len];
                            rt.buf.read(off, &mut data);
                            mem.write(user, &data)?;
                        }
                    }
                }
            }
            done += run;
        }
        let rt = s.rt.as_mut().unwrap();
        rt.appl_ptr += n;
        if dir == PLAYBACK && s.state == PREPARED {
            let rt = s.rt.as_ref().unwrap();
            if rt.hw_avail(dir) >= rt.start_threshold {
                s.start(now);
                drop(st);
                self.sound().set_playing(true);
            }
        }
        Ok(n)
    }

    /// The PCM ioctls (`'A'`).
    #[allow(clippy::too_many_lines)]
    pub(super) fn ioctl(
        &self,
        compat: bool,
        req: u32,
        arg: u64,
        mem: &mut Mem<'_>,
    ) -> Result<i64, i32> {
        let nr = req & 0xff;
        let size = ((req >> 16) & 0x3fff) as usize;
        let dir = self.0.dir;
        let w = word(compat);
        match nr {
            // PVERSION
            0x00 => {
                mem.write(arg, &PCM_VERSION.to_le_bytes())?;
                Ok(0)
            }
            // INFO
            0x01 => {
                mem.write(arg, &pcm_info(dir, 0))?;
                Ok(0)
            }
            // TSTAMP: obsolete, accepted.
            0x02 => Ok(0),
            // TTSTAMP
            0x03 => {
                let t = mem.read_u32(arg)?;
                if t > 2 {
                    return Err(EINVAL);
                }
                self.sound().0.st.lock().unwrap().streams[dir].tstamp_type = t;
                Ok(0)
            }
            // USER_PVERSION
            0x04 => {
                mem.read_u32(arg)?;
                Ok(0)
            }
            // HW_REFINE, HW_PARAMS
            0x10 | 0x11 if size == params::LEN || size == params::LEN32 => {
                let mut b = mem.read(arg, size)?;
                let mut p = HwParams::parse(&b);
                if nr == 0x10 {
                    params::refine(&HARDWARE, &mut p)?;
                    params::fixup(&HARDWARE, &mut p);
                } else {
                    self.hw_params(&mut p, compat, mem)?;
                }
                p.store(&mut b);
                mem.write(arg, &b)?;
                Ok(0)
            }
            // HW_FREE
            0x12 => {
                let mut st = self.lock();
                let s = &mut st.streams[dir];
                match s.state {
                    OPEN | SETUP | PREPARED => {}
                    _ => return Err(EBADFD),
                }
                s.rt = None;
                s.state = OPEN;
                Ok(0)
            }
            // SW_PARAMS
            0x13 => self.sw_params(compat, arg, size, mem),
            // STATUS, STATUS_EXT
            0x20 | 0x24 => {
                let b = self.status(compat, size)?;
                mem.write(arg, &b)?;
                Ok(0)
            }
            // DELAY
            0x21 => {
                let st = self.hwsync()?;
                let rt = st.streams[dir].rt.as_ref().ok_or(EBADFD)?;
                let d = if dir == PLAYBACK {
                    rt.appl_ptr as i64 - rt.hw_ptr as i64
                } else {
                    rt.hw_ptr.wrapping_sub(rt.appl_ptr) as i64
                };
                drop(st);
                mem.write(arg, &d.to_le_bytes()[..w])?;
                Ok(0)
            }
            // HWSYNC
            0x22 => self.hwsync().map(|_| 0),
            // SYNC_PTR
            0x23 => self.sync_ptr(compat, arg, size, mem),
            // CHANNEL_INFO
            0x32 => {
                let mut b = mem.read(arg, if compat { 16 } else { 24 })?;
                let ch = get(&b, 0, 4) as u32;
                let st = self.sound().0.st.lock().unwrap();
                let s = &st.streams[dir];
                let rt = match (&s.rt, s.state) {
                    (_, OPEN) | (None, _) => return Err(EBADFD),
                    (Some(rt), _) => rt,
                };
                if ch >= rt.channels {
                    return Err(EINVAL);
                }
                let width = rt.sample_bytes as u64 * 8;
                let (first, step) = if rt.interleaved() {
                    (u64::from(ch) * width, rt.frame_bytes as u64 * 8)
                } else {
                    (u64::from(ch) * rt.buffer_size * width, width)
                };
                let (o_off, o_first, o_step) = if compat { (4, 8, 12) } else { (8, 16, 20) };
                put(&mut b, o_off, 0, w);
                put(&mut b, o_first, first, 4);
                put(&mut b, o_step, step, 4);
                drop(st);
                mem.write(arg, &b)?;
                Ok(0)
            }
            // PREPARE
            0x40 => {
                let now = super::host_now();
                let mut st = self.lock();
                let s = &mut st.streams[dir];
                match s.state {
                    OPEN => return Err(EBADFD),
                    _ if s.running(dir) => return Err(EBUSY),
                    _ => {}
                }
                let rt = s.rt.as_mut().ok_or(EBADFD)?;
                rt.appl_ptr = rt.hw_ptr;
                rt.avail_max = 0;
                rt.tstamp_ns = now;
                s.state = PREPARED;
                Ok(0)
            }
            // RESET
            0x41 => {
                let mut st = self.lock();
                let s = &mut st.streams[dir];
                match s.state {
                    RUNNING | PREPARED | PAUSED => {}
                    _ => return Err(EBADFD),
                }
                let rt = s.rt.as_mut().ok_or(EBADFD)?;
                rt.appl_ptr = rt.hw_ptr;
                Ok(0)
            }
            // START
            0x42 => {
                let now = super::host_now();
                let mut st = self.lock();
                let s = &mut st.streams[dir];
                if s.state != PREPARED {
                    return Err(EBADFD);
                }
                let rt = s.rt.as_ref().ok_or(EBADFD)?;
                if dir == PLAYBACK && rt.hw_avail(dir) == 0 && rt.stop_threshold < rt.boundary {
                    return Err(EPIPE);
                }
                s.start(now);
                drop(st);
                if dir == PLAYBACK {
                    self.sound().set_playing(true);
                }
                Ok(0)
            }
            // DROP
            0x43 => {
                let now = super::host_now();
                let mut st = self.lock();
                let s = &mut st.streams[dir];
                if s.state == OPEN {
                    return Err(EBADFD);
                }
                if s.state != SETUP {
                    s.stop(SETUP, now);
                }
                drop(st);
                if dir == PLAYBACK {
                    self.sound().set_playing(false);
                }
                Ok(0)
            }
            // DRAIN
            0x44 => self.drain(),
            // PAUSE (the argument is the value)
            0x45 => {
                let now = super::host_now();
                let mut st = self.lock();
                let s = &mut st.streams[dir];
                if arg != 0 {
                    if s.state != RUNNING {
                        return Err(EBADFD);
                    }
                    s.stop(PAUSED, now);
                } else {
                    if s.state != PAUSED {
                        return Err(EBADFD);
                    }
                    s.start(now);
                }
                Ok(0)
            }
            // REWIND, FORWARD
            0x46 | 0x49 => {
                let frames = get(&mem.read(arg, w)?, 0, w);
                mem.write(arg, &[0u8; 8][..w])?;
                let mut st = self.hwsync_any()?;
                let s = &mut st.streams[dir];
                let rt = s.rt.as_mut().ok_or(EBADFD)?;
                let n = if nr == 0x46 {
                    // (Not to before the stream's first frame: a capture
                    // that has read nothing has nothing to go back over.)
                    let n = frames.min(rt.hw_avail(dir)).min(rt.appl_ptr);
                    rt.appl_ptr -= n;
                    n
                } else {
                    let n = frames.min(rt.avail(dir));
                    rt.appl_ptr += n;
                    n
                };
                drop(st);
                mem.write(arg, &n.to_le_bytes()[..w])?;
                Ok(0)
            }
            // RESUME: no suspend, no resume.
            0x47 => Err(ENOSYS),
            // XRUN
            0x48 => {
                let now = super::host_now();
                let mut st = self.lock();
                let s = &mut st.streams[dir];
                match s.state {
                    XRUN => Ok(0),
                    RUNNING => {
                        s.stop(XRUN, now);
                        Ok(0)
                    }
                    _ => Err(EBADFD),
                }
            }
            // WRITEI_FRAMES, READI_FRAMES, WRITEN_FRAMES, READN_FRAMES
            0x50..=0x53 => {
                if (nr & 1 == 0) != (dir == PLAYBACK) {
                    return Err(EINVAL);
                }
                let b = mem.read(arg, 3 * w)?;
                let (ptr, frames) = (get(&b, w, w), get(&b, 2 * w, w));
                mem.write(arg, &[0u8; 8][..w])?;
                let at = if nr < 0x52 {
                    Xfer::Interleaved(ptr)
                } else {
                    let ch = self.sound().0.st.lock().unwrap().streams[dir]
                        .rt
                        .as_ref()
                        .map_or(0, |rt| rt.channels as usize);
                    if ch == 0 {
                        return Err(EBADFD);
                    }
                    let raw = mem.read(ptr, ch * w)?;
                    Xfer::Split((0..ch).map(|c| get(&raw, c * w, w)).collect())
                };
                let n = self.xfer(&at, frames, mem)?;
                mem.write(arg, &n.to_le_bytes()[..w])?;
                Ok(0)
            }
            // LINK: one substream a direction, nothing to link.
            0x60 => Err(EINVAL),
            0x61 => Err(EALREADY),
            _ => Err(ENOTTY),
        }
    }

    /// `HW_PARAMS`: choose, take a buffer, and go to `SETUP`.
    fn hw_params(&self, p: &mut HwParams, compat: bool, mem: &mut Mem<'_>) -> Result<(), i32> {
        let dir = self.0.dir;
        {
            let st = self.lock();
            match st.streams[dir].state {
                OPEN | SETUP | PREPARED => {}
                _ => return Err(EBADFD),
            }
        }
        p.rmask = u32::MAX;
        params::refine(&HARDWARE, p)?;
        params::choose(&HARDWARE, p)?;
        params::fixup(&HARDWARE, p);
        let format = p.value(FORMAT);
        let channels = p.value(CHANNELS);
        let sample_bytes = params::physical_width(format).ok_or(EINVAL)? as usize / 8;
        let frame_bytes = sample_bytes * channels as usize;
        let buffer_size = u64::from(p.value(BUFFER_SIZE));
        let bytes = buffer_size * frame_bytes as u64;
        let size = bytes.next_multiple_of(crate::vcpu::mem::PAGE_SIZE);
        let buf = FileObj::new(mem.gm().phys_arc(), mem.gm().allocator(), size, true);
        buf.set_origin(if dir == PLAYBACK {
            "/dev/snd/pcmC0D0p"
        } else {
            "/dev/snd/pcmC0D0c"
        });
        // Every page now, so the clock never has to find a frame.
        let silence = vec![convert::silence_byte(format); size as usize];
        buf.write(0, &silence, mem.memcg).map_err(|_| ENOMEM)?;
        let boundary = if compat {
            boundary32(buffer_size)
        } else {
            let mut b = buffer_size;
            while b * 2 <= i64::MAX as u64 - buffer_size {
                b *= 2;
            }
            b
        };
        let period_size = u64::from(p.value(PERIOD_SIZE));
        let rt = Runtime {
            access: p.value(ACCESS),
            format,
            channels,
            rate: p.value(RATE),
            period_size,
            buffer_size,
            sample_bytes,
            frame_bytes,
            buf,
            memcg: mem.memcg,
            boundary,
            tstamp_mode: 0,
            avail_min: period_size,
            start_threshold: 1,
            stop_threshold: buffer_size,
            silence_threshold: 0,
            silence_size: 0,
            period_step: 1,
            hw_ptr: 0,
            appl_ptr: 0,
            base_ns: 0,
            base_pos: 0,
            tstamp_ns: super::host_now(),
            trigger_ns: 0,
            avail_max: 0,
        };
        let mut st = self.sound().0.st.lock().unwrap();
        let s = &mut st.streams[dir];
        s.rt = Some(rt);
        s.state = SETUP;
        Ok(())
    }

    fn sw_params(
        &self,
        compat: bool,
        arg: u64,
        size: usize,
        mem: &mut Mem<'_>,
    ) -> Result<i64, i32> {
        let want = if compat { 104 } else { 136 };
        if size != want {
            return Err(ENOTTY);
        }
        let mut b = mem.read(arg, size)?;
        let w = word(compat);
        // tstamp_mode, period_step, sleep_min, then words: avail_min,
        // xfer_align, start, stop, silence threshold and size, boundary;
        // then proto and tstamp_type.
        let base = if compat { 12 } else { 16 };
        let word_at = |i: usize| base + i * w;
        let tstamp_mode = get(&b, 0, 4) as u32;
        let period_step = get(&b, 4, 4) as u32;
        let avail_min = get(&b, word_at(0), w);
        let start = get(&b, word_at(2), w);
        let stop = get(&b, word_at(3), w);
        let sil_thr = get(&b, word_at(4), w);
        let mut sil_size = get(&b, word_at(5), w);
        let proto_at = word_at(7);
        let proto = get(&b, proto_at, 4) as u32;
        let tstamp_type = get(&b, proto_at + 4, 4) as u32;
        let dir = self.0.dir;
        let mut st = self.lock();
        let s = &mut st.streams[dir];
        if s.state == OPEN {
            return Err(EBADFD);
        }
        let rt = s.rt.as_mut().ok_or(EBADFD)?;
        if tstamp_mode > 1 || (proto >= 0x0002_000c && tstamp_type > 2) || avail_min == 0 {
            return Err(EINVAL);
        }
        if sil_size >= rt.boundary {
            if sil_thr != 0 {
                return Err(EINVAL);
            }
            sil_size = rt.boundary;
        } else if sil_size > sil_thr || sil_thr > rt.buffer_size {
            return Err(EINVAL);
        }
        rt.tstamp_mode = tstamp_mode;
        rt.period_step = period_step;
        rt.avail_min = avail_min;
        rt.start_threshold = start;
        rt.stop_threshold = stop;
        rt.silence_threshold = sil_thr;
        rt.silence_size = sil_size;
        put(&mut b, word_at(6), rt.boundary, w);
        if proto >= 0x0002_000c {
            s.tstamp_type = tstamp_type;
        }
        drop(st);
        mem.write(arg, &b)?;
        Ok(0)
    }

    /// The stream brought up to date, for a call that only works on a
    /// running or ready one (`HWSYNC`, `DELAY`).
    fn hwsync(&self) -> Result<std::sync::MutexGuard<'_, State>, i32> {
        let st = self.lock();
        match st.streams[self.0.dir].state {
            DRAINING if self.0.dir == CAPTURE => Err(EBADFD),
            RUNNING | DRAINING | PREPARED | PAUSED => Ok(st),
            XRUN => Err(EPIPE),
            _ => Err(EBADFD),
        }
    }

    /// The same for `REWIND` and `FORWARD`.
    fn hwsync_any(&self) -> Result<std::sync::MutexGuard<'_, State>, i32> {
        let st = self.lock();
        match st.streams[self.0.dir].state {
            RUNNING | DRAINING | PREPARED | PAUSED => Ok(st),
            XRUN => Err(EPIPE),
            _ => Err(EBADFD),
        }
    }

    fn drain(&self) -> Result<i64, i32> {
        let now = super::host_now();
        let dir = self.0.dir;
        let mut st = self.lock();
        let s = &mut st.streams[dir];
        match s.state {
            OPEN => return Err(EBADFD),
            PAUSED => s.start(now),
            _ => {}
        }
        if dir == PLAYBACK {
            match s.state {
                PREPARED => {
                    let rt = s.rt.as_ref().ok_or(EBADFD)?;
                    if rt.hw_avail(dir) > 0 {
                        s.start(now);
                        s.state = DRAINING;
                    } else {
                        s.state = SETUP;
                    }
                }
                RUNNING => s.state = DRAINING,
                XRUN => s.state = SETUP,
                _ => {}
            }
        } else if s.state == RUNNING {
            let rt = s.rt.as_ref().ok_or(EBADFD)?;
            let next = if rt.avail(dir) > 0 { DRAINING } else { SETUP };
            s.stop(next, now);
        }
        if dir == PLAYBACK && s.state == DRAINING {
            drop(st);
            return Err(if self.nonblock() { EAGAIN } else { BLOCK });
        }
        drop(st);
        if dir == PLAYBACK {
            self.sound().set_playing(false);
        }
        Ok(0)
    }

    /// `STATUS`/`STATUS_EXT` in the layout `size` says.
    fn status(&self, compat: bool, size: usize) -> Result<Vec<u8>, i32> {
        // state, trigger, tstamp, appl, hw, delay, avail, avail_max,
        // overrange, suspended_state, audio_tstamp_data, audio_tstamp,
        // driver_tstamp, accuracy; pointer and time widths.
        let (o, pw, tw): ([usize; 14], usize, usize) = match (compat, size) {
            (false, 152) => (
                [0, 8, 24, 40, 48, 56, 64, 72, 80, 88, 92, 96, 112, 128],
                8,
                8,
            ),
            (true, 128) => (
                [0, 8, 24, 40, 44, 48, 52, 56, 60, 64, 68, 72, 88, 104],
                4,
                8,
            ),
            (true, 108) => ([0, 4, 12, 20, 24, 28, 32, 36, 40, 44, 48, 52, 60, 68], 4, 4),
            _ => return Err(ENOTTY),
        };
        let dir = self.0.dir;
        let mut st = self.lock();
        let sound = self.sound().clone();
        let s = &mut st.streams[dir];
        let mut b = vec![0u8; size];
        put(&mut b, o[0], u64::from(s.state), 4);
        let tstamp_type = s.tstamp_type;
        let state = s.state;
        let Some(rt) = &mut s.rt else { return Ok(b) };
        let clock = |t: u64| sound.guest_ns(t, tstamp_type);
        if rt.trigger_ns != 0 {
            put_ts(&mut b, o[1], clock(rt.trigger_ns), tw);
        }
        let running = state == RUNNING || (state == DRAINING && dir == PLAYBACK);
        if rt.tstamp_mode == 1 {
            let t = if running {
                rt.tstamp_ns
            } else {
                super::host_now()
            };
            put_ts(&mut b, o[2], clock(t), tw);
            put_ts(&mut b, o[11], audio_ns(rt), tw);
            put_ts(&mut b, o[12], clock(t), tw);
        }
        put(&mut b, o[3], rt.wrap(rt.appl_ptr), pw);
        put(&mut b, o[4], rt.wrap(rt.hw_ptr), pw);
        let delay: i64 = if !running {
            0
        } else if dir == PLAYBACK {
            rt.appl_ptr as i64 - rt.hw_ptr as i64
        } else {
            rt.hw_ptr.wrapping_sub(rt.appl_ptr) as i64
        };
        put(&mut b, o[5], delay as u64, pw);
        put(&mut b, o[6], rt.avail(dir), pw);
        put(&mut b, o[7], rt.avail_max, pw);
        rt.avail_max = 0;
        Ok(b)
    }

    fn sync_ptr(&self, compat: bool, arg: u64, size: usize, mem: &mut Mem<'_>) -> Result<i64, i32> {
        // flags; state, hw_ptr, tstamp, suspended_state, audio_tstamp;
        // appl_ptr, avail_min; pointer and time widths.
        let (o, pw, tw): ([usize; 8], usize, usize) = match (compat, size) {
            (false, 136) => ([0, 8, 16, 24, 40, 48, 72, 80], 8, 8),
            // A time64 32-bit task: the 64-bit record, but the control's
            // two words as 2.0.15 laid them out (packed).
            (true, 136) => ([0, 8, 16, 24, 40, 48, 72, 76], 4, 8),
            (true, 132) => ([0, 4, 12, 16, 24, 28, 68, 72], 4, 4),
            _ => return Err(ENOTTY),
        };
        let mut b = mem.read(arg, size)?;
        let flags = get(&b, o[0], 4);
        let dir = self.0.dir;
        let mut st = self.lock();
        let sound = self.sound().clone();
        let s = &mut st.streams[dir];
        if flags & 1 != 0 {
            match s.state {
                DRAINING if dir == CAPTURE => return Err(EBADFD),
                RUNNING | DRAINING | PREPARED | PAUSED => {}
                XRUN => return Err(EPIPE),
                _ => return Err(EBADFD),
            }
        }
        let state = s.state;
        let tstamp_type = s.tstamp_type;
        let Some(rt) = &mut s.rt else {
            // Not set up yet (alsa-lib syncs as it opens): the state, and
            // pointers at zero.
            drop(st);
            let mut z = vec![0u8; size];
            z[..4].copy_from_slice(&b[..4]);
            put(&mut z, o[1], u64::from(state), 4);
            mem.write(arg, &z)?;
            return Ok(0);
        };
        if flags & 2 == 0 {
            // The pointer is the guest's to set, within what it can have
            // written or read: no further than a full buffer ahead of
            // the hardware when playing, than the hardware when
            // recording. (A guest that kept stepping it half a boundary
            // on ran it past what the positions are counted in.)
            let user = get(&b, o[6], pw);
            let ahead = if dir == PLAYBACK { rt.buffer_size } else { 0 };
            rt.appl_ptr = rt
                .unwrap(user, rt.appl_ptr)
                .min(rt.hw_ptr.saturating_add(ahead));
        }
        if flags & 4 == 0 {
            rt.avail_min = get(&b, o[7], pw).max(1);
        }
        put(&mut b, o[6], rt.wrap(rt.appl_ptr), pw);
        put(&mut b, o[7], rt.avail_min, pw);
        put(&mut b, o[1], u64::from(state), 4);
        put(&mut b, o[2], rt.wrap(rt.hw_ptr), pw);
        put_ts(&mut b, o[3], sound.guest_ns(rt.tstamp_ns, tstamp_type), tw);
        put(&mut b, o[4], 0, 4);
        put_ts(&mut b, o[5], audio_ns(rt), tw);
        drop(st);
        mem.write(arg, &b)?;
        Ok(0)
    }
}

/// The audio timestamp: the hardware pointer as time.
fn audio_ns(rt: &Runtime) -> u64 {
    (u128::from(rt.hw_ptr) * 1_000_000_000 / u128::from(rt.rate.max(1))) as u64
}

/// The kernel's `recalculate_boundary`: the largest power-of-two multiple
/// of the buffer a 32-bit task's pointers hold.
fn boundary32(buffer_size: u64) -> u64 {
    let border = 0x7fff_ffff_u64.saturating_sub(buffer_size);
    if buffer_size == 0 || buffer_size > border {
        return buffer_size.max(1);
    }
    let order = border.ilog2() - buffer_size.ilog2();
    let b = buffer_size << order;
    if b <= border { b } else { b / 2 }
}

/// Where a transfer's frames are in the caller's memory.
enum Xfer {
    /// Interleaved, from this address.
    Interleaved(u64),
    /// One run per channel (a null one skips its channel).
    Split(Vec<u64>),
}

/// The caller's memory (writable but for `write(2)`'s) and memory cgroup.
pub(super) struct Mem<'a> {
    pub mem: MemRef<'a>,
    pub memcg: u16,
}

pub(super) enum MemRef<'a> {
    Ro(&'a GuestMemory),
    Rw(&'a mut GuestMemory),
}

impl Mem<'_> {
    pub(super) fn gm(&self) -> &GuestMemory {
        match &self.mem {
            MemRef::Ro(m) => m,
            MemRef::Rw(m) => m,
        }
    }

    pub(super) fn read(&self, addr: u64, len: usize) -> Result<Vec<u8>, i32> {
        self.gm().read_vec(addr, len).map_err(|_| EFAULT)
    }

    pub(super) fn read_u32(&self, addr: u64) -> Result<u32, i32> {
        self.gm().read_u32(addr).map_err(|_| EFAULT)
    }

    pub(super) fn write(&mut self, addr: u64, b: &[u8]) -> Result<(), i32> {
        match &mut self.mem {
            MemRef::Rw(m) => m.write(addr, b).map_err(|_| EFAULT),
            MemRef::Ro(_) => Err(EFAULT),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_32_bit_boundary_is_the_kernel_s() {
        assert_eq!(boundary32(4096), 0x4000_0000);
        assert_eq!(boundary32(6000), 6000 << 18);
        assert!(boundary32(6000) <= 0x7fff_ffff - 6000);
    }
}
