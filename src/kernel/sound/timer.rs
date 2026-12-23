//! `/dev/snd/timer` (116:33), as far as the PCM streams' own timers go:
//! what alsa-lib's `hw` plugin opens for "period events" (an application
//! woken at every period whatever its `avail_min`, as PulseAudio asks when
//! it schedules by periods, which it does in a VM). A file selects the
//! timer of a substream (`SNDRV_TIMER_CLASS_PCM`, card 0, device 0,
//! subdevice `stream`), starts it, and reads a tick (`struct
//! snd_timer_tread`, or `snd_timer_read` without `TREAD`) for each period
//! the stream's hardware pointer passes (`sound/core/timer.c`). The global
//! timers aren't there: selecting one is `ENODEV`.

#![allow(clippy::match_same_arms)] // ioctl tables: one arm per request

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use super::Sound;
use super::pcm::{self, Mem};

const ENODEV: i32 = 19;
const EAGAIN: i32 = 11;
const EINVAL: i32 = 22;
const ENOTTY: i32 = 25;
const EBADFD: i32 = 77;

/// `SNDRV_TIMER_VERSION`, 2.0.8.
const TIMER_VERSION: u32 = 0x0002_0008;
/// `SNDRV_TIMER_CLASS_PCM`.
const CLASS_PCM: i32 = 3;
/// `SNDRV_TIMER_EVENT_TICK`.
const EVENT_TICK: u32 = 1;

/// How reads come.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Format {
    /// `struct snd_timer_read`: resolution and ticks.
    Plain,
    /// `struct snd_timer_tread` with a 32-bit `time_t` (16 bytes).
    Tread32,
    /// The same with a 64-bit one (32 bytes).
    Tread64,
}

#[derive(Debug)]
struct TimerState {
    /// The stream whose timer it is.
    stream: Option<usize>,
    running: bool,
    format: Format,
    /// Periods to a tick, and periods since the last one.
    ticks: u32,
    pending: u32,
    filter: u32,
    /// Ticks not read yet: (guest monotonic time, count).
    queue: VecDeque<(u64, u32)>,
    /// A tick's length in nanoseconds (the stream's period).
    resolution: u32,
    lost: u32,
}

#[derive(Debug)]
pub(super) struct TimerInner {
    sound: Sound,
    st: Mutex<TimerState>,
    nonblock: AtomicBool,
}

/// A descriptor on `/dev/snd/timer`.
#[derive(Debug, Clone)]
pub struct TimerFile(Arc<TimerInner>);

impl TimerInner {
    /// Stream `stream` passed `periods` period boundaries at guest time
    /// `ns`, each of `resolution` nanoseconds; whether a tick was queued.
    pub(super) fn periods(&self, stream: usize, periods: u64, ns: u64, resolution: u32) -> bool {
        let mut t = self.st.lock().unwrap();
        if t.stream != Some(stream) || !t.running {
            return false;
        }
        t.resolution = resolution;
        let total = u64::from(t.pending) + periods;
        let ticks = (total / u64::from(t.ticks.max(1))) as u32;
        t.pending = (total % u64::from(t.ticks.max(1))) as u32;
        if ticks == 0 || (t.filter & (1 << EVENT_TICK) == 0 && t.format != Format::Plain) {
            return false;
        }
        // A tick nobody read yet takes the new ones (as the kernel merges
        // them), and the queue has a bound.
        if let Some(last) = t.queue.back_mut() {
            last.1 += ticks;
            last.0 = ns;
        } else if t.queue.len() < 128 {
            t.queue.push_back((ns, ticks));
        } else {
            t.lost += ticks;
        }
        true
    }
}

impl Sound {
    /// Open the timer device.
    pub(super) fn open_timer(&self) -> TimerFile {
        let inner = Arc::new(TimerInner {
            sound: self.clone(),
            st: Mutex::new(TimerState {
                stream: None,
                running: false,
                format: Format::Plain,
                ticks: 1,
                pending: 0,
                filter: u32::MAX,
                queue: VecDeque::new(),
                resolution: 0,
                lost: 0,
            }),
            nonblock: AtomicBool::new(false),
        });
        let mut st = self.0.st.lock().unwrap();
        st.timers.retain(|w| w.strong_count() > 0);
        st.timers.push(Arc::downgrade(&inner));
        TimerFile(inner)
    }
}

fn put(b: &mut [u8], off: usize, v: u64, width: usize) {
    b[off..off + width].copy_from_slice(&v.to_le_bytes()[..width]);
}

fn get(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}

impl TimerFile {
    /// Whether `other` is the same open file.
    pub(super) fn same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    /// As a snapshot records it.
    pub(super) fn image(&self) -> crate::snapshot::image::SndTimerImage {
        let t = self.0.st.lock().unwrap();
        crate::snapshot::image::SndTimerImage {
            stream: t.stream.map(|s| s as u32),
            running: t.running,
            format: match t.format {
                Format::Plain => 0,
                Format::Tread32 => 1,
                Format::Tread64 => 2,
            },
            ticks: t.ticks,
            pending: t.pending,
            filter: t.filter,
            queue: t.queue.iter().copied().collect(),
            resolution: t.resolution,
            lost: t.lost,
            nonblock: self.nonblock(),
        }
    }

    /// The open file a snapshot recorded, on the restored card `sound`.
    pub(super) fn restored(
        sound: &Sound,
        i: &crate::snapshot::image::SndTimerImage,
    ) -> Result<Self, String> {
        let format = match i.format {
            0 => Format::Plain,
            1 => Format::Tread32,
            2 => Format::Tread64,
            f => return Err(format!("a sound timer read format {f}")),
        };
        if i.stream.is_some_and(|s| s > 1) || i.ticks == 0 || i.queue.len() > 128 {
            return Err("a sound timer of no stream, or with no period".into());
        }
        let file = sound.open_timer();
        *file.0.st.lock().unwrap() = TimerState {
            stream: i.stream.map(|s| s as usize),
            running: i.running,
            format,
            ticks: i.ticks,
            pending: i.pending,
            filter: i.filter,
            queue: i.queue.iter().copied().collect(),
            resolution: i.resolution,
            lost: i.lost,
        };
        file.set_nonblock(i.nonblock);
        Ok(file)
    }

    pub(super) fn set_nonblock(&self, nb: bool) {
        self.0.nonblock.store(nb, Ordering::Relaxed);
    }

    pub(super) fn nonblock(&self) -> bool {
        self.0.nonblock.load(Ordering::Relaxed)
    }

    /// `poll`: readable with ticks waiting.
    pub(super) fn poll(&self) -> u32 {
        if self.0.st.lock().unwrap().queue.is_empty() {
            0
        } else {
            0x1 | 0x40
        }
    }

    /// `read`: whole events; `pcm::BLOCK` to wait.
    pub(super) fn read(&self, count: u64) -> Result<Vec<u8>, i32> {
        let mut t = self.0.st.lock().unwrap();
        let unit = match t.format {
            Format::Plain => 8,
            Format::Tread32 => 16,
            Format::Tread64 => 32,
        };
        if count < unit {
            return Err(EINVAL);
        }
        if t.queue.is_empty() {
            return Err(if self.nonblock() { EAGAIN } else { pcm::BLOCK });
        }
        let mut out = Vec::new();
        while out.len() as u64 + unit <= count {
            let Some((ns, ticks)) = t.queue.pop_front() else {
                break;
            };
            let mut ev = vec![0u8; unit as usize];
            let (sec, nsec) = (ns / 1_000_000_000, ns % 1_000_000_000);
            match t.format {
                Format::Plain => {
                    put(&mut ev, 0, u64::from(t.resolution), 4);
                    put(&mut ev, 4, u64::from(ticks), 4);
                }
                Format::Tread32 => {
                    put(&mut ev, 0, u64::from(EVENT_TICK), 4);
                    put(&mut ev, 4, sec, 4);
                    put(&mut ev, 8, nsec, 4);
                    put(&mut ev, 12, u64::from(ticks), 4);
                }
                Format::Tread64 => {
                    put(&mut ev, 0, u64::from(EVENT_TICK), 4);
                    put(&mut ev, 8, sec, 8);
                    put(&mut ev, 16, nsec, 8);
                    put(&mut ev, 24, u64::from(ticks), 4);
                }
            }
            out.extend_from_slice(&ev);
        }
        Ok(out)
    }

    /// The timer ioctls (`'T'`).
    pub(super) fn ioctl(
        &self,
        compat: bool,
        req: u32,
        arg: u64,
        mem: &mut Mem<'_>,
    ) -> Result<i64, i32> {
        let nr = req & 0xff;
        let size = ((req >> 16) & 0x3fff) as usize;
        let w = if compat { 4 } else { 8 };
        match nr {
            // PVERSION
            0x00 => mem.write(arg, &TIMER_VERSION.to_le_bytes()).map(|()| 0),
            // NEXT_DEVICE: the PCM timers aren't listed (as on Linux,
            // where the walk covers global and card timers); none of those.
            0x01 => {
                let mut b = mem.read(arg, 20)?;
                b[..4].copy_from_slice(&(-1i32).to_le_bytes());
                mem.write(arg, &b).map(|()| 0)
            }
            // TREAD_OLD: the task's own `time_t`; TREAD64.
            0x02 | 0xa4 => {
                let on = mem.read_u32(arg)? != 0;
                let mut t = self.0.st.lock().unwrap();
                t.format = match (on, nr, compat) {
                    (false, ..) => Format::Plain,
                    (true, 0x02, true) => Format::Tread32,
                    _ => Format::Tread64,
                };
                t.queue.clear();
                Ok(0)
            }
            // SELECT
            0x10 => {
                let b = mem.read(arg, 20)?;
                let id = [0, 4, 8, 12, 16].map(|o| get(&b, o) as i32);
                if id[0] != CLASS_PCM || id[2] != 0 || id[3] != 0 || !(0..=1).contains(&id[4]) {
                    return Err(ENODEV);
                }
                let mut t = self.0.st.lock().unwrap();
                t.stream = Some(id[4] as usize & 1);
                t.running = false;
                t.queue.clear();
                Ok(0)
            }
            // INFO
            0x11 => {
                let t = self.0.st.lock().unwrap();
                let Some(stream) = t.stream else {
                    return Err(EBADFD);
                };
                drop(t);
                let mut b = vec![0u8; if compat { 224 } else { 232 }];
                put(&mut b, 4, 0, 4); // card 0
                let id = b"PCM timer";
                b[8..8 + id.len()].copy_from_slice(id);
                let name = format!("nixvm PCM {}", ["playback", "capture"][stream]);
                b[72..72 + name.len()].copy_from_slice(name.as_bytes());
                put(&mut b, 152 + w, u64::from(self.resolution(stream)), w);
                mem.write(arg, &b).map(|()| 0)
            }
            // PARAMS
            0x12 => {
                let b = mem.read(arg, 80)?;
                let mut t = self.0.st.lock().unwrap();
                if t.stream.is_none() {
                    return Err(EBADFD);
                }
                let ticks = get(&b, 4);
                if ticks == 0 {
                    return Err(EINVAL);
                }
                t.ticks = ticks;
                t.filter = get(&b, 16);
                t.queue.clear();
                Ok(0)
            }
            // STATUS, in the task's layout.
            0x14 => {
                let tw = match (compat, size) {
                    (_, 96) => 8,
                    (true, 88) => 4,
                    _ => return Err(ENOTTY),
                };
                let t = self.0.st.lock().unwrap();
                let Some(stream) = t.stream else {
                    return Err(EBADFD);
                };
                let (queue, lost) = (t.queue.len() as u64, u64::from(t.lost));
                drop(t);
                let mut b = vec![0u8; size];
                let now = self.0.sound.guest_ns(super::host_now(), 1);
                put(&mut b, 0, now / 1_000_000_000, tw);
                put(&mut b, tw, now % 1_000_000_000, tw);
                put(&mut b, 2 * tw, u64::from(self.resolution(stream)), 4);
                put(&mut b, 2 * tw + 4, lost, 4);
                put(&mut b, 2 * tw + 12, queue, 4);
                mem.write(arg, &b).map(|()| 0)
            }
            // START, CONTINUE; STOP, PAUSE.
            0xa0..=0xa3 => {
                let mut t = self.0.st.lock().unwrap();
                if t.stream.is_none() {
                    return Err(EBADFD);
                }
                t.running = matches!(nr, 0xa0 | 0xa2);
                if nr == 0xa0 {
                    t.pending = 0;
                }
                Ok(0)
            }
            // GINFO, GPARAMS, GSTATUS: no global timers.
            0x03..=0x05 => Err(ENODEV),
            _ => Err(ENOTTY),
        }
    }

    /// The period of stream `stream` in nanoseconds (0 if it has none).
    fn resolution(&self, stream: usize) -> u32 {
        let st = self.0.sound.0.st.lock().unwrap();
        st.streams[stream].rt.as_ref().map_or(0, |rt| {
            (u128::from(rt.period_size) * 1_000_000_000 / u128::from(rt.rate.max(1))) as u32
        })
    }
}
