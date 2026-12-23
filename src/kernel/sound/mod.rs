//! Sound: an ALSA card the guest plays to and records from, heard and fed
//! through the console ([`crate::console::AudioOut`], [`AudioIn`]).
//!
//! Card 0 ("nixvm") has a control device and one PCM device with a
//! playback and a capture substream, as the kernel's ALSA core presents
//! them to alsa-lib's `hw` plugin (and so to `aplay`, `amixer` and
//! PulseAudio):
//!
//! * `/dev/snd/controlC0` (116:0, the `ctl` module): card info, the PCM
//!   device, a Master playback volume and switch and a Capture volume and
//!   switch;
//! * `/dev/snd/pcmC0D0p` (116:16) and `pcmC0D0c` (116:24, `pcm`): the
//!   streams, refined (`HW_REFINE`) exactly as Linux does it ([`params`]):
//!   8-bit, 16-bit, 24-bit, 32-bit and float samples, one to eight
//!   channels, any rate from 8 to 192 kHz, read/write or mmap,
//!   interleaved or not;
//! * `/dev/snd/timer` (116:33, `timer`): the streams' period timers, which
//!   alsa-lib's period events tick on (PulseAudio asks for them in a VM);
//! * what finds them: `/proc/asound` (`cards`, `devices`, `pcm`,
//!   `version`, `card0/…`), sysfs (`/sys/class/sound/{card0,controlC0,
//!   pcmC0D0p,pcmC0D0c,timer}`, the card under a platform device,
//!   `/sys/dev/char/116:*`) and udev's database (`/run/udev/data/c116:*`,
//!   `+sound:card0` with `SOUND_INITIALIZED`).
//!
//! What plays reaches the console at the stream's own rate, 16-bit, mono
//! or stereo (more channels folded into two): the device doesn't resample
//! — a frontend converts if it must (the VNC server does, to what its
//! viewer asked for). The console keeps the latest half second; nothing
//! has to read it. Capture takes what the console sends in the capture
//! stream's rate and one or two channels ([`AudioIn::format`]), and
//! records silence when nothing comes.
//!
//! The global timers and the sequencer aren't there: the `hw` plugin
//! doesn't need them (alsa-lib's `dmix`, which takes a global timer, isn't
//! this card's default: an unknown driver's `default` is `plughw`).

pub mod params;

mod convert;
mod ctl;
mod nodes;
mod pcm;
pub(in crate::kernel) mod snapshot;
mod timer;

use std::collections::VecDeque;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

pub use ctl::CtlFile;
pub use pcm::PcmFile;
pub use timer::TimerFile;

use super::{Errno, Kernel, Service, ServiceCtx, err};
use crate::console::{AudioFormat, AudioIn, AudioOut};
use crate::fs::{Attrs, NodeKind};
use crate::vcpu::GuestMemory;
use crate::vcpu::filemap::FileObj;

/// The card's names, as `CARD_INFO` and `/proc/asound` give them.
const CARD_ID: &str = "nixvm";
const DRIVER: &str = "nixvm";
const CARD_NAME: &str = "nixvm";
const CARD_LONGNAME: &str = "nixvm virtual sound card";
const MIXER_NAME: &str = "nixvm mixer";

/// `CONFIG_SND_MAJOR`, and the static minors of card 0's devices.
pub const SOUND_MAJOR: u64 = 116;
const CONTROL_MINOR: u64 = 0;
const PLAYBACK_MINOR: u64 = 16;
const CAPTURE_MINOR: u64 = 24;
const TIMER_MINOR: u64 = 33;

/// The device nodes.
pub const CONTROL_NODE: &str = "/dev/snd/controlC0";
pub const PLAYBACK_NODE: &str = "/dev/snd/pcmC0D0p";
pub const CAPTURE_NODE: &str = "/dev/snd/pcmC0D0c";
pub const TIMER_NODE: &str = "/dev/snd/timer";

/// How much sound the console keeps either way, in milliseconds.
const KEEP_MS: usize = 500;

/// The host's monotonic clock, in nanoseconds.
fn host_now() -> u64 {
    CLOCK_BASE
        .saturating_add(u64::try_from(crate::clock::now_monotonic().as_nanos()).unwrap_or(u64::MAX))
}

/// Where the card's host times start: far enough from zero that a stream
/// restored from a snapshot can have been started before this host's own
/// clock began.
const CLOCK_BASE: u64 = 1 << 60;

/// The streams and the mixer.
#[derive(Debug, Default)]
struct State {
    /// Playback, then capture.
    streams: [pcm::Stream; 2],
    mixer: ctl::Mixer,
    /// Control files, for their events.
    ctls: Vec<Weak<ctl::CtlInner>>,
    /// Timer files, for their ticks.
    timers: Vec<Weak<timer::TimerInner>>,
}

/// Sound on its way between the device and the console.
#[derive(Debug, Default)]
struct Ring {
    format: Option<AudioFormat>,
    data: VecDeque<u8>,
    /// Playback only: whether a stream is playing.
    playing: bool,
}

impl Ring {
    /// Add `bytes` in `format`, keeping the latest [`KEEP_MS`]; how many
    /// bytes went in.
    fn push(&mut self, format: AudioFormat, bytes: &[u8]) -> usize {
        if self.format != Some(format) {
            self.data.clear();
            self.format = Some(format);
        }
        let frame = usize::from(format.channels.max(1)) * 2;
        let bytes = &bytes[..bytes.len() / frame * frame];
        self.data.extend(bytes);
        let max = (format.rate as usize * KEEP_MS / 1000).max(1) * frame;
        if self.data.len() > max {
            let drop = (self.data.len() - max).div_ceil(frame) * frame;
            self.data.drain(..drop.min(self.data.len()));
        }
        bytes.len()
    }
}

struct Inner {
    st: Mutex<State>,
    /// What played, for the console.
    out: Mutex<Ring>,
    /// What the console sent, for capture.
    inp: Mutex<Ring>,
    clock_off: AtomicI64,
    wake: Mutex<Option<Arc<AtomicU64>>>,
    next_id: AtomicU64,
}

/// The sound card: what the guest opens in `/dev/snd`, and the console's
/// [`AudioOut`] and [`AudioIn`]. Cheap to clone.
#[derive(Clone)]
pub struct Sound(Arc<Inner>);

impl std::fmt::Debug for Sound {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Sound").finish_non_exhaustive()
    }
}

impl Default for Sound {
    fn default() -> Self {
        Self::new()
    }
}

impl Sound {
    /// A sound card, attached to no machine yet.
    #[must_use]
    pub fn new() -> Self {
        Self(Arc::new(Inner {
            st: Mutex::new(State::default()),
            out: Mutex::new(Ring::default()),
            inp: Mutex::new(Ring::default()),
            clock_off: AtomicI64::new(-(CLOCK_BASE as i64)),
            wake: Mutex::new(None),
            next_id: AtomicU64::new(1),
        }))
    }

    /// The card as a frontend sees it: what plays, and where to send what
    /// it records. (`Console::audio_out` and `audio_in`.)
    #[must_use]
    pub fn audio_out(&self) -> Arc<dyn AudioOut> {
        Arc::new(self.clone())
    }

    /// See [`Self::audio_out`].
    #[must_use]
    pub fn audio_in(&self) -> Arc<dyn AudioIn> {
        Arc::new(self.clone())
    }

    fn next_id(&self) -> u64 {
        self.0.next_id.fetch_add(1, Ordering::Relaxed)
    }

    /// Wake the guest's waiters.
    fn wake(&self) {
        if let Some(w) = &*self.0.wake.lock().unwrap() {
            w.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Host time `host_ns` on the guest's clock: realtime for
    /// `tstamp_type` 0, else monotonic.
    fn guest_ns(&self, host_ns: u64, tstamp_type: u32) -> u64 {
        if tstamp_type == 0 {
            let ago = host_now().saturating_sub(host_ns);
            u64::try_from(crate::clock::now_unix().as_nanos())
                .unwrap_or(u64::MAX)
                .saturating_sub(ago)
        } else {
            host_ns.saturating_add_signed(self.0.clock_off.load(Ordering::Relaxed))
        }
    }

    /// The card's host time at which the guest's monotonic clock reads
    /// `guest_ns` (what [`Self::guest_ns`] turns back).
    fn host_ns(&self, guest_ns: u64) -> u64 {
        guest_ns.saturating_add_signed(self.0.clock_off.load(Ordering::Relaxed).saturating_neg())
    }

    /// Frames that played, for the console.
    fn played(&self, format: AudioFormat, bytes: &[u8]) {
        self.0.out.lock().unwrap().push(format, bytes);
    }

    /// `frames` frames of what the console sent for capture in `format`,
    /// after the `skip` before them that nobody wants, silence where it
    /// sent nothing.
    fn recorded(&self, format: AudioFormat, skip: u64, frames: usize) -> Vec<i16> {
        let n = frames * usize::from(format.channels);
        let mut out = vec![0i16; n];
        let mut q = self.0.inp.lock().unwrap();
        if q.format == Some(format) {
            // What came before the frames wanted is dropped where it is.
            let gone = skip
                .saturating_mul(2 * u64::from(format.channels))
                .min(q.data.len() as u64);
            q.data.drain(..gone as usize);
            let have = (q.data.len() / 2).min(n);
            for s in out.iter_mut().take(have) {
                let lo = q.data.pop_front().unwrap_or(0);
                let hi = q.data.pop_front().unwrap_or(0);
                *s = i16::from_le_bytes([lo, hi]);
            }
        }
        out
    }

    fn set_playing(&self, on: bool) {
        self.0.out.lock().unwrap().playing = on;
    }

    /// The scheduler's turn: move the running streams along, and wake the
    /// guest if a waiter may go on.
    fn tick(&self) {
        let now = host_now();
        let mut st = self.0.st.lock().unwrap();
        let mut wake = false;
        for dir in [pcm::PLAYBACK, pcm::CAPTURE] {
            wake |= st.advance(self, dir, now);
            let s = &mut st.streams[dir];
            let ready = s.ready(dir);
            if s.state != s.seen_state || (ready && !s.seen_ready) {
                wake = true;
            }
            s.seen_state = s.state;
            s.seen_ready = ready;
        }
        let playing = matches!(
            st.streams[pcm::PLAYBACK].state,
            pcm::RUNNING | pcm::DRAINING | pcm::PAUSED
        );
        drop(st);
        self.set_playing(playing);
        if wake {
            self.wake();
        }
    }
}

impl AudioOut for Sound {
    fn format(&self) -> Option<AudioFormat> {
        let out = self.0.out.lock().unwrap();
        if out.playing || !out.data.is_empty() {
            out.format
        } else {
            None
        }
    }

    fn read(&self, buf: &mut [u8]) -> usize {
        let mut out = self.0.out.lock().unwrap();
        let frame = out.format.map_or(2, |f| usize::from(f.channels.max(1)) * 2);
        let n = buf.len().min(out.data.len()) / frame * frame;
        for (d, s) in buf.iter_mut().zip(out.data.drain(..n)) {
            *d = s;
        }
        n
    }
}

impl AudioIn for Sound {
    fn format(&self) -> Option<AudioFormat> {
        let st = self.0.st.lock().unwrap();
        st.streams[pcm::CAPTURE]
            .rt
            .as_ref()
            .map(pcm::Runtime::console_format)
    }

    fn write(&self, data: &[u8]) -> usize {
        let Some(format) = AudioIn::format(self) else {
            return 0;
        };
        self.0.inp.lock().unwrap().push(format, data)
    }
}

/// A descriptor on one of the sound devices.
#[derive(Debug, Clone)]
pub enum SndFile {
    /// `/dev/snd/controlC0`.
    Ctl(CtlFile),
    /// `/dev/snd/pcmC0D0p` or `pcmC0D0c`.
    Pcm(PcmFile),
    /// `/dev/snd/timer`.
    Timer(TimerFile),
}

/// A result as the syscall returns it (waiting if it says so).
fn ret(cx: &mut ServiceCtx, r: Result<i64, i32>) -> i64 {
    match r {
        Ok(v) => v,
        Err(pcm::BLOCK) => {
            cx.block = true;
            0
        }
        Err(e) => -i64::from(e),
    }
}

impl SndFile {
    fn compat(cx: &ServiceCtx) -> bool {
        cx.ia32 || cx.arm32
    }

    /// `read`: control events, or captured frames.
    pub(super) fn read(
        &self,
        cx: &mut ServiceCtx,
        buf: u64,
        count: u64,
        mem: &mut GuestMemory,
    ) -> i64 {
        let r = match self {
            Self::Ctl(f) => f.read(count).and_then(|ev| {
                mem.write(buf, &ev)
                    .map(|()| ev.len() as i64)
                    .map_err(|_| 14)
            }),
            Self::Timer(f) => f.read(count).and_then(|ev| {
                mem.write(buf, &ev)
                    .map(|()| ev.len() as i64)
                    .map_err(|_| 14)
            }),
            Self::Pcm(f) => {
                let mut m = pcm::Mem {
                    mem: pcm::MemRef::Rw(mem),
                    memcg: cx.cur.memcg,
                };
                f.rw(false, buf, count, &mut m).map(|n| n as i64)
            }
        };
        ret(cx, r)
    }

    /// `write`: frames to play.
    pub(super) fn write(
        &self,
        cx: &mut ServiceCtx,
        buf: u64,
        count: u64,
        mem: &GuestMemory,
    ) -> i64 {
        let r = match self {
            Self::Ctl(_) | Self::Timer(_) => Err(22),
            Self::Pcm(f) => {
                let mut m = pcm::Mem {
                    mem: pcm::MemRef::Ro(mem),
                    memcg: cx.cur.memcg,
                };
                f.rw(true, buf, count, &mut m).map(|n| n as i64)
            }
        };
        ret(cx, r)
    }

    /// `ioctl`.
    pub(super) fn ioctl(
        &self,
        cx: &mut ServiceCtx,
        req: u32,
        arg: u64,
        mem: &mut GuestMemory,
    ) -> i64 {
        let compat = Self::compat(cx);
        let mut m = pcm::Mem {
            mem: pcm::MemRef::Rw(mem),
            memcg: cx.cur.memcg,
        };
        let r = match self {
            Self::Ctl(f) => f.ioctl(compat, req, arg, &mut m),
            Self::Pcm(f) => f.ioctl(compat, req, arg, &mut m),
            Self::Timer(f) => f.ioctl(compat, req, arg, &mut m),
        };
        ret(cx, r)
    }

    /// Whether `req` is the device's own.
    pub(super) fn owns_ioctl(&self, req: u32) -> bool {
        let ty = (req >> 8) & 0xff;
        match self {
            Self::Ctl(_) => ty == u32::from(b'U'),
            Self::Pcm(_) => ty == u32::from(b'A'),
            Self::Timer(_) => ty == u32::from(b'T'),
        }
    }

    /// `poll` readiness.
    pub(super) fn poll(&self) -> u32 {
        match self {
            Self::Ctl(f) => f.poll(),
            Self::Pcm(f) => f.poll(),
            Self::Timer(f) => f.poll(),
        }
    }

    pub(super) fn set_nonblock(&self, nb: bool) {
        match self {
            Self::Ctl(f) => f.set_nonblock(nb),
            Self::Pcm(f) => f.set_nonblock(nb),
            Self::Timer(f) => f.set_nonblock(nb),
        }
    }

    pub(super) fn nonblock(&self) -> bool {
        match self {
            Self::Ctl(f) => f.nonblock(),
            Self::Pcm(f) => f.nonblock(),
            Self::Timer(f) => f.nonblock(),
        }
    }

    /// A PCM's data buffer, for `mmap`.
    pub(super) fn mapping(&self, offset: u64, len: u64) -> Option<(Arc<FileObj>, u64)> {
        match self {
            Self::Ctl(_) | Self::Timer(_) => None,
            Self::Pcm(f) => f.mapping(offset, len),
        }
    }

    fn minor(&self) -> u64 {
        match self {
            Self::Ctl(_) => CONTROL_MINOR,
            Self::Pcm(f) if f.dir() == pcm::PLAYBACK => PLAYBACK_MINOR,
            Self::Pcm(_) => CAPTURE_MINOR,
            Self::Timer(_) => TIMER_MINOR,
        }
    }

    /// What `/proc/<pid>/fd/N` shows.
    pub(super) fn path(&self) -> String {
        match self {
            Self::Ctl(_) => CONTROL_NODE.into(),
            Self::Pcm(f) if f.dir() == pcm::PLAYBACK => PLAYBACK_NODE.into(),
            Self::Pcm(_) => CAPTURE_NODE.into(),
            Self::Timer(_) => TIMER_NODE.into(),
        }
    }

    /// `fstat`.
    pub(super) fn attrs(&self) -> Attrs {
        let minor = self.minor();
        Attrs {
            kind: NodeKind::CharDevice,
            size: 0,
            mode: 0o020_660,
            uid: 0,
            gid: 0,
            inode: 0x4456_f300 + minor,
            nlink: 1,
            rdev: makedev(SOUND_MAJOR, minor),
            dev: 6,
            blocks: None,
            ..Attrs::synthetic()
        }
    }
}

/// `makedev`, as glibc encodes it.
const fn makedev(major: u64, minor: u64) -> u64 {
    ((major & 0xfff) << 8) | (minor & 0xff) | ((minor & !0xff) << 12)
}

/// The sound card's turn between slices: it moves the running streams
/// along on the clock (and being installed keeps the scheduler looking
/// every millisecond, so they keep time while the guest waits).
pub(in crate::kernel) struct SoundService(Sound);

impl Service for SoundService {
    fn snapshot_service(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn service(&mut self, _kernel: &Kernel) {
        self.0.tick();
    }
}

impl Kernel {
    /// Give the guest the sound card `sound`: `/dev/snd/*` open to it from
    /// now on, and what finds them is in place (see the module docs).
    ///
    /// # Errors
    /// `EBUSY` if a sound card is already attached.
    pub fn attach_sound(&self, sound: &Sound) -> Result<(), i64> {
        self.attach_sound_as(sound, false)
    }

    /// [`Self::attach_sound`]; `restored` for a machine made from a
    /// snapshot, whose filesystems already hold what attaching leaves in
    /// `/run/udev` (or lack what the guest removed there).
    pub(in crate::kernel) fn attach_sound_as(
        &self,
        sound: &Sound,
        restored: bool,
    ) -> Result<(), i64> {
        self.sound
            .set(sound.clone())
            .map_err(|_| err(Errno::EBUSY))?;
        sound.0.clock_off.store(
            self.mono.offset_ns().saturating_sub(CLOCK_BASE as i64),
            Ordering::Relaxed,
        );
        *sound.0.wake.lock().unwrap() = Some(Arc::clone(&self.io_events));
        self.sound_nodes(sound, !restored);
        self.add_service(Box::new(SoundService(sound.clone())));
        Ok(())
    }

    /// The attached sound card, if any.
    #[must_use]
    pub fn sound(&self) -> Option<&Sound> {
        self.sound.get()
    }

    /// Open `abs` if it is a sound device node.
    pub(super) fn open_sound_device(
        &self,
        cx: &mut ServiceCtx,
        abs: &str,
        flags: u64,
    ) -> Option<i64> {
        const O_CLOEXEC: u64 = 0o2_000_000;
        const O_NONBLOCK: u64 = 0o4000;
        let sound = self.sound.get()?;
        let file = match abs {
            CONTROL_NODE => SndFile::Ctl(sound.open_ctl()),
            TIMER_NODE => SndFile::Timer(sound.open_timer()),
            PLAYBACK_NODE | CAPTURE_NODE => {
                let dir = if abs == PLAYBACK_NODE {
                    pcm::PLAYBACK
                } else {
                    pcm::CAPTURE
                };
                match sound.open_pcm(dir) {
                    Ok(f) => SndFile::Pcm(f),
                    Err(e) => return Some(-i64::from(e)),
                }
            }
            _ => return None,
        };
        file.set_nonblock(flags & O_NONBLOCK != 0);
        let fd = cx
            .cur
            .fds
            .alloc(super::Fd::Device(super::devices::DevFile::Sound(file)));
        cx.cur.fds.set_cloexec(fd, flags & O_CLOEXEC != 0);
        Some(i64::from(fd))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_console_keeps_the_latest_half_second() {
        let mut r = Ring::default();
        let f = AudioFormat {
            rate: 1000,
            channels: 2,
        };
        let data: Vec<u8> = (0..4000u32).map(|i| i as u8).collect();
        r.push(f, &data);
        assert_eq!(r.data.len(), 2000, "500 frames of 4 bytes");
        assert_eq!(r.data[0], (2000u32 % 256) as u8, "the oldest went");
        r.push(
            AudioFormat {
                rate: 1000,
                channels: 1,
            },
            &[1, 2, 3],
        );
        assert_eq!(r.data.len(), 2, "a new format starts afresh, whole frames");
    }
}
