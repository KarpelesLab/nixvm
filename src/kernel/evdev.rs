//! `/dev/input/event0` (a keyboard) and `/dev/input/event1` (an absolute
//! pointer, like a VM's USB tablet): evdev devices for the input stack of a
//! guest's own X server or Wayland compositor (libinput, libevdev, Xorg's
//! evdev driver), fed from a frontend through [`crate::console::Controls`].
//!
//! Each open file gets every event of its device (unless another has
//! grabbed it, `EVIOCGRAB`) as `struct input_event`s — 24 bytes, or 16 for a
//! 32-bit task — framed by `SYN_REPORT`, stamped on the clock it chose
//! (`EVIOCSCLOCKID`; `CLOCK_REALTIME` by default). A file that falls too far
//! behind loses its queue and reads `SYN_DROPPED`, as on Linux. The `EVIOCG*`
//! queries answer what the devices are: their ids, names, properties, event
//! bits, the pointer's axes, and the current key and LED state.
//!
//! The pointer's `ABS_X`/`ABS_Y` run over 0..=32767 across the screen,
//! whatever its size; scrolling gives wheel clicks (`REL_WHEEL`,
//! `REL_HWHEEL`) and their high-resolution counterparts (`*_HI_RES`, 120 to
//! a click).
//!
//! The keyboard repeats (`EV_REP`), as Linux's input core does for it: a
//! key held down past the delay (250 ms) comes again as value 2 every
//! period (33 ms) until it, or any key, is released or another is
//! pressed; `EVIOCSREP` sets both, a zero turning repeat off.

#![allow(clippy::match_same_arms)] // ioctl tables: one arm per request

pub(super) mod snapshot;

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak};

use super::{Errno, Fd, Kernel, ServiceCtx, err};
use crate::console::{Controls, Input, Screen};
use crate::vcpu::GuestMemory;

/// `INPUT_MAJOR` and the first event device's minor.
pub const INPUT_MAJOR: u64 = 13;
pub const EVENT_MINOR_BASE: u64 = 64;

/// The devices: `(name, product id)`, `event0` then `event1`.
pub const DEVICES: [(&str, u16); 2] = [("nixvm keyboard", 1), ("nixvm tablet", 2)];
/// `BUS_VIRTUAL` and the vendor id the devices report.
pub const BUS: u16 = 0x06;
pub const VENDOR: u16 = 0x1af4;

const KEYBOARD: usize = 0;
const POINTER: usize = 1;

// Event types and codes.
const EV_SYN: u16 = 0x00;
const EV_KEY: u16 = 0x01;
const EV_REL: u16 = 0x02;
const EV_ABS: u16 = 0x03;
const EV_MSC: u16 = 0x04;
const EV_SW: u16 = 0x05;
const EV_LED: u16 = 0x11;
const EV_SND: u16 = 0x12;
const EV_REP: u16 = 0x14;
const EV_FF: u16 = 0x15;
const SYN_REPORT: u16 = 0;
const SYN_DROPPED: u16 = 3;
const REL_HWHEEL: u16 = 0x06;
const REL_WHEEL: u16 = 0x08;
const REL_WHEEL_HI_RES: u16 = 0x0b;
const REL_HWHEEL_HI_RES: u16 = 0x0c;
const ABS_X: u16 = 0;
const ABS_Y: u16 = 1;
const BTN_LEFT: u16 = 0x110;
const BTN_EXTRA: u16 = 0x114;
/// The keyboard's keys: `KEY_ESC` to `KEY_MICMUTE`.
const KEYS: std::ops::RangeInclusive<u16> = 1..=248;
/// The pointer's axes' range.
pub const ABS_MAX: i32 = 32767;

// The `*_MAX` of each kind of bit.
const EV_MAX: usize = 0x1f;
const KEY_MAX: usize = 0x2ff;
const REL_MAX: usize = 0x0f;
const ABS_MAX_CODE: usize = 0x3f;
const MSC_MAX: usize = 0x07;
const LED_MAX: usize = 0x0f;
const SND_MAX: usize = 0x07;
const REP_MAX: usize = 0x01;
const FF_MAX: usize = 0x7f;
const SW_MAX: usize = 0x10;
const PROP_MAX: usize = 0x1f;

/// Events a file may have waiting before it loses them.
const QUEUE: usize = 1024;
/// Scroll pixels to a wheel click (as [`Input::Scroll`] counts them).
const PIXELS_PER_CLICK: f64 = 50.0;

/// One event, stamped with the two clocks a reader may ask for.
#[derive(Debug, Clone, Copy)]
struct Event {
    mono_ns: u64,
    real_ns: u64,
    ty: u16,
    code: u16,
    value: i32,
}

/// What a device is and has.
#[derive(Debug)]
struct DevState {
    keys: [u8; (KEY_MAX + 1) / 8],
    leds: u16,
    abs: [i32; 2],
    rep: [u32; 2],
    /// The files open on it.
    clients: Vec<Weak<ClientInner>>,
    /// The file that grabbed it.
    grab: Option<usize>,
}

impl Default for DevState {
    fn default() -> Self {
        Self {
            keys: [0; (KEY_MAX + 1) / 8],
            leds: 0,
            abs: [0; 2],
            rep: [0; 2],
            clients: Vec::new(),
            grab: None,
        }
    }
}

#[derive(Debug, Default)]
struct Shared {
    devs: [DevState; 2],
    /// Scrolling not yet given as whole hi-res steps, and as whole clicks
    /// (in 120ths).
    scroll_hires: [f64; 2],
    scroll_clicks: [i32; 2],
}

struct EvInner {
    /// Keep an entire frontend packet on one side of a snapshot.
    delivery: Mutex<()>,
    st: Mutex<Shared>,
    screen: Arc<dyn Screen>,
    clock_off: AtomicI64,
    wake: Mutex<Option<Arc<AtomicU64>>>,
    next_client: AtomicU64,
    /// The key repeating, and when next (host monotonic ns); its thread
    /// waits on `rep_cv`, started at the first key.
    rep: Mutex<Option<(u16, u64)>>,
    rep_cv: Condvar,
    rep_thread: AtomicBool,
}

/// The input devices: what the guest reads from `/dev/input/event*`, and
/// the [`Controls`] a frontend sends input to. Cheap to clone.
#[derive(Clone)]
pub struct Evdev(Arc<EvInner>);

impl std::fmt::Debug for Evdev {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Evdev").finish_non_exhaustive()
    }
}

fn set_bit(bits: &mut [u8], n: usize) {
    bits[n / 8] |= 1 << (n % 8);
}

impl Evdev {
    /// Input devices for a picture on `screen` (pointer positions are in
    /// its pixels).
    #[must_use]
    pub fn new(screen: Arc<dyn Screen>) -> Self {
        let mut st = Shared::default();
        st.devs[KEYBOARD].rep = [250, 33];
        Self(Arc::new(EvInner {
            delivery: Mutex::new(()),
            st: Mutex::new(st),
            screen,
            clock_off: AtomicI64::new(0),
            wake: Mutex::new(None),
            next_client: AtomicU64::new(1),
            rep: Mutex::new(None),
            rep_cv: Condvar::new(),
            rep_thread: AtomicBool::new(false),
        }))
    }

    /// Host monotonic ns, which repeats are timed on.
    fn host_ns() -> u64 {
        u64::try_from(crate::clock::now_monotonic().as_nanos()).unwrap_or(u64::MAX)
    }

    /// Serialize key transitions with repeat delivery. Otherwise a repeat
    /// that already checked the held bit could arrive after key-up and
    /// mark the released key down again.
    fn key(&self, code: u16, pressed: bool) {
        let mut rep = self.0.rep.lock().unwrap();
        self.send(KEYBOARD, &[(EV_KEY, code, i32::from(pressed))]);
        let [delay, period] = self.0.st.lock().unwrap().devs[KEYBOARD].rep;
        *rep = (pressed && delay > 0 && period > 0)
            .then(|| (code, Self::host_ns() + u64::from(delay) * 1_000_000));
        drop(rep);
        self.0.rep_cv.notify_all();
        if pressed {
            self.start_repeat();
        }
    }

    fn start_repeat(&self) {
        #[cfg(not(target_arch = "wasm32"))]
        if !self.0.rep_thread.swap(true, Ordering::AcqRel) {
            let weak = Arc::downgrade(&self.0);
            let _ = std::thread::Builder::new()
                .name("nixvm-evdev-repeat".into())
                .spawn(move || Self::repeat_loop(&weak));
        }
    }

    /// The repeat thread: sends the held key again (value 2) each period
    /// once due, until the devices are gone.
    #[cfg(not(target_arch = "wasm32"))]
    fn repeat_loop(weak: &Weak<EvInner>) {
        while let Some(inner) = weak.upgrade() {
            let ev = Self(inner);
            let mut rep = ev.0.rep.lock().unwrap();
            let Some((key, due)) = *rep else {
                // (Waking now and then to see whether the devices went.)
                let _ =
                    ev.0.rep_cv
                        .wait_timeout(rep, std::time::Duration::from_secs(1));
                continue;
            };
            let now = Self::host_ns();
            if now < due {
                let wait = std::time::Duration::from_nanos(due - now)
                    .min(std::time::Duration::from_secs(1));
                let _ = ev.0.rep_cv.wait_timeout(rep, wait);
                continue;
            }
            let (held, period) = {
                let st = ev.0.st.lock().unwrap();
                let d = &st.devs[KEYBOARD];
                (d.keys[usize::from(key) / 8] >> (key % 8) & 1 == 1, d.rep[1])
            };
            if !held || period == 0 {
                *rep = None;
                continue;
            }
            // The next one a period on (or from now, if this one was late).
            let next = (due + u64::from(period) * 1_000_000).max(now);
            *rep = Some((key, next));
            ev.send_sync(KEYBOARD, &[(EV_KEY, key, 2)], 1);
        }
    }

    /// Run on the guest's clock and tick `wake` when input arrives.
    pub(super) fn attach(&self, off: i64, wake: Arc<AtomicU64>) {
        self.0.clock_off.store(off, Ordering::Relaxed);
        *self.0.wake.lock().unwrap() = Some(wake);
    }

    /// The event bits device `dev` has of type `ty` (0: the types).
    fn bits(dev: usize, ty: u16) -> Option<Vec<u8>> {
        let max = match ty {
            EV_SYN => EV_MAX,
            EV_KEY => KEY_MAX,
            EV_REL => REL_MAX,
            EV_ABS => ABS_MAX_CODE,
            EV_MSC => MSC_MAX,
            EV_LED => LED_MAX,
            EV_SND => SND_MAX,
            EV_FF => FF_MAX,
            EV_SW => SW_MAX,
            EV_REP => REP_MAX,
            _ => return None,
        };
        let mut b = vec![0u8; max / 8 + 1];
        let set: Vec<u16> = match (dev, ty) {
            (KEYBOARD, EV_SYN) => vec![EV_SYN, EV_KEY, EV_LED, EV_REP],
            (KEYBOARD, EV_KEY) => KEYS.collect(),
            (KEYBOARD, EV_LED) => vec![0, 1, 2],
            // REP_DELAY, REP_PERIOD.
            (KEYBOARD, EV_REP) => vec![0, 1],
            (POINTER, EV_SYN) => vec![EV_SYN, EV_KEY, EV_REL, EV_ABS],
            (POINTER, EV_KEY) => (BTN_LEFT..=BTN_EXTRA).collect(),
            (POINTER, EV_REL) => vec![REL_HWHEEL, REL_WHEEL, REL_WHEEL_HI_RES, REL_HWHEEL_HI_RES],
            (POINTER, EV_ABS) => vec![ABS_X, ABS_Y],
            _ => vec![],
        };
        for n in set {
            set_bit(&mut b, usize::from(n));
        }
        Some(b)
    }

    /// The capability masks sysfs shows (`capabilities/ev`, `…/key`, …):
    /// hex words, most significant first, as Linux prints a bitmap.
    #[must_use]
    pub fn sysfs_caps(dev: usize, ty: u16) -> String {
        let Some(b) = Self::bits(dev, ty) else {
            return "0\n".into();
        };
        let mut words: Vec<u64> = b
            .chunks(8)
            .map(|c| {
                let mut w = [0u8; 8];
                w[..c.len()].copy_from_slice(c);
                u64::from_le_bytes(w)
            })
            .collect();
        while words.len() > 1 && *words.last().unwrap() == 0 {
            words.pop();
        }
        let mut s: Vec<String> = Vec::new();
        for (i, w) in words.iter().rev().enumerate() {
            s.push(if i == 0 {
                format!("{w:x}")
            } else {
                format!("{w:016x}")
            });
        }
        s.join(" ") + "\n"
    }

    fn now(&self) -> (u64, u64) {
        let mono = i128::try_from(crate::clock::now_monotonic().as_nanos()).unwrap_or(i128::MAX)
            + i128::from(self.0.clock_off.load(Ordering::Relaxed));
        let real = crate::clock::now_unix().as_nanos();
        (
            u64::try_from(mono).unwrap_or(0),
            u64::try_from(real).unwrap_or(0),
        )
    }

    /// Hand `events` (closed by a `SYN_REPORT`) to device `dev`'s readers.
    fn send(&self, dev: usize, events: &[(u16, u16, i32)]) {
        self.send_sync(dev, events, 0);
    }

    /// [`Self::send`], the `SYN_REPORT` carrying `sync` (1 after a repeat,
    /// as Linux's).
    fn send_sync(&self, dev: usize, events: &[(u16, u16, i32)], sync: i32) {
        if events.is_empty() {
            return;
        }
        let (mono_ns, real_ns) = self.now();
        let mk = |&(ty, code, value): &(u16, u16, i32)| Event {
            mono_ns,
            real_ns,
            ty,
            code,
            value,
        };
        let mut packet: Vec<Event> = events.iter().map(mk).collect();
        packet.push(mk(&(EV_SYN, SYN_REPORT, sync)));
        let clients: Vec<Arc<ClientInner>> = {
            let mut st = self.0.st.lock().unwrap();
            let d = &mut st.devs[dev];
            for e in &packet {
                match e.ty {
                    EV_KEY => {
                        let k = usize::from(e.code);
                        if e.value != 0 {
                            set_bit(&mut d.keys, k);
                        } else {
                            d.keys[k / 8] &= !(1 << (k % 8));
                        }
                    }
                    EV_ABS => d.abs[usize::from(e.code)] = e.value,
                    _ => {}
                }
            }
            d.clients.retain(|c| c.strong_count() > 0);
            let grab = d.grab;
            d.clients
                .iter()
                .filter_map(Weak::upgrade)
                .filter(|c| grab.is_none_or(|g| g == c.id))
                .collect()
        };
        for c in &clients {
            c.push(&packet);
        }
        // Dropped with the devices unlocked: a file's release locks them.
        drop(clients);
        if let Some(w) = &*self.0.wake.lock().unwrap() {
            w.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn scroll(&self, axis: usize, pixels: f64) -> Vec<(u16, u16, i32)> {
        // Positive `pixels` scroll down / right; the wheel turns the other
        // way for down.
        // (What a frontend passes on is its peer's number: one that is no
        // number is no scroll, and a turn of the wheel is ten thousand
        // clicks at most, which the counts below hold.)
        if !pixels.is_finite() {
            return Vec::new();
        }
        let v120 = (if axis == 0 { -pixels } else { pixels } * 120.0 / PIXELS_PER_CLICK)
            .clamp(-1_200_000.0, 1_200_000.0);
        let mut st = self.0.st.lock().unwrap();
        st.scroll_hires[axis] += v120;
        let whole = st.scroll_hires[axis].trunc();
        st.scroll_hires[axis] -= whole;
        let hires = whole as i32;
        if hires == 0 {
            return Vec::new();
        }
        st.scroll_clicks[axis] += hires;
        let clicks = st.scroll_clicks[axis] / 120;
        st.scroll_clicks[axis] -= clicks * 120;
        let (wheel, hi) = if axis == 0 {
            (REL_WHEEL, REL_WHEEL_HI_RES)
        } else {
            (REL_HWHEEL, REL_HWHEEL_HI_RES)
        };
        let mut ev = Vec::new();
        if clicks != 0 {
            ev.push((EV_REL, wheel, clicks));
        }
        ev.push((EV_REL, hi, hires));
        ev
    }
}

impl Controls for Evdev {
    fn input(&self, ev: Input) {
        let _delivery = self.0.delivery.lock().unwrap();
        match ev {
            Input::PointerMove { x, y } => {
                let (w, h) = self.0.screen.size();
                let scale = |v: f64, n: u32| {
                    let span = f64::from(n.max(2) - 1);
                    (v / span * f64::from(ABS_MAX))
                        .round()
                        .clamp(0.0, f64::from(ABS_MAX)) as i32
                };
                self.send(
                    POINTER,
                    &[(EV_ABS, ABS_X, scale(x, w)), (EV_ABS, ABS_Y, scale(y, h))],
                );
            }
            Input::PointerButton { button, pressed } => {
                if let Ok(b) = u16::try_from(button)
                    && (BTN_LEFT..=BTN_EXTRA).contains(&b)
                {
                    self.send(POINTER, &[(EV_KEY, b, i32::from(pressed))]);
                }
            }
            Input::Scroll { dx, dy } => {
                let mut ev = self.scroll(0, dy);
                ev.extend(self.scroll(1, dx));
                self.send(POINTER, &ev);
            }
            Input::Key { code, pressed } => {
                if let Ok(k) = u16::try_from(code)
                    && KEYS.contains(&k)
                {
                    self.key(k, pressed);
                }
            }
            Input::PointerLeave | Input::Resize { .. } => {}
        }
    }
}

/// An open `/dev/input/eventN`.
#[derive(Debug, Clone)]
pub struct EvdevFile(Arc<ClientInner>);

struct ClientInner {
    ev: Evdev,
    dev: usize,
    id: usize,
    st: Mutex<ClientState>,
    nonblock: AtomicBool,
}

impl std::fmt::Debug for ClientInner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EvdevFile")
            .field("dev", &self.dev)
            .field("id", &self.id)
            .finish_non_exhaustive()
    }
}

#[derive(Debug, Default)]
struct ClientState {
    queue: VecDeque<Event>,
    /// `EVIOCSCLOCKID`: 0 realtime, 1 monotonic, 7 boottime.
    clock: u32,
    revoked: bool,
}

impl ClientInner {
    fn push(&self, packet: &[Event]) {
        let mut st = self.st.lock().unwrap();
        if st.revoked {
            return;
        }
        if st.queue.len() + packet.len() > QUEUE {
            // Too far behind: what it had is gone, and it is told so.
            let at = packet[0];
            st.queue.clear();
            st.queue.push_back(Event {
                ty: EV_SYN,
                code: SYN_DROPPED,
                value: 0,
                ..at
            });
        }
        st.queue.extend(packet.iter().copied());
    }
}

impl Drop for ClientInner {
    fn drop(&mut self) {
        let mut st = self.ev.0.st.lock().unwrap();
        let d = &mut st.devs[self.dev];
        if d.grab == Some(self.id) {
            d.grab = None;
        }
    }
}

impl Kernel {
    /// Open input device `dev` of `ev`.
    #[allow(clippy::unused_self)]
    pub(super) fn open_evdev(
        &self,
        cx: &mut ServiceCtx,
        ev: &Evdev,
        dev: usize,
        flags: u64,
    ) -> i64 {
        const O_CLOEXEC: u64 = 0o2_000_000;
        const O_NONBLOCK: u64 = 0o4000;
        let file = Arc::new(ClientInner {
            ev: ev.clone(),
            dev,
            id: ev.0.next_client.fetch_add(1, Ordering::Relaxed) as usize,
            st: Mutex::new(ClientState::default()),
            nonblock: AtomicBool::new(flags & O_NONBLOCK != 0),
        });
        {
            // (Without the ones that closed: with no input to send, only
            // an open looks at the list.)
            let mut st = ev.0.st.lock().unwrap();
            let clients = &mut st.devs[dev].clients;
            clients.retain(|c| c.strong_count() > 0);
            clients.push(Arc::downgrade(&file));
        }
        let fd = cx
            .cur
            .fds
            .alloc(Fd::Device(super::devices::DevFile::Evdev(EvdevFile(file))));
        cx.cur.fds.set_cloexec(fd, flags & O_CLOEXEC != 0);
        i64::from(fd)
    }
}

const EINVAL: i32 = 22;
const EFAULT: i32 = 14;

impl EvdevFile {
    /// Which device: 0 for `event0`, …
    pub(super) fn index(&self) -> usize {
        self.0.dev
    }

    pub(super) fn set_nonblock(&self, nb: bool) {
        self.0.nonblock.store(nb, Ordering::Relaxed);
    }

    pub(super) fn nonblock(&self) -> bool {
        self.0.nonblock.load(Ordering::Relaxed)
    }

    /// `poll`: readable with events waiting; `POLLERR | POLLHUP` revoked.
    pub(super) fn poll(&self) -> u32 {
        let st = self.0.st.lock().unwrap();
        if st.revoked {
            0x8 | 0x10
        } else if st.queue.is_empty() {
            0x4
        } else {
            0x1 | 0x4
        }
    }

    /// `read`: whole `input_event`s.
    pub(super) fn read(
        &self,
        cx: &mut ServiceCtx,
        buf: u64,
        count: u64,
        mem: &mut GuestMemory,
    ) -> i64 {
        let compat = cx.ia32 || cx.arm32;
        let size: u64 = if compat { 16 } else { 24 };
        if count < size {
            return err(Errno::EINVAL);
        }
        let mut out = Vec::new();
        {
            let mut st = self.0.st.lock().unwrap();
            if st.revoked {
                return err(Errno::ENODEV);
            }
            if st.queue.is_empty() {
                drop(st);
                if self.nonblock() {
                    return err(Errno::EAGAIN);
                }
                cx.block = true;
                return 0;
            }
            let clock = st.clock;
            while out.len() as u64 + size <= count {
                let Some(e) = st.queue.pop_front() else { break };
                let t = if clock == 0 { e.real_ns } else { e.mono_ns };
                let (sec, usec) = (t / 1_000_000_000, t % 1_000_000_000 / 1000);
                if compat {
                    out.extend_from_slice(&(sec as u32).to_le_bytes());
                    out.extend_from_slice(&(usec as u32).to_le_bytes());
                } else {
                    out.extend_from_slice(&sec.to_le_bytes());
                    out.extend_from_slice(&usec.to_le_bytes());
                }
                out.extend_from_slice(&e.ty.to_le_bytes());
                out.extend_from_slice(&e.code.to_le_bytes());
                out.extend_from_slice(&e.value.to_le_bytes());
            }
        }
        if mem.write(buf, &out).is_err() {
            return err(Errno::EFAULT);
        }
        out.len() as i64
    }

    /// `write`: events from the reader to the device (LEDs); taken whole.
    pub(super) fn write(&self, cx: &ServiceCtx, buf: u64, count: u64, mem: &GuestMemory) -> i64 {
        let size: usize = if cx.ia32 || cx.arm32 { 16 } else { 24 };
        let count = (count as usize).min(64 * size);
        if count < size {
            return err(Errno::EINVAL);
        }
        let Ok(data) = mem.read_vec(buf, count - count % size) else {
            return err(Errno::EFAULT);
        };
        let mut st = self.0.ev.0.st.lock().unwrap();
        let d = &mut st.devs[self.0.dev];
        for e in data.chunks_exact(size) {
            let o = size - 8;
            let ty = u16::from_le_bytes([e[o], e[o + 1]]);
            let code = u16::from_le_bytes([e[o + 2], e[o + 3]]);
            let value = i32::from_le_bytes(e[o + 4..o + 8].try_into().unwrap());
            if ty == EV_LED && self.0.dev == KEYBOARD && code <= 2 {
                if value != 0 {
                    d.leds |= 1 << code;
                } else {
                    d.leds &= !(1 << code);
                }
            }
        }
        data.len() as i64
    }

    /// An `EVIOC*` ioctl.
    #[allow(clippy::too_many_lines)]
    pub(super) fn ioctl(
        &self,
        cx: &mut ServiceCtx,
        req: u32,
        arg: u64,
        mem: &mut GuestMemory,
    ) -> i64 {
        if (req >> 8) & 0xff != u32::from(b'E') {
            return err(Errno::ENOTTY);
        }
        let compat = cx.ia32 || cx.arm32;
        let nr = req & 0xff;
        let len = ((req >> 16) & 0x3fff) as usize;
        let write_dir = req >> 30 == 1;
        let dev = self.0.dev;
        let ev = &self.0.ev;
        let r: Result<i64, i32> = (|| {
            let put = |mem: &mut GuestMemory, data: &[u8]| -> Result<i64, i32> {
                mem.write(arg, data).map_err(|_| EFAULT)?;
                Ok(0)
            };
            // A string or bitmap, cut to what the caller has room for: the
            // length copied is the result.
            let put_n = |mem: &mut GuestMemory, data: &[u8]| -> Result<i64, i32> {
                let n = data.len().min(len);
                mem.write(arg, &data[..n]).map_err(|_| EFAULT)?;
                Ok(n as i64)
            };
            // A bitmap of `bits` bits is that many longs of the caller's.
            let bitmap = |mut b: Vec<u8>, bits: usize| {
                let word = if compat { 4 } else { 8 };
                b.resize(bits.div_ceil(word * 8) * word, 0);
                b
            };
            let int_arg = |mem: &GuestMemory| -> Result<i32, i32> {
                mem.read_u32(arg).map(u32::cast_signed).map_err(|_| EFAULT)
            };
            match nr {
                // EVIOCGVERSION.
                0x01 => put(mem, &0x0001_0001u32.to_le_bytes()),
                // EVIOCGID: bustype, vendor, product, version.
                0x02 => {
                    let mut id = Vec::new();
                    for v in [BUS, VENDOR, DEVICES[dev].1, 1] {
                        id.extend_from_slice(&v.to_le_bytes());
                    }
                    put(mem, &id)
                }
                // EVIOCGREP / EVIOCSREP.
                0x03 if dev == KEYBOARD => {
                    if write_dir {
                        let d = mem.read_vec(arg, 8).map_err(|_| EFAULT)?;
                        let mut st = ev.0.st.lock().unwrap();
                        st.devs[dev].rep = [
                            u32::from_le_bytes(d[0..4].try_into().unwrap()),
                            u32::from_le_bytes(d[4..8].try_into().unwrap()),
                        ];
                        Ok(0)
                    } else {
                        let rep = ev.0.st.lock().unwrap().devs[dev].rep;
                        let mut b = rep[0].to_le_bytes().to_vec();
                        b.extend_from_slice(&rep[1].to_le_bytes());
                        put(mem, &b)
                    }
                }
                // EVIOCGKEYCODE(_V2) / EVIOCSKEYCODE: no scancode map.
                0x03 | 0x04 => Err(EINVAL),
                // EVIOCGNAME, EVIOCGPHYS: NUL-terminated.
                0x06 => put_n(mem, format!("{}\0", DEVICES[dev].0).as_bytes()),
                0x07 => put_n(mem, format!("nixvm/input{dev}\0").as_bytes()),
                // EVIOCGUNIQ: none.
                0x08 => Err(2),
                // EVIOCGPROP: none.
                0x09 => put_n(mem, &bitmap(vec![0], PROP_MAX + 1)),
                // EVIOCGMTSLOTS: not a multitouch device.
                0x0a => Err(EINVAL),
                // EVIOCGKEY, EVIOCGLED, EVIOCGSND, EVIOCGSW: state.
                0x18 => {
                    let keys = ev.0.st.lock().unwrap().devs[dev].keys.to_vec();
                    put_n(mem, &bitmap(keys, KEY_MAX + 1))
                }
                0x19 => {
                    let leds = ev.0.st.lock().unwrap().devs[dev].leds;
                    put_n(mem, &bitmap(leds.to_le_bytes().to_vec(), LED_MAX + 1))
                }
                0x1a => put_n(mem, &bitmap(vec![0], SND_MAX + 1)),
                0x1b => put_n(mem, &bitmap(vec![0], SW_MAX + 1)),
                // EVIOCGBIT(ev, len).
                0x20..=0x3f => {
                    let ty = (nr - 0x20) as u16;
                    let b = Evdev::bits(dev, ty).ok_or(EINVAL)?;
                    let bits = b.len() * 8;
                    put_n(mem, &bitmap(b, bits))
                }
                // EVIOCGABS(abs): value, minimum, maximum, fuzz, flat, resolution.
                0x40..=0x7f if !write_dir => {
                    if dev != POINTER {
                        return Err(EINVAL);
                    }
                    let code = (nr - 0x40) as usize;
                    let mut info = [0i32; 6];
                    if code < 2 {
                        info[0] = ev.0.st.lock().unwrap().devs[dev].abs[code];
                        info[2] = ABS_MAX;
                    }
                    let b: Vec<u8> = info.iter().flat_map(|v| v.to_le_bytes()).collect();
                    put(mem, &b[..len.min(24)])
                }
                // EVIOCSABS(abs): the axes stay as they are.
                0xc0..=0xff if dev == POINTER => Ok(0),
                // EVIOCSFF, EVIOCRMFF: no force feedback.
                0x80 | 0x81 => Err(EINVAL),
                // EVIOCGEFFECTS.
                0x84 => put(mem, &0u32.to_le_bytes()),
                // EVIOCGRAB.
                0x90 => {
                    let mut st = ev.0.st.lock().unwrap();
                    let d = &mut st.devs[dev];
                    if arg != 0 {
                        match d.grab {
                            None => d.grab = Some(self.0.id),
                            Some(g) if g == self.0.id => return Err(16),
                            Some(_) => return Err(16), // EBUSY
                        }
                    } else if d.grab == Some(self.0.id) {
                        d.grab = None;
                    } else {
                        return Err(EINVAL);
                    }
                    Ok(0)
                }
                // EVIOCREVOKE.
                0x91 => {
                    if arg != 0 {
                        return Err(EINVAL);
                    }
                    let mut st = self.0.st.lock().unwrap();
                    st.revoked = true;
                    st.queue.clear();
                    Ok(0)
                }
                // EVIOCGMASK / EVIOCSMASK: every event is delivered.
                0x92 | 0x93 => Ok(0),
                // EVIOCSCLOCKID.
                0xa0 => {
                    let c = int_arg(mem)?;
                    if !matches!(c, 0 | 1 | 7) {
                        return Err(EINVAL);
                    }
                    let mut st = self.0.st.lock().unwrap();
                    st.clock = c as u32;
                    st.queue.clear();
                    Ok(0)
                }
                _ => Err(EINVAL),
            }
        })();
        match r {
            Ok(v) => v,
            Err(e) => -i64::from(e),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fixed;
    impl Screen for Fixed {
        fn size(&self) -> (u32, u32) {
            (101, 51)
        }
        fn generation(&self) -> u64 {
            0
        }
        fn frame(&self, _: u64, _: &mut dyn FnMut(crate::console::Frame<'_>)) -> Option<u64> {
            None
        }
    }

    #[test]
    fn sysfs_capabilities_print_as_linux_does() {
        assert_eq!(Evdev::sysfs_caps(KEYBOARD, EV_SYN), "120003\n");
        assert_eq!(Evdev::sysfs_caps(POINTER, EV_SYN), "f\n");
        assert_eq!(Evdev::sysfs_caps(POINTER, EV_REL), "1940\n");
        assert_eq!(Evdev::sysfs_caps(POINTER, EV_ABS), "3\n");
        assert_eq!(
            Evdev::sysfs_caps(POINTER, EV_KEY),
            "1f0000 0000000000000000 0000000000000000 0000000000000000 0000000000000000\n"
        );
        assert!(Evdev::sysfs_caps(KEYBOARD, EV_KEY).ends_with("fffffffffffffffe\n"));
    }

    #[test]
    fn input_becomes_framed_events() {
        let ev = Evdev::new(Arc::new(Fixed));
        let c = Arc::new(ClientInner {
            ev: ev.clone(),
            dev: POINTER,
            id: 1,
            st: Mutex::new(ClientState::default()),
            nonblock: AtomicBool::new(true),
        });
        ev.0.st.lock().unwrap().devs[POINTER]
            .clients
            .push(Arc::downgrade(&c));
        ev.input(Input::PointerMove { x: 100.0, y: 25.0 });
        ev.input(Input::PointerButton {
            button: 0x110,
            pressed: true,
        });
        ev.input(Input::Scroll { dx: 0.0, dy: 25.0 });
        ev.input(Input::Scroll { dx: 0.0, dy: 25.0 });
        let got: Vec<(u16, u16, i32)> =
            c.st.lock()
                .unwrap()
                .queue
                .iter()
                .map(|e| (e.ty, e.code, e.value))
                .collect();
        assert_eq!(
            got,
            [
                (EV_ABS, ABS_X, ABS_MAX),
                (EV_ABS, ABS_Y, ABS_MAX / 2 + 1),
                (EV_SYN, 0, 0),
                (EV_KEY, BTN_LEFT, 1),
                (EV_SYN, 0, 0),
                (EV_REL, REL_WHEEL_HI_RES, -60),
                (EV_SYN, 0, 0),
                (EV_REL, REL_WHEEL, -1),
                (EV_REL, REL_WHEEL_HI_RES, -60),
                (EV_SYN, 0, 0),
            ]
        );
        // Keys go to the keyboard, not here.
        ev.input(Input::Key {
            code: 30,
            pressed: true,
        });
        assert_eq!(c.st.lock().unwrap().queue.len(), 10);
        assert_eq!(ev.0.st.lock().unwrap().devs[KEYBOARD].keys[3], 1 << 6);
    }

    /// A key held down repeats (value 2, each `SYN_REPORT` 1) after the
    /// delay, every period, until released; then nothing more comes.
    #[test]
    fn a_held_key_repeats_until_released() {
        let ev = Evdev::new(Arc::new(Fixed));
        let c = Arc::new(ClientInner {
            ev: ev.clone(),
            dev: KEYBOARD,
            id: 1,
            st: Mutex::new(ClientState::default()),
            nonblock: AtomicBool::new(true),
        });
        ev.0.st.lock().unwrap().devs[KEYBOARD]
            .clients
            .push(Arc::downgrade(&c));
        ev.0.st.lock().unwrap().devs[KEYBOARD].rep = [100, 20];
        let events = || -> Vec<(u16, u16, i32)> {
            c.st.lock()
                .unwrap()
                .queue
                .iter()
                .map(|e| (e.ty, e.code, e.value))
                .collect()
        };
        ev.input(Input::Key {
            code: 30,
            pressed: true,
        });
        // Measure the events themselves. The test thread can be descheduled
        // for longer than the delay, even on a short sleep.
        let start = std::time::Instant::now();
        while c.st.lock().unwrap().queue.len() < 8 {
            assert!(start.elapsed().as_secs() < 10, "no repeats: {:?}", events());
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        ev.input(Input::Key {
            code: 30,
            pressed: false,
        });
        let got = events();
        let n = got.len();
        assert_eq!(got[..2], [(EV_KEY, 30, 1), (EV_SYN, 0, 0)]);
        assert_eq!(got[n - 2..], [(EV_KEY, 30, 0), (EV_SYN, 0, 0)]);
        for packet in got[2..n - 2].chunks(2) {
            assert_eq!(packet, [(EV_KEY, 30, 2), (EV_SYN, 0, 1)]);
        }
        {
            let st = c.st.lock().unwrap();
            let down = st.queue[0].mono_ns;
            assert!(st.queue[2].mono_ns >= down + 100_000_000, "initial delay");
            assert!(st.queue[6].mono_ns >= down + 140_000_000, "two periods");
        }
        assert!(ev.0.rep.lock().unwrap().is_none(), "released: no more");
        // Repeat off (a zero period): a held key comes once.
        ev.0.st.lock().unwrap().devs[KEYBOARD].rep = [100, 0];
        ev.input(Input::Key {
            code: 31,
            pressed: true,
        });
        assert!(ev.0.rep.lock().unwrap().is_none(), "repeat disabled");
        assert_eq!(events().len(), n + 2);
    }
}
