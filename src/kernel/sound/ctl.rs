//! The control device, `/dev/snd/controlC0`: the card's identity, its PCM
//! device, and the mixer (`sound/core/control.c`, with
//! `control_compat.c`'s 32-bit layouts) — four elements, as amixer and
//! alsa-lib's simple mixer name them: "Master Playback Volume" and
//! "Master Playback Switch", "Capture Volume" and "Capture Switch", two
//! channels each, the volumes 0–100 (a linear gain in percent, no dB
//! scale). A subscribed file reads an event for each value that changes.

#![allow(clippy::match_same_arms)] // ioctl tables: one arm per request

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use super::Sound;
use super::pcm::{self, CAPTURE, Mem, PLAYBACK};

const ENOENT: i32 = 2;
const ENXIO: i32 = 6;
const EAGAIN: i32 = 11;
const ENOMEM: i32 = 12;
const EINVAL: i32 = 22;
const ENOTTY: i32 = 25;
const EBADFD: i32 = 77;
const ENOPROTOOPT: i32 = 92;

/// `SNDRV_CTL_VERSION`, 2.0.9.
const CTL_VERSION: u32 = 0x0002_0009;
/// `SNDRV_CTL_ELEM_IFACE_MIXER`.
const IFACE_MIXER: u32 = 2;

/// The mixer's elements: name, whether a switch (else a volume), and the
/// stream it acts on. `numid` is the index plus one.
const ELEMS: [(&str, bool, usize); 4] = [
    ("Master Playback Volume", false, PLAYBACK),
    ("Master Playback Switch", true, PLAYBACK),
    ("Capture Volume", false, CAPTURE),
    ("Capture Switch", true, CAPTURE),
];
/// The volumes' top.
pub const VOLUME_MAX: u32 = 100;

/// The mixer's values.
#[derive(Debug)]
pub(super) struct Mixer {
    /// Per stream, per channel.
    pub volume: [[u32; 2]; 2],
    pub on: [[bool; 2]; 2],
}

impl Default for Mixer {
    fn default() -> Self {
        Self {
            volume: [[VOLUME_MAX; 2]; 2],
            on: [[true; 2]; 2],
        }
    }
}

impl Mixer {
    /// Stream `dir`'s gain per channel, in percent.
    pub fn gain(&self, dir: usize) -> [u32; 2] {
        [0, 1].map(|c| {
            if self.on[dir][c] {
                self.volume[dir][c] * 100 / VOLUME_MAX
            } else {
                0
            }
        })
    }

    fn get(&self, elem: usize) -> [u32; 2] {
        let (_, switch, dir) = ELEMS[elem];
        if switch {
            self.on[dir].map(u32::from)
        } else {
            self.volume[dir]
        }
    }

    /// As a snapshot records it: the volumes and the switches, playback
    /// left and right, then capture's.
    pub fn image(&self) -> (Vec<u32>, Vec<bool>) {
        (self.volume.concat(), self.on.concat())
    }

    /// From a snapshot's record.
    pub fn from_image(volume: &[u32], on: &[bool]) -> Result<Self, String> {
        let (&[p0, p1, c0, c1], &[sp0, sp1, sc0, sc1]) = (volume, on) else {
            return Err("a sound mixer that isn't four values".into());
        };
        if volume.iter().any(|&v| v > VOLUME_MAX) {
            return Err("a sound mixer volume out of range".into());
        }
        Ok(Self {
            volume: [[p0, p1], [c0, c1]],
            on: [[sp0, sp1], [sc0, sc1]],
        })
    }

    /// Set element `elem`; whether that changed it.
    fn set(&mut self, elem: usize, v: [i64; 2]) -> bool {
        let (_, switch, dir) = ELEMS[elem];
        let old = self.get(elem);
        for c in 0..2 {
            if switch {
                self.on[dir][c] = v[c] != 0;
            } else {
                self.volume[dir][c] = v[c].clamp(0, i64::from(VOLUME_MAX)) as u32;
            }
        }
        self.get(elem) != old
    }
}

/// A descriptor on the control device.
#[derive(Debug, Clone)]
pub struct CtlFile(Arc<CtlInner>);

#[derive(Debug)]
pub(super) struct CtlInner {
    sound: Sound,
    subscribed: AtomicBool,
    nonblock: AtomicBool,
    /// Elements whose values changed, as events not yet read.
    events: Mutex<VecDeque<usize>>,
}

impl CtlInner {
    /// Queue an event for `elem` if subscribed.
    pub(super) fn notify(&self, elem: usize) {
        if !self.subscribed.load(Ordering::Relaxed) {
            return;
        }
        let mut q = self.events.lock().unwrap();
        if !q.contains(&elem) {
            q.push_back(elem);
        }
    }
}

impl Sound {
    /// Open the control device.
    pub(super) fn open_ctl(&self) -> CtlFile {
        let inner = Arc::new(CtlInner {
            sound: self.clone(),
            subscribed: AtomicBool::new(false),
            nonblock: AtomicBool::new(false),
            events: Mutex::new(VecDeque::new()),
        });
        let mut st = self.0.st.lock().unwrap();
        st.ctls.retain(|w| w.strong_count() > 0);
        st.ctls.push(Arc::downgrade(&inner));
        CtlFile(inner)
    }
}

fn put(b: &mut [u8], off: usize, v: u64, width: usize) {
    b[off..off + width].copy_from_slice(&v.to_le_bytes()[..width]);
}

fn get(b: &[u8], off: usize, width: usize) -> u64 {
    let mut w = [0u8; 8];
    w[..width].copy_from_slice(&b[off..off + width]);
    u64::from_le_bytes(w)
}

fn text(b: &mut [u8], off: usize, s: &str) {
    b[off..off + s.len()].copy_from_slice(s.as_bytes());
}

/// `struct snd_ctl_elem_id` of element `elem`.
fn elem_id(elem: usize) -> [u8; 64] {
    let mut b = [0u8; 64];
    put(&mut b, 0, elem as u64 + 1, 4);
    put(&mut b, 4, u64::from(IFACE_MIXER), 4);
    text(&mut b, 16, ELEMS[elem].0);
    b
}

/// The element a `struct snd_ctl_elem_id` names: by `numid` if it has
/// one, else by interface, device, subdevice, name and index.
fn find(id: &[u8]) -> Result<usize, i32> {
    let numid = get(id, 0, 4) as usize;
    if numid != 0 {
        return if numid <= ELEMS.len() {
            Ok(numid - 1)
        } else {
            Err(ENOENT)
        };
    }
    let name = &id[16..60];
    let name = &name[..name.iter().position(|&c| c == 0).unwrap_or(name.len())];
    if get(id, 4, 4) != u64::from(IFACE_MIXER) || get(id, 8, 8) != 0 || get(id, 60, 4) != 0 {
        return Err(ENOENT);
    }
    ELEMS
        .iter()
        .position(|(n, ..)| n.as_bytes() == name)
        .ok_or(ENOENT)
}

/// `struct snd_ctl_card_info`.
pub(super) fn card_info() -> Vec<u8> {
    let mut b = vec![0u8; 376];
    text(&mut b, 8, super::CARD_ID);
    text(&mut b, 24, super::DRIVER);
    text(&mut b, 40, super::CARD_NAME);
    text(&mut b, 72, super::CARD_LONGNAME);
    text(&mut b, 168, super::MIXER_NAME);
    b
}

impl CtlFile {
    /// Whether `other` is the same open file.
    pub(super) fn same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    /// As a snapshot records it.
    pub(super) fn image(&self) -> crate::snapshot::image::SndCtlImage {
        crate::snapshot::image::SndCtlImage {
            subscribed: self.0.subscribed.load(Ordering::Relaxed),
            nonblock: self.nonblock(),
            events: self
                .0
                .events
                .lock()
                .unwrap()
                .iter()
                .map(|&e| e as u32)
                .collect(),
        }
    }

    /// The open file a snapshot recorded, on the restored card `sound`.
    pub(super) fn restored(
        sound: &Sound,
        i: &crate::snapshot::image::SndCtlImage,
    ) -> Result<Self, String> {
        if i.events.iter().any(|&e| e as usize >= ELEMS.len()) {
            return Err("a sound control event for no element".into());
        }
        let file = sound.open_ctl();
        file.0.subscribed.store(i.subscribed, Ordering::Relaxed);
        file.set_nonblock(i.nonblock);
        file.0
            .events
            .lock()
            .unwrap()
            .extend(i.events.iter().map(|&e| e as usize));
        Ok(file)
    }

    pub(super) fn set_nonblock(&self, nb: bool) {
        self.0.nonblock.store(nb, Ordering::Relaxed);
    }

    pub(super) fn nonblock(&self) -> bool {
        self.0.nonblock.load(Ordering::Relaxed)
    }

    /// `poll`: readable with events waiting.
    pub(super) fn poll(&self) -> u32 {
        if self.0.events.lock().unwrap().is_empty() {
            0
        } else {
            0x1 | 0x40
        }
    }

    /// `read`: whole `struct snd_ctl_event`s; `pcm::BLOCK` to wait.
    pub(super) fn read(&self, count: u64) -> Result<Vec<u8>, i32> {
        if !self.0.subscribed.load(Ordering::Relaxed) {
            return Err(EBADFD);
        }
        if count < 72 {
            return Err(EINVAL);
        }
        let mut q = self.0.events.lock().unwrap();
        if q.is_empty() {
            return Err(if self.nonblock() { EAGAIN } else { pcm::BLOCK });
        }
        let mut out = Vec::new();
        while out.len() as u64 + 72 <= count {
            let Some(elem) = q.pop_front() else { break };
            let mut ev = [0u8; 72];
            put(&mut ev, 4, 1, 4); // SNDRV_CTL_EVENT_MASK_VALUE
            ev[8..72].copy_from_slice(&elem_id(elem));
            out.extend_from_slice(&ev);
        }
        Ok(out)
    }

    /// The control ioctls (`'U'`).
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
        let minus_one = |mem: &mut Mem<'_>| mem.write(arg, &(-1i32).to_le_bytes()).map(|()| 0);
        match nr {
            // PVERSION
            0x00 => mem.write(arg, &CTL_VERSION.to_le_bytes()).map(|()| 0),
            // CARD_INFO
            0x01 => mem.write(arg, &card_info()).map(|()| 0),
            // ELEM_LIST
            0x10 => {
                let mut b = mem.read(arg, if compat { 72 } else { 80 })?;
                let offset = get(&b, 0, 4) as usize;
                let space = get(&b, 4, 4) as usize;
                let pids = get(&b, 16, w);
                let used = space.min(ELEMS.len().saturating_sub(offset));
                for i in 0..used {
                    mem.write(pids + (i * 64) as u64, &elem_id(offset + i))?;
                }
                put(&mut b, 8, used as u64, 4);
                put(&mut b, 12, ELEMS.len() as u64, 4);
                mem.write(arg, &b).map(|()| 0)
            }
            // ELEM_INFO
            0x11 => {
                let mut b = mem.read(arg, 272)?;
                let e = find(&b[..64])?;
                b[..64].copy_from_slice(&elem_id(e));
                let switch = ELEMS[e].1;
                put(&mut b, 64, if switch { 1 } else { 2 }, 4);
                put(&mut b, 68, 3, 4); // read | write
                put(&mut b, 72, 2, 4);
                put(&mut b, 76, u64::from(u32::MAX), 4); // no owner
                b[80..208].fill(0);
                let max = if switch { 1 } else { VOLUME_MAX };
                put(&mut b, 80, 0, w);
                put(&mut b, 80 + w, u64::from(max), w);
                put(&mut b, 80 + 2 * w, u64::from(!switch), w);
                mem.write(arg, &b).map(|()| 0)
            }
            // ELEM_READ, ELEM_WRITE: the values start after the id and
            // the `indirect` word, where the ABI's alignment puts them.
            0x12 | 0x13 => {
                let vo = match (compat, size) {
                    (false, 1224) => 72,
                    (true, 708) => 68,
                    (true, 712) => 72,
                    _ => return Err(ENOTTY),
                };
                let mut b = mem.read(arg, size)?;
                let e = find(&b[..64])?;
                b[..64].copy_from_slice(&elem_id(e));
                let mut st = self.0.sound.0.st.lock().unwrap();
                if nr == 0x13 {
                    let v = [0, 1].map(|c| {
                        let raw = get(&b, vo + c * w, w);
                        if w == 4 {
                            i64::from(raw as u32 as i32)
                        } else {
                            raw as i64
                        }
                    });
                    if st.mixer.set(e, v) {
                        let files: Vec<_> = st
                            .ctls
                            .iter()
                            .filter_map(std::sync::Weak::upgrade)
                            .collect();
                        drop(st);
                        for f in files {
                            f.notify(e);
                        }
                        self.0.sound.wake();
                    }
                    return Ok(0);
                }
                let v = st.mixer.get(e);
                drop(st);
                for (c, x) in v.iter().enumerate() {
                    put(&mut b, vo + c * w, u64::from(*x), w);
                }
                mem.write(arg, &b).map(|()| 0)
            }
            // ELEM_LOCK, ELEM_UNLOCK
            0x14 | 0x15 => mem.read(arg, 64).and_then(|id| find(&id)).map(|_| 0),
            // SUBSCRIBE_EVENTS
            0x16 => {
                let v = mem.read_u32(arg)? as i32;
                if v < 0 {
                    let on = u32::from(self.0.subscribed.load(Ordering::Relaxed));
                    return mem.write(arg, &on.to_le_bytes()).map(|()| 0);
                }
                self.0.subscribed.store(v > 0, Ordering::Relaxed);
                if v == 0 {
                    self.0.events.lock().unwrap().clear();
                }
                Ok(0)
            }
            // ELEM_ADD, ELEM_REPLACE: no room for user elements.
            0x17 | 0x18 => Err(ENOMEM),
            0x19 => Err(ENOENT),
            // TLV_*: no dB scales.
            0x1a..=0x1c => Err(ENXIO),
            // HWDEP_NEXT_DEVICE, RAWMIDI_NEXT_DEVICE, UMP_NEXT_DEVICE: none.
            0x20 | 0x40 | 0x43 => minus_one(mem),
            0x21 | 0x41 | 0x44 | 0x45 => Err(ENXIO),
            0x42 => Ok(0),
            // PCM_NEXT_DEVICE: device 0 only.
            0x30 => {
                let d = mem.read_u32(arg)? as i32;
                let next: i32 = if d < 0 { 0 } else { -1 };
                mem.write(arg, &next.to_le_bytes()).map(|()| 0)
            }
            // PCM_INFO
            0x31 => {
                let b = mem.read(arg, 288)?;
                let (dev, sub, stream) = (get(&b, 0, 4), get(&b, 4, 4), get(&b, 8, 4));
                if dev != 0 {
                    return Err(ENXIO);
                }
                if stream > 1 {
                    return Err(EINVAL);
                }
                if sub != 0 {
                    return Err(ENXIO);
                }
                let st = self.0.sound.0.st.lock().unwrap();
                let avail = u32::from(st.streams[stream as usize].owner.is_none());
                drop(st);
                mem.write(arg, &pcm::pcm_info(stream as usize, avail))
                    .map(|()| 0)
            }
            // PCM_PREFER_SUBDEVICE
            0x32 => mem.read_u32(arg).map(|_| 0),
            // POWER, POWER_STATE (D0).
            0xd0 => Err(ENOPROTOOPT),
            0xd1 => mem.write(arg, &0u32.to_le_bytes()).map(|()| 0),
            _ => Err(ENOTTY),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn elements_are_found_by_number_or_name() {
        let mut id = elem_id(2);
        assert_eq!(find(&id), Ok(2));
        id[..4].fill(0);
        assert_eq!(find(&id), Ok(2), "by name");
        id[16] = b'X';
        assert_eq!(find(&id), Err(ENOENT));
        let mut m = Mixer::default();
        assert!(m.set(0, [50, 200]));
        assert_eq!(m.get(0), [50, 100], "clamped");
        assert!(!m.set(0, [50, 100]));
        assert!(m.set(1, [1, 0]));
        assert_eq!(m.gain(PLAYBACK), [50, 0]);
    }
}
