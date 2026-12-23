//! The card in a snapshot (docs/snapshot.md, area sound): its streams
//! (parameters, pointers, the clock's position; each buffer is one of the
//! snapshot's memory objects, so a task that mapped it still shares it with
//! the card), the mixer, the sound in transit to and from a frontend, and
//! the open files of its devices, which descriptors name by index.
//!
//! Times are kept as the guest's monotonic clock has them, which carries
//! on over a snapshot: so does a running stream's pointer, from where
//! that clock had it, and time the machine spent stored doesn't play.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use super::{CtlFile, PcmFile, Ring, SndFile, Sound, TimerFile, ctl, pcm};
use crate::console::AudioFormat;
use crate::snapshot::SnapshotError;
use crate::snapshot::image as img;
use crate::snapshot::rec::Bytes;
use crate::vcpu::filemap::FileObj;

/// The most a [`Ring`] holds: half a second of the fastest stream.
const RING_MAX: usize = 192_000 / 2 * 4;

/// The open files of the sound devices a snapshot holds, each once, in
/// the order descriptors name them.
#[derive(Default)]
pub(in crate::kernel) struct Files {
    ctls: Vec<CtlFile>,
    pcms: Vec<PcmFile>,
    timers: Vec<TimerFile>,
}

/// `v`'s index in `list`, found by `same` or added.
fn index<T: Clone>(list: &mut Vec<T>, v: &T, same: impl Fn(&T, &T) -> bool) -> u64 {
    let n = list.iter().position(|k| same(k, v)).unwrap_or_else(|| {
        list.push(v.clone());
        list.len() - 1
    });
    n as u64
}

impl Files {
    /// The kind and index a descriptor of `file` is recorded with.
    pub(in crate::kernel) fn descriptor(&mut self, file: &SndFile) -> (&'static str, u64) {
        match file {
            SndFile::Ctl(f) => ("snd-ctl", index(&mut self.ctls, f, CtlFile::same)),
            SndFile::Pcm(f) => ("snd-pcm", index(&mut self.pcms, f, PcmFile::same)),
            SndFile::Timer(f) => ("snd-timer", index(&mut self.timers, f, TimerFile::same)),
        }
    }

    /// The kinds descriptors on the sound devices are recorded with.
    pub(in crate::kernel) const KINDS: [&'static str; 3] = ["snd-ctl", "snd-pcm", "snd-timer"];

    /// The open file a descriptor recorded as `kind` (one of
    /// [`Self::KINDS`]), `index` names, if there is one.
    pub(in crate::kernel) fn get(&self, kind: &str, index: u64) -> Option<SndFile> {
        let n = usize::try_from(index).ok()?;
        match kind {
            "snd-ctl" => self.ctls.get(n).cloned().map(SndFile::Ctl),
            "snd-pcm" => self.pcms.get(n).cloned().map(SndFile::Pcm),
            "snd-timer" => self.timers.get(n).cloned().map(SndFile::Timer),
            _ => None,
        }
    }
}

fn ring_image(r: &Ring) -> Option<img::SndRingImage> {
    let format = r.format?;
    Some(img::SndRingImage {
        rate: format.rate,
        channels: u32::from(format.channels),
        data: Bytes(r.data.iter().copied().collect()),
        playing: r.playing,
    })
}

fn ring_from(i: Option<&img::SndRingImage>) -> Result<Ring, String> {
    let Some(i) = i else {
        return Ok(Ring::default());
    };
    let channels = u16::try_from(i.channels)
        .ok()
        .filter(|c| (1..=2).contains(c));
    let (Some(channels), true) = (channels, i.rate > 0 && i.data.0.len() <= RING_MAX) else {
        return Err("sound in transit in no format".into());
    };
    Ok(Ring {
        format: Some(AudioFormat {
            rate: i.rate,
            channels,
        }),
        data: i.data.0.iter().copied().collect(),
        playing: i.playing,
    })
}

impl Sound {
    /// The card as a snapshot records it, the machine stopped. `files`:
    /// the open files its descriptors were recorded with; `object` gives a
    /// stream's buffer its index among the snapshot's memory objects.
    pub(in crate::kernel) fn snapshot(
        &self,
        files: &Files,
        object: &mut dyn FnMut(&Arc<FileObj>) -> Result<u32, SnapshotError>,
    ) -> Result<img::SoundImage, SnapshotError> {
        let st = self.0.st.lock().unwrap();
        let mut streams = Vec::with_capacity(2);
        for s in &st.streams {
            // Its file is in a descriptor table (or in flight on a socket);
            // held any other way it couldn't be put back, and the stream
            // would stay taken for good.
            if let Some(owner) = s.owner
                && !files.pcms.iter().any(|f| f.image().id == owner)
            {
                return Err(SnapshotError::Unsupported(
                    "a sound stream whose descriptor is out of reach".into(),
                ));
            }
            let rt = match &s.rt {
                Some(rt) => Some(rt.image(self, object(&rt.buf)?)),
                None => None,
            };
            streams.push(img::SndStreamImage {
                owner: s.owner,
                state: s.state,
                tstamp_type: s.tstamp_type,
                rt,
            });
        }
        let (volume, on) = st.mixer.image();
        drop(st);
        Ok(img::SoundImage {
            compat: img::SOUND_COMPAT,
            streams,
            volume,
            on,
            ctls: files.ctls.iter().map(CtlFile::image).collect(),
            pcms: files.pcms.iter().map(PcmFile::image).collect(),
            timers: files.timers.iter().map(TimerFile::image).collect(),
            next_id: self.0.next_id.load(Ordering::Relaxed),
            played: ring_image(&self.0.out.lock().unwrap()),
            recording: ring_image(&self.0.inp.lock().unwrap()),
        })
    }

    /// Put a snapshot's record into this card (new, attached to the
    /// restored machine): `objects` are the snapshot's memory objects,
    /// restored. Returns the open files, for the descriptors that name
    /// them.
    pub(in crate::kernel) fn restore(
        &self,
        i: &img::SoundImage,
        objects: &[Arc<FileObj>],
    ) -> Result<Files, String> {
        let [playback, capture] = i.streams.as_slice() else {
            return Err("a sound card that isn't a playback and a capture stream".into());
        };
        let mixer = ctl::Mixer::from_image(&i.volume, &i.on)?;
        let mut streams = Vec::with_capacity(2);
        for (dir, s) in [playback, capture].into_iter().enumerate() {
            let rt = match &s.rt {
                Some(r) => {
                    let buf = objects
                        .get(r.buf as usize)
                        .ok_or("a sound stream's buffer is missing")?;
                    buf.set_origin(if dir == pcm::PLAYBACK {
                        super::PLAYBACK_NODE
                    } else {
                        super::CAPTURE_NODE
                    });
                    Some(pcm::Runtime::from_image(r, Arc::clone(buf), self)?)
                }
                None => None,
            };
            // Set up or not, as its state says; and nobody's only if closed.
            if s.state > pcm::PAUSED
                || s.tstamp_type > 2
                || rt.is_none() != (s.state == pcm::OPEN)
                || (s.owner.is_none() && rt.is_some())
            {
                return Err("a sound stream in no state".into());
            }
            // A file of it, and only one.
            let owners = i.pcms.iter().filter(|f| usize::from(f.capture) == dir);
            if owners.map(|f| f.id).collect::<Vec<_>>() != s.owner.into_iter().collect::<Vec<_>>() {
                return Err("a sound stream that isn't its open file's".into());
            }
            streams.push(pcm::Stream {
                owner: s.owner,
                state: s.state,
                rt,
                tstamp_type: s.tstamp_type,
                seen_state: s.state,
                seen_ready: false,
            });
        }
        let out = ring_from(i.played.as_ref())?;
        let inp = ring_from(i.recording.as_ref())?;
        {
            let mut st = self.0.st.lock().unwrap();
            for (slot, s) in st.streams.iter_mut().zip(streams) {
                *slot = s;
            }
            st.mixer = mixer;
        }
        *self.0.out.lock().unwrap() = out;
        *self.0.inp.lock().unwrap() = inp;
        let files = Files {
            pcms: i.pcms.iter().map(|f| PcmFile::restored(self, f)).collect(),
            ctls: i
                .ctls
                .iter()
                .map(|f| CtlFile::restored(self, f))
                .collect::<Result<_, _>>()?,
            timers: i
                .timers
                .iter()
                .map(|f| TimerFile::restored(self, f))
                .collect::<Result<_, _>>()?,
        };
        let used = i.pcms.iter().map(|f| f.id).max().unwrap_or(0);
        self.0
            .next_id
            .store(i.next_id.max(used + 1).max(1), Ordering::Relaxed);
        Ok(files)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vcpu::GuestMemory;
    use crate::vcpu::mem::PAGE_SIZE;

    /// A card in use: a running playback stream of a file, the capture
    /// stream closed, a control file with an event to read, a timer.
    fn in_use() -> img::SoundImage {
        img::SoundImage {
            compat: img::SOUND_COMPAT,
            streams: vec![
                img::SndStreamImage {
                    owner: Some(5),
                    state: pcm::RUNNING,
                    tstamp_type: 1,
                    rt: Some(img::SndRuntimeImage {
                        access: 0,
                        format: super::super::params::FORMAT_S16_LE,
                        channels: 2,
                        rate: 48000,
                        period_size: 480,
                        buffer_size: 1920,
                        buf: 0,
                        boundary: 1920 << 40,
                        tstamp_mode: 1,
                        avail_min: 480,
                        start_threshold: 1,
                        stop_threshold: 1920,
                        silence_threshold: 0,
                        silence_size: 0,
                        period_step: 1,
                        hw_ptr: 96000,
                        appl_ptr: 97000,
                        base_ns: 5_000_000_000,
                        base_pos: 480,
                        tstamp_ns: 6_990_000_000,
                        trigger_ns: Some(5_000_000_000),
                        avail_max: 1900,
                    }),
                },
                img::SndStreamImage::default(),
            ],
            volume: vec![100, 50, 30, 80],
            on: vec![true, true, false, true],
            ctls: vec![img::SndCtlImage {
                subscribed: true,
                nonblock: true,
                events: vec![3, 0],
            }],
            pcms: vec![img::SndPcmFileImage {
                capture: false,
                id: 5,
                nonblock: true,
            }],
            timers: vec![img::SndTimerImage {
                stream: Some(0),
                running: true,
                format: 2,
                ticks: 2,
                pending: 1,
                filter: 1 << 1,
                queue: vec![(6_980_000_000, 7)],
                resolution: 10_000_000,
                lost: 0,
                nonblock: true,
            }],
            next_id: 9,
            played: Some(img::SndRingImage {
                rate: 48000,
                channels: 2,
                data: Bytes(vec![1, 0, 2, 0, 3, 0, 4, 0]),
                playing: true,
            }),
            recording: None,
        }
    }

    #[test]
    fn a_card_in_use_is_restored_as_it_was_recorded() {
        let mem = GuestMemory::new(PAGE_SIZE, 8 << 20);
        let buf = FileObj::new(mem.phys_arc(), mem.allocator(), 2 * PAGE_SIZE, true);
        let objects = [Arc::clone(&buf)];
        let image = in_use();
        let card = Sound::new();
        let files = card.restore(&image, &objects).expect("restore");
        // Descriptors find their files, each kind by its index.
        assert!(matches!(files.get("snd-pcm", 0), Some(SndFile::Pcm(_))));
        assert!(matches!(files.get("snd-ctl", 0), Some(SndFile::Ctl(_))));
        assert!(matches!(files.get("snd-timer", 0), Some(SndFile::Timer(_))));
        assert!(files.get("snd-timer", 1).is_none());
        assert!(files.get("file", 0).is_none());
        // The buffer is the object the memory area restored, under the
        // device's name.
        assert_eq!(buf.origin(), super::super::PLAYBACK_NODE);
        // And it records as it was.
        let again = card
            .snapshot(&files, &mut |obj| {
                assert!(Arc::ptr_eq(obj, &buf));
                Ok(0)
            })
            .expect("snapshot");
        assert_eq!(again, image);
        // The stream is its file's: closing that frees it.
        assert!(card.open_pcm(pcm::PLAYBACK).is_err());
        drop(files);
        assert!(card.open_pcm(pcm::PLAYBACK).is_ok());
    }

    #[test]
    fn a_record_the_card_cannot_have_is_refused() {
        let mem = GuestMemory::new(PAGE_SIZE, 8 << 20);
        let buf = FileObj::new(mem.phys_arc(), mem.allocator(), 2 * PAGE_SIZE, true);
        let objects = [buf];
        let refused = |change: &dyn Fn(&mut img::SoundImage)| {
            let mut image = in_use();
            change(&mut image);
            Sound::new().restore(&image, &objects).err()
        };
        assert_eq!(refused(&|_| ()), None);
        let rt = |i: &mut img::SoundImage, f: &dyn Fn(&mut img::SndRuntimeImage)| {
            f(i.streams[0].rt.as_mut().unwrap());
        };
        for (what, change) in [
            (
                "one stream",
                &(|i: &mut img::SoundImage| i.streams.truncate(1)) as &dyn Fn(&mut img::SoundImage),
            ),
            ("no buffer", &|i| rt(i, &|r| r.buf = 1)),
            ("a format", &|i| rt(i, &|r| r.format = 77)),
            ("nine channels", &|i| rt(i, &|r| r.channels = 9)),
            ("a rate", &|i| rt(i, &|r| r.rate = 1)),
            ("a long buffer", &|i| rt(i, &|r| r.buffer_size = 4096)),
            ("no period", &|i| rt(i, &|r| r.period_size = 0)),
            ("a small boundary", &|i| rt(i, &|r| r.boundary = 100)),
            ("a far pointer", &|i| rt(i, &|r| r.appl_ptr = u64::MAX)),
            ("running, not set up", &|i| i.streams[0].rt = None),
            ("a state", &|i| i.streams[0].state = 9),
            ("nobody's", &|i| i.streams[0].owner = None),
            ("another's", &|i| i.pcms[0].id = 6),
            ("two files", &|i| {
                let again = i.pcms[0].clone();
                i.pcms.push(again);
            }),
            ("a file of a closed stream", &|i| i.pcms[0].capture = true),
            ("a loud mixer", &|i| i.volume[2] = 101),
            ("a short mixer", &|i| i.on.truncate(3)),
            ("an event of no element", &|i| i.ctls[0].events.push(4)),
            ("a timer of no stream", &|i| i.timers[0].stream = Some(2)),
            ("a timer read format", &|i| i.timers[0].format = 3),
            ("three channels to a frontend", &|i| {
                i.played.as_mut().unwrap().channels = 3;
            }),
        ] {
            assert!(refused(change).is_some(), "{what}");
        }
    }
}
