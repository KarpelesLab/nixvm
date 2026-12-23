//! Modesetting state while the guest is stopped. Pixel storage belongs to
//! the snapshot memory objects. A handle, a PRIME fd and the scanout can
//! all name one object, even after the mapping or handle went away.

use super::{
    Arc, AtomicBool, Blob, Bo, CARD_NODE, FIRST_ID, FORMATS, Fb, FileInner, FileObj, FileState,
    HashMap, Kms, KmsDmaBuf, KmsFile, MAX_BO, MAX_DIM, MAX_EVENTS, Mode, ModeState, Mutex,
    Ordering, PAGE_SIZE, Pending, PlaneState, VBLANK_NS, VblankWait, Weak,
};
use crate::snapshot::SnapshotError;
use crate::snapshot::rec::{Bytes, record};
use std::collections::BTreeMap;

record! {
    pub struct Image {
        1 => preferred: (u32,u32),
        2 => epoch: u64,
        3 => unplugged: Option<(u64,Option<u64>)>,
        4 => edid: u32,
        5 => next_id: u32,
        6 => next_file: u64,
        7 => master: Option<u64>,
        8 => base_ns: u64,
        9 => generation: u64,
        10 => shown: bool,
        11 => active: bool,
        12 => connected: bool,
        13 => mode: Option<Bytes>,
        14 => mode_blob: u32,
        15 => dpms: u64,
        16 => primary: Plane,
        17 => cursor: Plane,
        18 => buffers: Vec<u32>,
        19 => fbs: Vec<Framebuffer>,
        20 => blobs: Vec<Property>,
        21 => files: Vec<Card>,
        22 => pending: Option<Flip>,
        23 => waits: Vec<(u64,(u64,u64))>,
    }
}

record! {
    pub struct Plane {
        1 => fb: Option<u32>,
        2 => on_crtc: bool,
        3 => src: Vec<u32>,
        4 => dst: ((i32,i32),(u32,u32)),
    }
}
record! {
    pub struct Framebuffer {
        1 => id: u32,
        2 => owner: u64,
        3 => listed: bool,
        4 => size: (u32,u32),
        5 => format: u32,
        6 => pitch: u32,
        7 => offset: u32,
        8 => modifier: Option<u64>,
        9 => buffer: u32,
    }
}
record! {
    pub struct Property {
        1 => id: u32,
        2 => owner: u64,
        3 => data: Bytes,
    }
}
record! {
    pub struct Card {
        1 => id: u64,
        2 => nonblock: bool,
        3 => atomic: bool,
        4 => universal: bool,
        5 => next_handle: u32,
        6 => handles: Vec<(u32,u32)>,
        7 => events: Vec<Bytes>,
    }
}
record! {
    pub struct Flip {
        1 => due_ns: u64,
        2 => seq: u64,
        3 => event: Option<(u64,u64)>,
    }
}

/// The ids below are original per-device file ids. Buffer numbers are
/// local to this image and assigned in first-reference order.
#[derive(Default)]
pub(in crate::kernel) struct Files {
    cards: BTreeMap<u64, KmsFile>,
    buffers: Vec<Arc<Bo>>,
}

impl Files {
    pub(in crate::kernel) fn card(&mut self, file: &KmsFile) -> u64 {
        let id = file.0.id as u64;
        self.cards.entry(id).or_insert_with(|| file.clone());
        id
    }

    pub(in crate::kernel) fn dma(&mut self, dma: &KmsDmaBuf) -> u64 {
        u64::from(self.buffer(&dma.0))
    }

    fn buffer(&mut self, bo: &Arc<Bo>) -> u32 {
        if let Some(n) = self.buffers.iter().position(|b| Arc::ptr_eq(b, bo)) {
            return n as u32;
        }
        let n = self.buffers.len() as u32;
        self.buffers.push(Arc::clone(bo));
        n
    }

    pub(in crate::kernel) fn get_card(&self, id: u64) -> Option<KmsFile> {
        self.cards.get(&id).cloned()
    }

    pub(in crate::kernel) fn get_dma(&self, id: u64) -> Option<KmsDmaBuf> {
        self.buffers
            .get(usize::try_from(id).ok()?)
            .cloned()
            .map(KmsDmaBuf)
    }

    pub(in crate::kernel) fn capture(
        mut self,
        dev: &Kms,
        mut object: impl FnMut(&Arc<FileObj>) -> Result<u32, SnapshotError>,
    ) -> Result<Image, SnapshotError> {
        dev.tick();
        let cards = std::mem::take(&mut self.cards);
        let _delivery = dev.0.delivery.lock().unwrap();
        let st = dev.0.st.lock().unwrap();
        let ms = &st.ms;
        let plane = |p: &PlaneState| Plane {
            fb: p.fb.as_ref().map(|f| f.id),
            on_crtc: p.on_crtc,
            src: p.src.to_vec(),
            dst: ((p.dst.0, p.dst.1), (p.dst.2, p.dst.3)),
        };
        let mut files = Vec::new();
        for (&id, file) in &cards {
            let s = file.0.st.lock().unwrap();
            let mut handles: Vec<_> = s.handles.iter().collect();
            handles.sort_unstable_by_key(|&(&h, _)| h);
            files.push(Card {
                id,
                nonblock: file.nonblock(),
                atomic: s.atomic,
                universal: s.universal,
                next_handle: s.next_handle,
                handles: handles
                    .into_iter()
                    .map(|(&h, bo)| (h, self.buffer(bo)))
                    .collect(),
                events: s.events.iter().cloned().map(Bytes).collect(),
            });
        }
        // CLOSEFB leaves a plane's reference intact. A legacy cursor is
        // likewise private to its plane and never listed to clients.
        let mut all = BTreeMap::new();
        for f in st
            .fbs
            .values()
            .chain(ms.primary.fb.iter())
            .chain(ms.cursor.fb.iter())
        {
            all.insert(f.id, f);
        }
        let fbs = all
            .into_values()
            .map(|f| Framebuffer {
                id: f.id,
                owner: f.owner as u64,
                listed: st.fbs.contains_key(&f.id),
                size: (f.width, f.height),
                format: f.format,
                pitch: f.pitch,
                offset: f.offset,
                modifier: f.modifier,
                buffer: self.buffer(&f.bo),
            })
            .collect();
        let mut blobs: Vec<_> = st
            .blobs
            .iter()
            .map(|(&id, b)| Property {
                id,
                owner: b.owner as u64,
                data: Bytes(b.data.clone()),
            })
            .collect();
        blobs.sort_unstable_by_key(|b| b.id);
        let mut buffers = Vec::new();
        for bo in &self.buffers {
            #[cfg(feature = "gpu")]
            if bo.gpu.is_some() {
                return Err(SnapshotError::Unsupported(
                    "a GPU buffer imported into KMS".into(),
                ));
            }
            buffers.push(object(&bo.obj)?);
        }
        let event = |f: &Weak<FileInner>, data| f.upgrade().map(|f| (f.id as u64, data));
        Ok(Image {
            preferred: st.pref,
            epoch: st.epoch,
            unplugged: st.unplugged,
            edid: st.edid,
            next_id: st.next_id,
            next_file: dev.0.next_file.load(Ordering::Relaxed),
            master: st.master.map(|n| n as u64),
            base_ns: st.base_ns,
            generation: st.generation,
            shown: st.shown_any,
            active: ms.active,
            connected: ms.connected,
            mode: ms.mode.map(|m| Bytes(m.0.to_vec())),
            mode_blob: ms.mode_blob,
            dpms: ms.dpms,
            primary: plane(&ms.primary),
            cursor: plane(&ms.cursor),
            buffers,
            fbs,
            blobs,
            files,
            pending: st.pending.as_ref().map(|p| Flip {
                due_ns: p.due_ns,
                seq: p.seq,
                event: p.event.as_ref().and_then(|(f, data)| event(f, *data)),
            }),
            waits: st
                .waits
                .iter()
                .filter_map(|w| Some((w.seq, event(&w.file, w.user_data)?)))
                .collect(),
        })
    }
}

impl Image {
    pub(in crate::kernel) fn restore(
        &self,
        dev: &Kms,
        objects: &[Arc<FileObj>],
    ) -> Result<Files, &'static str> {
        let valid_size = |(w, h)| (1..=MAX_DIM).contains(&w) && (1..=MAX_DIM).contains(&h);
        if !valid_size(self.preferred)
            || self.next_id == u32::MAX
            || self.next_file == 0
            || self.next_file >= usize::MAX as u64
            || self.generation == u64::MAX
            || self.epoch >= u64::MAX - 1
            || self.unplugged.is_some_and(|(a, b)| {
                a > u64::MAX - 1_000_000_000 || b.is_some_and(|x| x > u64::MAX - 1_000_000_000)
            })
        {
            return Err("invalid KMS display geometry or counter");
        }
        let mut files = Files::default();
        let mut seen = std::collections::HashSet::new();
        for &idx in &self.buffers {
            let obj = objects
                .get(idx as usize)
                .ok_or("missing KMS buffer storage")?;
            let size = obj.size();
            if !seen.insert(idx)
                || !obj.is_shmem()
                || size == 0
                || size > MAX_BO
                || !size.is_multiple_of(PAGE_SIZE)
            {
                return Err("invalid KMS buffer storage");
            }
            obj.set_origin(CARD_NODE);
            files.buffers.push(Arc::new(Bo {
                obj: Arc::clone(obj),
                size,
                #[cfg(feature = "gpu")]
                gpu: None,
            }));
        }
        let buffer = |n: u32| {
            files
                .buffers
                .get(n as usize)
                .cloned()
                .ok_or("missing KMS buffer")
        };
        for f in &self.files {
            if f.id == 0
                || f.id >= self.next_file
                || files.cards.contains_key(&f.id)
                || f.events.len() > MAX_EVENTS
                || f.events.iter().any(|e| e.0.len() != 32)
                || f.next_handle == 0
                || f.next_handle == u32::MAX
            {
                return Err("invalid KMS open file");
            }
            let mut handles = HashMap::new();
            for &(h, idx) in &f.handles {
                if h == 0 || h >= f.next_handle || handles.insert(h, buffer(idx)?).is_some() {
                    return Err("invalid KMS buffer handle");
                }
            }
            files.cards.insert(
                f.id,
                KmsFile(Arc::new(FileInner {
                    dev: dev.clone(),
                    id: f.id as usize,
                    nonblock: AtomicBool::new(f.nonblock),
                    st: Mutex::new(FileState {
                        handles,
                        next_handle: f.next_handle,
                        atomic: f.atomic,
                        universal: f.universal,
                        events: f.events.iter().map(|e| e.0.clone()).collect(),
                    }),
                })),
            );
        }
        let owns = |owner| owner == 0 || files.cards.contains_key(&owner);
        if self.master.is_some_and(|m| !files.cards.contains_key(&m)) {
            return Err("missing KMS master");
        }
        let mut blobs = HashMap::new();
        for b in &self.blobs {
            if !(FIRST_ID..self.next_id).contains(&b.id)
                || !owns(b.owner)
                || b.data.0.is_empty()
                || b.data.0.len() > 1 << 20
                || blobs
                    .insert(
                        b.id,
                        Blob {
                            data: b.data.0.clone(),
                            owner: b.owner as usize,
                        },
                    )
                    .is_some()
            {
                return Err("invalid KMS property blob");
            }
        }
        if [FIRST_ID, FIRST_ID + 1, self.edid]
            .iter()
            .any(|k| !blobs.contains_key(k))
        {
            return Err("missing KMS connector property");
        }
        let mut all = HashMap::new();
        let mut fbs = HashMap::new();
        for f in &self.fbs {
            let (width, height) = f.size;
            let bo = buffer(f.buffer)?;
            if !valid_size(f.size)
                || !FORMATS.contains(&f.format)
                || f.pitch < width * 4
                || u64::from(f.offset)
                    + u64::from(height - 1) * u64::from(f.pitch)
                    + u64::from(width) * 4
                    > bo.size
                || !(FIRST_ID..self.next_id).contains(&f.id)
                || blobs.contains_key(&f.id)
                || (f.listed && !owns(f.owner))
                || f.owner >= self.next_file
                || all.contains_key(&f.id)
            {
                return Err("invalid KMS framebuffer");
            }
            let fb = Arc::new(Fb {
                id: f.id,
                owner: f.owner as usize,
                width,
                height,
                format: f.format,
                pitch: f.pitch,
                offset: f.offset,
                modifier: f.modifier,
                bo,
            });
            if f.listed {
                fbs.insert(f.id, Arc::clone(&fb));
            }
            all.insert(f.id, fb);
        }
        let plane = |p: &Plane| -> Result<PlaneState, &'static str> {
            let ((x, y), (w, h)) = p.dst;
            Ok(PlaneState {
                fb: p
                    .fb
                    .map(|n| all.get(&n).cloned().ok_or("missing KMS plane framebuffer"))
                    .transpose()?,
                on_crtc: p.on_crtc,
                src: p
                    .src
                    .as_slice()
                    .try_into()
                    .map_err(|_| "invalid KMS source rectangle")?,
                dst: (x, y, w, h),
            })
        };
        let ms = ModeState {
            active: self.active,
            connected: self.connected,
            mode: self
                .mode
                .as_ref()
                .map(|b| Mode::from_bytes(&b.0).ok_or("invalid KMS mode"))
                .transpose()?,
            mode_blob: self.mode_blob,
            dpms: self.dpms,
            primary: plane(&self.primary)?,
            cursor: plane(&self.cursor)?,
        };
        let event = |(id, data)| {
            files
                .cards
                .get(&id)
                .map(|f| (Arc::downgrade(&f.0), data))
                .ok_or("missing KMS event recipient")
        };
        let mut waits = Vec::new();
        for &(seq, e) in &self.waits {
            let (file, user_data) = event(e)?;
            if seq > (u64::MAX - self.base_ns) / VBLANK_NS {
                return Err("invalid KMS vblank");
            }
            waits.push(VblankWait {
                seq,
                file,
                user_data,
            });
        }
        let pending = if let Some(p) = &self.pending {
            Some(Pending {
                due_ns: p.due_ns,
                seq: p.seq,
                event: p.event.map(event).transpose()?,
            })
        } else {
            None
        };
        // No fallible operation while holding the lock. Dropping a file on
        // error can release its framebuffers and takes this same lock.
        let mut st = dev.0.st.lock().unwrap();
        st.ms = ms;
        st.epoch = self.epoch;
        st.unplugged = self.unplugged;
        st.edid = self.edid;
        st.next_id = self.next_id;
        st.master = self.master.map(|n| n as usize);
        st.fbs = fbs;
        st.blobs_held = blobs.values().map(Blob::cost).sum();
        st.blobs = blobs;
        st.base_ns = self.base_ns;
        st.generation = self.generation;
        st.shown_any = self.shown;
        st.pending = pending;
        st.waits = waits;
        dev.0.next_file.store(self.next_file, Ordering::Relaxed);
        Ok(files)
    }
}
