//! evdev open descriptions, their independent queues and the held state
//! of the two devices. Repeat delays exclude time spent in a snapshot.

use super::{
    Arc, AtomicBool, ClientInner, ClientState, DEVICES, Evdev, EvdevFile, Event, KEY_MAX, Mutex,
    Ordering, QUEUE, Shared, Weak,
};
use crate::snapshot::rec::{Bytes, record};
use std::collections::BTreeMap;

record! {
    pub struct Image {
        1 => devices: Vec<Device>,
        2 => next_client: u64,
        3 => hires: (u64,u64),
        4 => clicks: (i32,i32),
        5 => repeat: Option<(u16,u64)>,
    }
}
record! {
    pub struct Device {
        1 => keys: Bytes,
        2 => leds: u16,
        3 => abs: (i32,i32),
        4 => rep: (u32,u32),
        5 => grab: Option<u64>,
        6 => files: Vec<File>,
    }
}
record! {
    pub struct File {
        1 => id: u64,
        2 => nonblock: bool,
        3 => revoked: bool,
        4 => clock: u32,
        5 => queue: Vec<Packet>,
    }
}
record! {
    pub struct Packet {
        1 => mono_ns: u64,
        2 => real_ns: u64,
        3 => ty: u16,
        4 => code: u16,
        5 => value: i32,
    }
}

impl EvdevFile {
    pub(in crate::kernel) fn snapshot_id(&self) -> u64 {
        self.0.id as u64
    }
}

impl Evdev {
    pub(in crate::kernel) fn snapshot(&self) -> Image {
        let _delivery = self.0.delivery.lock().unwrap();
        let repeat = self.0.rep.lock().unwrap();
        let st = self.0.st.lock().unwrap();
        let devices = st
            .devs
            .iter()
            .map(|dev| {
                let files = dev
                    .clients
                    .iter()
                    .filter_map(Weak::upgrade)
                    .map(|f| {
                        let s = f.st.lock().unwrap();
                        File {
                            id: f.id as u64,
                            nonblock: f.nonblock.load(Ordering::Relaxed),
                            revoked: s.revoked,
                            clock: s.clock,
                            queue: s
                                .queue
                                .iter()
                                .map(|e| Packet {
                                    mono_ns: e.mono_ns,
                                    real_ns: e.real_ns,
                                    ty: e.ty,
                                    code: e.code,
                                    value: e.value,
                                })
                                .collect(),
                        }
                    })
                    .collect();
                Device {
                    keys: Bytes(dev.keys.to_vec()),
                    leds: dev.leds,
                    abs: dev.abs.into(),
                    rep: dev.rep.into(),
                    grab: dev.grab.map(|id| id as u64),
                    files,
                }
            })
            .collect();
        Image {
            devices,
            next_client: self.0.next_client.load(Ordering::Relaxed),
            hires: st.scroll_hires.map(f64::to_bits).into(),
            clicks: st.scroll_clicks.into(),
            repeat: repeat.map(|(key, due)| (key, due.saturating_sub(Self::host_ns()))),
        }
    }

    pub(in crate::kernel) fn restore_input(
        &self,
        image: &Image,
    ) -> Result<BTreeMap<u64, EvdevFile>, &'static str> {
        if image.devices.len() != DEVICES.len()
            || image.next_client == 0
            || image.next_client >= usize::MAX as u64
        {
            return Err("invalid input devices");
        }
        let mut st = Shared {
            scroll_hires: [f64::from_bits(image.hires.0), f64::from_bits(image.hires.1)],
            scroll_clicks: image.clicks.into(),
            ..Shared::default()
        };
        if !st.scroll_hires.iter().all(|v| v.is_finite()) {
            return Err("invalid input scroll position");
        }
        let mut files = BTreeMap::new();
        for (dev, d) in image.devices.iter().enumerate() {
            let state = &mut st.devs[dev];
            state.keys = d
                .keys
                .0
                .as_slice()
                .try_into()
                .map_err(|_| "invalid key bitmap")?;
            state.leds = d.leds;
            state.abs = d.abs.into();
            state.rep = d.rep.into();
            for f in &d.files {
                if f.id == 0
                    || f.id >= image.next_client
                    || files.contains_key(&f.id)
                    || f.queue.len() > QUEUE
                    || !matches!(f.clock, 0 | 1 | 7)
                {
                    return Err("invalid input file or queue");
                }
                let file = Arc::new(ClientInner {
                    ev: self.clone(),
                    dev,
                    id: f.id as usize,
                    nonblock: AtomicBool::new(f.nonblock),
                    st: Mutex::new(ClientState {
                        clock: f.clock,
                        revoked: f.revoked,
                        queue: f
                            .queue
                            .iter()
                            .map(|e| Event {
                                mono_ns: e.mono_ns,
                                real_ns: e.real_ns,
                                ty: e.ty,
                                code: e.code,
                                value: e.value,
                            })
                            .collect(),
                    }),
                });
                state.clients.push(Arc::downgrade(&file));
                files.insert(f.id, EvdevFile(file));
            }
            if let Some(id) = d.grab {
                if files.get(&id).is_none_or(|f| f.index() != dev) {
                    return Err("invalid input grab");
                }
                state.grab = Some(id as usize);
            }
        }
        if let Some((code, left)) = image.repeat {
            if usize::from(code) > KEY_MAX || left > u64::from(u32::MAX) * 1_000_000 {
                return Err("invalid input key repeat");
            }
            *self.0.rep.lock().unwrap() = Some((code, left));
        }
        self.0
            .next_client
            .store(image.next_client, Ordering::Relaxed);
        *self.0.st.lock().unwrap() = st;
        Ok(files)
    }

    /// The receiver calls this once at resume, after handoff commit.
    pub(in crate::kernel) fn resume_input(&self) {
        if self.0.rep_thread.load(Ordering::Acquire) {
            return;
        }
        let mut repeat = self.0.rep.lock().unwrap();
        if let Some((_, left)) = repeat.as_mut() {
            *left = Self::host_ns().saturating_add(*left);
            self.start_repeat();
        }
    }
}
