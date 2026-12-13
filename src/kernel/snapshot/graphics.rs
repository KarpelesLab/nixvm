//! Graphics state is an optional critical chunk. Device descriptions are
//! referenced by ordinary fd images, including duplicates sent over Unix
//! sockets. The memory area owns the buffers and carries each page once.

use super::super::devices::{ConsoleDevices, ConsoleService, DevFile};
use super::super::{Kernel, evdev, kms};
use super::{SnapshotError, corrupt, img, memory, unsupported};
use crate::snapshot::rec::{Bytes, record};
use crate::vcpu::filemap::FileObj;
use std::collections::BTreeMap;
use std::sync::Arc;

pub(super) const COMPAT: u32 = 1;
record! {
    pub struct Image {
        0 => compat: u32,
        1 => kms: Option<kms::snapshot::Image>,
        2 => input: Option<evdev::snapshot::Image>,
        3 => hotplug: Option<(u64, u64)>,
        4 => display: Option<Bytes>,
    }
}

pub(super) fn descriptor(
    files: &mut kms::snapshot::Files,
    dev: &DevFile,
    f: &mut img::FdImage,
) -> Result<(), SnapshotError> {
    let (kind, index) = match dev {
        DevFile::Kms(card) => ("kms", files.card(card)),
        DevFile::DmaBuf(buf) => ("kms-buffer", files.dma(buf)),
        DevFile::Evdev(input) => ("evdev", input.snapshot_id()),
        DevFile::Vt(vt) => ("vt", u64::from(*vt)),
        DevFile::Sound(_) => return Err(unsupported("a sound device")),
    };
    kind.clone_into(&mut f.kind);
    f.index = index;
    Ok(())
}

pub(super) fn blocker(kernel: &Kernel) -> Option<String> {
    for service in &*kernel.services.lock().unwrap() {
        if service
            .snapshot_service()
            .is_some_and(<dyn std::any::Any>::is::<ConsoleService>)
        {
            continue;
        }
        return Some("a built-in display or other service with no snapshot support".into());
    }
    None
}

pub(super) fn capture(
    kernel: &Kernel,
    files: kms::snapshot::Files,
    memory: &mut memory::MemCapture,
) -> Result<Option<Image>, SnapshotError> {
    let mut image = Image {
        compat: COMPAT,
        ..Image::default()
    };
    for service in &*kernel.services.lock().unwrap() {
        if let Some(s) = service
            .snapshot_service()
            .and_then(|s| s.downcast_ref::<ConsoleService>())
        {
            image.hotplug = Some((s.epoch, s.seqnum));
        } else {
            return Err(unsupported(
                "a built-in display or other service with no snapshot support",
            ));
        }
    }
    if let Some(devs) = kernel.console_devices() {
        image.kms = Some(files.capture(&devs.screen, |obj| memory.graphics_object(obj))?);
        image.input = Some(devs.input.snapshot());
    }
    Ok((image.kms.is_some() || image.display.is_some()).then_some(image))
}

#[derive(Default)]
pub(super) struct Load {
    files: kms::snapshot::Files,
    input: BTreeMap<u64, evdev::EvdevFile>,
    vt: bool,
}

impl Load {
    pub(super) fn descriptor(&self, f: &img::FdImage) -> Result<DevFile, SnapshotError> {
        match f.kind.as_str() {
            "kms" => self.files.get_card(f.index).map(DevFile::Kms),
            "kms-buffer" => self.files.get_dma(f.index).map(DevFile::DmaBuf),
            "evdev" => self.input.get(&f.index).cloned().map(DevFile::Evdev),
            "vt" if self.vt && f.index < 8 => Some(DevFile::Vt(f.index as u32)),
            _ => None,
        }
        .ok_or_else(|| corrupt("a descriptor of no display device"))
    }
}

pub(super) fn restore(
    kernel: &Kernel,
    image: Option<&Image>,
    objects: &[Arc<FileObj>],
) -> Result<Load, SnapshotError> {
    let Some(i) = image else {
        return Ok(Load::default());
    };
    match (&i.kms, &i.input, i.hotplug, &i.display) {
        (Some(kms), Some(input), Some((epoch, seq)), None) if seq != u64::MAX => {
            let devs = ConsoleDevices::new(kms.preferred.0, kms.preferred.1);
            kernel
                .attach_console_at(&devs, Some((epoch, seq)))
                .map_err(|_| corrupt("duplicate display devices"))?;
            let files = kms.restore(&devs.screen, objects).map_err(corrupt)?;
            let input = devs.input.restore_input(input).map_err(corrupt)?;
            let _ = kernel.snap.console.set(devs.console());
            Ok(Load {
                files,
                input,
                vt: true,
            })
        }
        _ => Err(corrupt("incomplete or conflicting graphics state")),
    }
}
