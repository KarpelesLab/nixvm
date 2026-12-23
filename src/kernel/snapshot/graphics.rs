//! Graphics state is an optional critical chunk. Device descriptions are
//! referenced by ordinary fd images, including duplicates sent over Unix
//! sockets. The memory area owns the buffers and carries each page once.

use super::super::devices::{ConsoleDevices, ConsoleService, DevFile};
use super::super::sound::SoundService;
use super::super::{Kernel, evdev, kms};
use super::{SnapshotError, corrupt, img, memory, unsupported};
use crate::display::{DisplayImage, Server};
use crate::kernel::{Fd, ServedFd};
use crate::snapshot::rec::record;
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
        4 => display: Option<DisplayImage>,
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
    let mut display = false;
    for service in &*kernel.services.lock().unwrap() {
        match service.snapshot_service() {
            Some(s) if s.is::<ConsoleService>() || s.is::<SoundService>() => {}
            Some(s) if !display && kernel.console_devices().is_none() && s.is::<Server>() => {
                display = true;
                if let Some(reason) = s.downcast_ref::<Server>()?.snapshot_blocker() {
                    return Some(reason);
                }
            }
            _ => return Some("a second display or an unsupported built-in service".into()),
        }
    }
    None
}

/// Preserve Wayland's open files before closing the file-description table.
pub(super) fn services(
    kernel: &Kernel,
    cap: &mut super::FdCapture,
) -> Result<Image, SnapshotError> {
    let mut image = Image {
        compat: COMPAT,
        ..Image::default()
    };
    for service in &*kernel.services.lock().unwrap() {
        let s = service
            .snapshot_service()
            .ok_or_else(|| unsupported("a built-in service"))?;
        if let Some(console) = s.downcast_ref::<ConsoleService>() {
            image.hotplug = Some((console.epoch, console.seqnum));
        } else if s.is::<SoundService>() {
            // Area sound's (`super::sound`).
        } else if let Some(display) = s.downcast_ref::<Server>()
            && image.display.is_none()
            && kernel.console_devices().is_none()
        {
            image.display = Some(display.snapshot(&mut |fd| match &fd.0 {
                f @ Fd::File { .. } => cap.image(f),
                _ => Err(unsupported("a pending Wayland descriptor transfer")),
            })?);
        } else {
            return Err(unsupported(
                "a second display or an unsupported built-in service",
            ));
        }
    }
    Ok(image)
}

pub(super) fn capture(
    kernel: &Kernel,
    mut image: Image,
    files: kms::snapshot::Files,
    memory: &mut memory::MemCapture,
) -> Result<Option<Image>, SnapshotError> {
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
    display: Option<DisplayImage>,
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
    image: Option<Image>,
    objects: &[Arc<FileObj>],
) -> Result<Load, SnapshotError> {
    let Some(i) = image else {
        return Ok(Load::default());
    };
    match (&i.kms, &i.input, i.hotplug, i.display) {
        (None, None, None, Some(display)) => Ok(Load {
            display: Some(display),
            ..Load::default()
        }),
        (Some(kms), Some(input), Some((epoch, seq)), None) if seq != u64::MAX => {
            let devs = ConsoleDevices::new(kms.preferred.0, kms.preferred.1);
            kernel
                .attach_console_at(&devs, Some((epoch, seq)))
                .map_err(|_| corrupt("duplicate display devices"))?;
            let files = kms.restore(&devs.screen, objects).map_err(corrupt)?;
            let input = devs.input.restore_input(input).map_err(corrupt)?;
            let _ = kernel
                .snap
                .console
                .set(super::sound::console(kernel, devs.console()));
            Ok(Load {
                files,
                input,
                vt: true,
                display: None,
            })
        }
        _ => Err(corrupt("incomplete or conflicting graphics state")),
    }
}

pub(super) fn restore_display(
    kernel: &Kernel,
    m: &img::MachineImage,
    fd: &mut super::FdLoad<'_>,
) -> Result<(), SnapshotError> {
    if let Some(display) = fd.graphics.display.take() {
        let display = display.restore(
            kernel,
            &|idx, kind| {
                let i = usize::try_from(idx).map_err(|_| corrupt("invalid display socket"))?;
                m.net
                    .as_ref()
                    .and_then(|n| n.socks.get(i))
                    .and_then(Option::as_ref)
                    .filter(|s| s.domain == 1 && s.kind == kind)
                    .map(|_| i)
                    .ok_or_else(|| corrupt("missing Wayland socket"))
            },
            &|f| match fd.fd(f)? {
                f @ Fd::File { .. } => Ok(ServedFd(f)),
                _ => Err(corrupt("invalid Wayland descriptor")),
            },
        )?;
        let _ = kernel
            .snap
            .console
            .set(super::sound::console(kernel, display.console()));
    }
    Ok(())
}
