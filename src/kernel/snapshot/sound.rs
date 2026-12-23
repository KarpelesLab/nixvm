//! The sound card (area sound; docs/snapshot.md § 7): its own critical
//! chunk, written when the machine has one. Descriptors on its devices are
//! ordinary fd images (`snd-ctl`, `snd-pcm`, `snd-timer`) naming an open
//! file there by index, so one shared by `dup`, `fork` or a Unix socket
//! stays one; the memory area owns the streams' buffers and carries each
//! page once, mapped or not.

use std::sync::Arc;

use super::super::Kernel;
use super::super::devices::DevFile;
use super::super::sound::Sound;
pub(super) use super::super::sound::snapshot::Files;
use super::{SnapshotError, corrupt, img, memory};
use crate::vcpu::filemap::FileObj;

/// The card's record, with the open files `files` gathered from the
/// descriptors; `None` for a machine without a card.
pub(super) fn capture(
    kernel: &Kernel,
    files: &Files,
    memory: &mut memory::MemCapture,
) -> Result<Option<img::SoundImage>, SnapshotError> {
    let Some(sound) = kernel.sound() else {
        return Ok(None);
    };
    sound
        .snapshot(files, &mut |obj| memory.graphics_object(obj))
        .map(Some)
}

/// `console` (a restored machine's), carrying the restored card's sound
/// both ways, as a machine booted with a card has it.
pub(super) fn console(
    kernel: &Kernel,
    mut console: crate::console::Console,
) -> crate::console::Console {
    if let Some(sound) = kernel.sound() {
        console.audio_out = Some(sound.audio_out());
        console.audio_in = Some(sound.audio_in());
    }
    console
}

/// The restored card's open files, for the descriptors that name them.
#[derive(Default)]
pub(super) struct Load {
    files: Files,
}

impl Load {
    /// The device file a descriptor image of kind `snd-*` names; `None` if
    /// it is of another kind.
    pub(super) fn descriptor(&self, f: &img::FdImage) -> Option<Result<DevFile, SnapshotError>> {
        Files::KINDS.contains(&f.kind.as_str()).then(|| {
            self.files
                .get(&f.kind, f.index)
                .map(DevFile::Sound)
                .ok_or_else(|| corrupt("a descriptor of no sound device"))
        })
    }
}

/// Give the restored machine its card back, as the record `image` has it,
/// its buffers among the restored memory objects `objects`.
pub(super) fn restore(
    kernel: &Kernel,
    image: Option<&img::SoundImage>,
    objects: &[Arc<FileObj>],
) -> Result<Load, SnapshotError> {
    let Some(i) = image else {
        return Ok(Load::default());
    };
    let sound = Sound::new();
    kernel
        .attach_sound_as(&sound, true)
        .map_err(|_| corrupt("two sound cards"))?;
    let files = sound.restore(i, objects).map_err(corrupt)?;
    Ok(Load { files })
}
