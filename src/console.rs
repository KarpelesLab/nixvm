//! The VM's console as the outside world sees it: a screen to look at,
//! input to send, sound to hear and send, and a clipboard to share.
//!
//! Two sides meet here. The *devices* are what the guest drives: nixvm's
//! built-in Wayland compositor ([`crate::display`]), or the emulated
//! display, input and sound devices a guest's own X server or Wayland
//! compositor uses (DRM/KMS, evdev, ALSA). The *frontends* are what a user
//! connects with from outside: a VNC server today, other protocols later.
//! A frontend only ever talks to a [`Console`], so it works the same
//! whichever device makes the picture.
//!
//! Every method is called from the frontend's own threads and must not
//! block on the guest: devices keep the latest state behind their own
//! locks and the scheduler's services move it in and out of the guest.

use std::sync::Arc;

pub use crate::display::Input;

/// A frame: `width * height` pixels, 4 bytes each, rows `stride` bytes
/// apart, in [`PixelFormat`] order.
#[derive(Debug, Clone, Copy)]
pub struct Frame<'a> {
    /// The pixels.
    pub data: &'a [u8],
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Bytes from one row to the next.
    pub stride: u32,
    /// How the 4 bytes of a pixel are laid out.
    pub format: PixelFormat,
    /// What changed since the generation the caller passed to
    /// [`Screen::frame`], as rectangles `(x, y, w, h)`; empty means all of it.
    pub damage: &'a [(u32, u32, u32, u32)],
}

/// The byte order of a 32-bit pixel in memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum PixelFormat {
    /// R, G, B, A (what [`crate::display::Display::frame`] gives).
    Rgba8888,
    /// B, G, R, X: DRM's `XRGB8888` on a little-endian host, what most KMS
    /// clients scan out.
    Bgrx8888,
}

/// Something that makes the picture.
pub trait Screen: Send + Sync {
    /// The current size in pixels.
    fn size(&self) -> (u32, u32);
    /// Bumped each time the picture changes.
    fn generation(&self) -> u64;
    /// Show the current frame to `show` if it changed since `since` (a
    /// [`Self::generation`] the caller saw), and return the generation
    /// shown; `None` if nothing changed or there is no picture yet. A
    /// `since` the screen never had (frontends pass `u64::MAX`) asks for
    /// the current frame whatever it is.
    fn frame(&self, since: u64, show: &mut dyn FnMut(Frame<'_>)) -> Option<u64>;
    /// The current guest picture as a PNG. A frontend periodically saving
    /// frames should leave the last one in place on `None`, e.g. when a
    /// display has no connected clients. Optional for custom screens.
    fn capture_png(&self) -> Option<Vec<u8>> {
        None
    }
    /// The frontend's viewport is now `width` × `height`: a device that can
    /// change mode (a hotplugged connector's preferred mode, the built-in
    /// compositor's size) follows it. The default ignores it.
    fn request_size(&self, width: u32, height: u32) {
        let _ = (width, height);
    }
}

/// Where input from the frontend goes.
pub trait Controls: Send + Sync {
    /// Deliver an event. Pointer positions are in the [`Screen`]'s pixels.
    fn input(&self, ev: Input);
}

/// A stream of interleaved signed 16-bit little-endian samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioFormat {
    /// Samples per second per channel.
    pub rate: u32,
    /// Interleaved channels.
    pub channels: u16,
}

/// The guest's sound output, for the frontend to play.
pub trait AudioOut: Send + Sync {
    /// The format of what [`Self::read`] gives, if anything is playing.
    fn format(&self) -> Option<AudioFormat>;
    /// Move up to `buf.len()` bytes of played sound into `buf`; returns
    /// how many. Never blocks.
    fn read(&self, buf: &mut [u8]) -> usize;
}

/// Sound from the frontend for the guest to record.
pub trait AudioIn: Send + Sync {
    /// The format the guest is recording in, if it is.
    fn format(&self) -> Option<AudioFormat>;
    /// Hand recorded bytes to the guest; returns how many it took.
    fn write(&self, data: &[u8]) -> usize;
}

/// The guest's clipboard, as text.
pub trait Clipboard: Send + Sync {
    /// Bumped each time the guest's clipboard changes.
    fn generation(&self) -> u64;
    /// The guest's clipboard text, if it has some.
    fn get(&self) -> Option<String>;
    /// Set the guest's clipboard to `text` (the frontend's user copied it).
    fn set(&self, text: &str);
}

/// What a frontend serves: a screen, and whichever of the rest the VM has.
#[derive(Clone, Default)]
pub struct Console {
    /// The picture.
    pub screen: Option<Arc<dyn Screen>>,
    /// Keyboard and pointer.
    pub controls: Option<Arc<dyn Controls>>,
    /// Sound out of the guest.
    pub audio_out: Option<Arc<dyn AudioOut>>,
    /// Sound into the guest.
    pub audio_in: Option<Arc<dyn AudioIn>>,
    /// The clipboard.
    pub clipboard: Option<Arc<dyn Clipboard>>,
}

impl std::fmt::Debug for Console {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Console")
            .field("screen", &self.screen.is_some())
            .field("controls", &self.controls.is_some())
            .field("audio_out", &self.audio_out.is_some())
            .field("audio_in", &self.audio_in.is_some())
            .field("clipboard", &self.clipboard.is_some())
            .finish()
    }
}
