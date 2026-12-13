//! The clipboard between the guest's clients and the world outside (a VNC
//! viewer's, through [`crate::console::Clipboard`]).
//!
//! Guest to outside: when a client sets the selection to a source offering
//! text, nixvm asks it for the text as any client pasting would — a
//! `wl_data_source.send` with the write end of a pipe whose read end nixvm
//! keeps — and reads the pipe over the next turns until the client closes it.
//!
//! Outside to guest: nixvm itself becomes the selection's owner, a source of
//! its own ([`OWN_SOURCE`]) offering the text in the usual text MIME types;
//! a client that pastes gets the text written into the pipe it passed with
//! `wl_data_offer.receive`.

use super::server::{Compositor, Data, SurfRef};
use super::wire::Ev;
use crate::kernel::{Kernel, ServedFd};

/// The selection when nixvm owns it (no client has id 0).
pub const OWN_SOURCE: SurfRef = (0, 0);

/// What nixvm's own source offers.
pub const OWN_MIMES: [&str; 5] = [
    "text/plain;charset=utf-8",
    "UTF8_STRING",
    "text/plain",
    "TEXT",
    "STRING",
];

/// The most clipboard text nixvm reads from a client.
const MAX_TEXT: usize = 8 << 20;

/// The most pastes of nixvm's text in flight at once.
const MAX_WRITES: usize = 16;

/// A client's selection being read.
pub struct ClipRead {
    src: SurfRef,
    fd: ServedFd,
    buf: Vec<u8>,
}

/// The clipboard's side of the compositor.
#[derive(Default)]
pub struct ClipState {
    /// The text nixvm offers while it owns the selection.
    pub(super) own: Vec<u8>,
    /// The selection last seen, so a change starts a read.
    pub(super) seen: Option<SurfRef>,
    /// The client selection being read, if any.
    read: Option<ClipRead>,
    /// Pastes of nixvm's text: the pipe, how much of the text went in.
    writes: Vec<(ServedFd, usize)>,
    /// Text read from a client and not yet handed to the display.
    pub got: Option<String>,
    /// The selection's text, once known: nixvm's own, or what its owner
    /// gave when asked.
    pub text: Option<Vec<u8>>,
    /// Bumped each time the selection changes hands.
    pub serial: u64,
    /// The selection is nixvm's on behalf of the X clipboard (see
    /// [`super::xwm`]): it came from there.
    pub from_x: bool,
}

impl ClipState {
    /// Whether a read or write is in flight (the compositor's turn must
    /// keep coming to move it).
    pub fn busy(&self) -> bool {
        self.read.is_some() || !self.writes.is_empty()
    }

    /// Whether the selection's text is on its way from its owner.
    pub fn reading(&self) -> bool {
        self.read.is_some()
    }
}

/// The text MIME type a source offers that nixvm reads, best first.
fn text_mime(mimes: &[String]) -> Option<&str> {
    OWN_MIMES
        .iter()
        .find_map(|want| mimes.iter().find(|m| m.as_str() == *want))
        .map(String::as_str)
}

impl Compositor {
    /// Make nixvm the selection's owner, offering `text`.
    pub fn set_own_selection(&mut self, text: &str) {
        if let Some(old) = self.selection
            && old != OWN_SOURCE
        {
            self.send(old.0, Ev::new(old.1, 2)); // wl_data_source.cancelled
        }
        self.clip.own = text.as_bytes().to_vec();
        self.clip.text = Some(self.clip.own.clone());
        self.clip.serial += 1;
        self.clip.from_x = false;
        self.selection = Some(OWN_SOURCE);
        self.clip.seen = Some(OWN_SOURCE);
        if let Some(f) = self.kb_focus {
            self.send_selection(f.0);
        }
    }

    /// Make nixvm the selection's owner with `text` from the X clipboard:
    /// as [`Self::set_own_selection`], and the world outside hears of it.
    pub fn set_x_selection(&mut self, text: &str) {
        self.set_own_selection(text);
        self.clip.from_x = true;
        self.clip.got = Some(text.to_string());
    }

    /// A client pastes nixvm's text into `fd`.
    pub fn paste_own(&mut self, kernel: &Kernel, fd: ServedFd) {
        if self.clip.writes.len() >= MAX_WRITES {
            kernel.served_close_fd(fd);
            return;
        }
        self.clip.writes.push((fd, 0));
    }

    /// Move the clipboard along: start reading a new client selection,
    /// read what came, write what's owed.
    pub fn clipboard_turn(&mut self, kernel: &Kernel) {
        if self.selection != self.clip.seen {
            self.clip.seen = self.selection;
            self.clip.serial += 1;
            self.clip.from_x = false;
            self.clip.text = None;
            if let Some(r) = self.clip.read.take() {
                kernel.served_close_fd(r.fd);
            }
            if let Some(src) = self.selection.filter(|&s| s != OWN_SOURCE) {
                self.start_read(kernel, src);
            }
        }
        if let Some(r) = &mut self.clip.read {
            match kernel.served_pipe_read(&r.fd, &mut r.buf, MAX_TEXT) {
                Some(false) if r.buf.len() < MAX_TEXT => {}
                _ => {
                    let r = self.clip.read.take().unwrap();
                    kernel.served_close_fd(r.fd);
                    // A source that vanished before writing anything gave
                    // no text, not an empty one.
                    if !r.buf.is_empty() || self.selection == Some(r.src) {
                        self.clip.got = Some(String::from_utf8_lossy(&r.buf).into_owned());
                    }
                    if self.selection == Some(r.src) {
                        self.clip.text = Some(r.buf);
                    }
                }
            }
        }
        let own = &self.clip.own;
        let mut done = Vec::new();
        for (i, (fd, off)) in self.clip.writes.iter_mut().enumerate() {
            match kernel.served_pipe_write(fd, &own[(*off).min(own.len())..]) {
                Some(n) => {
                    *off += n;
                    if *off >= own.len() {
                        done.push(i);
                    }
                }
                None => done.push(i),
            }
        }
        for i in done.into_iter().rev() {
            let (fd, _) = self.clip.writes.swap_remove(i);
            kernel.served_close_fd(fd);
        }
    }

    /// Ask client source `src` for its text.
    fn start_read(&mut self, kernel: &Kernel, src: SurfRef) {
        let mime = match self.object(src.0, src.1).map(|o| &o.data) {
            Some(Data::Mimes(m)) => text_mime(m).map(str::to_string),
            _ => None,
        };
        let Some(mime) = mime else {
            return;
        };
        let Some(c) = self.clients.get_mut(&src.0) else {
            return;
        };
        let (rd, wr) = kernel.served_pipe();
        c.send_fd(Ev::new(src.1, 1).string(&mime), wr); // wl_data_source.send
        self.clip.read = Some(ClipRead {
            src,
            fd: rd,
            buf: Vec::new(),
        });
    }
}
