//! Just enough of the X11 wire protocol for nixvm's X window manager
//! ([`super::xwm`]) to talk to Xwayland: the connection setup, the
//! requests a window manager and a selection bridge make, and the replies,
//! events and errors that come back. Little-endian only (nixvm's side
//! chooses the byte order), no authorization (Xwayland's `-wm` connection
//! needs none) and no Xlib or xcb: requests are built byte by byte, as the
//! protocol document lays them out.

/// Predefined atoms.
pub mod atom {
    pub const ATOM: u32 = 4;
    pub const CARDINAL: u32 = 6;
    pub const STRING: u32 = 31;
    pub const WINDOW: u32 = 33;
    pub const WM_HINTS: u32 = 35;
    pub const WM_NAME: u32 = 39;
    pub const WM_NORMAL_HINTS: u32 = 40;
    pub const WM_CLASS: u32 = 67;
    pub const WM_TRANSIENT_FOR: u32 = 68;
}

/// Event codes.
pub mod ev {
    pub const CREATE_NOTIFY: u8 = 16;
    pub const DESTROY_NOTIFY: u8 = 17;
    pub const UNMAP_NOTIFY: u8 = 18;
    pub const MAP_NOTIFY: u8 = 19;
    pub const MAP_REQUEST: u8 = 20;
    pub const REPARENT_NOTIFY: u8 = 21;
    pub const CONFIGURE_NOTIFY: u8 = 22;
    pub const CONFIGURE_REQUEST: u8 = 23;
    pub const PROPERTY_NOTIFY: u8 = 28;
    pub const SELECTION_REQUEST: u8 = 30;
    pub const SELECTION_NOTIFY: u8 = 31;
    pub const CLIENT_MESSAGE: u8 = 33;
}

/// Event masks.
pub mod mask {
    pub const STRUCTURE_NOTIFY: u32 = 1 << 17;
    pub const SUBSTRUCTURE_NOTIFY: u32 = 1 << 19;
    pub const SUBSTRUCTURE_REDIRECT: u32 = 1 << 20;
    pub const PROPERTY_CHANGE: u32 = 1 << 22;
}

/// What the server said about itself at connection setup.
#[derive(Debug, Clone, Default)]
pub struct Setup {
    pub id_base: u32,
    pub id_mask: u32,
    /// The first screen's root window.
    pub root: u32,
}

/// Something the server sent.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Msg {
    /// A reply to request `seq`: the whole of it, header included.
    Reply { seq: u16, data: Vec<u8> },
    /// An event (32 bytes; a generic event's extra data dropped).
    Event(Vec<u8>),
    /// An error for request `seq`.
    Error {
        seq: u16,
        code: u8,
        major: u8,
        bad: u32,
    },
}

/// The client's side of one connection: requests on their way out, bytes
/// in, sequence numbers and resource ids.
#[derive(Debug, Default)]
pub struct Conn {
    /// Requests not yet sent.
    pub out: Vec<u8>,
    inbuf: Vec<u8>,
    /// The sequence number of the last request queued.
    seq: u16,
    pub setup: Option<Setup>,
    /// The setup failed: the server's reason.
    pub refused: Option<String>,
    next_id: u32,
}

/// The largest reply or event taken (a selection's INCR piece is far
/// smaller).
const MAX_MESSAGE: usize = 64 << 20;

fn pad4(n: usize) -> usize {
    (n + 3) & !3
}

fn u16_at(b: &[u8], at: usize) -> u16 {
    b.get(at..at + 2)
        .map_or(0, |s| u16::from_le_bytes([s[0], s[1]]))
}

/// A little-endian `u32` at `at` (0 past the end).
#[must_use]
pub fn u32_at(b: &[u8], at: usize) -> u32 {
    b.get(at..at + 4)
        .map_or(0, |s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

/// A request being built: the opcode, the byte after it, and the body.
pub struct Req {
    buf: Vec<u8>,
}

impl Req {
    #[must_use]
    pub fn new(opcode: u8, data: u8) -> Self {
        Self {
            buf: vec![opcode, data, 0, 0],
        }
    }

    #[must_use]
    pub fn u8(mut self, v: u8) -> Self {
        self.buf.push(v);
        self
    }

    #[must_use]
    pub fn u16(mut self, v: u16) -> Self {
        self.buf.extend_from_slice(&v.to_le_bytes());
        self
    }

    #[must_use]
    pub fn u32(mut self, v: u32) -> Self {
        self.buf.extend_from_slice(&v.to_le_bytes());
        self
    }

    /// `bytes`, padded to a multiple of four.
    #[must_use]
    pub fn bytes(mut self, b: &[u8]) -> Self {
        self.buf.extend_from_slice(b);
        self.buf.resize(pad4(self.buf.len()), 0);
        self
    }

    #[must_use]
    pub fn pad(mut self, n: usize) -> Self {
        self.buf.resize(self.buf.len() + n, 0);
        self
    }
}

impl Conn {
    /// A connection about to be set up: its setup request is queued.
    #[must_use]
    pub fn new() -> Self {
        let mut c = Self::default();
        // 'l' (little-endian), protocol 11.0, no authorization.
        c.out
            .extend_from_slice(&[b'l', 0, 11, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        c
    }

    /// Whether the setup reply came.
    #[must_use]
    pub fn ready(&self) -> bool {
        self.setup.is_some()
    }

    /// A new resource id (window, pixmap…).
    pub fn id(&mut self) -> u32 {
        let s = self
            .setup
            .as_ref()
            .map_or((0, 0x1f_ffff), |s| (s.id_base, s.id_mask));
        self.next_id = self.next_id.wrapping_add(1);
        // The mask's lowest bit is where ids count from (a server whose
        // mask has none gives its clients one id, the base).
        let shift = s.1.trailing_zeros();
        s.0 | (self.next_id.checked_shl(shift).unwrap_or(0) & s.1)
    }

    /// Queue `r`; its sequence number.
    pub fn send(&mut self, r: Req) -> u16 {
        let mut buf = r.buf;
        buf.resize(pad4(buf.len()), 0);
        let words = u16::try_from(buf.len() / 4).unwrap_or(u16::MAX);
        buf[2..4].copy_from_slice(&words.to_le_bytes());
        self.out.extend_from_slice(&buf);
        self.seq = self.seq.wrapping_add(1);
        self.seq
    }

    /// Feed bytes that came from the server.
    pub fn feed(&mut self, data: &[u8]) {
        self.inbuf.extend_from_slice(data);
    }

    /// The next whole message received, if one is.
    pub fn next(&mut self) -> Option<Msg> {
        if self.setup.is_none() {
            self.parse_setup();
            self.setup.as_ref()?;
        }
        if self.inbuf.len() < 32 {
            return None;
        }
        let kind = self.inbuf[0];
        let seq = u16_at(&self.inbuf, 2);
        let extra = if kind == 1 || kind & 0x7f == 35 {
            (u32_at(&self.inbuf, 4) as usize).saturating_mul(4)
        } else {
            0
        };
        if extra > MAX_MESSAGE {
            // Nothing nixvm asks for is that large: the server is broken.
            self.refused = Some(format!("a {extra}-byte message"));
            self.inbuf.clear();
            return None;
        }
        let len = 32 + extra;
        if self.inbuf.len() < len {
            return None;
        }
        let data: Vec<u8> = self.inbuf.drain(..len).collect();
        Some(match kind {
            0 => Msg::Error {
                seq,
                code: data[1],
                bad: u32_at(&data, 4),
                major: data[10],
            },
            1 => Msg::Reply { seq, data },
            _ => Msg::Event(data[..32].to_vec()),
        })
    }

    fn parse_setup(&mut self) {
        if self.inbuf.len() < 8 {
            return;
        }
        let len = 8 + usize::from(u16_at(&self.inbuf, 6)) * 4;
        if self.inbuf.len() < len {
            return;
        }
        let b: Vec<u8> = self.inbuf.drain(..len).collect();
        if b[0] != 1 {
            let n = usize::from(b[1]).min(b.len().saturating_sub(8));
            self.refused = Some(String::from_utf8_lossy(&b[8..8 + n]).into_owned());
            return;
        }
        let vendor_len = usize::from(u16_at(&b, 24));
        let formats = usize::from(*b.get(29).unwrap_or(&0));
        let screen = 40 + pad4(vendor_len) + formats * 8;
        self.setup = Some(Setup {
            id_base: u32_at(&b, 12),
            id_mask: u32_at(&b, 16),
            root: u32_at(&b, screen),
        });
    }
}

/// Request builders, by the protocol's names.
pub mod req {
    use super::Req;

    pub fn create_window(
        wid: u32,
        parent: u32,
        geom: (i16, i16, u16, u16),
        class: u16,
        values: &[(u32, u32)],
    ) -> Req {
        let mut r = Req::new(1, 0)
            .u32(wid)
            .u32(parent)
            .u16(geom.0.cast_unsigned())
            .u16(geom.1.cast_unsigned())
            .u16(geom.2)
            .u16(geom.3)
            .u16(0) // border width
            .u16(class)
            .u32(0); // visual: CopyFromParent
        r = value_list(r, values);
        r
    }

    /// A value mask and list, from `(bit, value)` pairs in bit order.
    fn value_list(mut r: Req, values: &[(u32, u32)]) -> Req {
        let m = values.iter().fold(0, |m, (bit, _)| m | bit);
        r = r.u32(m);
        for (_, v) in values {
            r = r.u32(*v);
        }
        r
    }

    pub fn change_window_attributes(win: u32, values: &[(u32, u32)]) -> Req {
        value_list(Req::new(2, 0).u32(win), values)
    }

    pub fn map_window(win: u32) -> Req {
        Req::new(8, 0).u32(win)
    }

    /// `ConfigureWindow` with `(bit, value)` pairs: x 1, y 2, width 4,
    /// height 8, border 16, sibling 32, stack mode 64.
    pub fn configure_window(win: u32, values: &[(u16, u32)]) -> Req {
        let m = values.iter().fold(0u16, |m, (bit, _)| m | bit);
        let mut r = Req::new(12, 0).u32(win).u16(m).pad(2);
        for (_, v) in values {
            r = r.u32(*v);
        }
        r
    }

    pub fn intern_atom(name: &str, only_if_exists: bool) -> Req {
        Req::new(16, u8::from(only_if_exists))
            .u16(u16::try_from(name.len()).unwrap_or(0))
            .pad(2)
            .bytes(name.as_bytes())
    }

    /// `ChangeProperty` mode Replace (0) or Append (2).
    pub fn change_property(mode: u8, win: u32, prop: u32, ty: u32, format: u8, data: &[u8]) -> Req {
        let unit = usize::from(format / 8).max(1);
        Req::new(18, mode)
            .u32(win)
            .u32(prop)
            .u32(ty)
            .u8(format)
            .pad(3)
            .u32(u32::try_from(data.len() / unit).unwrap_or(0))
            .bytes(data)
    }

    pub fn change_property32(win: u32, prop: u32, ty: u32, values: &[u32]) -> Req {
        let data: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        change_property(0, win, prop, ty, 32, &data)
    }

    /// `GetProperty` of any type, up to `words` 32-bit units.
    pub fn get_property(delete: bool, win: u32, prop: u32, words: u32) -> Req {
        Req::new(20, u8::from(delete))
            .u32(win)
            .u32(prop)
            .u32(0)
            .u32(0)
            .u32(words)
    }

    pub fn set_selection_owner(owner: u32, selection: u32, time: u32) -> Req {
        Req::new(22, 0).u32(owner).u32(selection).u32(time)
    }

    pub fn convert_selection(
        requestor: u32,
        selection: u32,
        target: u32,
        prop: u32,
        time: u32,
    ) -> Req {
        Req::new(24, 0)
            .u32(requestor)
            .u32(selection)
            .u32(target)
            .u32(prop)
            .u32(time)
    }

    /// `SendEvent` of the 32-byte event `event` to `dest`.
    pub fn send_event(propagate: bool, dest: u32, mask: u32, event: &[u8; 32]) -> Req {
        Req::new(25, u8::from(propagate))
            .u32(dest)
            .u32(mask)
            .bytes(event)
    }

    /// `SetInputFocus`, reverting to `PointerRoot` (1).
    pub fn set_input_focus(win: u32, time: u32) -> Req {
        Req::new(42, 1).u32(win).u32(time)
    }

    pub fn query_extension(name: &str) -> Req {
        Req::new(98, 0)
            .u16(u16::try_from(name.len()).unwrap_or(0))
            .pad(2)
            .bytes(name.as_bytes())
    }

    pub fn composite_query_version(major: u8) -> Req {
        Req::new(major, 0).u32(0).u32(4)
    }

    /// `CompositeRedirectSubwindows`, `Manual`.
    pub fn composite_redirect_subwindows(major: u8, win: u32) -> Req {
        Req::new(major, 2).u32(win).u8(1).pad(3)
    }

    pub fn xfixes_query_version(major: u8) -> Req {
        Req::new(major, 0).u32(5).u32(0)
    }

    /// `XFixesSelectSelectionInput`: owner changes, the owner's window
    /// destroyed, its client gone.
    pub fn xfixes_select_selection_input(major: u8, win: u32, selection: u32) -> Req {
        Req::new(major, 2).u32(win).u32(selection).u32(7)
    }
}

/// A 32-byte event, for [`req::send_event`].
#[must_use]
pub fn client_message(win: u32, ty: u32, data: [u32; 5]) -> [u8; 32] {
    let mut e = [0u8; 32];
    e[0] = ev::CLIENT_MESSAGE;
    e[1] = 32;
    e[4..8].copy_from_slice(&win.to_le_bytes());
    e[8..12].copy_from_slice(&ty.to_le_bytes());
    for (i, d) in data.iter().enumerate() {
        e[12 + i * 4..16 + i * 4].copy_from_slice(&d.to_le_bytes());
    }
    e
}

/// A `SelectionNotify` event, for [`req::send_event`].
#[must_use]
pub fn selection_notify(
    time: u32,
    requestor: u32,
    selection: u32,
    target: u32,
    prop: u32,
) -> [u8; 32] {
    let mut e = [0u8; 32];
    e[0] = ev::SELECTION_NOTIFY;
    for (i, v) in [time, requestor, selection, target, prop]
        .iter()
        .enumerate()
    {
        e[4 + i * 4..8 + i * 4].copy_from_slice(&v.to_le_bytes());
    }
    e
}

/// A `ConfigureNotify` event, for [`req::send_event`] (ICCCM's synthetic
/// one, telling a client where it is when its request changed nothing).
#[must_use]
pub fn configure_notify(win: u32, x: i16, y: i16, w: u16, h: u16) -> [u8; 32] {
    let mut e = [0u8; 32];
    e[0] = ev::CONFIGURE_NOTIFY;
    e[4..8].copy_from_slice(&win.to_le_bytes());
    e[8..12].copy_from_slice(&win.to_le_bytes());
    e[16..18].copy_from_slice(&x.to_le_bytes());
    e[18..20].copy_from_slice(&y.to_le_bytes());
    e[20..22].copy_from_slice(&w.to_le_bytes());
    e[22..24].copy_from_slice(&h.to_le_bytes());
    e
}

/// A `GetProperty` reply: its type, format and value.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Property {
    pub ty: u32,
    pub format: u8,
    pub value: Vec<u8>,
    /// Bytes left beyond what was asked for.
    pub after: u32,
}

impl Property {
    /// Parse a `GetProperty` reply.
    #[must_use]
    pub fn parse(r: &[u8]) -> Self {
        let format = *r.get(1).unwrap_or(&0);
        let n = u32_at(r, 16) as usize;
        let bytes = n.saturating_mul(usize::from(format / 8));
        let value = r
            .get(32..32usize.saturating_add(bytes))
            .unwrap_or_default()
            .to_vec();
        Self {
            ty: u32_at(r, 8),
            format,
            value,
            after: u32_at(r, 12),
        }
    }

    /// Its value as 32-bit items.
    #[must_use]
    pub fn u32s(&self) -> Vec<u32> {
        if self.format != 32 {
            return Vec::new();
        }
        self.value
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect()
    }

    /// Its value as text (Latin-1 for `STRING`, else UTF-8).
    #[must_use]
    pub fn text(&self) -> String {
        if self.ty == atom::STRING {
            self.value.iter().map(|&b| char::from(b)).collect()
        } else {
            String::from_utf8_lossy(&self.value).into_owned()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requests_are_padded_and_sized() {
        let mut c = Conn::new();
        c.out.clear();
        let seq = c.send(req::intern_atom("CLIPBOARD", false));
        assert_eq!(seq, 1);
        // 8 bytes of header, 9 of name padded to 12.
        assert_eq!(c.out.len(), 20);
        assert_eq!(&c.out[..4], &[16, 0, 5, 0]);
        assert_eq!(&c.out[8..17], b"CLIPBOARD");
    }

    #[test]
    fn setup_then_replies_and_events() {
        let mut c = Conn::new();
        // A setup reply: vendor "ab", no formats, one screen.
        let mut s = vec![1, 0, 11, 0, 0, 0, 0, 0];
        let mut body = vec![0u8; 32];
        body[4..8].copy_from_slice(&0x0020_0000u32.to_le_bytes());
        body[8..12].copy_from_slice(&0x001f_ffffu32.to_le_bytes());
        body[16..18].copy_from_slice(&2u16.to_le_bytes());
        body[18..20].copy_from_slice(&0xffffu16.to_le_bytes());
        body[20] = 1;
        body.extend_from_slice(b"ab\0\0");
        let mut screen = vec![0u8; 40];
        screen[0..4].copy_from_slice(&0x123u32.to_le_bytes());
        screen[20..22].copy_from_slice(&640u16.to_le_bytes());
        screen[22..24].copy_from_slice(&480u16.to_le_bytes());
        body.extend_from_slice(&screen);
        let words = u16::try_from(body.len() / 4).unwrap();
        s[6..8].copy_from_slice(&words.to_le_bytes());
        s.extend_from_slice(&body);
        c.feed(&s[..10]);
        assert_eq!(c.next(), None);
        c.feed(&s[10..]);
        assert_eq!(c.next(), None);
        let setup = c.setup.clone().expect("set up");
        assert_eq!(setup.root, 0x123);
        assert_eq!(c.id(), 0x0020_0001);
        // A reply with 4 bytes more, then an event.
        let mut r = vec![0u8; 36];
        r[0] = 1;
        r[2] = 7;
        r[4] = 1;
        let mut e = vec![0u8; 32];
        e[0] = ev::MAP_REQUEST;
        c.feed(&r);
        c.feed(&e);
        assert!(matches!(c.next(), Some(Msg::Reply { seq: 7, ref data }) if data.len() == 36));
        assert_eq!(c.next(), Some(Msg::Event(e)));
        assert_eq!(c.next(), None);
    }
}
