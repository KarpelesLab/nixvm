//! nixvm's X window manager: an X client on Xwayland's `-wm` connection
//! (see [`super::xwayland`]) that applies the display's kiosk policy to X
//! windows and bridges the X clipboard to the compositor's.
//!
//! It redirects the root window's substructure, so X clients' map and
//! configure requests come to it: a toplevel fills the display; a dialog (a
//! transient window, a dialog/utility/splash type, or one whose size hints
//! fix its size) keeps its size, centered; a menu, tooltip or other popup
//! type stays where the client put it, as override-redirect windows do. X
//! coordinates are display coordinates, so a window is shown where X thinks
//! it is. Each X window's `wl_surface` is matched to it by the serial
//! Xwayland sends as a `WL_SURFACE_SERIAL` client message (or, from an older
//! Xwayland, the surface id in `WL_SURFACE_ID`) and gives the compositor
//! through `xwayland_shell_v1`; the compositor stacks managed windows with
//! the Wayland toplevels and gives the keyboard to the top one, and the
//! window manager follows: X input focus (`SetInputFocus`, `WM_TAKE_FOCUS`,
//! `_NET_ACTIVE_WINDOW`) and X stacking track the compositor's.
//!
//! Clipboard: when an X client takes `CLIPBOARD` (XFIXES tells), the window
//! manager converts it to `UTF8_STRING` (or `STRING`), incrementally (INCR)
//! when it is large, and makes the text the compositor's selection — which
//! the Wayland clients and the world outside (a VNC viewer) then see. When
//! the selection changes hands on the Wayland side, the window manager
//! takes `CLIPBOARD` and answers X clients' requests with the selection's
//! text, again INCR when it is large.

use std::collections::HashMap;

use super::server::Compositor;
use super::xproto::{self, Conn, Msg, Property, atom, ev, mask, req};
use super::xwayland::XView;
use crate::kernel::{Kernel, ServedRecv};

/// The atoms the window manager uses, by [`A`].
const NAMES: &[&str] = &[
    "WM_PROTOCOLS",
    "WM_DELETE_WINDOW",
    "WM_TAKE_FOCUS",
    "WM_STATE",
    "WM_S0",
    "_NET_SUPPORTED",
    "_NET_SUPPORTING_WM_CHECK",
    "_NET_WM_NAME",
    "UTF8_STRING",
    "_NET_WM_WINDOW_TYPE",
    "_NET_WM_WINDOW_TYPE_NORMAL",
    "_NET_WM_WINDOW_TYPE_DIALOG",
    "_NET_WM_WINDOW_TYPE_UTILITY",
    "_NET_WM_WINDOW_TYPE_SPLASH",
    "_NET_WM_WINDOW_TYPE_MENU",
    "_NET_WM_WINDOW_TYPE_DROPDOWN_MENU",
    "_NET_WM_WINDOW_TYPE_POPUP_MENU",
    "_NET_WM_WINDOW_TYPE_TOOLTIP",
    "_NET_WM_WINDOW_TYPE_NOTIFICATION",
    "_NET_WM_WINDOW_TYPE_COMBO",
    "_NET_WM_WINDOW_TYPE_DND",
    "_NET_WM_STATE",
    "_NET_WM_STATE_FULLSCREEN",
    "_NET_WM_STATE_MAXIMIZED_VERT",
    "_NET_WM_STATE_MAXIMIZED_HORZ",
    "_NET_WM_STATE_MODAL",
    "_NET_ACTIVE_WINDOW",
    "_NET_CLIENT_LIST",
    "WL_SURFACE_ID",
    "WL_SURFACE_SERIAL",
    "CLIPBOARD",
    "TARGETS",
    "TIMESTAMP",
    "TEXT",
    "INCR",
    "_NIXVM_SELECTION",
    "text/plain;charset=utf-8",
];

/// Indexes into [`NAMES`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)] // some are only ever advertised
enum A {
    WmProtocols,
    WmDeleteWindow,
    WmTakeFocus,
    WmState,
    WmS0,
    NetSupported,
    NetSupportingWmCheck,
    NetWmName,
    Utf8String,
    NetWmWindowType,
    TypeNormal,
    TypeDialog,
    TypeUtility,
    TypeSplash,
    TypeMenu,
    TypeDropdownMenu,
    TypePopupMenu,
    TypeTooltip,
    TypeNotification,
    TypeCombo,
    TypeDnd,
    NetWmState,
    StateFullscreen,
    StateMaxVert,
    StateMaxHorz,
    StateModal,
    NetActiveWindow,
    NetClientList,
    WlSurfaceId,
    WlSurfaceSerial,
    Clipboard,
    Targets,
    Timestamp,
    Text,
    Incr,
    NixvmSelection,
    TextPlainUtf8,
}

/// The most selection text taken from an X client.
const MAX_TEXT: usize = 8 << 20;

/// Selection data larger than this goes incrementally (INCR), in pieces
/// this size.
const CHUNK: usize = 64 << 10;

/// The most X selection requests waiting for the Wayland side's text.
const MAX_WAITING: usize = 64;

/// The most top-level X windows tracked.
const MAX_WINDOWS: usize = 1 << 16;

/// How an X window is shown.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum Kind {
    /// Fills the display.
    #[default]
    Toplevel,
    /// At its own size, centered.
    Dialog,
    /// At its own position and size, above the toplevels.
    Popup,
}

/// A top-level X window.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Default)]
struct Win {
    /// Where it is (X says), and the size it asked for.
    x: i32,
    y: i32,
    w: u32,
    h: u32,
    req: (i32, i32, u32, u32),
    override_redirect: bool,
    /// X mapped it.
    mapped: bool,
    /// The window manager mapped it (from a `MapRequest`), and how.
    managed: bool,
    kind: Kind,
    /// A `MapRequest` is waiting for these many properties.
    props_pending: u32,
    map_wanted: bool,
    transient_for: u32,
    types: Vec<u32>,
    states: Vec<u32>,
    protocols: Vec<u32>,
    no_input: bool,
    min: (u32, u32),
    max: (u32, u32),
    title: String,
    class: String,
}

/// What a reply answers.
#[derive(Debug, Clone, Copy)]
enum Pending {
    Atom(usize),
    Xfixes,
    Composite,
    Ignore,
    /// A window property, and whether a map waits for it.
    Prop {
        win: u32,
        prop: u32,
        for_map: bool,
    },
    /// The selection's data (or the first INCR piece's announcement).
    SelData,
    /// An INCR piece.
    SelChunk,
}

/// A selection request from an X client.
#[derive(Debug, Clone, Copy)]
struct SelReq {
    time: u32,
    requestor: u32,
    selection: u32,
    target: u32,
    prop: u32,
}

/// Selection data on its way to an X client in INCR pieces.
#[derive(Debug)]
struct IncrSend {
    requestor: u32,
    prop: u32,
    ty: u32,
    data: Vec<u8>,
    off: usize,
}

/// The clipboard bridge's state.
#[derive(Debug, Default)]
struct Sel {
    /// The window manager owns X's `CLIPBOARD` (for the Wayland side).
    owned: bool,
    /// The compositor's selection serial last acted on.
    seen: u64,
    /// An X selection being read: the target asked for, the text so far,
    /// whether it comes INCR.
    fetch: Option<(u32, Vec<u8>, bool)>,
    /// Requests waiting for the Wayland side's text.
    waiting: Vec<SelReq>,
    sends: Vec<IncrSend>,
}

/// The window manager.
pub struct Xwm {
    conn: usize,
    x: Conn,
    started: bool,
    atoms: Vec<u32>,
    atoms_left: usize,
    replies: std::collections::VecDeque<(u16, Pending)>,
    xfixes_event: Option<u8>,
    root: u32,
    wm_win: u32,
    windows: HashMap<u32, Win>,
    /// X windows waiting for their surface: by serial, by surface id.
    serials: HashMap<u64, u32>,
    surface_ids: HashMap<u32, u32>,
    /// The X window given the input focus last.
    focused: Option<u32>,
    /// The managed windows' order as last given to X, bottom to top.
    stacked: Vec<u32>,
    /// The display's size windows were last placed for.
    size: (u32, u32),
    client_list: Vec<u32>,
    sel: Sel,
    /// The connection is gone.
    pub dead: bool,
    debug: bool,
}

impl Xwm {
    /// A window manager on connection `conn` (nixvm's end of Xwayland's
    /// `-wm` socket pair).
    #[must_use]
    pub fn new(conn: usize) -> Self {
        Self {
            conn,
            x: Conn::new(),
            started: false,
            atoms: vec![0; NAMES.len()],
            atoms_left: NAMES.len(),
            replies: std::collections::VecDeque::new(),
            xfixes_event: None,
            root: 0,
            wm_win: 0,
            windows: HashMap::new(),
            serials: HashMap::new(),
            surface_ids: HashMap::new(),
            focused: None,
            stacked: Vec::new(),
            size: (0, 0),
            client_list: Vec::new(),
            sel: Sel::default(),
            dead: false,
            debug: crate::env::var("NIXVM_XWM_DEBUG").is_some_and(|v| v != "0"),
        }
    }

    fn atom(&self, a: A) -> u32 {
        self.atoms[a as usize]
    }

    fn send(&mut self, r: xproto::Req, p: Pending) {
        let seq = self.x.send(r);
        if !matches!(p, Pending::Ignore) {
            self.replies.push_back((seq, p));
        }
    }

    fn req(&mut self, r: xproto::Req) {
        self.x.send(r);
    }

    /// The window manager's turn: read what Xwayland sent, act on it and on
    /// what changed in the compositor, send what's due.
    pub fn turn(&mut self, kernel: &Kernel, comp: &mut Compositor) {
        if self.dead {
            return;
        }
        let mut buf = Vec::new();
        let mut fds = Vec::new();
        let r = kernel.served_recv(self.conn, &mut buf, &mut fds);
        for f in fds {
            kernel.served_drop_fd(f);
        }
        self.x.feed(&buf);
        while let Some(m) = self.x.next() {
            self.handle(comp, m);
        }
        if let Some(why) = self.x.refused.take() {
            if self.debug {
                eprintln!("xwm: Xwayland refused the connection: {why}");
            }
            self.dead = true;
        }
        if self.x.ready() && !self.started {
            self.started = true;
            self.start();
        }
        if self.atoms_left == 0 {
            self.sync(comp);
        }
        if !self.x.out.is_empty() {
            let out = std::mem::take(&mut self.x.out);
            if !kernel.served_send(self.conn, &out, Vec::new()) {
                self.dead = true;
            }
        }
        if r == ServedRecv::Closed {
            self.dead = true;
        }
        if self.dead {
            kernel.served_close(self.conn);
        }
    }

    /// Right after the setup: ask for the atoms and the XFIXES extension.
    fn start(&mut self) {
        let setup = self.x.setup.clone().unwrap_or_default();
        self.root = setup.root;
        for (i, name) in NAMES.iter().enumerate() {
            self.send(req::intern_atom(name, false), Pending::Atom(i));
        }
        self.send(req::query_extension("Composite"), Pending::Composite);
        self.send(req::query_extension("XFIXES"), Pending::Xfixes);
    }

    /// The atoms are known: become the window manager.
    fn init(&mut self) {
        let root = self.root;
        self.wm_win = self.x.id();
        // InputOnly, never mapped: the WM check window, and where X
        // selections are converted to.
        self.req(req::create_window(
            self.wm_win,
            root,
            (-100, -100, 1, 1),
            2,
            &[(1 << 11, mask::PROPERTY_CHANGE)],
        ));
        self.req(req::change_window_attributes(
            root,
            &[(
                1 << 11,
                mask::SUBSTRUCTURE_REDIRECT | mask::SUBSTRUCTURE_NOTIFY | mask::PROPERTY_CHANGE,
            )],
        ));
        let check = self.atom(A::NetSupportingWmCheck);
        self.req(req::change_property32(
            root,
            check,
            atom::WINDOW,
            &[self.wm_win],
        ));
        self.req(req::change_property32(
            self.wm_win,
            check,
            atom::WINDOW,
            &[self.wm_win],
        ));
        let (name, utf8) = (self.atom(A::NetWmName), self.atom(A::Utf8String));
        self.req(req::change_property(
            0,
            self.wm_win,
            name,
            utf8,
            8,
            b"nixvm",
        ));
        let supported: Vec<u32> = [
            A::NetSupported,
            A::NetSupportingWmCheck,
            A::NetWmName,
            A::NetWmWindowType,
            A::TypeNormal,
            A::TypeDialog,
            A::TypeUtility,
            A::TypeSplash,
            A::TypeMenu,
            A::TypeDropdownMenu,
            A::TypePopupMenu,
            A::TypeTooltip,
            A::TypeNotification,
            A::TypeCombo,
            A::TypeDnd,
            A::NetWmState,
            A::StateFullscreen,
            A::StateMaxVert,
            A::StateMaxHorz,
            A::NetActiveWindow,
            A::NetClientList,
        ]
        .iter()
        .map(|&a| self.atom(a))
        .collect();
        let sup = self.atom(A::NetSupported);
        self.req(req::change_property32(root, sup, atom::ATOM, &supported));
        self.req(req::change_property32(
            root,
            self.atom(A::NetClientList),
            atom::WINDOW,
            &[],
        ));
        self.req(req::set_selection_owner(self.wm_win, self.atom(A::WmS0), 0));
    }

    fn handle(&mut self, comp: &mut Compositor, m: Msg) {
        match m {
            Msg::Reply { seq, data } => {
                let Some(p) = self.reply_for(seq) else {
                    return;
                };
                self.reply(comp, p, &data);
            }
            Msg::Error {
                seq,
                code,
                major,
                bad,
            } => {
                if self.debug {
                    eprintln!("xwm: X error {code} (request {major}, resource {bad:#x})");
                }
                if let Some(p) = self.reply_for(seq) {
                    // As if the property were empty: a map waiting for it
                    // goes on.
                    self.reply(comp, p, &[]);
                }
            }
            Msg::Event(e) => self.event(comp, &e),
        }
    }

    /// The pending reply `seq` answers (earlier ones never will).
    fn reply_for(&mut self, seq: u16) -> Option<Pending> {
        while let Some(&(s, p)) = self.replies.front() {
            // Sequence numbers wrap: compare by distance.
            let d = seq.wrapping_sub(s);
            if d >= 0x8000 {
                return None;
            }
            self.replies.pop_front();
            if d == 0 {
                return Some(p);
            }
        }
        None
    }

    fn reply(&mut self, comp: &mut Compositor, p: Pending, r: &[u8]) {
        match p {
            Pending::Atom(i) => {
                self.atoms[i] = xproto::u32_at(r, 8);
                self.atoms_left -= 1;
                if self.atoms_left == 0 {
                    self.init();
                }
            }
            Pending::Composite => {
                // Xwayland gives a window a surface only if it is
                // redirected (manually: Xwayland draws it, not the WM).
                if r.get(8) == Some(&1) {
                    let major = r[9];
                    self.send(req::composite_query_version(major), Pending::Ignore);
                    self.req(req::composite_redirect_subwindows(major, self.root));
                }
            }
            Pending::Xfixes => {
                if r.get(8) == Some(&1) {
                    let major = r[9];
                    self.xfixes_event = Some(r[10]);
                    self.send(req::xfixes_query_version(major), Pending::Ignore);
                    let clip = self.atom(A::Clipboard);
                    self.req(req::xfixes_select_selection_input(major, self.wm_win, clip));
                }
            }
            Pending::Ignore => {}
            Pending::Prop { win, prop, for_map } => {
                let p = Property::parse(r);
                self.got_property(comp, win, prop, &p);
                if for_map && let Some(w) = self.windows.get_mut(&win) {
                    w.props_pending = w.props_pending.saturating_sub(1);
                    if w.props_pending == 0 && w.map_wanted {
                        self.finish_map(comp, win);
                    }
                }
            }
            Pending::SelData => self.sel_data(comp, &Property::parse(r)),
            Pending::SelChunk => self.sel_chunk(comp, &Property::parse(r)),
        }
    }

    #[allow(clippy::too_many_lines)]
    fn event(&mut self, comp: &mut Compositor, e: &[u8]) {
        let code = e[0] & 0x7f;
        if self.debug {
            eprintln!("xwm: event {code} {:02x?}", &e[..16]);
        }
        let u32_at = |at| xproto::u32_at(e, at);
        let i16_at = |at: usize| i32::from(i16::from_le_bytes([e[at], e[at + 1]]));
        let u16_at = |at: usize| u32::from(u16::from_le_bytes([e[at], e[at + 1]]));
        if self.xfixes_event == Some(code) {
            // XFixesSelectionNotify: the selection's owner changed.
            let (owner, selection) = (u32_at(8), u32_at(12));
            if selection == self.atom(A::Clipboard) {
                self.x_selection_owner(owner, u32_at(20));
            }
            return;
        }
        match code {
            ev::CREATE_NOTIFY => {
                let (parent, win) = (u32_at(4), u32_at(8));
                if parent != self.root || win == self.wm_win || self.windows.len() >= MAX_WINDOWS {
                    return;
                }
                let (x, y, w, h) = (i16_at(12), i16_at(14), u16_at(16), u16_at(18));
                self.windows.insert(
                    win,
                    Win {
                        x,
                        y,
                        w,
                        h,
                        req: (x, y, w, h),
                        override_redirect: e[22] != 0,
                        ..Win::default()
                    },
                );
                // Its title and state changes.
                self.req(req::change_window_attributes(
                    win,
                    &[(1 << 11, mask::PROPERTY_CHANGE)],
                ));
            }
            ev::DESTROY_NOTIFY => {
                let win = u32_at(8);
                if self.windows.remove(&win).is_some() {
                    comp.xwl_forget(win);
                    self.serials.retain(|_, w| *w != win);
                    self.surface_ids.retain(|_, w| *w != win);
                    self.stacked.retain(|&w| w != win);
                    if self.focused == Some(win) {
                        self.focused = None;
                    }
                    self.update_client_list();
                }
            }
            ev::UNMAP_NOTIFY => {
                let win = u32_at(8);
                let Some(w) = self.windows.get_mut(&win) else {
                    return;
                };
                w.mapped = false;
                if w.managed {
                    w.managed = false;
                    let ws = self.atom(A::WmState);
                    self.req(req::change_property32(win, ws, ws, &[0, 0]));
                }
                self.push_view(comp, win);
                self.update_client_list();
            }
            ev::MAP_NOTIFY => {
                let win = u32_at(8);
                let Some(w) = self.windows.get_mut(&win) else {
                    return;
                };
                w.mapped = true;
                w.override_redirect = e[12] != 0;
                self.push_view(comp, win);
            }
            ev::MAP_REQUEST => self.map_request(u32_at(8)),
            ev::REPARENT_NOTIFY => {
                // A window that is no longer the root's child isn't ours.
                let (win, parent) = (u32_at(8), u32_at(12));
                if parent != self.root && self.windows.remove(&win).is_some() {
                    comp.xwl_forget(win);
                }
            }
            ev::CONFIGURE_NOTIFY => {
                let win = u32_at(8);
                let Some(w) = self.windows.get_mut(&win) else {
                    return;
                };
                (w.x, w.y, w.w, w.h) = (i16_at(16), i16_at(18), u16_at(20), u16_at(22));
                w.override_redirect = e[26] != 0;
                if w.override_redirect {
                    w.req = (w.x, w.y, w.w, w.h);
                }
                self.push_view(comp, win);
            }
            ev::CONFIGURE_REQUEST => {
                let win = u32_at(8);
                let m = u16::from_le_bytes([e[26], e[27]]);
                self.configure_request(
                    comp,
                    win,
                    m,
                    (i16_at(16), i16_at(18), u16_at(20), u16_at(22)),
                    (u32_at(12), e[1]),
                );
            }
            ev::PROPERTY_NOTIFY => {
                let (win, prop, deleted) = (u32_at(4), u32_at(8), e[16] == 1);
                self.property_notify(win, prop, deleted);
            }
            ev::SELECTION_REQUEST => {
                let r = SelReq {
                    time: u32_at(4),
                    requestor: u32_at(12),
                    selection: u32_at(16),
                    target: u32_at(20),
                    prop: u32_at(24),
                };
                self.selection_request(comp, r);
            }
            ev::SELECTION_NOTIFY => {
                let (requestor, selection, target, prop) =
                    (u32_at(8), u32_at(12), u32_at(16), u32_at(20));
                if requestor == self.wm_win && selection == self.atom(A::Clipboard) {
                    self.selection_notify(target, prop);
                }
            }
            ev::CLIENT_MESSAGE => {
                let (win, ty) = (u32_at(4), u32_at(8));
                let d = [u32_at(12), u32_at(16), u32_at(20), u32_at(24), u32_at(28)];
                // Xwayland's own (not another client's SendEvent) say which
                // surface is which window.
                let synthetic = e[0] & 0x80 != 0;
                self.client_message(comp, win, ty, d, synthetic);
            }
            _ => {}
        }
    }

    fn client_message(
        &mut self,
        comp: &mut Compositor,
        win: u32,
        ty: u32,
        d: [u32; 5],
        synthetic: bool,
    ) {
        if self.debug {
            eprintln!("xwm: client message {ty} on {win:#x}: {d:?}");
        }
        let surface_news = [self.atom(A::WlSurfaceSerial), self.atom(A::WlSurfaceId)];
        if synthetic && surface_news.contains(&ty) {
            return;
        }
        if ty == self.atom(A::WlSurfaceSerial) {
            let serial = u64::from(d[1]) << 32 | u64::from(d[0]);
            if self.serials.len() < 4096 {
                self.serials.insert(serial, win);
            }
        } else if ty == self.atom(A::WlSurfaceId) {
            if self.surface_ids.len() < 4096 {
                self.surface_ids.insert(d[0], win);
            }
        } else if ty == self.atom(A::NetWmState) {
            let full = self.atom(A::StateFullscreen);
            let Some(w) = self.windows.get_mut(&win) else {
                return;
            };
            let mut changed = false;
            for p in [d[1], d[2]] {
                if p != full {
                    continue;
                }
                let has = w.states.contains(&full);
                let want = match d[0] {
                    0 => false,
                    1 => true,
                    _ => !has,
                };
                if want != has {
                    changed = true;
                    if want {
                        w.states.push(full);
                    } else {
                        w.states.retain(|&s| s != full);
                    }
                }
            }
            if changed && w.managed {
                self.place(comp, win);
            }
        } else if ty == self.atom(A::NetActiveWindow)
            && self.windows.get(&win).is_some_and(|w| w.managed)
        {
            comp.xwl_raise(win);
        }
    }

    /// The properties the window manager reads, and asks for at map.
    fn watched(&self) -> [u32; 9] {
        [
            atom::WM_TRANSIENT_FOR,
            self.atom(A::NetWmWindowType),
            self.atom(A::NetWmState),
            self.atom(A::WmProtocols),
            atom::WM_HINTS,
            atom::WM_NORMAL_HINTS,
            atom::WM_NAME,
            self.atom(A::NetWmName),
            atom::WM_CLASS,
        ]
    }

    fn map_request(&mut self, win: u32) {
        let watched = self.watched();
        let Some(w) = self.windows.get_mut(&win) else {
            // Not a window we know (not the root's child): just map it.
            self.req(req::map_window(win));
            return;
        };
        w.map_wanted = true;
        w.props_pending += u32::try_from(watched.len()).unwrap_or(0);
        for prop in watched {
            self.send(
                req::get_property(false, win, prop, 4096),
                Pending::Prop {
                    win,
                    prop,
                    for_map: true,
                },
            );
        }
    }

    fn got_property(&mut self, comp: &mut Compositor, win: u32, prop: u32, p: &Property) {
        let a = |x: A| self.atoms[x as usize];
        let (ty, state, protocols, net_name) = (
            a(A::NetWmWindowType),
            a(A::NetWmState),
            a(A::WmProtocols),
            a(A::NetWmName),
        );
        let Some(w) = self.windows.get_mut(&win) else {
            return;
        };
        match prop {
            atom::WM_TRANSIENT_FOR => w.transient_for = p.u32s().first().copied().unwrap_or(0),
            atom::WM_HINTS => {
                let v = p.u32s();
                // InputHint (flag 1) false: the client takes no focus.
                w.no_input = v.first().is_some_and(|f| f & 1 != 0) && v.get(1) == Some(&0);
            }
            atom::WM_NORMAL_HINTS => {
                let v = p.u32s();
                let flags = v.first().copied().unwrap_or(0);
                let get = |i: usize| v.get(i).copied().unwrap_or(0);
                w.min = if flags & 16 != 0 {
                    (get(5), get(6))
                } else {
                    (0, 0)
                };
                w.max = if flags & 32 != 0 {
                    (get(7), get(8))
                } else {
                    (0, 0)
                };
            }
            atom::WM_NAME => {
                if w.title.is_empty() || p.ty == atom::STRING {
                    w.title = p.text();
                }
            }
            atom::WM_CLASS => {
                w.class = p.text().split('\0').nth(1).unwrap_or_default().to_string();
            }
            _ if prop == net_name => {
                if !p.value.is_empty() {
                    w.title = p.text();
                }
            }
            _ if prop == ty => w.types = p.u32s(),
            _ if prop == state => {
                if !w.managed {
                    w.states = p.u32s();
                }
            }
            _ if prop == protocols => w.protocols = p.u32s(),
            _ => return,
        }
        if self.debug {
            eprintln!("xwm: window {win:#x} property {prop} now {p:?}");
        }
        // A type or a parent learnt after the map may change how it shows.
        if w.managed && w.mapped && (prop == ty || prop == atom::WM_TRANSIENT_FOR) {
            self.place(comp, win);
        }
    }

    /// How window `w` is shown.
    fn kind_of(&self, w: &Win) -> Kind {
        let popups = [
            A::TypeMenu,
            A::TypeDropdownMenu,
            A::TypePopupMenu,
            A::TypeTooltip,
            A::TypeNotification,
            A::TypeCombo,
            A::TypeDnd,
        ];
        if popups.iter().any(|&a| w.types.contains(&self.atom(a))) {
            return Kind::Popup;
        }
        if w.states.contains(&self.atom(A::StateFullscreen)) {
            return Kind::Toplevel;
        }
        let dialogs = [A::TypeDialog, A::TypeUtility, A::TypeSplash];
        let fixed = w.min.0 > 0 && w.min == w.max;
        if w.transient_for != 0 || fixed || dialogs.iter().any(|&a| w.types.contains(&self.atom(a)))
        {
            return Kind::Dialog;
        }
        Kind::Toplevel
    }

    /// Where window `w` goes on a `width` × `height` display.
    #[allow(clippy::cast_possible_wrap)]
    fn geometry(w: &Win, width: u32, height: u32) -> (i32, i32, u32, u32) {
        match w.kind {
            Kind::Toplevel => (0, 0, width, height),
            Kind::Dialog => {
                let (rw, rh) = (w.req.2.clamp(1, width), w.req.3.clamp(1, height));
                ((width - rw) as i32 / 2, (height - rh) as i32 / 2, rw, rh)
            }
            Kind::Popup => w.req,
        }
    }

    /// The properties are in: show the window.
    fn finish_map(&mut self, comp: &mut Compositor, win: u32) {
        let Some(w) = self.windows.get(&win) else {
            return;
        };
        let kind = self.kind_of(w);
        if self.debug {
            eprintln!(
                "xwm: map {win:#x} \"{}\" ({}) as {kind:?}, asked {:?}",
                w.title, w.class, w.req
            );
        }
        if let Some(w) = self.windows.get_mut(&win) {
            w.kind = kind;
            w.map_wanted = false;
            w.managed = true;
        }
        self.place(comp, win);
        let ws = self.atom(A::WmState);
        self.req(req::change_property32(win, ws, ws, &[1, 0]));
        self.req(req::map_window(win));
        self.update_client_list();
    }

    /// Put managed window `win` where the policy says, and tell it.
    fn place(&mut self, comp: &mut Compositor, win: u32) {
        let (width, height) = (comp.width, comp.height);
        let full = self.atom(A::StateFullscreen);
        let max = [self.atom(A::StateMaxVert), self.atom(A::StateMaxHorz)];
        let net_state = self.atom(A::NetWmState);
        let Some(kind) = self.windows.get(&win).map(|w| self.kind_of(w)) else {
            return;
        };
        let Some(w) = self.windows.get_mut(&win) else {
            return;
        };
        w.kind = kind;
        let (x, y, gw, gh) = Self::geometry(w, width, height);
        (w.x, w.y, w.w, w.h) = (x, y, gw, gh);
        let fullscreen = w.states.contains(&full);
        let states: Vec<u32> = match kind {
            Kind::Toplevel if fullscreen => vec![full],
            Kind::Toplevel => max.to_vec(),
            _ => Vec::new(),
        };
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let geom = [(1u16, x as u32), (2, y as u32), (4, gw), (8, gh), (16, 0)];
        self.req(req::configure_window(win, &geom));
        #[allow(clippy::cast_possible_truncation)]
        let ev = xproto::configure_notify(win, x as i16, y as i16, gw as u16, gh as u16);
        self.req(req::send_event(false, win, mask::STRUCTURE_NOTIFY, &ev));
        self.req(req::change_property32(win, net_state, atom::ATOM, &states));
        self.push_view(comp, win);
    }

    fn configure_request(
        &mut self,
        comp: &mut Compositor,
        win: u32,
        m: u16,
        (x, y, width, height): (i32, i32, u32, u32),
        (sibling, stack_mode): (u32, u8),
    ) {
        let Some(w) = self.windows.get_mut(&win) else {
            // Not ours to judge: grant it.
            let mut v = Vec::new();
            #[allow(clippy::cast_sign_loss)]
            for (bit, val) in [
                (1u16, x as u32),
                (2, y as u32),
                (4, width),
                (8, height),
                (32, sibling),
                (64, u32::from(stack_mode)),
            ] {
                if m & bit != 0 {
                    v.push((bit, val));
                }
            }
            self.req(req::configure_window(win, &v));
            return;
        };
        if m & 1 != 0 {
            w.req.0 = x;
        }
        if m & 2 != 0 {
            w.req.1 = y;
        }
        if m & 4 != 0 {
            w.req.2 = width.max(1);
        }
        if m & 8 != 0 {
            w.req.3 = height.max(1);
        }
        if w.managed {
            self.place(comp, win);
        } else {
            let r = w.req;
            #[allow(clippy::cast_sign_loss)]
            let v = [
                (1u16, r.0 as u32),
                (2, r.1 as u32),
                (4, r.2),
                (8, r.3),
                (16, 0),
            ];
            self.req(req::configure_window(win, &v));
        }
    }

    fn property_notify(&mut self, win: u32, prop: u32, deleted: bool) {
        if win == self.wm_win {
            if prop == self.atom(A::NixvmSelection)
                && !deleted
                && matches!(self.sel.fetch, Some((_, _, true)))
            {
                let p = self.atom(A::NixvmSelection);
                self.send(
                    req::get_property(true, win, p, 0x0040_0000),
                    Pending::SelChunk,
                );
            }
            return;
        }
        if deleted
            && let Some(i) = self
                .sel
                .sends
                .iter()
                .position(|s| s.requestor == win && s.prop == prop)
        {
            self.incr_next(i);
            return;
        }
        if !deleted && self.windows.contains_key(&win) && self.watched().contains(&prop) {
            self.send(
                req::get_property(false, win, prop, 4096),
                Pending::Prop {
                    win,
                    prop,
                    for_map: false,
                },
            );
        }
    }

    /// Tell the compositor where window `win` is and how it shows.
    fn push_view(&mut self, comp: &mut Compositor, win: u32) {
        let Some(w) = self.windows.get(&win) else {
            return;
        };
        comp.xwl_update(
            win,
            XView {
                x: w.x,
                y: w.y,
                mapped: w.mapped,
                popup: w.override_redirect || (w.managed && w.kind == Kind::Popup),
            },
        );
    }

    fn update_client_list(&mut self) {
        let mut list: Vec<u32> = self
            .windows
            .iter()
            .filter(|(_, w)| w.managed)
            .map(|(&id, _)| id)
            .collect();
        list.sort_unstable();
        if list != self.client_list {
            let a = self.atom(A::NetClientList);
            self.req(req::change_property32(self.root, a, atom::WINDOW, &list));
            self.client_list = list;
        }
    }

    /// Follow the compositor: surfaces matched to windows, the keyboard
    /// focus, the stacking, the display's size, the clipboard.
    fn sync(&mut self, comp: &mut Compositor) {
        if !self.serials.is_empty() {
            let matched: Vec<(u64, u32)> = self
                .serials
                .iter()
                .filter(|(s, _)| comp.xwl.serials.contains_key(s))
                .map(|(&s, &w)| (s, w))
                .collect();
            for (serial, win) in matched {
                self.serials.remove(&serial);
                if let Some(s) = comp.xwl.serials.remove(&serial) {
                    if self.debug {
                        eprintln!("xwm: window {win:#x} is surface {s:?}");
                    }
                    comp.xwl_bind(s, win);
                    self.push_view(comp, win);
                }
            }
        }
        if !self.surface_ids.is_empty()
            && let Some(cid) = comp.xwl.client
        {
            let found: Vec<(u32, u32)> = self
                .surface_ids
                .iter()
                .filter(|(sid, _)| comp.surface((cid, **sid)).is_some())
                .map(|(&s, &w)| (s, w))
                .collect();
            for (sid, win) in found {
                self.surface_ids.remove(&sid);
                comp.xwl_bind((cid, sid), win);
                self.push_view(comp, win);
            }
        }
        if (comp.width, comp.height) != self.size {
            self.size = (comp.width, comp.height);
            let managed: Vec<u32> = self
                .windows
                .iter()
                .filter(|(_, w)| w.managed)
                .map(|(&id, _)| id)
                .collect();
            for win in managed {
                self.place(comp, win);
            }
        }
        self.sync_focus(comp);
        self.sync_stacking(comp);
        self.sync_selection(comp);
    }

    fn sync_focus(&mut self, comp: &Compositor) {
        let want = comp.kb_focus.and_then(|s| comp.xwl_window(s));
        if want == self.focused {
            return;
        }
        self.focused = want;
        let active = self.atom(A::NetActiveWindow);
        let Some((win, w)) = want.and_then(|w| self.windows.get(&w).map(|x| (w, x))) else {
            self.req(req::set_input_focus(0, 0));
            self.req(req::change_property32(
                self.root,
                active,
                atom::WINDOW,
                &[0],
            ));
            return;
        };
        // ICCCM: the input hint says whether to set the focus, WM_TAKE_FOCUS
        // whether to ask the client to.
        let take = w.protocols.contains(&self.atom(A::WmTakeFocus));
        if !w.no_input {
            self.req(req::set_input_focus(win, 0));
        }
        if take {
            let ev = xproto::client_message(
                win,
                self.atom(A::WmProtocols),
                [self.atom(A::WmTakeFocus), 0, 0, 0, 0],
            );
            self.req(req::send_event(false, win, 0, &ev));
        }
        self.req(req::change_property32(
            self.root,
            active,
            atom::WINDOW,
            &[win],
        ));
    }

    fn sync_stacking(&mut self, comp: &Compositor) {
        let order: Vec<u32> = comp
            .stack
            .iter()
            .filter_map(|&s| comp.xwl_window(s))
            .collect();
        if order == self.stacked {
            return;
        }
        // Each just above the one below it.
        for pair in order.windows(2) {
            self.req(req::configure_window(pair[1], &[(32, pair[0]), (64, 0)]));
        }
        self.stacked = order;
    }

    // The clipboard.

    /// `CLIPBOARD` has a new owner on the X side.
    fn x_selection_owner(&mut self, owner: u32, time: u32) {
        if owner == self.wm_win {
            return;
        }
        self.sel.owned = false;
        if owner == 0 {
            return;
        }
        let utf8 = self.atom(A::Utf8String);
        self.convert(utf8, time);
    }

    fn convert(&mut self, target: u32, time: u32) {
        let (clip, prop) = (self.atom(A::Clipboard), self.atom(A::NixvmSelection));
        self.req(req::convert_selection(
            self.wm_win,
            clip,
            target,
            prop,
            time,
        ));
        self.sel.fetch = Some((target, Vec::new(), false));
    }

    fn selection_notify(&mut self, target: u32, prop: u32) {
        if prop == 0 {
            // Refused: try plain STRING before giving up.
            if target == self.atom(A::Utf8String) {
                self.convert(atom::STRING, 0);
            } else {
                self.sel.fetch = None;
            }
            return;
        }
        if self.sel.fetch.is_some() {
            self.send(
                req::get_property(true, self.wm_win, prop, 0x0040_0000),
                Pending::SelData,
            );
        }
    }

    fn sel_data(&mut self, comp: &mut Compositor, p: &Property) {
        let incr = self.atom(A::Incr);
        let Some(fetch) = &mut self.sel.fetch else {
            return;
        };
        if p.ty == incr {
            // The pieces follow, each announced by a property change.
            fetch.2 = true;
            return;
        }
        let text = decode(p);
        self.sel.fetch = None;
        self.x_text(comp, &text);
    }

    fn sel_chunk(&mut self, comp: &mut Compositor, p: &Property) {
        let Some((_, buf, true)) = &mut self.sel.fetch else {
            return;
        };
        if p.value.is_empty() {
            let text = String::from_utf8_lossy(buf).into_owned();
            self.sel.fetch = None;
            self.x_text(comp, &text);
            return;
        }
        if buf.len() + p.value.len() > MAX_TEXT {
            self.sel.fetch = None;
            return;
        }
        if p.ty == atom::STRING {
            buf.extend(decode(p).bytes());
        } else {
            buf.extend_from_slice(&p.value);
        }
    }

    /// The X selection's text is in: make it the compositor's selection.
    fn x_text(&mut self, comp: &mut Compositor, text: &str) {
        if self.debug {
            eprintln!("xwm: X clipboard: {} bytes", text.len());
        }
        comp.set_x_selection(text);
        self.sel.seen = comp.clip.serial;
        for r in std::mem::take(&mut self.sel.waiting) {
            self.refuse(r);
        }
    }

    /// The Wayland side's selection changed hands: own `CLIPBOARD` for it
    /// (or let go); answer what waited for its text.
    fn sync_selection(&mut self, comp: &Compositor) {
        if comp.clip.serial != self.sel.seen {
            self.sel.seen = comp.clip.serial;
            if !comp.clip.from_x {
                for r in std::mem::take(&mut self.sel.waiting) {
                    self.refuse(r);
                }
                let clip = self.atom(A::Clipboard);
                if comp.selection.is_some() {
                    self.req(req::set_selection_owner(self.wm_win, clip, 0));
                    self.sel.owned = true;
                } else if self.sel.owned {
                    self.req(req::set_selection_owner(0, clip, 0));
                    self.sel.owned = false;
                }
            }
        }
        if !self.sel.waiting.is_empty() {
            if let Some(text) = &comp.clip.text {
                let text = text.clone();
                for r in std::mem::take(&mut self.sel.waiting) {
                    self.send_text(r, &text);
                }
            } else if !comp.clip.reading() {
                for r in std::mem::take(&mut self.sel.waiting) {
                    self.refuse(r);
                }
            }
        }
    }

    fn selection_request(&mut self, comp: &Compositor, mut r: SelReq) {
        if r.prop == 0 {
            r.prop = r.target; // an obsolete client
        }
        if !self.sel.owned || r.selection != self.atom(A::Clipboard) {
            self.refuse(r);
            return;
        }
        let texts = [
            self.atom(A::Utf8String),
            atom::STRING,
            self.atom(A::Text),
            self.atom(A::TextPlainUtf8),
        ];
        if r.target == self.atom(A::Targets) {
            let mut targets = vec![self.atom(A::Targets), self.atom(A::Timestamp)];
            targets.extend(texts);
            self.req(req::change_property32(
                r.requestor,
                r.prop,
                atom::ATOM,
                &targets,
            ));
            self.notify(r, r.prop);
        } else if r.target == self.atom(A::Timestamp) {
            self.req(req::change_property32(
                r.requestor,
                r.prop,
                atom::CARDINAL,
                &[r.time],
            ));
            self.notify(r, r.prop);
        } else if texts.contains(&r.target) {
            if let Some(text) = &comp.clip.text {
                let text = text.clone();
                self.send_text(r, &text);
            } else if comp.clip.reading() && self.sel.waiting.len() < MAX_WAITING {
                self.sel.waiting.push(r);
            } else {
                self.refuse(r);
            }
        } else {
            self.refuse(r);
        }
    }

    fn notify(&mut self, r: SelReq, prop: u32) {
        let ev = xproto::selection_notify(r.time, r.requestor, r.selection, r.target, prop);
        self.req(req::send_event(false, r.requestor, 0, &ev));
    }

    fn refuse(&mut self, r: SelReq) {
        self.notify(r, 0);
    }

    /// Answer request `r` with `text`, INCR if it is large.
    fn send_text(&mut self, r: SelReq, text: &[u8]) {
        let (ty, data) = if r.target == atom::STRING {
            let latin1: Vec<u8> = String::from_utf8_lossy(text)
                .chars()
                .map(|c| u8::try_from(u32::from(c)).unwrap_or(b'?'))
                .collect();
            (atom::STRING, latin1)
        } else {
            (self.atom(A::Utf8String), text.to_vec())
        };
        if data.len() <= CHUNK {
            self.req(req::change_property(0, r.requestor, r.prop, ty, 8, &data));
            self.notify(r, r.prop);
            return;
        }
        // INCR: the size first; a piece each time the requestor deletes the
        // property.
        self.req(req::change_window_attributes(
            r.requestor,
            &[(1 << 11, mask::PROPERTY_CHANGE)],
        ));
        let len = u32::try_from(data.len()).unwrap_or(u32::MAX);
        self.req(req::change_property32(
            r.requestor,
            r.prop,
            self.atom(A::Incr),
            &[len],
        ));
        self.notify(r, r.prop);
        self.sel
            .sends
            .retain(|s| s.requestor != r.requestor || s.prop != r.prop);
        if self.sel.sends.len() >= MAX_WAITING {
            self.sel.sends.remove(0);
        }
        self.sel.sends.push(IncrSend {
            requestor: r.requestor,
            prop: r.prop,
            ty,
            data,
            off: 0,
        });
    }

    /// The requestor took INCR send `i`'s last piece: the next one (an
    /// empty one ends it).
    fn incr_next(&mut self, i: usize) {
        let s = &mut self.sel.sends[i];
        let end = (s.off + CHUNK).min(s.data.len());
        let piece = s.data[s.off..end].to_vec();
        let (requestor, prop, ty) = (s.requestor, s.prop, s.ty);
        let done = piece.is_empty();
        s.off = end;
        self.req(req::change_property(0, requestor, prop, ty, 8, &piece));
        if done {
            self.sel.sends.remove(i);
        }
    }
}

/// A selection property's value as text.
fn decode(p: &Property) -> String {
    let mut t = p.text();
    if t.len() > MAX_TEXT {
        let mut end = MAX_TEXT;
        while !t.is_char_boundary(end) {
            end -= 1;
        }
        t.truncate(end);
    }
    t
}

#[cfg(test)]
mod tests {
    use super::*;

    fn win(kind: Kind, req: (i32, i32, u32, u32)) -> Win {
        Win {
            req,
            kind,
            ..Win::default()
        }
    }

    #[test]
    fn toplevels_fill_dialogs_center_popups_stay() {
        let (w, h) = (800, 600);
        assert_eq!(
            Xwm::geometry(&win(Kind::Toplevel, (5, 5, 100, 100)), w, h),
            (0, 0, 800, 600)
        );
        assert_eq!(
            Xwm::geometry(&win(Kind::Dialog, (5, 5, 200, 100)), w, h),
            (300, 250, 200, 100)
        );
        // A dialog larger than the display is cut to it.
        assert_eq!(
            Xwm::geometry(&win(Kind::Dialog, (0, 0, 1000, 100)), w, h),
            (0, 250, 800, 100)
        );
        assert_eq!(
            Xwm::geometry(&win(Kind::Popup, (-3, 40, 50, 60)), w, h),
            (-3, 40, 50, 60)
        );
    }

    #[test]
    fn surface_news_only_from_xwayland_itself() {
        let mut x = Xwm::new(0);
        for (i, a) in x.atoms.iter_mut().enumerate() {
            *a = 1000 + u32::try_from(i).unwrap();
        }
        let mut comp = Compositor::new(
            8,
            8,
            std::sync::Arc::new(std::sync::Mutex::new(Box::new(
                super::super::compose::Software::new(8, 8),
            ))),
        );
        let serial = x.atom(A::WlSurfaceSerial);
        x.client_message(&mut comp, 0x40_0001, serial, [7, 0, 0, 0, 0], true);
        assert!(x.serials.is_empty(), "another client's SendEvent");
        x.client_message(&mut comp, 0x40_0001, serial, [7, 0, 0, 0, 0], false);
        assert_eq!(x.serials.get(&7), Some(&0x40_0001));
    }
}
