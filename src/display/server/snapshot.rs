//! State of the built-in Wayland server at a guest scheduler boundary.
//! Socket queues and shared-memory files belong to the normal IPC and file
//! tables. A committed surface retains a separate copy of its pixels because
//! the client can reuse its wl_buffer immediately after release.

use super::{
    Buffer, Client, Compositor, Cursor, Data, Iface, MAX_CLIENTS, MAX_OBJECTS, Object, Pending,
    PointerState, Pool, PopupInfo, Positioner, Rect, Role, SERVER_IDS, SubInfo, SurfRef, Surface,
    TopInfo, now_ms,
};
use crate::display::{Display, Input, Server, compose, keymap, render};
use crate::kernel::{Kernel, ServedFd};
use crate::snapshot::SnapshotError;
use crate::snapshot::image::FdImage;
use crate::snapshot::rec::{Bytes, record};
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, atomic::Ordering};

type Result<T, E = SnapshotError> = std::result::Result<T, E>;
type Point = (i32, i32);
type Box2 = (Point, Point);
type Coord = (u64, u64);
type Source = (Coord, Coord);

fn corrupt() -> SnapshotError {
    SnapshotError::Corrupt("invalid Wayland display state".into())
}
fn unavailable(what: &str) -> SnapshotError {
    SnapshotError::Unsupported(format!("a Wayland display with {what}"))
}

record! {
    pub struct Image {
        1 => size: (u32,u32), 2 => listener: u64,
        3 => clients: Vec<Connection>, 4 => pools: Vec<(FdImage,u64)>,
        5 => next_client: u32, 6 => serial: u32,
        7 => stack: Vec<SurfRef>, 8 => popups: Vec<SurfRef>,
        9 => kb_focus: Option<SurfRef>, 10 => mods: ((u32,u32),(u32,u32)),
        11 => keys: Vec<u32>, 12 => keymap: (String,u32),
        13 => point: Coord, 14 => inside: bool, 15 => focus: Option<SurfRef>,
        16 => buttons: Vec<u32>, 17 => scroll: Coord, 18 => hidden: bool,
        19 => cursor: Option<(SurfRef,Point)>,
        20 => generation: u64, 21 => presented: (u64,u64),
        22 => input: Vec<(u8, Coord)>,
        23 => selection: Option<SurfRef>, 24 => seen: Option<SurfRef>,
        25 => own: Bytes, 26 => clip_text: Option<Bytes>, 27 => clip_serial: u64,
        28 => clip_generation: u64, 29 => clip_get: Option<String>,
        30 => clip_set: Option<String>, 31 => clip_got: Option<String>,
        32 => format_table_path: String,
    }
}
record! {
    pub struct Connection {
        1 => id: u32, 2 => conn: u64, 3 => next_id: u32, 4 => doomed: bool,
        5 => input: Bytes, 6 => output: Bytes,
        7 => infds: Vec<FdImage>, 8 => outfds: Vec<FdImage>,
        9 => objects: Vec<(u32,Resource)>, 10 => surfaces: Vec<(u32,Window)>,
        11 => frames: Vec<(u32,u64)>,
    }
}
record! {
    pub struct Resource {
        1 => iface: u32, 2 => version: u32, 3 => pool: Option<u32>,
        4 => buffer: Option<SharedBuffer>, 5 => positioner: Option<Placement>,
        6 => surface: Option<u32>, 7 => mimes: Option<Vec<String>>, 8 => offer: Option<SurfRef>,
    }
}
record! {
    pub struct SharedBuffer {
        1 => pool: u32, 2 => offset: u64, 3 => size: (u32,u32),
        4 => stride: u32, 5 => format: u32,
    }
}
record! {
    pub struct Placement {
        1 => size: Point, 2 => rect: Box2, 3 => anchor: u32, 4 => gravity: u32,
        5 => constraint: u32, 6 => offset: Point,
    }
}
record! {
    pub struct Window {
        1 => pending: Change, 2 => cached: Option<Change>,
        3 => size: (u32,u32), 4 => pixels: Option<Bytes>, 5 => opaque: bool,
        6 => scale: i32, 7 => src: Option<Source>, 8 => dst: Option<Point>,
        9 => geometry: Option<Box2>, 10 => xdg: Option<u32>,
        11 => stack: Vec<u32>, 12 => viewport: Option<u32>, 13 => entered: bool,
        14 => cursor: bool, 15 => sub: Option<Sub>, 16 => top: Option<Top>,
        17 => popup: Option<Popup>,
    }
}
record! {
    pub struct Change {
        // A change is absent, a reset, or a new value. An outer singleton
        // array keeps those first two cases distinct on the wire.
        1 => attach: Vec<Option<u32>>, 2 => offset: Point, 3 => damage: Vec<Box2>,
        4 => damage_buffer: Vec<Box2>, 5 => frames: Vec<u32>, 6 => scale: Option<i32>,
        7 => src: Vec<Option<Source>>, 8 => dst: Vec<Option<Point>>, 9 => geometry: Option<Box2>,
    }
}
record! {
    pub struct Sub {
        1 => parent: u32, 2 => pos: Point, 3 => pending_pos: Option<Point>, 4 => sync: bool,
    }
}
record! {
    pub struct Top {
        1 => id: u32, 2 => parent: Option<u32>, 3 => configured: bool, 4 => mapped: bool,
        5 => fullscreen: bool, 6 => decoration: Option<u32>, 7 => title: String,
        8 => app_id: String, 9 => activated: bool, 10 => size: Point,
    }
}
record! {
    pub struct Popup {
        1 => id: u32, 2 => parent: u32, 3 => positioner: Placement, 4 => rect: Box2,
        5 => grab: bool, 6 => configured: bool, 7 => mapped: bool,
    }
}

// Wire IDs. Append only, independent of Rust enum discriminants.
const IFACES: &[Iface] = &[
    Iface::Display,
    Iface::Registry,
    Iface::Callback,
    Iface::Compositor,
    Iface::Subcompositor,
    Iface::Surface,
    Iface::Region,
    Iface::Subsurface,
    Iface::Shm,
    Iface::ShmPool,
    Iface::Buffer,
    Iface::Seat,
    Iface::Pointer,
    Iface::Keyboard,
    Iface::Touch,
    Iface::Output,
    Iface::XdgOutputManager,
    Iface::XdgOutput,
    Iface::WmBase,
    Iface::Positioner,
    Iface::XdgSurface,
    Iface::Toplevel,
    Iface::Popup,
    Iface::DataDeviceManager,
    Iface::DataSource,
    Iface::DataDevice,
    Iface::DataOffer,
    Iface::DecorationManager,
    Iface::Decoration,
    Iface::Viewporter,
    Iface::Viewport,
];

fn bounds((x, y, w, h): Rect) -> Box2 {
    ((x, y), (w, h))
}
fn rect(((x, y), (w, h)): Box2) -> Rect {
    (x, y, w, h)
}
fn coord((x, y): (f64, f64)) -> Coord {
    (x.to_bits(), y.to_bits())
}
fn point((a, b): Coord) -> Result<(f64, f64)> {
    let (x, y) = (f64::from_bits(a), f64::from_bits(b));
    if !x.is_finite() || !y.is_finite() {
        return Err(corrupt());
    }
    Ok((x, y))
}
fn source((x, y, w, h): (f64, f64, f64, f64)) -> Source {
    (coord((x, y)), coord((w, h)))
}
fn viewport((p, d): Source) -> Result<(f64, f64, f64, f64)> {
    let (x, y) = point(p)?;
    let (w, h) = point(d)?;
    Ok((x, y, w, h))
}

impl From<Positioner> for Placement {
    fn from(p: Positioner) -> Self {
        Self {
            size: p.size,
            rect: bounds(p.anchor_rect),
            anchor: p.anchor,
            gravity: p.gravity,
            constraint: p.constraint,
            offset: p.offset,
        }
    }
}
impl From<Placement> for Positioner {
    fn from(p: Placement) -> Self {
        Self {
            size: p.size,
            anchor_rect: rect(p.rect),
            anchor: p.anchor,
            gravity: p.gravity,
            constraint: p.constraint,
            offset: p.offset,
        }
    }
}

impl From<&Pending> for Change {
    fn from(p: &Pending) -> Self {
        Self {
            attach: p.attach.into_iter().collect(),
            offset: p.offset,
            damage: p.damage.iter().copied().map(bounds).collect(),
            damage_buffer: p.damage_buffer.iter().copied().map(bounds).collect(),
            frames: p.frames.clone(),
            scale: p.scale,
            src: p.vp_src.into_iter().map(|s| s.map(source)).collect(),
            dst: p.vp_dst.into_iter().collect(),
            geometry: p.geometry.map(bounds),
        }
    }
}
impl Change {
    fn load(self) -> Result<Pending> {
        if self.attach.len() > 1 || self.src.len() > 1 || self.dst.len() > 1 {
            return Err(corrupt());
        }
        Ok(Pending {
            attach: self.attach.into_iter().next(),
            offset: self.offset,
            damage: self.damage.into_iter().map(rect).collect(),
            damage_buffer: self.damage_buffer.into_iter().map(rect).collect(),
            frames: self.frames,
            scale: self.scale,
            vp_src: self
                .src
                .into_iter()
                .next()
                .map(|s| s.map(viewport).transpose())
                .transpose()?,
            vp_dst: self.dst.into_iter().next(),
            geometry: self.geometry.map(rect),
        })
    }
}

fn input(ev: Input) -> (u8, Coord) {
    match ev {
        Input::PointerMove { x, y } => (1, coord((x, y))),
        Input::PointerButton { button, pressed } => (2, (button.into(), pressed.into())),
        Input::Scroll { dx, dy } => (3, coord((dx, dy))),
        Input::PointerLeave => (4, (0, 0)),
        Input::Key { code, pressed } => (5, (code.into(), pressed.into())),
        Input::Resize { width, height } => (6, (width.into(), height.into())),
    }
}
fn event((tag, (a, b)): (u8, Coord)) -> Result<Input> {
    Ok(match tag {
        1 => {
            let (x, y) = point((a, b))?;
            Input::PointerMove { x, y }
        }
        2 if b <= 1 => Input::PointerButton {
            button: a.try_into().map_err(|_| corrupt())?,
            pressed: b != 0,
        },
        3 => {
            let (dx, dy) = point((a, b))?;
            Input::Scroll { dx, dy }
        }
        4 => Input::PointerLeave,
        5 if b <= 1 => Input::Key {
            code: a.try_into().map_err(|_| corrupt())?,
            pressed: b != 0,
        },
        6 => Input::Resize {
            width: a.try_into().map_err(|_| corrupt())?,
            height: b.try_into().map_err(|_| corrupt())?,
        },
        _ => return Err(corrupt()),
    })
}

fn valid_size((w, h): (u32, u32)) -> bool {
    (1..=8192).contains(&w) && (1..=8192).contains(&h)
}
fn valid_buffer(size: (u32, u32)) -> bool {
    valid_size(size) && size.0 * size.1 <= 8192 * 4096
}

impl Window {
    fn save(s: &Surface, img: Option<&render::Image>) -> Result<Self> {
        if s.has_buffer != img.is_some() || img.is_some_and(|i| (i.width, i.height) != s.buf_size) {
            return Err(unavailable("unresolved surface pixels"));
        }
        let mut w = Self {
            pending: (&s.pending).into(),
            cached: s.cached.as_ref().map(Into::into),
            size: s.buf_size,
            pixels: img.map(|i| Bytes(i.pixels.iter().flat_map(|p| p.to_le_bytes()).collect())),
            opaque: img.is_some_and(|i| i.opaque),
            scale: s.scale,
            src: s.vp_src.map(source),
            dst: s.vp_dst,
            geometry: s.geometry.map(bounds),
            xdg: s.xdg,
            stack: s.stack.clone(),
            viewport: s.viewport,
            entered: s.entered,
            ..Self::default()
        };
        match &s.role {
            Role::None => {}
            Role::Cursor => w.cursor = true,
            Role::Sub(v) => {
                w.sub = Some(Sub {
                    parent: v.parent,
                    pos: v.pos,
                    pending_pos: v.pending_pos,
                    sync: v.sync,
                });
            }
            Role::Toplevel(v) => {
                w.top = Some(Top {
                    id: v.id,
                    parent: v.parent,
                    configured: v.configured,
                    mapped: v.mapped,
                    fullscreen: v.fullscreen,
                    decoration: v.decoration,
                    title: v.title.clone(),
                    app_id: v.app_id.clone(),
                    activated: v.activated,
                    size: v.size,
                });
            }
            Role::Popup(v) => {
                w.popup = Some(Popup {
                    id: v.id,
                    parent: v.parent,
                    positioner: v.positioner.into(),
                    rect: bounds(v.rect),
                    grab: v.grab,
                    configured: v.configured,
                    mapped: v.mapped,
                });
            }
            Role::Xwl(_) => return Err(unavailable("an Xwayland window")),
        }
        Ok(w)
    }
    fn load(self, key: SurfRef, output: &mut dyn compose::Compositor) -> Result<Surface> {
        let role = match (self.cursor, self.sub, self.top, self.popup) {
            (false, None, None, None) => Role::None,
            (true, None, None, None) => Role::Cursor,
            (false, Some(v), None, None) => Role::Sub(SubInfo {
                parent: v.parent,
                pos: v.pos,
                pending_pos: v.pending_pos,
                sync: v.sync,
            }),
            (false, None, Some(v), None) => Role::Toplevel(TopInfo {
                id: v.id,
                parent: v.parent,
                configured: v.configured,
                mapped: v.mapped,
                fullscreen: v.fullscreen,
                decoration: v.decoration,
                title: v.title,
                app_id: v.app_id,
                activated: v.activated,
                size: v.size,
            }),
            (false, None, None, Some(v)) => Role::Popup(PopupInfo {
                id: v.id,
                parent: v.parent,
                positioner: v.positioner.into(),
                rect: rect(v.rect),
                grab: v.grab,
                configured: v.configured,
                mapped: v.mapped,
            }),
            _ => return Err(corrupt()),
        };
        let has_buffer = self.pixels.is_some();
        if let Some(Bytes(bytes)) = self.pixels {
            if !valid_buffer(self.size) || bytes.len() != (self.size.0 * self.size.1 * 4) as usize {
                return Err(corrupt());
            }
            let stride = self.size.0 as usize * 4;
            output.write(key, self.size, self.opaque, None, &mut |row, out| {
                for (px, src) in out.iter_mut().zip(bytes[row * stride..].as_chunks::<4>().0) {
                    *px = u32::from_le_bytes(*src);
                }
            });
        }
        Ok(Surface {
            pending: self.pending.load()?,
            cached: self.cached.map(Change::load).transpose()?,
            buf_size: self.size,
            has_buffer,
            scale: self.scale,
            vp_src: self.src.map(viewport).transpose()?,
            vp_dst: self.dst,
            geometry: self.geometry.map(rect),
            role,
            xdg: self.xdg,
            stack: self.stack,
            viewport: self.viewport,
            entered: self.entered,
        })
    }
}

type SaveFd<'a> = dyn FnMut(&ServedFd) -> Result<FdImage> + 'a;
type LoadFd<'a> = dyn Fn(&FdImage) -> Result<ServedFd> + 'a;

impl Resource {
    fn save(obj: &Object, pool: &mut impl FnMut(&Arc<Pool>) -> Result<u32>) -> Result<Self> {
        let iface = IFACES
            .iter()
            .position(|i| *i == obj.iface)
            .ok_or_else(|| unavailable("a GPU or Xwayland interface"))?;
        let mut res = Self {
            iface: iface as u32,
            version: obj.version,
            ..Self::default()
        };
        match &obj.data {
            Data::None => {}
            Data::Pool(p) => res.pool = Some(pool(p)?),
            Data::Buffer(b) => {
                res.buffer = Some(SharedBuffer {
                    pool: pool(&b.pool)?,
                    offset: b.offset,
                    size: (b.width, b.height),
                    stride: b.stride,
                    format: b.format,
                });
            }
            Data::Positioner(p) => res.positioner = Some((*p).into()),
            Data::Surface(s) => res.surface = Some(*s),
            Data::Mimes(m) => res.mimes = Some(m.clone()),
            Data::Offer(o) => res.offer = Some(*o),
            Data::Params(_) | Data::DmaBuffer(_) => return Err(unavailable("a GPU buffer")),
        }
        Ok(res)
    }

    fn load(self, pools: &[Arc<Pool>]) -> Result<Object> {
        let iface = *IFACES.get(self.iface as usize).ok_or_else(corrupt)?;
        let pool = |id: u32| pools.get(id as usize).cloned().ok_or_else(corrupt);
        let data = match (
            self.pool,
            self.buffer,
            self.positioner,
            self.surface,
            self.mimes,
            self.offer,
        ) {
            (None, None, None, None, None, None) => Data::None,
            (Some(i), None, None, None, None, None) if iface == Iface::ShmPool => {
                Data::Pool(pool(i)?)
            }
            (None, Some(b), None, None, None, None) if iface == Iface::Buffer => {
                let pool = pool(b.pool)?;
                let (width, height) = b.size;
                let bpp = render::bytes_per_pixel(b.format).ok_or_else(corrupt)?;
                if !valid_buffer(b.size)
                    || b.offset > i32::MAX as u64
                    || (b.stride as usize) < width as usize * bpp
                    || b.offset + u64::from(height) * u64::from(b.stride)
                        > pool.size.load(Ordering::Relaxed)
                {
                    return Err(corrupt());
                }
                Data::Buffer(Buffer {
                    pool,
                    offset: b.offset,
                    width,
                    height,
                    stride: b.stride,
                    format: b.format,
                })
            }
            (None, None, Some(p), None, None, None) if iface == Iface::Positioner => {
                Data::Positioner(p.into())
            }
            (None, None, None, Some(s), None, None) => Data::Surface(s),
            (None, None, None, None, Some(m), None) if iface == Iface::DataSource => Data::Mimes(m),
            (None, None, None, None, None, Some(o)) if iface == Iface::DataOffer => Data::Offer(o),
            _ => return Err(corrupt()),
        };
        Ok(Object {
            iface,
            version: self.version,
            data,
        })
    }
}

impl Connection {
    fn save(
        id: u32,
        c: &Client,
        images: &HashMap<compose::Key, render::Image>,
        pool_ids: &mut HashMap<*const Pool, u32>,
        pools: &mut Vec<(FdImage, u64)>,
        fd: &mut SaveFd<'_>,
    ) -> Result<Self> {
        let mut objects = Vec::new();
        let mut surfaces = Vec::new();
        for (&n, obj) in &c.objects {
            let r = Resource::save(obj, &mut |p| {
                let k = Arc::as_ptr(p);
                if let Some(index) = pool_ids.get(&k) {
                    return Ok(*index);
                }
                let index = pools.len() as u32;
                pool_ids.insert(k, index);
                pools.push((fd(&p.fd)?, p.size.load(Ordering::Relaxed)));
                Ok(index)
            })?;
            objects.push((n, r));
        }
        for (&n, s) in &c.surfaces {
            surfaces.push((n, Window::save(s, images.get(&(id, n)))?));
        }
        objects.sort_unstable_by_key(|e| e.0);
        surfaces.sort_unstable_by_key(|e| e.0);
        Ok(Self {
            id,
            conn: c.conn as u64,
            next_id: c.next_id,
            doomed: c.doomed,
            input: Bytes(c.inbuf.clone()),
            output: Bytes(c.out.clone()),
            infds: c.infds.iter().map(&mut *fd).collect::<Result<_>>()?,
            outfds: c.outfds.iter().map(fd).collect::<Result<_>>()?,
            objects,
            surfaces,
            frames: c.frames.iter().map(|&(n, at, _)| (n, at)).collect(),
        })
    }

    fn load(
        self,
        conn: usize,
        pools: &[Arc<Pool>],
        output: &mut dyn compose::Compositor,
        fd: &LoadFd<'_>,
    ) -> Result<Client> {
        if self.objects.len() > MAX_OBJECTS
            || self.next_id < SERVER_IDS
            || self.surfaces.len() > self.objects.len()
        {
            return Err(corrupt());
        }
        let mut objects = HashMap::new();
        let mut surfaces = HashMap::new();
        for (n, r) in self.objects {
            if n == 0 || objects.insert(n, r.load(pools)?).is_some() {
                return Err(corrupt());
            }
        }
        if objects.get(&1).is_none_or(|o| o.iface != Iface::Display) {
            return Err(corrupt());
        }
        for (n, s) in self.surfaces {
            if objects.get(&n).is_none_or(|o| o.iface != Iface::Surface)
                || surfaces.insert(n, s.load((self.id, n), output)?).is_some()
            {
                return Err(corrupt());
            }
        }
        // A subsurface has one parent. Reject repeated edges before walking
        // the scene to avoid unbounded expansion of a malformed tree.
        let mut seen = HashSet::new();
        for (&n, s) in &surfaces {
            for &child in &s.stack {
                if child != n
                    && (!seen.insert(child)
                        || !matches!(surfaces.get(&child).map(|s|&s.role),Some(Role::Sub(info)) if info.parent==n))
                {
                    return Err(corrupt());
                }
            }
        }
        Ok(Client {
            conn,
            inbuf: self.input.0,
            infds: self.infds.iter().map(fd).collect::<Result<_>>()?,
            out: self.output.0,
            outfds: self.outfds.iter().map(fd).collect::<Result<_>>()?,
            objects,
            surfaces,
            frames: self
                .frames
                .into_iter()
                .map(|(n, at)| (n, at, now_ms()))
                .collect(),
            doomed: self.doomed,
            next_id: self.next_id,
        })
    }
}

impl Server {
    pub(crate) fn snapshot_blocker(&self) -> Option<String> {
        let comp = &self.comp;
        let output = comp.compose.lock().unwrap();
        let pixels = output.snapshot_images().map(|images| {
            images
                .iter()
                .filter(|&(key, _)| *key != compose::ARROW)
                .map(|(_, i)| i.pixels.len() as u64 * 4)
                .sum::<u64>()
        });
        let reason = if self.xwm.is_some() || comp.xwl.client.is_some() || comp.clip.from_x {
            "Xwayland"
        } else if comp.gpu.is_some() || pixels.is_none() {
            "GPU state"
        } else if pixels.is_some_and(|n| n >= u64::from(crate::snapshot::container::MAX_CHUNK)) {
            "at least 64 MiB of committed surface pixels"
        } else if comp.clip.busy() {
            "an in-flight clipboard transfer"
        } else {
            return None;
        };
        Some(format!("a Wayland display with {reason}"))
    }

    pub(crate) fn snapshot(&self, fd: &mut SaveFd<'_>) -> Result<Image> {
        if let Some(reason) = self.snapshot_blocker() {
            return Err(SnapshotError::Unsupported(reason));
        }
        let st = self.shared.lock().unwrap();
        let c = &self.comp;
        let compose = c.compose.lock().unwrap();
        let images = compose
            .snapshot_images()
            .ok_or_else(|| unavailable("a GPU compositor"))?;
        let mut pools = Vec::new();
        let mut ids = HashMap::new();
        let mut clients = Vec::new();
        for (&id, client) in &c.clients {
            clients.push(Connection::save(
                id, client, images, &mut ids, &mut pools, fd,
            )?);
        }
        Ok(Image {
            size: (c.width, c.height),
            listener: self.listener as u64,
            clients,
            pools,
            next_client: c.next_client,
            serial: c.serial,
            stack: c.stack.clone(),
            popups: c.popups.clone(),
            kb_focus: c.kb_focus,
            mods: (
                (c.mods.depressed, c.mods.latched),
                (c.mods.locked, c.mods.group),
            ),
            keys: c.keys.clone(),
            keymap: (c.keymap_path.clone(), c.keymap_len),
            point: coord((c.ptr.x, c.ptr.y)),
            inside: c.ptr.inside,
            focus: c.ptr.focus,
            buttons: c.ptr.buttons.clone(),
            scroll: coord(c.ptr.scroll_acc),
            hidden: c.cursor == Cursor::Hidden,
            cursor: match c.cursor {
                Cursor::Surface(s, x, y) => Some((s, (x, y))),
                _ => None,
            },
            generation: st.generation,
            presented: (st.presented, c.presented),
            input: st.input.iter().copied().map(input).collect(),
            selection: c.selection,
            seen: c.clip.seen,
            own: Bytes(c.clip.own.clone()),
            clip_text: c.clip.text.clone().map(Bytes),
            clip_serial: c.clip.serial,
            clip_generation: st.clip_gen,
            clip_get: st.clip_text.clone(),
            clip_set: st.clip_set.clone(),
            clip_got: c.clip.got.clone(),
            format_table_path: c.format_table_path.clone(),
        })
    }
}

impl Image {
    pub(crate) fn restore(
        self,
        kernel: &Kernel,
        socket: &dyn Fn(u64, &str) -> Result<usize>,
        fd: &LoadFd<'_>,
    ) -> Result<Display> {
        if !valid_size(self.size)
            || self.clients.len() > MAX_CLIENTS
            || self.next_client == 0
            || self.next_client == u32::MAX
            || [
                self.generation,
                self.presented.0,
                self.presented.1,
                self.clip_serial,
                self.clip_generation,
            ]
            .contains(&u64::MAX)
        {
            return Err(corrupt());
        }
        let listener = socket(self.listener, "listener")?;
        let (w, h) = self.size;
        let display = Display::new(w, h);
        let mut st = display.inner.lock().unwrap();
        let mut comp = Compositor::new(w, h, st.compose.clone());
        let mut pools = Vec::new();
        for (f, size) in self.pools {
            if size == 0 || size > i32::MAX as u64 {
                return Err(corrupt());
            }
            pools.push(Arc::new(Pool {
                fd: fd(&f)?,
                size: size.into(),
            }));
        }
        let mut conns = HashSet::new();
        for c in self.clients {
            let conn = socket(c.conn, "pair")?;
            if !conns.insert(conn)
                || c.id == 0
                || c.id >= self.next_client
                || comp.clients.contains_key(&c.id)
            {
                return Err(corrupt());
            }
            comp.clients.insert(
                c.id,
                c.load(conn, &pools, &mut **st.compose.lock().unwrap(), fd)?,
            );
        }
        comp.pixels = comp
            .clients
            .values()
            .flat_map(|c| c.surfaces.values())
            .map(Surface::pixels)
            .sum();
        comp.next_client = self.next_client;
        comp.serial = self.serial;
        comp.stack = self.stack;
        comp.popups = self.popups;
        comp.kb_focus = self.kb_focus;
        let ((depressed, latched), (locked, group)) = self.mods;
        comp.mods = keymap::Mods {
            depressed,
            latched,
            locked,
            group,
        };
        comp.keys = self.keys;
        (comp.keymap_path, comp.keymap_len) = self.keymap;
        comp.format_table_path = self.format_table_path;
        let (x, y) = point(self.point)?;
        comp.ptr = PointerState {
            x,
            y,
            inside: self.inside,
            focus: self.focus,
            buttons: self.buttons,
            scroll_acc: point(self.scroll)?,
        };
        comp.cursor = match (self.hidden, self.cursor) {
            (true, None) => Cursor::Hidden,
            (false, None) => Cursor::Default,
            (false, Some((s, (x, y)))) => Cursor::Surface(s, x, y),
            _ => return Err(corrupt()),
        };
        comp.selection = self.selection;
        comp.clip.seen = self.seen;
        comp.clip.own = self.own.0;
        comp.clip.got = self.clip_got;
        comp.clip.text = self.clip_text.map(|b| b.0);
        comp.clip.serial = self.clip_serial;
        st.clip_text = self.clip_get;
        st.clip_gen = self.clip_generation;
        st.clip_set = self.clip_set;
        st.clients = comp.clients.len();
        st.input = self.input.into_iter().map(event).collect::<Result<_>>()?;
        (st.presented, comp.presented) = self.presented;
        // Rebuild the cached scene before a host can request a frame. This
        // is the same guest generation, not a fresh client commit.
        comp.composite(&mut st.generation);
        st.generation = self.generation;
        drop(st);
        kernel.add_service(Box::new(Server {
            shared: display.inner.clone(),
            comp,
            listener,
            last_io: u64::MAX,
            gl_wanted: false,
            gl_settled: true,
            xwm: None,
        }));
        Ok(display)
    }
}
