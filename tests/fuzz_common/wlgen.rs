//! Wayland requests as a client makes them, for the fuzzers: a
//! [`Client`] keeps the objects it has made and writes requests on them
//! with their arguments shaped, most of them ones the compositor takes
//! (a request it refuses is a protocol error, which ends the client: a
//! generator that is refused at once reaches nothing behind the parser),
//! and some with a number that is none a program would send.

#![allow(dead_code)]

use super::Rng;

/// The sizes of the files a client has to make pools of (the guest makes
/// them: see the fuzzer).
pub const FILES: [u64; 3] = [4096, 1 << 20, 4 << 20];

/// What an object is.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum K {
    Display,
    Registry,
    Callback,
    Compositor,
    Subcompositor,
    Shm,
    Seat,
    Output,
    WmBase,
    Ddm,
    DecoMgr,
    Viewporter,
    OutMgr,
    Dmabuf,
    Surface,
    Region,
    Buffer,
    Pool,
    Subsurface,
    Pointer,
    Keyboard,
    Touch,
    Positioner,
    XdgSurface,
    Toplevel,
    Popup,
    Source,
    Device,
    Offer,
    Deco,
    Viewport,
    XdgOutput,
    Params,
    Feedback,
    XwlShell,
    XwlSurface,
}

/// An argument of a request.
#[derive(Clone, Copy)]
enum A {
    New(K),
    Obj(K),
    /// An object, or none.
    Opt(K),
    /// A surface that has no role yet (the request gives it one).
    Fresh,
    /// A coordinate.
    Pos,
    /// A length.
    Len,
    Uint,
    Fixed,
    Str,
    Fd,
}

use A::{Fd, Fixed, Fresh, Len, New, Obj, Opt, Pos, Str, Uint};

/// The requests: whose, the opcode, the arguments, and whether the
/// object is gone after it.
const REQS: &[(K, u16, &[A], bool)] = &[
    (K::Display, 0, &[New(K::Callback)], false),
    (K::Compositor, 0, &[New(K::Surface)], false),
    (K::Compositor, 1, &[New(K::Region)], false),
    (K::Surface, 0, &[], true),
    (K::Surface, 1, &[Opt(K::Buffer), Pos, Pos], false),
    (K::Surface, 2, &[Pos, Pos, Len, Len], false),
    (K::Surface, 3, &[New(K::Callback)], false),
    (K::Surface, 4, &[Opt(K::Region)], false),
    (K::Surface, 5, &[Opt(K::Region)], false),
    (K::Surface, 6, &[], false),
    (K::Surface, 6, &[], false),
    (K::Surface, 6, &[], false),
    (K::Surface, 7, &[Uint], false),
    (K::Surface, 9, &[Pos, Pos, Len, Len], false),
    (K::Surface, 10, &[Pos, Pos], false),
    (K::Region, 0, &[], true),
    (K::Region, 1, &[Pos, Pos, Len, Len], false),
    (K::Region, 2, &[Pos, Pos, Len, Len], false),
    (K::Buffer, 0, &[], true),
    (K::Subsurface, 0, &[], true),
    (K::Subsurface, 1, &[Pos, Pos], false),
    (K::Subsurface, 4, &[], false),
    (K::Subsurface, 5, &[], false),
    (K::Pool, 1, &[], true),
    (K::Seat, 0, &[New(K::Pointer)], false),
    (K::Seat, 1, &[New(K::Keyboard)], false),
    (K::Seat, 2, &[New(K::Touch)], false),
    (K::Pointer, 0, &[Uint, Opt(K::Surface), Pos, Pos], false),
    (K::Pointer, 1, &[], true),
    (K::Keyboard, 0, &[], true),
    (K::Touch, 0, &[], true),
    (K::WmBase, 1, &[New(K::Positioner)], false),
    (K::WmBase, 2, &[New(K::XdgSurface), Fresh], false),
    (K::WmBase, 3, &[Uint], false),
    (K::Positioner, 0, &[], true),
    (K::Positioner, 1, &[Len, Len], false),
    (K::Positioner, 2, &[Pos, Pos, Len, Len], false),
    (K::Positioner, 3, &[Uint], false),
    (K::Positioner, 4, &[Uint], false),
    (K::Positioner, 5, &[Uint], false),
    (K::Positioner, 6, &[Pos, Pos], false),
    (K::Positioner, 7, &[], false),
    (K::Positioner, 8, &[Len, Len], false),
    (K::Positioner, 9, &[Uint], false),
    (K::XdgSurface, 0, &[], true),
    (K::XdgSurface, 3, &[Pos, Pos, Len, Len], false),
    (K::XdgSurface, 4, &[Uint], false),
    (K::Toplevel, 0, &[], true),
    (K::Toplevel, 1, &[Opt(K::Toplevel)], false),
    (K::Toplevel, 2, &[Str], false),
    (K::Toplevel, 3, &[Str], false),
    (K::Toplevel, 4, &[Obj(K::Seat), Uint, Pos, Pos], false),
    (K::Toplevel, 5, &[Obj(K::Seat), Uint], false),
    (K::Toplevel, 6, &[Obj(K::Seat), Uint, Uint], false),
    (K::Toplevel, 7, &[Len, Len], false),
    (K::Toplevel, 8, &[Len, Len], false),
    (K::Toplevel, 9, &[], false),
    (K::Toplevel, 10, &[], false),
    (K::Toplevel, 11, &[Opt(K::Output)], false),
    (K::Toplevel, 12, &[], false),
    (K::Toplevel, 13, &[], false),
    (K::Popup, 0, &[], true),
    (K::Popup, 1, &[Obj(K::Seat), Uint], false),
    (K::Popup, 2, &[Obj(K::Positioner), Uint], false),
    (K::Ddm, 0, &[New(K::Source)], false),
    (K::Ddm, 1, &[New(K::Device), Obj(K::Seat)], false),
    (K::Source, 0, &[Str], false),
    (K::Source, 1, &[], true),
    (K::Source, 2, &[Uint], false),
    (
        K::Device,
        0,
        &[Opt(K::Source), Obj(K::Surface), Opt(K::Surface), Uint],
        false,
    ),
    (K::Device, 1, &[Opt(K::Source), Uint], false),
    (K::Device, 1, &[Opt(K::Source), Uint], false),
    (K::Device, 2, &[], true),
    (K::Offer, 0, &[Uint, Str], false),
    (K::Offer, 1, &[Str, Fd], false),
    (K::Offer, 2, &[], true),
    (K::Offer, 3, &[], false),
    (K::Offer, 4, &[Uint, Uint], false),
    (K::Deco, 0, &[], true),
    (K::Deco, 1, &[Uint], false),
    (K::Deco, 2, &[], false),
    (K::Viewport, 0, &[], true),
    (K::Viewport, 1, &[Fixed, Fixed, Fixed, Fixed], false),
    (K::Viewport, 2, &[Len, Len], false),
    (K::OutMgr, 1, &[New(K::XdgOutput), Obj(K::Output)], false),
    (K::XdgOutput, 0, &[], true),
    (K::Dmabuf, 1, &[New(K::Params)], false),
    (K::Dmabuf, 2, &[New(K::Feedback)], false),
    (K::Dmabuf, 3, &[New(K::Feedback), Obj(K::Surface)], false),
    (K::Params, 0, &[], true),
    (K::Params, 1, &[Fd, Uint, Uint, Uint, Uint, Uint], false),
    (K::Params, 2, &[Len, Len, Uint, Uint], false),
    (K::Params, 3, &[New(K::Buffer), Len, Len, Uint, Uint], false),
    (K::Feedback, 0, &[], true),
    (K::XwlShell, 1, &[New(K::XwlSurface), Fresh], false),
    (K::XwlShell, 1, &[New(K::XwlSurface), Fresh], false),
    (K::XwlSurface, 0, &[Uint, Uint], false),
    (K::XwlSurface, 1, &[], true),
];

/// The globals, by their names in the registry.
const GLOBALS: [(K, &str, u32); 12] = [
    (K::Compositor, "wl_compositor", 6),
    (K::Subcompositor, "wl_subcompositor", 1),
    (K::Shm, "wl_shm", 2),
    (K::Seat, "wl_seat", 7),
    (K::Output, "wl_output", 4),
    (K::WmBase, "xdg_wm_base", 5),
    (K::Ddm, "wl_data_device_manager", 3),
    (K::DecoMgr, "zxdg_decoration_manager_v1", 1),
    (K::Viewporter, "wp_viewporter", 1),
    (K::OutMgr, "zxdg_output_manager_v1", 3),
    (K::Dmabuf, "zwp_linux_dmabuf_v1", 4),
    (K::XwlShell, "xwayland_shell_v1", 1),
];

const TEXTS: [&str; 8] = [
    "text/plain;charset=utf-8",
    "text/plain",
    "UTF8_STRING",
    "STRING",
    "nixvm",
    "",
    "image/png",
    "a window \u{1f980}",
];

struct Object {
    id: u32,
    k: K,
    /// A surface with a role, an xdg_surface that is a window, a
    /// positioner that is complete.
    used: bool,
    /// What can be had once only is had (a viewport, a decoration).
    extra: bool,
    /// A pool's size as the compositor knows it.
    size: i64,
}

/// A batch of requests, and the files that go with it: for each
/// descriptor argument, which of [`FILES`] (or, past them, something that
/// is no file of memory).
pub struct Batch {
    pub bytes: Vec<u8>,
    pub fds: Vec<usize>,
}

/// A client: the objects it has, and the next id.
pub struct Client {
    next: u32,
    live: Vec<Object>,
    /// Whether the VM has a GPU (and the compositor the dmabuf global).
    gpu: bool,
    /// It has made its one large buffer.
    big: bool,
    /// It is Xwayland's connection, which is offered a global of its own.
    pub xwl: bool,
}

/// Request `op` on object `obj`, with `body`, after what `out` has.
pub fn msg(out: &mut Vec<u8>, obj: u32, op: u16, body: &[u8]) {
    out.extend_from_slice(&obj.to_le_bytes());
    let size = 8 + body.len() as u32;
    out.extend_from_slice(&((size << 16) | u32::from(op)).to_le_bytes());
    out.extend_from_slice(body);
}

fn string(body: &mut Vec<u8>, s: &[u8]) {
    body.extend_from_slice(&(s.len() as u32 + 1).to_le_bytes());
    body.extend_from_slice(s);
    body.push(0);
    while !body.len().is_multiple_of(4) {
        body.push(0);
    }
}

pub fn words(w: &[u32]) -> Vec<u8> {
    w.iter().flat_map(|w| w.to_le_bytes()).collect()
}

impl Client {
    pub fn new(gpu: bool) -> Self {
        Self {
            next: 2,
            live: vec![Object {
                id: 1,
                k: K::Display,
                used: false,
                extra: false,
                size: 0,
            }],
            gpu,
            big: false,
            xwl: false,
        }
    }

    fn add(&mut self, k: K) -> u32 {
        let id = self.next;
        self.next += 1;
        self.live.push(Object {
            id,
            k,
            used: false,
            extra: false,
            size: 0,
        });
        id
    }

    fn first(&self, k: K) -> Option<u32> {
        self.live.iter().find(|o| o.k == k).map(|o| o.id)
    }

    fn any(&self, rng: &mut Rng, k: K, fresh: bool) -> Option<usize> {
        let of: Vec<usize> = (0..self.live.len())
            .filter(|&i| self.live[i].k == k && !(fresh && self.live[i].used))
            .collect();
        (!of.is_empty()).then(|| rng.pick(&of))
    }

    /// What a client says first: the registry, and every global bound.
    pub fn hello(&mut self) -> Vec<u8> {
        let mut out = Vec::new();
        let reg = self.add(K::Registry);
        msg(&mut out, 1, 1, &words(&[reg]));
        for (i, (k, name, version)) in GLOBALS.iter().enumerate() {
            if (*k == K::Dmabuf && !self.gpu) || (*k == K::XwlShell && !self.xwl) {
                continue;
            }
            let id = self.add(*k);
            let mut body = words(&[i as u32 + 1]);
            string(&mut body, name.as_bytes());
            body.extend_from_slice(&words(&[*version, id]));
            msg(&mut out, reg, 0, &body);
        }
        out
    }

    /// A pool of file `file` of [`FILES`]: `wl_shm.create_pool`.
    fn pool(&mut self, rng: &mut Rng, b: &mut Batch) -> Option<u32> {
        let shm = self.first(K::Shm)?;
        let file = rng.below(FILES.len() as u64) as usize;
        let size = if rng.chance(1, 24) {
            rng.pick(&[
                4096i64,
                FILES[file] as i64 + 4096,
                64 << 20,
                0x7fff_ffff,
                0,
                -1,
            ])
        } else {
            FILES[file] as i64
        };
        let id = self.add(K::Pool);
        self.live.last_mut().unwrap().size = size;
        b.fds
            .push(if rng.chance(1, 40) { FILES.len() } else { file });
        msg(&mut b.bytes, shm, 0, &words(&[id, size as u32]));
        Some(id)
    }

    /// A buffer of a pool: `wl_shm_pool.create_buffer`.
    fn buffer(&mut self, rng: &mut Rng, b: &mut Batch) -> Option<u32> {
        let at = match self.any(rng, K::Pool, false) {
            Some(at) if !rng.chance(1, 6) => at,
            _ => {
                self.pool(rng, b)?;
                self.live.len() - 1
            }
        };
        let (pool, size) = (self.live[at].id, self.live[at].size);
        let (mut w, mut h) = (
            rng.pick(&[8i64, 16, 64, 100, 320, 640]),
            rng.pick(&[1i64, 16, 48, 200, 480]),
        );
        let mut offset = rng.pick(&[0i64, 0, 0, 4096, 64]);
        while offset + w * h * 4 > size && (w > 1 || h > 1 || offset > 0) {
            (w, h, offset) = ((w / 2).max(1), (h / 2).max(1), 0);
        }
        let (mut stride, mut format) = (w * 4, rng.pick(&[0u32, 1, 1]));
        if rng.chance(1, 40) {
            let odd = i64::from(rng.interesting() as u32);
            match rng.below(8) {
                0 => offset = odd,
                1 => w = odd,
                2 => h = odd,
                3 => stride = odd,
                4 => format = rng.pick(&[0x3432_4241, 0x3432_4258, 0x3631_4752, 2, odd as u32]),
                // The largest there may be, which the compositor copies
                // (one of them: they are counted against a budget, and
                // against what a case may allocate), and a larger one.
                5 if !self.big => {
                    self.big = true;
                    (w, h, stride) = (4096, 4096, 4096 * 4);
                }
                5 => (w, h, stride) = (8192, 4096, 8192 * 4),
                6 => (w, h, stride) = (8192, 8192, 8192 * 4),
                _ => stride = w * 4 + rng.pick(&[1, 4, -1, 0x1000]),
            }
        }
        let id = self.add(K::Buffer);
        let args = [id, offset as u32, w as u32, h as u32, stride as u32, format];
        msg(&mut b.bytes, pool, 0, &words(&args));
        Some(id)
    }

    /// A surface with a buffer on it, committed.
    fn painted(&mut self, rng: &mut Rng, b: &mut Batch, surface: u32) -> Option<u32> {
        let buf = self.buffer(rng, b)?;
        msg(&mut b.bytes, surface, 1, &words(&[buf, 0, 0]));
        msg(
            &mut b.bytes,
            surface,
            9,
            &words(&[0, 0, 0x7fff_ffff, 0x7fff_ffff]),
        );
        msg(&mut b.bytes, surface, 6, &[]);
        Some(buf)
    }

    /// A new surface.
    fn surface(&mut self, b: &mut Batch) -> Option<u32> {
        let comp = self.first(K::Compositor)?;
        let s = self.add(K::Surface);
        msg(&mut b.bytes, comp, 0, &words(&[s]));
        Some(s)
    }

    /// A window as a program makes one: a surface, its xdg_surface and
    /// toplevel, the first commit, then a buffer. Returns the four.
    pub fn window(&mut self, rng: &mut Rng, b: &mut Batch) -> Option<[u32; 4]> {
        let wm = self.first(K::WmBase)?;
        let s = self.surface(b)?;
        self.live.last_mut().unwrap().used = true;
        let x = self.add(K::XdgSurface);
        self.live.last_mut().unwrap().used = true;
        msg(&mut b.bytes, wm, 2, &words(&[x, s]));
        let t = self.add(K::Toplevel);
        msg(&mut b.bytes, x, 1, &words(&[t]));
        msg(&mut b.bytes, s, 6, &[]);
        msg(&mut b.bytes, x, 4, &words(&[rng.below(8) as u32]));
        let buf = self.painted(rng, b, s)?;
        Some([s, x, t, buf])
    }

    /// A popup of a window: a positioner that says where, a surface and
    /// its xdg_surface, the popup, a buffer.
    fn popup(&mut self, rng: &mut Rng, b: &mut Batch) -> Option<()> {
        let wm = self.first(K::WmBase)?;
        let parent = self
            .any(rng, K::XdgSurface, false)
            .map(|i| self.live[i].id)?;
        let p = self.add(K::Positioner);
        msg(&mut b.bytes, wm, 1, &words(&[p]));
        let (w, h) = (rng.pick(&[1u32, 40, 100]), rng.pick(&[1u32, 30, 80]));
        msg(&mut b.bytes, p, 1, &words(&[w, h]));
        msg(
            &mut b.bytes,
            p,
            2,
            &words(&[rng.below(100) as u32, 10, 20, 20]),
        );
        let s = self.surface(b)?;
        self.live.last_mut().unwrap().used = true;
        let x = self.add(K::XdgSurface);
        self.live.last_mut().unwrap().used = true;
        msg(&mut b.bytes, wm, 2, &words(&[x, s]));
        let pop = self.add(K::Popup);
        msg(&mut b.bytes, x, 2, &words(&[pop, parent, p]));
        msg(&mut b.bytes, s, 6, &[]);
        self.painted(rng, b, s);
        Some(())
    }

    /// A subsurface of a surface, painted.
    fn sub(&mut self, rng: &mut Rng, b: &mut Batch) -> Option<()> {
        let subc = self.first(K::Subcompositor)?;
        let parent = self.any(rng, K::Surface, false).map(|i| self.live[i].id)?;
        let s = self.surface(b)?;
        self.live.last_mut().unwrap().used = true;
        let sub = self.add(K::Subsurface);
        self.live.last_mut().unwrap().size = i64::from(parent);
        msg(&mut b.bytes, subc, 1, &words(&[sub, s, parent]));
        self.painted(rng, b, s);
        msg(&mut b.bytes, parent, 6, &[]);
        Some(())
    }

    /// What a program with something to paste does: a source with its
    /// types, set as the selection.
    fn selection(&mut self, rng: &mut Rng, b: &mut Batch) -> Option<()> {
        let ddm = self.first(K::Ddm)?;
        let seat = self.first(K::Seat)?;
        let dev = match self.first(K::Device) {
            Some(d) => d,
            None => {
                let d = self.add(K::Device);
                msg(&mut b.bytes, ddm, 1, &words(&[d, seat]));
                d
            }
        };
        let src = self.add(K::Source);
        msg(&mut b.bytes, ddm, 0, &words(&[src]));
        for _ in 0..rng.range(1, 4) {
            let mut body = Vec::new();
            string(&mut body, rng.pick(&TEXTS).as_bytes());
            msg(&mut b.bytes, src, 0, &body);
        }
        msg(&mut b.bytes, dev, 1, &words(&[src, rng.below(64) as u32]));
        Some(())
    }

    /// One request on an object the client has, with its arguments.
    fn request(&mut self, rng: &mut Rng, b: &mut Batch) -> Option<()> {
        // An offer is the compositor's object: its id is one of its own.
        let (at, id, k) = if rng.chance(1, 40) {
            (usize::MAX, 0xff00_0000 + rng.below(4) as u32, K::Offer)
        } else {
            let at = rng.below(self.live.len() as u64) as usize;
            (at, self.live[at].id, self.live[at].k)
        };
        // (Buffers of the GPU's are made of the GPU's memory, which a
        // client here has none of: what it asks for is refused.)
        if k == K::Params && !rng.chance(1, 4) {
            return None;
        }
        // What has a shape of its own.
        match (k, rng.below(3)) {
            (K::Shm, _) => return self.pool(rng, b).map(drop),
            (K::Pool, 0) => return self.buffer(rng, b).map(drop),
            (K::Pool, 1) => {
                let size = self.live[at].size;
                let to = if rng.chance(1, 8) {
                    i64::from(rng.interesting() as u32)
                } else {
                    rng.pick(&[size, size * 2, size + 4096, size.max(4 << 20)])
                };
                if to >= size && to <= 0x7fff_ffff {
                    self.live[at].size = to;
                }
                msg(&mut b.bytes, id, 2, &words(&[to as u32]));
                return Some(());
            }
            (K::Surface, 0) if rng.chance(1, 3) => {
                // The scale: one a screen has.
                let scale = if rng.chance(1, 12) {
                    rng.interesting() as u32
                } else {
                    rng.range(1, 4) as u32
                };
                msg(&mut b.bytes, id, 8, &words(&[scale]));
                return Some(());
            }
            (K::Surface, 1) => return self.painted(rng, b, id).map(drop),
            (K::Subsurface, 0) => {
                // Above or below a sibling, or its parent (which is the
                // one this knows), or what is neither.
                let by = if rng.chance(1, 12) {
                    self.any(rng, K::Surface, false).map(|i| self.live[i].id)?
                } else {
                    self.live[at].size as u32
                };
                msg(&mut b.bytes, id, 2 + rng.below(2) as u16, &words(&[by]));
                return Some(());
            }
            (K::XdgSurface, 0) if !self.live[at].used => {
                self.live[at].used = true;
                let t = self.add(K::Toplevel);
                msg(&mut b.bytes, id, 1, &words(&[t]));
                return Some(());
            }
            (K::Viewporter | K::DecoMgr, _) => {
                // A surface has one viewport and a window one decoration.
                let (of, new) = if k == K::Viewporter {
                    (K::Surface, K::Viewport)
                } else {
                    (K::Toplevel, K::Deco)
                };
                let on =
                    (0..self.live.len()).find(|&i| self.live[i].k == of && !self.live[i].extra)?;
                self.live[on].extra = true;
                let on = self.live[on].id;
                let v = self.add(new);
                msg(&mut b.bytes, id, 1, &words(&[v, on]));
                return Some(());
            }
            _ => {}
        }
        let of: Vec<&(K, u16, &[A], bool)> = REQS.iter().filter(|r| r.0 == k).collect();
        if of.is_empty() {
            return None;
        }
        let (_, op, args, gone) = *rng.pick(&of);
        // (What is destroyed is gone for good: not often.)
        if gone && !rng.chance(1, 5) {
            return None;
        }
        let mut body = Vec::new();
        let (mark, next) = (self.live.len(), self.next);
        let mut fds = Vec::new();
        for a in args {
            // (A number that is none a program sends: seldom where it
            // ends the client, more often where it is a place or a size.)
            let odd = match *a {
                Pos => rng.chance(1, 12),
                Len | Fixed | Uint => rng.chance(1, 24),
                _ => rng.chance(1, 80),
            };
            match *a {
                New(k) => {
                    let id = self.add(k);
                    // (An id in use, or none, now and then.)
                    let id = if odd && rng.chance(1, 4) {
                        rng.pick(&[0, 1, id - 1, 0xff00_0000])
                    } else {
                        id
                    };
                    body.extend_from_slice(&id.to_le_bytes());
                }
                Obj(_) | Opt(_) | Fresh => {
                    let (k, fresh) = match *a {
                        Obj(k) | Opt(k) => (k, false),
                        _ => (K::Surface, true),
                    };
                    let none = matches!(a, Opt(_)) && rng.chance(1, 4);
                    let id = if none {
                        0
                    } else if odd {
                        rng.pick(&[0, 1, 2, 3, self.next, 0xff00_0000])
                    } else {
                        let Some(i) = self.any(rng, k, fresh) else {
                            // (What this request would have made isn't.)
                            self.live.truncate(mark);
                            self.next = next;
                            return None;
                        };
                        self.live[i].used |= fresh;
                        self.live[i].id
                    };
                    body.extend_from_slice(&id.to_le_bytes());
                }
                Pos => {
                    let v = if odd {
                        rng.interesting() as u32
                    } else {
                        (rng.below(240) as i32 - 20) as u32
                    };
                    body.extend_from_slice(&v.to_le_bytes());
                }
                Len => {
                    let v = if odd {
                        rng.interesting() as u32
                    } else {
                        rng.pick(&[1u32, 8, 16, 64, 100, 200, 320])
                    };
                    body.extend_from_slice(&v.to_le_bytes());
                }
                Uint => {
                    let v = if odd {
                        rng.interesting() as u32
                    } else {
                        rng.below(8) as u32
                    };
                    body.extend_from_slice(&v.to_le_bytes());
                }
                Fixed => {
                    let v = if odd {
                        rng.interesting() as u32
                    } else if rng.chance(1, 8) {
                        (-256i32) as u32
                    } else {
                        (rng.below(200) as u32) << 8
                    };
                    body.extend_from_slice(&v.to_le_bytes());
                }
                Str => {
                    if odd {
                        // Long, or with a length that lies.
                        match rng.below(3) {
                            0 => string(&mut body, &vec![b'a'; rng.range(1000, 5000) as usize]),
                            1 => body.extend_from_slice(&(rng.interesting() as u32).to_le_bytes()),
                            _ => body.extend_from_slice(&0u32.to_le_bytes()),
                        }
                    } else {
                        string(&mut body, rng.pick(&TEXTS).as_bytes());
                    }
                }
                Fd => fds.push(if odd {
                    FILES.len()
                } else {
                    rng.below(FILES.len() as u64) as usize
                }),
            }
        }
        if gone && at != usize::MAX {
            self.live.remove(at);
        }
        b.fds.extend(fds);
        msg(&mut b.bytes, id, op, &body);
        Some(())
    }

    /// A few requests, as one write.
    pub fn batch(&mut self, rng: &mut Rng) -> Batch {
        let mut b = Batch {
            bytes: Vec::new(),
            fds: Vec::new(),
        };
        let n = rng.range(1, 8);
        let mut tries = 0;
        let mut made = 0;
        while made < n && tries < 40 && b.bytes.len() < 0x3000 {
            tries += 1;
            let did = match rng.below(40) {
                0 | 1 => self.window(rng, &mut b).map(drop),
                2 => self.popup(rng, &mut b),
                3 => self.sub(rng, &mut b),
                4 => self.selection(rng, &mut b),
                _ => self.request(rng, &mut b),
            };
            made += u64::from(did.is_some());
        }
        // The bytes themselves, wrong: a word that is another, the write
        // cut short, or more after it.
        if rng.chance(1, 40) && b.bytes.len() >= 8 {
            match rng.below(3) {
                0 => {
                    let at = rng.below(b.bytes.len() as u64 / 4) as usize * 4;
                    let v = rng.interesting() as u32;
                    b.bytes[at..at + 4].copy_from_slice(&v.to_le_bytes());
                }
                1 => {
                    let to = rng.below(b.bytes.len() as u64) as usize;
                    b.bytes.truncate(to);
                }
                _ => {
                    let n = rng.range(1, 64) as usize;
                    let more = rng.bytes(n);
                    b.bytes.extend_from_slice(&more);
                }
            }
        }
        b
    }
}
