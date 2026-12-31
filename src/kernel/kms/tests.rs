//! The KMS display and input devices through real syscalls: what a
//! compositor does, start to finish.

use super::*;
use crate::abi::arch::Sysno;
use crate::console::{Controls, Input};
use crate::kernel::ConsoleDevices;
use crate::kernel::testutil::{BASE, DummyVcpu, call, put_str, setup};

/// Where ioctl arguments go, and arrays they point at.
const ARGS: u64 = BASE + 0x100;
const ARR: u64 = BASE + 0x1000;
const PATH: u64 = BASE;

struct G {
    k: Kernel,
    mem: GuestMemory,
    v: DummyVcpu,
    cx: ServiceCtx,
    devs: ConsoleDevices,
}

/// `DRM_IOWR('d', nr, size)`.
fn iowr(nr: u32, size: u32) -> u32 {
    (3 << 30) | (size << 16) | (u32::from(b'd') << 8) | nr
}

fn words(w: &[u32]) -> Vec<u8> {
    w.iter().flat_map(|x| x.to_le_bytes()).collect()
}

impl G {
    fn new() -> Self {
        let (k, mem, v, cx) = setup();
        // A `/sys` with its top directories, as sysfs has them (and no
        // `class/drm`, `devices/platform`, …).
        {
            let mut vfs = k.vfs.lock().unwrap();
            for d in [
                "/sys",
                "/sys/class",
                "/sys/dev",
                "/sys/devices",
                "/sys/devices/virtual",
                "/sys/bus",
                "/dev",
            ] {
                vfs.mkdir(d, 0o755).unwrap();
            }
        }
        let devs = ConsoleDevices::new(64, 48);
        k.attach_console_devices(&devs).unwrap();
        Self {
            k,
            mem,
            v,
            cx,
            devs,
        }
    }

    fn sys(&mut self, no: Sysno, a: [u64; 6]) -> i64 {
        call(&self.k, &mut self.cx, &mut self.mem, &mut self.v, no, a)
    }

    fn open(&mut self, path: &str, flags: u64) -> i64 {
        put_str(&mut self.mem, PATH, path);
        self.sys(
            Sysno::Openat,
            [(-100i64).cast_unsigned(), PATH, flags, 0, 0, 0],
        )
    }

    /// `ioctl(fd, req, ARGS)` with `arg` there first; the struct after.
    fn ioctl(&mut self, fd: i64, req: u32, arg: &[u8]) -> (i64, Vec<u8>) {
        self.mem.write(ARGS, arg).unwrap();
        let r = self.sys(Sysno::Ioctl, [fd as u64, u64::from(req), ARGS, 0, 0, 0]);
        (r, self.mem.read_vec(ARGS, arg.len()).unwrap())
    }

    fn read_file(&mut self, path: &str) -> String {
        let fd = self.open(path, 0);
        assert!(fd >= 0, "{path}: {fd}");
        let n = self.sys(Sysno::Read, [fd as u64, ARR, 512, 0, 0, 0]);
        assert!(n >= 0, "{path}: {n}");
        self.sys(Sysno::Close, [fd as u64, 0, 0, 0, 0, 0]);
        String::from_utf8(self.mem.read_vec(ARR, n as usize).unwrap()).unwrap()
    }

    /// A dumb buffer `w` × `h`, mapped: (handle, pitch, address).
    fn dumb(&mut self, fd: i64, w: u32, h: u32) -> (u32, u32, u64) {
        let (r, out) = self.ioctl(
            fd,
            iowr(nr::CREATE_DUMB, 32),
            &words(&[h, w, 32, 0, 0, 0, 0, 0]),
        );
        assert_eq!(r, 0);
        let (handle, pitch, size) = (le32(&out, 16), le32(&out, 20), le64(&out, 24));
        assert_eq!(pitch, w * 4);
        let (r, out) = self.ioctl(fd, iowr(nr::MAP_DUMB, 16), &words(&[handle, 0, 0, 0]));
        assert_eq!(r, 0);
        let off = le64(&out, 8);
        let addr = self.sys(Sysno::Mmap, [0, size, 3, 1, fd as u64, off]);
        assert!(addr > 0, "mmap: {addr}");
        (handle, pitch, addr as u64)
    }

    fn fill(&mut self, addr: u64, w: u32, h: u32, bgrx: [u8; 4]) {
        let px: Vec<u8> = (0..w * h).flat_map(|_| bgrx).collect();
        self.mem.write(addr, &px).unwrap();
    }

    fn addfb2(
        &mut self,
        fd: i64,
        w: u32,
        h: u32,
        format: u32,
        handle: u32,
        pitch: u32,
    ) -> (i64, u32) {
        let mut a = vec![0u8; 104];
        put32(&mut a, 4, w);
        put32(&mut a, 8, h);
        put32(&mut a, 12, format);
        put32(&mut a, 16, 2); // DRM_MODE_FB_MODIFIERS
        put32(&mut a, 20, handle);
        put32(&mut a, 36, pitch);
        put64(&mut a, 72, MOD_LINEAR);
        let (r, out) = self.ioctl(fd, iowr(nr::ADDFB2, 104), &a);
        (r, le32(&out, 0))
    }

    /// The screen's center pixel (B, G, R).
    fn center(&self) -> Option<[u8; 3]> {
        let mut px = None;
        self.devs.screen.frame(0, &mut |f| {
            let i = (f.height / 2 * f.stride + f.width / 2 * 4) as usize;
            px = Some([f.data[i], f.data[i + 1], f.data[i + 2]]);
        })?;
        px
    }
}

#[test]
fn modeset_draw_flip_and_read_the_event() {
    let mut g = G::new();
    let fd = g.open(CARD_NODE, 2);
    assert!(fd >= 0, "open: {fd}");
    // A second opener isn't master.
    let other = g.open(CARD_NODE, 2 | 0o4000);
    assert!(other >= 0);
    // fstat: 226:0.
    assert_eq!(g.sys(Sysno::Fstat, [fd as u64, ARR, 0, 0, 0, 0]), 0);
    assert_eq!(g.mem.read_u64(ARR + 16 + 16).unwrap(), card_rdev());
    // VERSION names the driver.
    let mut v = vec![0u8; 64];
    v[16..24].copy_from_slice(&16u64.to_le_bytes());
    v[24..32].copy_from_slice(&ARR.to_le_bytes());
    assert_eq!(g.ioctl(fd, iowr(nr::VERSION, 64), &v).0, 0);
    assert_eq!(g.mem.read_vec(ARR, 5).unwrap(), b"nixvm");
    // Caps.
    for (cap, want) in [(1u64, 1u64), (5, 3), (6, 1), (8, 64), (0x12, 1), (7, 0)] {
        let (r, out) = g.ioctl(
            fd,
            iowr(nr::GET_CAP, 16),
            &[cap.to_le_bytes(), [0; 8]].concat(),
        );
        assert_eq!((r, le64(&out, 8)), (0, want), "cap {cap}");
    }
    // GETRESOURCES: counts first, then the ids.
    let (r, out) = g.ioctl(fd, iowr(nr::GETRESOURCES, 64), &[0u8; 64]);
    assert_eq!(r, 0);
    assert_eq!(
        (
            le32(&out, 32),
            le32(&out, 36),
            le32(&out, 40),
            le32(&out, 44)
        ),
        (0, 1, 1, 1)
    );
    let mut res = vec![0u8; 64];
    put64(&mut res, 8, ARR);
    put64(&mut res, 16, ARR + 8);
    put64(&mut res, 24, ARR + 16);
    put32(&mut res, 36, 1);
    put32(&mut res, 40, 1);
    put32(&mut res, 44, 1);
    assert_eq!(g.ioctl(fd, iowr(nr::GETRESOURCES, 64), &res).0, 0);
    assert_eq!(g.mem.read_u32(ARR).unwrap(), CRTC);
    assert_eq!(g.mem.read_u32(ARR + 8).unwrap(), CONNECTOR);
    assert_eq!(g.mem.read_u32(ARR + 16).unwrap(), ENCODER);
    // GETCONNECTOR: Virtual, connected, the preferred mode first.
    let mut c = vec![0u8; 80];
    put32(&mut c, 48, CONNECTOR);
    let (r, out) = g.ioctl(fd, iowr(nr::GETCONNECTOR, 80), &c);
    assert_eq!(r, 0);
    let n_modes = le32(&out, 32);
    assert!(n_modes > 1);
    assert_eq!((le32(&out, 52), le32(&out, 60)), (15, 1));
    put64(&mut c, 8, ARR);
    put32(&mut c, 32, n_modes);
    assert_eq!(g.ioctl(fd, iowr(nr::GETCONNECTOR, 80), &c).0, 0);
    let mode = g.mem.read_vec(ARR, 68).unwrap();
    assert_eq!((le16(&mode, 4), le16(&mode, 14)), (64, 48));
    assert_ne!(le32(&mode, 32) & (1 << 3), 0, "preferred");
    // A framebuffer of red.
    let (h1, pitch, a1) = g.dumb(fd, 64, 48);
    g.fill(a1, 64, 48, [0, 0, 0xff, 0]);
    let (r, fb1) = g.addfb2(fd, 64, 48, XRGB8888, h1, pitch);
    assert_eq!(r, 0);
    // No picture before a modeset.
    assert_eq!(g.center(), None);
    // SETCRTC: only the master may.
    g.mem.write(ARR, &CONNECTOR.to_le_bytes()).unwrap();
    let mut sc = vec![0u8; 104];
    put64(&mut sc, 0, ARR);
    put32(&mut sc, 8, 1);
    put32(&mut sc, 12, CRTC);
    put32(&mut sc, 16, fb1);
    put32(&mut sc, 32, 1);
    sc[36..104].copy_from_slice(&mode);
    assert_eq!(
        g.ioctl(other, iowr(nr::SETCRTC, 104), &sc).0,
        -i64::from(EACCES)
    );
    assert_eq!(g.ioctl(fd, iowr(nr::SETCRTC, 104), &sc).0, 0);
    assert_eq!(g.center(), Some([0, 0, 0xff]));
    let gen1 = g.devs.screen.generation();
    // GETCRTC says so.
    let mut gc = vec![0u8; 104];
    put32(&mut gc, 12, CRTC);
    let (_, out) = g.ioctl(fd, iowr(nr::GETCRTC, 104), &gc);
    assert_eq!((le32(&out, 16), le32(&out, 32)), (fb1, 1));
    // A second framebuffer, green, flipped to with an event.
    let (h2, _, a2) = g.dumb(fd, 64, 48);
    g.fill(a2, 64, 48, [0, 0xff, 0, 0]);
    let (_, fb2) = g.addfb2(fd, 64, 48, XRGB8888, h2, pitch);
    let flip = |fb: u32| {
        let mut f = words(&[CRTC, fb, 1, 0]);
        f.extend_from_slice(&0x1234u64.to_le_bytes());
        f
    };
    assert_eq!(g.ioctl(fd, iowr(nr::PAGE_FLIP, 24), &flip(fb2)).0, 0);
    // The picture changes now; another flip before the vblank is busy.
    assert_eq!(g.center(), Some([0, 0xff, 0]));
    assert!(g.devs.screen.generation() > gen1);
    assert_eq!(
        g.ioctl(fd, iowr(nr::PAGE_FLIP, 24), &flip(fb1)).0,
        -i64::from(EBUSY)
    );
    // The event comes at the vblank: poll says readable, read gives it.
    std::thread::sleep(std::time::Duration::from_millis(40));
    let pfd = ARR + 0x100;
    g.mem.write(pfd, &words(&[fd as u32, 1])).unwrap();
    assert_eq!(g.sys(Sysno::Ppoll, [pfd, 1, 0, 0, 0, 0]), 1);
    let n = g.sys(Sysno::Read, [fd as u64, ARR + 0x200, 4096, 0, 0, 0]);
    assert_eq!(n, 32);
    let e = g.mem.read_vec(ARR + 0x200, 32).unwrap();
    assert_eq!((le32(&e, 0), le32(&e, 4), le64(&e, 8)), (2, 32, 0x1234));
    assert_eq!(le32(&e, 28), CRTC);
    assert!(le32(&e, 16) > 0 || le32(&e, 20) > 0, "a timestamp");
    // Nothing more: the other file (non-blocking) has nothing either.
    let n = g.sys(Sysno::Read, [other as u64, ARR + 0x200, 4096, 0, 0, 0]);
    assert_eq!(n, crate::kernel::testutil::e(Errno::EAGAIN));
    // DIRTYFB of a corner gives that damage.
    g.fill(a2, 64, 1, [0xff, 0, 0, 0]);
    let since = g.devs.screen.generation();
    g.mem.write(ARR, &[0, 0, 0, 0, 64, 0, 1, 0]).unwrap();
    let mut d = words(&[fb2, 0, 0, 1]);
    d.extend_from_slice(&ARR.to_le_bytes());
    assert_eq!(g.ioctl(fd, iowr(nr::DIRTYFB, 24), &d).0, 0);
    let mut damage = Vec::new();
    let mut top = [0u8; 3];
    g.devs.screen.frame(since, &mut |f| {
        damage = f.damage.to_vec();
        top.copy_from_slice(&f.data[..3]);
    });
    assert_eq!(damage, [(0, 0, 64, 1)]);
    assert_eq!(top, [0xff, 0, 0]);
    // RMFB of the one on screen turns the CRTC off.
    assert_eq!(g.ioctl(fd, iowr(nr::RMFB, 4), &fb2.to_le_bytes()).0, 0);
    let (_, out) = g.ioctl(fd, iowr(nr::GETCRTC, 104), &gc);
    assert_eq!(le32(&out, 32), 0);
    // The master goes: the other may take over.
    assert_eq!(
        g.ioctl(other, iowr(nr::SET_MASTER, 0), &[]).0,
        -i64::from(EBUSY)
    );
    assert_eq!(g.sys(Sysno::Close, [fd as u64, 0, 0, 0, 0, 0]), 0);
    assert_eq!(g.ioctl(other, iowr(nr::SET_MASTER, 0), &[]).0, 0);
}

#[test]
fn atomic_commits_with_test_only_nonblock_and_events() {
    let mut g = G::new();
    let fd = g.open(CARD_NODE, 2);
    // Atomic needs the cap; with it, the planes are listed.
    let (r, out) = g.ioctl(fd, iowr(nr::GETPLANERESOURCES, 16), &[0u8; 16]);
    assert_eq!((r, le32(&out, 8)), (0, 0));
    assert_eq!(
        g.ioctl(
            fd,
            iowr(nr::SET_CLIENT_CAP, 16),
            &[3u64.to_le_bytes(), 1u64.to_le_bytes()].concat()
        )
        .0,
        0
    );
    let (_, out) = g.ioctl(fd, iowr(nr::GETPLANERESOURCES, 16), &[0u8; 16]);
    assert_eq!(le32(&out, 8), 2);
    // The plane's properties, by name.
    let mut op = vec![0u8; 32];
    put64(&mut op, 0, ARR);
    put64(&mut op, 8, ARR + 0x100);
    put32(&mut op, 16, 32);
    put32(&mut op, 20, PRIMARY);
    put32(&mut op, 24, OBJ_PLANE);
    let (r, out) = g.ioctl(fd, iowr(nr::OBJ_GETPROPERTIES, 32), &op);
    assert_eq!(r, 0);
    let n = le32(&out, 16) as usize;
    let ids: Vec<u32> = (0..n)
        .map(|i| g.mem.read_u32(ARR + i as u64 * 4).unwrap())
        .collect();
    let mut names = Vec::new();
    for id in &ids {
        let mut gp = vec![0u8; 64];
        put32(&mut gp, 16, *id);
        let (r, out) = g.ioctl(fd, iowr(nr::GETPROPERTY, 64), &gp);
        assert_eq!(r, 0);
        let name: String = out[24..56]
            .iter()
            .take_while(|&&b| b != 0)
            .map(|&b| b as char)
            .collect();
        names.push(name);
    }
    for want in ["type", "FB_ID", "CRTC_ID", "SRC_W", "CRTC_H", "IN_FORMATS"] {
        assert!(names.iter().any(|n| n == want), "{want}: {names:?}");
    }
    // A mode blob.
    let mode = Mode::new(64, 48, true);
    g.mem.write(ARR, &mode.0).unwrap();
    let mut cb = vec![0u8; 16];
    put64(&mut cb, 0, ARR);
    put32(&mut cb, 8, 68);
    let (r, out) = g.ioctl(fd, iowr(nr::CREATEPROPBLOB, 16), &cb);
    assert_eq!(r, 0);
    let blob = le32(&out, 12);
    let (h, pitch, addr) = g.dumb(fd, 64, 48);
    g.fill(addr, 64, 48, [0x40, 0x80, 0xc0, 0]);
    let (_, fb) = g.addfb2(fd, 64, 48, XRGB8888, h, pitch);
    // The commit: objects, their property counts, ids and values.
    let commit = |g: &mut G, flags: u32, props: &[(u32, u32, u64)]| {
        let mut objs: Vec<u32> = Vec::new();
        let mut counts: Vec<u32> = Vec::new();
        for &(o, _, _) in props {
            if objs.last() != Some(&o) {
                objs.push(o);
                counts.push(0);
            }
            *counts.last_mut().unwrap() += 1;
        }
        let ids: Vec<u32> = props.iter().map(|p| p.1).collect();
        let vals: Vec<u8> = props.iter().flat_map(|p| p.2.to_le_bytes()).collect();
        g.mem.write(ARR + 0x400, &words(&objs)).unwrap();
        g.mem.write(ARR + 0x500, &words(&counts)).unwrap();
        g.mem.write(ARR + 0x600, &words(&ids)).unwrap();
        g.mem.write(ARR + 0x800, &vals).unwrap();
        let mut a = vec![0u8; 56];
        put32(&mut a, 0, flags);
        put32(&mut a, 4, objs.len() as u32);
        put64(&mut a, 8, ARR + 0x400);
        put64(&mut a, 16, ARR + 0x500);
        put64(&mut a, 24, ARR + 0x600);
        put64(&mut a, 32, ARR + 0x800);
        put64(&mut a, 48, 0x77);
        g.ioctl(fd, iowr(nr::ATOMIC, 56), &a).0
    };
    let full = [
        (CONNECTOR, P_CONN_CRTC_ID, u64::from(CRTC)),
        (CRTC, P_ACTIVE, 1),
        (CRTC, P_MODE_ID, u64::from(blob)),
        (PRIMARY, P_FB_ID, u64::from(fb)),
        (PRIMARY, P_CRTC_ID, u64::from(CRTC)),
        (PRIMARY, P_SRC_W, 64 << 16),
        (PRIMARY, P_SRC_H, 48 << 16),
        (PRIMARY, P_CRTC_W, 64),
        (PRIMARY, P_CRTC_H, 48),
    ];
    // A modeset needs ALLOW_MODESET; TEST_ONLY changes nothing.
    assert_eq!(commit(&mut g, 0, &full), -i64::from(EINVAL));
    assert_eq!(commit(&mut g, 0x100 | 0x400, &full), 0);
    assert_eq!(g.center(), None);
    // Scaling is refused.
    let mut scaled = full;
    scaled[7].2 = 32;
    assert_eq!(commit(&mut g, 0x400 | 0x100, &scaled), -i64::from(ERANGE));
    assert_eq!(commit(&mut g, 0x400 | 1, &full), 0);
    assert_eq!(g.center(), Some([0x40, 0x80, 0xc0]));
    // Another, non-blocking, before the vblank: busy.
    assert_eq!(
        commit(&mut g, 0x200 | 1, &[(PRIMARY, P_FB_ID, u64::from(fb))]),
        -i64::from(EBUSY)
    );
    std::thread::sleep(std::time::Duration::from_millis(40));
    let n = g.sys(Sysno::Read, [fd as u64, ARR + 0x200, 4096, 0, 0, 0]);
    assert_eq!(n, 32);
    assert_eq!(g.mem.read_u64(ARR + 0x208).unwrap(), 0x77);
    // A cursor on the cursor plane, blended.
    let (ch, cpitch, caddr) = g.dumb(fd, 16, 16);
    g.fill(caddr, 16, 16, [0, 0, 0xff, 0xff]);
    let (r, cfb) = g.addfb2(fd, 16, 16, ARGB8888, ch, cpitch);
    assert_eq!(r, 0);
    let since = g.devs.screen.generation();
    assert_eq!(
        commit(
            &mut g,
            0x200,
            &[
                (CURSOR, P_FB_ID, u64::from(cfb)),
                (CURSOR, P_CRTC_ID, u64::from(CRTC)),
                (CURSOR, P_SRC_W, 16 << 16),
                (CURSOR, P_SRC_H, 16 << 16),
                (CURSOR, P_CRTC_X, 24),
                (CURSOR, P_CRTC_Y, 16),
                (CURSOR, P_CRTC_W, 16),
                (CURSOR, P_CRTC_H, 16),
            ]
        ),
        0
    );
    let mut damage = Vec::new();
    g.devs
        .screen
        .frame(since, &mut |f| damage = f.damage.to_vec());
    assert_eq!(damage, [(24, 16, 16, 16)]);
    assert_eq!(g.center(), Some([0, 0, 0xff]));
}

#[test]
fn prime_export_and_import_of_a_dumb_buffer() {
    let mut g = G::new();
    let fd = g.open(CARD_NODE, 2);
    let (h, _, addr) = g.dumb(fd, 32, 32);
    let (r, out) = g.ioctl(
        fd,
        iowr(nr::PRIME_HANDLE_TO_FD, 12),
        &words(&[h, 0o2_000_000, u32::MAX]),
    );
    assert_eq!(r, 0);
    let buf = le32(&out, 8);
    // The dma-buf maps the same pages, and says its size.
    assert_eq!(g.sys(Sysno::Lseek, [u64::from(buf), 0, 2, 0, 0, 0]), 4096);
    let a2 = g.sys(Sysno::Mmap, [0, 4096, 3, 1, u64::from(buf), 0]);
    assert!(a2 > 0);
    g.mem.write(addr, b"same").unwrap();
    assert_eq!(g.mem.read_vec(a2 as u64, 4).unwrap(), b"same");
    // Imported back: the same handle; in another file, a new one.
    let (r, out) = g.ioctl(fd, iowr(nr::PRIME_FD_TO_HANDLE, 12), &words(&[0, 0, buf]));
    assert_eq!((r, le32(&out, 0)), (0, h));
    let fd2 = g.open(CARD_NODE, 2);
    let (r, out) = g.ioctl(fd2, iowr(nr::PRIME_FD_TO_HANDLE, 12), &words(&[0, 0, buf]));
    assert_eq!(r, 0);
    assert_ne!(le32(&out, 0), 0);
}

#[test]
fn input_devices_read_events_and_answer_queries() {
    let mut g = G::new();
    let kbd = g.open("/dev/input/event0", 0o4000);
    let ptr = g.open("/dev/input/event1", 0o4000);
    assert!(kbd >= 0 && ptr >= 0);
    let eioc = |nr: u32, size: u32| (2 << 30) | (size << 16) | (u32::from(b'E') << 8) | nr;
    // EVIOCGNAME: the length copied.
    g.mem.write(ARGS, &[0u8; 64]).unwrap();
    let n = g.sys(
        Sysno::Ioctl,
        [kbd as u64, u64::from(eioc(0x06, 64)), ARGS, 0, 0, 0],
    );
    assert_eq!(n, 15);
    assert_eq!(g.mem.read_vec(ARGS, 15).unwrap(), b"nixvm keyboard\0");
    // EVIOCGBIT(0): the types; EVIOCGBIT(EV_ABS) on the pointer.
    let n = g.sys(
        Sysno::Ioctl,
        [kbd as u64, u64::from(eioc(0x20, 8)), ARGS, 0, 0, 0],
    );
    assert_eq!(n, 8);
    assert_eq!(g.mem.read_u32(ARGS).unwrap(), 0x12_0003);
    let n = g.sys(
        Sysno::Ioctl,
        [ptr as u64, u64::from(eioc(0x23, 8)), ARGS, 0, 0, 0],
    );
    assert_eq!(n, 8);
    assert_eq!(g.mem.read_u32(ARGS).unwrap(), 3);
    // EVIOCGABS(ABS_X): 0..=32767.
    assert_eq!(
        g.sys(
            Sysno::Ioctl,
            [ptr as u64, u64::from(eioc(0x40, 24)), ARGS, 0, 0, 0]
        ),
        0
    );
    assert_eq!(g.mem.read_u32(ARGS + 8).unwrap(), 32767);
    // EVIOCSCLOCKID(CLOCK_MONOTONIC).
    g.mem.write(ARGS, &1u32.to_le_bytes()).unwrap();
    let w = |nr: u32, size: u32| (1 << 30) | (size << 16) | (u32::from(b'E') << 8) | nr;
    assert_eq!(
        g.sys(
            Sysno::Ioctl,
            [kbd as u64, u64::from(w(0xa0, 4)), ARGS, 0, 0, 0]
        ),
        0
    );
    // Nothing yet.
    assert_eq!(
        g.sys(Sysno::Read, [kbd as u64, ARR, 240, 0, 0, 0]),
        crate::kernel::testutil::e(Errno::EAGAIN)
    );
    g.devs.input.input(Input::Key {
        code: 30,
        pressed: true,
    });
    g.devs.input.input(Input::PointerMove { x: 63.0, y: 0.0 });
    let pfd = ARR + 0x400;
    g.mem
        .write(pfd, &words(&[kbd as u32, 1, ptr as u32, 1]))
        .unwrap();
    assert_eq!(g.sys(Sysno::Ppoll, [pfd, 2, 0, 0, 0, 0]), 2);
    // KEY_A down, SYN_REPORT, on the monotonic clock.
    let n = g.sys(Sysno::Read, [kbd as u64, ARR, 240, 0, 0, 0]);
    assert_eq!(n, 48);
    let ev = g.mem.read_vec(ARR, 48).unwrap();
    assert_eq!((le16(&ev, 16), le16(&ev, 18), le32(&ev, 20)), (1, 30, 1));
    assert_eq!((le16(&ev, 40), le16(&ev, 42)), (0, 0));
    let mono = crate::clock::now_monotonic().as_secs();
    assert!(le64(&ev, 0) <= mono && le64(&ev, 0) + 5 >= mono);
    // EVIOCGKEY: A is down.
    let n = g.sys(
        Sysno::Ioctl,
        [kbd as u64, u64::from(eioc(0x18, 96)), ARGS, 0, 0, 0],
    );
    assert_eq!(n, 96);
    assert_eq!(g.mem.read_vec(ARGS + 3, 1).unwrap(), [1 << 6]);
    let n = g.sys(Sysno::Read, [ptr as u64, ARR, 240, 0, 0, 0]);
    assert_eq!(n, 72);
    let ev = g.mem.read_vec(ARR, 72).unwrap();
    assert_eq!((le16(&ev, 16), le16(&ev, 18), le32(&ev, 20)), (3, 0, 32767));
    assert_eq!((le16(&ev, 40), le16(&ev, 42), le32(&ev, 44)), (3, 1, 0));
}

#[test]
fn nodes_and_udev_data_are_where_libudev_looks() {
    let mut g = G::new();
    assert_eq!(g.read_file("/sys/class/drm/card0/dev"), "226:0\n");
    assert_eq!(
        g.read_file("/sys/dev/char/226:0/uevent").lines().next(),
        Some("MAJOR=226")
    );
    assert!(
        g.read_file("/sys/class/drm/card0-Virtual-1/modes")
            .starts_with("64x48\n")
    );
    assert_eq!(
        g.read_file("/sys/class/drm/card0-Virtual-1/status"),
        "connected\n"
    );
    assert_eq!(
        g.read_file("/sys/class/input/event1/device/name"),
        "nixvm tablet\n"
    );
    assert_eq!(g.read_file("/sys/dev/char/13:64/dev"), "13:64\n");
    assert!(
        g.read_file("/run/udev/data/c13:65")
            .contains("E:ID_INPUT_MOUSE=1\n")
    );
    assert!(
        g.read_file("/run/udev/data/c226:0")
            .contains("E:ID_SEAT=seat0\n")
    );
    // The connector follows the frontend's size: unplugged, then back.
    g.devs.screen.request_size(800, 600);
    assert_eq!(
        g.read_file("/sys/class/drm/card0-Virtual-1/status"),
        "disconnected\n"
    );
    assert_eq!(g.read_file("/sys/class/drm/card0-Virtual-1/modes"), "");
    g.devs.screen.replug_now();
    assert!(
        g.read_file("/sys/class/drm/card0-Virtual-1/modes")
            .starts_with("800x600\n3840x2160\n")
    );
    // The device files: char devices with their numbers.
    put_str(&mut g.mem, PATH, "/dev/input/event1");
    assert_eq!(
        g.sys(
            Sysno::Newfstatat,
            [(-100i64).cast_unsigned(), PATH, ARR, 0, 0, 0]
        ),
        0
    );
    assert_eq!(g.mem.read_u64(ARR + 32).unwrap(), (13 << 8) | 0x41);
}

/// A new size from the frontend reaches a udev monitor's socket (the
/// libudev group) as a `change` event with `HOTPLUG=1`, from root.
#[test]
fn a_new_size_is_a_hotplug_uevent() {
    const AF_NETLINK: u64 = 16;
    let mut g = G::new();
    // socket(AF_NETLINK, SOCK_RAW | SOCK_NONBLOCK, NETLINK_KOBJECT_UEVENT),
    // bound to group 2 (udev's).
    let s = g.sys(Sysno::Socket, [AF_NETLINK, 3 | 0o4000, 15, 0, 0, 0]);
    assert!(s >= 0, "socket: {s}");
    let s = s as u64;
    let mut sa = [0u8; 12];
    sa[0..2].copy_from_slice(&16u16.to_le_bytes());
    sa[8..12].copy_from_slice(&2u32.to_le_bytes());
    g.mem.write(ARGS, &sa).unwrap();
    assert_eq!(g.sys(Sysno::Bind, [s, ARGS, 12, 0, 0, 0]), 0);
    // SO_PASSCRED, and a socket filter (accepted on a uevent socket).
    g.mem.write(ARGS, &1u32.to_le_bytes()).unwrap();
    assert_eq!(g.sys(Sysno::Setsockopt, [s, 1, 16, ARGS, 4, 0]), 0);
    let prog = ARGS + 0x40;
    g.mem.write(prog, &[0u8; 16]).unwrap();
    assert_eq!(g.sys(Sysno::Setsockopt, [s, 1, 26, prog, 16, 0]), 0);
    let recv = |g: &mut G| g.sys(Sysno::Recvfrom, [s, ARR, 4096, 0, 0, 0]);
    assert_eq!(recv(&mut g), crate::kernel::testutil::e(Errno::EAGAIN));
    g.devs.screen.request_size(640, 480);
    g.k.run_services();
    let n = recv(&mut g);
    assert!(n > 40, "recv: {n}");
    let msg = g.mem.read_vec(ARR, n as usize).unwrap();
    assert_eq!(&msg[..8], b"libudev\0");
    assert_eq!(&msg[8..12], &0xfeed_cafe_u32.to_be_bytes());
    let props = String::from_utf8_lossy(&msg[40..]).into_owned();
    for want in [
        "ACTION=change",
        "SUBSYSTEM=drm",
        "HOTPLUG=1",
        "DEVNAME=/dev/dri/card0",
    ] {
        assert!(props.split('\0').any(|p| p == want), "{want}: {props:?}");
    }
    // One event per change.
    g.k.run_services();
    assert_eq!(recv(&mut g), crate::kernel::testutil::e(Errno::EAGAIN));
}

impl G {
    /// The connector's `EDID` property's blob, through the ioctls.
    fn edid_blob(&mut self, fd: i64) -> (u32, Vec<u8>) {
        let mut op = vec![0u8; 32];
        put64(&mut op, 0, ARR);
        put64(&mut op, 8, ARR + 0x100);
        put32(&mut op, 16, 32);
        put32(&mut op, 20, CONNECTOR);
        put32(&mut op, 24, OBJ_CONNECTOR);
        let (r, out) = self.ioctl(fd, iowr(nr::OBJ_GETPROPERTIES, 32), &op);
        assert_eq!(r, 0);
        let n = le32(&out, 16) as usize;
        let i = (0..n)
            .position(|i| self.mem.read_u32(ARR + i as u64 * 4).unwrap() == P_EDID)
            .expect("an EDID property");
        let id = self.mem.read_u64(ARR + 0x100 + i as u64 * 8).unwrap() as u32;
        let mut gb = vec![0u8; 16];
        put32(&mut gb, 0, id);
        put32(&mut gb, 4, 256);
        put64(&mut gb, 8, ARR + 0x400);
        let (r, out) = self.ioctl(fd, iowr(nr::GETPROPBLOB, 16), &gb);
        assert_eq!(r, 0);
        let len = le32(&out, 4) as usize;
        (id, self.mem.read_vec(ARR + 0x400, len).unwrap())
    }

    fn read_bytes(&mut self, path: &str) -> Vec<u8> {
        let fd = self.open(path, 0);
        assert!(fd >= 0, "{path}: {fd}");
        let n = self.sys(Sysno::Read, [fd as u64, ARR, 512, 0, 0, 0]);
        assert!(n >= 0, "{path}: {n}");
        self.sys(Sysno::Close, [fd as u64, 0, 0, 0, 0, 0]);
        self.mem.read_vec(ARR, n as usize).unwrap()
    }
}

/// Checks an EDID 1.4 base block: header, version, checksum, the monitor
/// name, the range limits, the standard timings, and the preferred (first
/// detailed) timing.
fn check_edid(e: &[u8], w: u32, h: u32) {
    assert_eq!(e.len(), 128);
    assert_eq!(e[..8], [0, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0]);
    assert_eq!((e[18], e[19]), (1, 4), "EDID 1.4");
    assert_eq!(e.iter().fold(0u8, |a, b| a.wrapping_add(*b)), 0, "checksum");
    assert_eq!(e[24] & 2, 2, "the first detailed timing is preferred");
    let d = &e[54..72];
    let hact = u32::from(d[2]) | u32::from(d[4] >> 4) << 8;
    let vact = u32::from(d[5]) | u32::from(d[7] >> 4) << 8;
    assert_eq!((hact, vact), (w, h));
    let clock = u32::from(le16(d, 0)) * 10;
    assert_eq!(clock, Mode::new(w, h, true).clock(), "the mode's clock");
    let descs: Vec<&[u8]> = e[72..126].chunks(18).collect();
    let name = descs.iter().find(|d| d[3] == 0xfc).expect("a name");
    assert_eq!(&name[5..11], b"nixvm\n");
    let range = descs.iter().find(|d| d[3] == 0xfd).expect("range limits");
    assert!(range[5] <= 60 && range[6] >= 60);
    for s in e[38..54].chunks(2).filter(|s| s != &[1, 1]) {
        let sw = (u32::from(s[0]) + 31) * 8;
        let sh = match s[1] >> 6 {
            0 => sw * 10 / 16,
            1 => sw * 3 / 4,
            2 => sw * 4 / 5,
            _ => sw * 9 / 16,
        };
        assert!(
            STANDARD_MODES.contains(&(sw, sh)),
            "standard timing {sw}x{sh}"
        );
        assert_eq!(s[1] & 0x3f, 0, "60 Hz");
    }
}

/// The connector has an EDID (its property's blob, and sysfs `edid`) whose
/// preferred timing is the preferred mode, named "nixvm"; a new size makes
/// a new one.
#[test]
fn the_connector_has_an_edid_that_follows_its_size() {
    let mut g = G::new();
    let fd = g.open(CARD_NODE, 2);
    let (id, e) = g.edid_blob(fd);
    check_edid(&e, 64, 48);
    assert_eq!(g.read_bytes("/sys/class/drm/card0-Virtual-1/edid"), e);
    g.devs.screen.request_size(1280, 1024);
    g.devs.screen.replug_now();
    let (id2, e2) = g.edid_blob(fd);
    assert_ne!(id, id2, "a new blob");
    check_edid(&e2, 1280, 1024);
    assert_eq!(e2[21], 34, "34 cm wide at 96 dpi");
    assert_eq!(g.read_bytes("/sys/class/drm/card0-Virtual-1/edid"), e2);
    // The old blob is gone.
    let mut gb = vec![0u8; 16];
    put32(&mut gb, 0, id);
    assert_eq!(
        g.ioctl(fd, iowr(nr::GETPROPBLOB, 16), &gb).0,
        crate::kernel::testutil::e(Errno::ENOENT)
    );
    // Bigger than a detailed timing holds: the largest standard mode is.
    let big = Kms::new(8000, 6000).sysfs_attr("edid");
    check_edid(&big, 3840, 2160);
}

/// The keyboard says it repeats (`EVIOCGBIT(EV_REP)`), `EVIOCGREP`/
/// `EVIOCSREP` read and set the delay and period, and a key held through
/// the console's controls repeats.
#[test]
fn the_keyboard_repeats_as_set() {
    let mut g = G::new();
    let kbd = g.open("/dev/input/event0", 0o4000);
    let ior = |nr: u32, size: u32| (2 << 30) | (size << 16) | (u32::from(b'E') << 8) | nr;
    let iow = |nr: u32, size: u32| (1 << 30) | (size << 16) | (u32::from(b'E') << 8) | nr;
    let ioctl =
        |g: &mut G, req: u32| g.sys(Sysno::Ioctl, [kbd as u64, u64::from(req), ARGS, 0, 0, 0]);
    assert_eq!(ioctl(&mut g, ior(0x20 + 0x14, 8)), 8);
    assert_eq!(g.mem.read_u32(ARGS).unwrap(), 3, "REP_DELAY, REP_PERIOD");
    assert_eq!(ioctl(&mut g, ior(0x03, 8)), 0);
    assert_eq!(g.mem.read_vec(ARGS, 8).unwrap(), words(&[250, 33]));
    g.mem.write(ARGS, &words(&[100, 20])).unwrap();
    assert_eq!(ioctl(&mut g, iow(0x03, 8)), 0);
    g.mem.write(ARGS, &[0u8; 8]).unwrap();
    assert_eq!(ioctl(&mut g, ior(0x03, 8)), 0);
    assert_eq!(g.mem.read_vec(ARGS, 8).unwrap(), words(&[100, 20]));
    // Held, KEY_A comes again as value 2 once the delay is past.
    g.devs.input.input(Input::Key {
        code: 30,
        pressed: true,
    });
    std::thread::sleep(std::time::Duration::from_millis(250));
    g.devs.input.input(Input::Key {
        code: 30,
        pressed: false,
    });
    let n = g.sys(Sysno::Read, [kbd as u64, ARR, 24 * 40, 0, 0, 0]);
    assert!(n > 0, "read: {n}");
    let ev = g.mem.read_vec(ARR, n as usize).unwrap();
    let values: Vec<i32> = ev
        .chunks(24)
        .filter(|e| le16(e, 16) == 1)
        .map(|e| le32(e, 20).cast_signed())
        .collect();
    assert_eq!(values.first(), Some(&1));
    assert_eq!(values.last(), Some(&0));
    assert!(values[1..values.len() - 1].iter().all(|&v| v == 2));
    assert!(values.len() >= 4, "{values:?}");
}

/// libdrm's `drmIsMaster`: `AUTH_MAGIC` of 0 is `EINVAL` for the master,
/// `EACCES` for anyone else (wlroots drops master on an fd it thinks has
/// it).
#[test]
fn auth_magic_tells_the_master() {
    let mut g = G::new();
    let master = g.open(CARD_NODE, 2);
    let other = g.open(CARD_NODE, 2);
    let auth = (1 << 30) | (4 << 16) | (u32::from(b'd') << 8) | nr::AUTH_MAGIC;
    assert_eq!(g.ioctl(master, auth, &[0; 4]).0, -i64::from(EINVAL));
    assert_eq!(g.ioctl(other, auth, &[0; 4]).0, -i64::from(EACCES));
    let drop_master = u32::from(b'd') << 8 | nr::DROP_MASTER;
    assert_eq!(g.ioctl(other, drop_master, &[]).0, -i64::from(EINVAL));
    assert_eq!(g.ioctl(master, drop_master, &[]).0, 0);
}

/// Property blobs are bounded in all, `ENOMEM` past 64 MiB of them with
/// what keeping each costs, and what is destroyed makes room again. A file
/// made as many as it asked for, a megabyte each.
#[test]
fn property_blobs_are_bounded_in_all() {
    const ENOMEM: i64 = -12;
    let mut g = G::new();
    let fd = g.open(CARD_NODE, 2);
    assert!(fd >= 0, "open: {fd}");
    const LEN: u32 = 2048;
    let mut cb = vec![0u8; 16];
    put64(&mut cb, 0, ARR);
    put32(&mut cb, 8, LEN);
    let most = (64usize << 20) / (LEN as usize + 128);
    let mut last = 0;
    for i in 0..most {
        let (r, out) = g.ioctl(fd, iowr(nr::CREATEPROPBLOB, 16), &cb);
        assert_eq!(r, 0, "{i}");
        last = le32(&out, 12);
    }
    assert_eq!(g.ioctl(fd, iowr(nr::CREATEPROPBLOB, 16), &cb).0, ENOMEM);
    let (r, _) = g.ioctl(fd, iowr(nr::DESTROYPROPBLOB, 4), &words(&[last]));
    assert_eq!(r, 0);
    assert_eq!(g.ioctl(fd, iowr(nr::CREATEPROPBLOB, 16), &cb).0, 0);
    assert_eq!(g.ioctl(fd, iowr(nr::CREATEPROPBLOB, 16), &cb).0, ENOMEM);
    // Closing the file frees them.
    assert_eq!(g.sys(Sysno::Close, [fd as u64, 0, 0, 0, 0, 0]), 0);
    let fd = g.open(CARD_NODE, 2);
    assert_eq!(g.ioctl(fd, iowr(nr::CREATEPROPBLOB, 16), &cb).0, 0);
}

/// What `ioctl` `req` with `arg` answered.
fn answer(g: &mut G, fd: i64, req: u32, arg: &[u8]) -> i64 {
    g.ioctl(fd, req, arg).0
}

/// A property blob of `len` bytes at `at`: its id, or the error.
fn blob(g: &mut G, fd: i64, at: u64, len: u32) -> Result<u32, i64> {
    let mut a = vec![0u8; 16];
    put64(&mut a, 0, at);
    put32(&mut a, 8, len);
    let (r, out) = g.ioctl(fd, iowr(nr::CREATEPROPBLOB, 16), &a);
    if r == 0 { Ok(le32(&out, 12)) } else { Err(r) }
}

/// Ids were counted up without end, and so were a file's handles: after
/// four billion of them (an hour of a guest making and destroying blobs)
/// the count wrapped, onto the ids of the CRTC and the planes and of what
/// was still in use.
#[test]
fn ids_come_round_past_the_ones_in_use() {
    let mut g = G::new();
    let fd = g.open(CARD_NODE, 2);
    g.mem.write(ARR, &[0; 16]).unwrap();
    let first = blob(&mut g, fd, ARR, 16).unwrap();
    assert_eq!(first, FIRST_ID + 3);
    g.devs.screen.0.st.lock().unwrap().next_id = u32::MAX - 2;
    let ids: Vec<u32> = (0..4).map(|_| blob(&mut g, fd, ARR, 16).unwrap()).collect();
    // The last two ids, then the first that is free: neither `u32::MAX`
    // (which a legacy call says for "the framebuffer there is"), nor a
    // fixed object's, nor the blob made above.
    assert_eq!(ids[..2], [u32::MAX - 2, u32::MAX - 1]);
    assert!(
        ids[2] >= FIRST_ID && ids[2] < first + 2 && ids[2] != first,
        "{ids:?}"
    );
    assert!(ids[3] > ids[2] && ids[3] != first, "{ids:?}");
    let st = g.devs.screen.0.st.lock().unwrap();
    assert!(ids.iter().all(|id| st.blobs.contains_key(id)) && st.blobs.contains_key(&first));
    drop(st);
    // A file's handles the same.
    let mut next = u32::MAX;
    assert_eq!(next_handle(&mut next, |_| false), u32::MAX);
    assert_eq!(next_handle(&mut next, |h| h == 1 || h == 2), 3);
    assert_eq!(next, 4);
}

/// Framebuffers and vblank events asked for were as many as a guest
/// made: host memory by the call.
#[test]
fn framebuffers_and_vblank_waits_are_bounded() {
    const ENOMEM: i64 = -12;
    let mut g = G::new();
    let fd = g.open(CARD_NODE, 2);
    let (handle, pitch, _) = g.dumb(fd, 64, 48);
    let mut fb = vec![0u8; 28];
    for (off, v) in [
        (4, 64),
        (8, 48),
        (12, pitch),
        (16, 32),
        (20, 24),
        (24, handle),
    ] {
        put32(&mut fb, off, v);
    }
    // As many framebuffers as there may be, and no more until one goes.
    let mut made = Vec::new();
    let refused = loop {
        let (r, out) = g.ioctl(fd, iowr(nr::ADDFB, 28), &fb);
        if r != 0 {
            break r;
        }
        made.push(le32(&out, 0));
        assert!(made.len() <= MAX_FBS, "more framebuffers than there may be");
    };
    assert_eq!(refused, ENOMEM);
    assert_eq!(made.len(), MAX_FBS);
    let id = made.pop().unwrap();
    assert_eq!(answer(&mut g, fd, iowr(nr::RMFB, 4), &words(&[id])), 0);
    assert_eq!(answer(&mut g, fd, iowr(nr::ADDFB, 28), &fb), 0);
    // Vblank events for a sequence a day ahead, on a screen that is on:
    // as many as a file may have waiting to be read.
    let mut c = vec![0u8; 80];
    put32(&mut c, 48, CONNECTOR);
    put64(&mut c, 8, ARR + 0x100);
    put32(&mut c, 32, 64);
    assert_eq!(answer(&mut g, fd, iowr(nr::GETCONNECTOR, 80), &c), 0);
    let mode = g.mem.read_vec(ARR + 0x100, 68).unwrap();
    let id = made.pop().unwrap();
    assert_eq!(answer(&mut g, fd, iowr(nr::RMFB, 4), &words(&[id])), 0);
    let (r, fb) = g.addfb2(fd, 64, 48, XRGB8888, handle, pitch);
    assert_eq!(r, 0);
    g.mem.write(ARR, &CONNECTOR.to_le_bytes()).unwrap();
    let mut sc = vec![0u8; 104];
    put64(&mut sc, 0, ARR);
    put32(&mut sc, 8, 1);
    put32(&mut sc, 12, CRTC);
    put32(&mut sc, 16, fb);
    put32(&mut sc, 32, 1);
    sc[36..104].copy_from_slice(&mode);
    assert_eq!(answer(&mut g, fd, iowr(nr::SETCRTC, 104), &sc), 0);
    let wait = words(&[0x0400_0001, 5_000_000, 0, 0, 0, 0]);
    let answers: Vec<i64> = (0..MAX_EVENTS + 4)
        .map(|_| answer(&mut g, fd, iowr(nr::WAIT_VBLANK, 24), &wait))
        .collect();
    assert!(answers[..MAX_EVENTS].iter().all(|r| *r == 0), "{answers:?}");
    assert!(
        answers[MAX_EVENTS..].iter().all(|r| *r == ENOMEM),
        "{answers:?}"
    );
}

/// The virtual consoles an X server or seatd looks for: nodes in `/dev`, and
/// what `fstat` says of one opened.
#[test]
fn the_virtual_consoles_are_nodes_of_dev() {
    let (mut k, mem, v, cx) = setup();
    let dev = Box::new(crate::fs::DevFs::new());
    k.vfs.get_mut().unwrap().mount("/dev", dev);
    let devs = ConsoleDevices::new(64, 48);
    k.attach_console_devices(&devs).unwrap();
    let mut g = G {
        k,
        mem,
        v,
        cx,
        devs,
    };
    let there = {
        let mut vfs = g.k.vfs.lock().unwrap();
        let names = vfs.readdir("/dev").unwrap();
        assert!(names.iter().any(|e| e.name == "tty0"));
        assert!(vfs.stat("/dev/tty8").is_none());
        vfs.stat("/dev/tty7").unwrap()
    };
    assert_eq!(
        (there.kind, there.rdev),
        (crate::fs::NodeKind::CharDevice, 0x407)
    );
    assert!(g.open("/dev/tty0", 2) >= 0);
    let fd = i32::try_from(g.open("/dev/tty7", 2)).unwrap();
    let Some(Fd::Device(d)) = g.cx.cur.fds.get(fd) else {
        panic!("no device at {fd}");
    };
    let open = d.attrs();
    assert_eq!((open.rdev, open.inode), (there.rdev, there.inode));
}
