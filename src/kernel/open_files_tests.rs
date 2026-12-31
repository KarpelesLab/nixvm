//! What's done through a descriptor or a mapping is done to the open file,
//! whatever has become of the name it was opened by, on every kind of
//! filesystem a guest writes to. (`tests/guest/open_files.c` is the same
//! from inside a guest, and on Linux.)

use super::ServiceCtx;
use super::testutil::{BASE, DummyVcpu, call, e, put_str, setup};
use super::{Kernel, PAGE_SIZE};
use crate::abi::arch::Sysno;
use crate::abi::errno::Errno;
use crate::fs::{MountFs, Overlay, TmpFs};
use crate::vcpu::GuestMemory;

const CWD: u64 = (-100i64) as u64;
const O_RDWR: u64 = 2;
const O_CREAT: u64 = 0o100;
const MAP_SHARED: u64 = 1;
const MAP_PRIVATE_FIXED_ANON: u64 = 0x32;
/// Where syscalls find their paths and buffers.
const OLD: u64 = BASE;
const NEW: u64 = BASE + 0x200;
const BUF: u64 = BASE + 0x1000;

/// A guest with one filesystem under test at `/m`.
struct Vm {
    k: Kernel,
    mem: GuestMemory,
    v: DummyVcpu,
    cx: ServiceCtx,
}

impl Vm {
    /// With `/m/real/f`, `/m/real/g`, both a page of `.`, and `/m/link`, a
    /// symlink to `/m/real`.
    fn new(mut fs: Box<dyn MountFs>) -> Self {
        for (path, mode) in [("real", 0o755), ("other", 0o755)] {
            if fs.stat(path).is_none() {
                fs.mkdir(path, mode).unwrap();
            }
        }
        fs.symlink("real", "link").unwrap();
        let (k, mem, v, cx) = setup();
        k.vfs.lock().unwrap().mount_guest("/m", fs);
        let mut vm = Self { k, mem, v, cx };
        for f in ["/m/real/f", "/m/real/g"] {
            let fd = vm.open(f, O_CREAT | O_RDWR);
            vm.pwrite(fd, 0, &[b'.'; PAGE_SIZE as usize]);
            vm.ok(Sysno::Close, [fd, 0, 0, 0, 0, 0]);
        }
        vm
    }

    fn sys(&mut self, s: Sysno, a: [u64; 6]) -> i64 {
        call(&self.k, &mut self.cx, &mut self.mem, &mut self.v, s, a)
    }

    #[track_caller]
    fn ok(&mut self, s: Sysno, a: [u64; 6]) -> u64 {
        let r = self.sys(s, a);
        assert!(r >= 0, "{s:?}: {r}");
        r as u64
    }

    #[track_caller]
    fn open(&mut self, path: &str, flags: u64) -> u64 {
        put_str(&mut self.mem, OLD, path);
        self.ok(Sysno::Openat, [CWD, OLD, flags, 0o600, 0, 0])
    }

    #[track_caller]
    fn pwrite(&mut self, fd: u64, off: u64, data: &[u8]) {
        self.mem.write(BUF, data).unwrap();
        let n = self.ok(Sysno::Pwrite64, [fd, BUF, data.len() as u64, off, 0, 0]);
        assert_eq!(n, data.len() as u64);
    }

    #[track_caller]
    fn map(&mut self, fd: u64, len: u64) -> u64 {
        self.ok(Sysno::Mmap, [0, len, 3, MAP_SHARED, fd, 0])
    }

    /// The first `n` bytes at `off` of the file at `path` (no page cache of
    /// it being left, as the filesystem has them).
    #[track_caller]
    fn read(&mut self, path: &str, off: u64, n: u64) -> Vec<u8> {
        let fd = self.open(path, 0);
        let got = self.pread(fd, off, n);
        self.ok(Sysno::Close, [fd, 0, 0, 0, 0, 0]);
        got
    }

    #[track_caller]
    fn pread(&mut self, fd: u64, off: u64, n: u64) -> Vec<u8> {
        let n = self.ok(Sysno::Pread64, [fd, BUF, n, off, 0, 0]);
        self.mem.read_vec(BUF, n as usize).unwrap()
    }

    fn rename(&mut self, from: &str, to: &str) -> i64 {
        put_str(&mut self.mem, OLD, from);
        put_str(&mut self.mem, NEW, to);
        self.sys(Sysno::Renameat, [CWD, OLD, CWD, NEW, 0, 0])
    }

    fn unlink(&mut self, path: &str) -> i64 {
        put_str(&mut self.mem, OLD, path);
        self.sys(Sysno::Unlinkat, [CWD, OLD, 0, 0, 0, 0])
    }

    /// `st_nlink` and `st_ino` of a descriptor (as aarch64 lays them out).
    #[track_caller]
    fn fstat(&mut self, fd: u64) -> (u32, u64) {
        self.ok(Sysno::Fstat, [fd, BUF, 0, 0, 0, 0]);
        let b = self.mem.read_vec(BUF, 128).unwrap();
        (
            u32::from_le_bytes(b[20..24].try_into().unwrap()),
            u64::from_le_bytes(b[8..16].try_into().unwrap()),
        )
    }
}

/// Run `test` on each kind of filesystem.
fn on_each(test: impl Fn(&str, &mut Vm)) {
    test("tmpfs", &mut Vm::new(Box::new(TmpFs::new())));
    let overlay = Overlay::new(Box::new(TmpFs::new()), Box::new(TmpFs::new()));
    test("overlay", &mut Vm::new(Box::new(overlay)));
    // The directory and all in it from the lower layer.
    let mut lower = TmpFs::new();
    lower.mkdir("real", 0o755).unwrap();
    lower.mkdir("other", 0o755).unwrap();
    for f in ["real/f", "real/g"] {
        lower.create(f, 0o600).unwrap();
        lower.write_at(f, 0, b"lower").unwrap();
    }
    let overlay = Overlay::new(Box::new(lower), Box::new(TmpFs::new()));
    test("overlay, lower", &mut Vm::new(Box::new(overlay)));
    #[cfg(unix)]
    {
        use std::sync::atomic::{AtomicU32, Ordering};
        static N: AtomicU32 = AtomicU32::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("nixvm-open-{}-{n}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        test(
            "passthrough",
            &mut Vm::new(Box::new(crate::fs::Passthrough::new(&dir))),
        );
        let left: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .filter(|n| n.starts_with(".nixvm"))
            .collect();
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(left.is_empty(), "left behind: {left:?}");
    }
    #[cfg(feature = "fstool")]
    test(
        "fstool",
        &mut Vm::new(Box::new(
            crate::fs::FsToolMount::format_ram(8 << 20).unwrap(),
        )),
    );
}

/// The ways to `real/f` a descriptor is opened by, and the name moved by.
const WAYS: [(&str, &str); 4] = [
    ("/m/real", "/m/real"),
    ("/m/link", "/m/real"),
    ("/m/real", "/m/link"),
    ("/m/link", "/m/link"),
];

#[test]
fn a_descriptor_is_of_its_file_through_a_symlinked_directory() {
    on_each(|fs, vm| {
        for (via, by) in WAYS {
            for how in ["unlink", "rename", "replace"] {
                let what = format!("{fs}: opened by {via}, {how} by {by}");
                let fd = vm.open(&format!("{via}/f"), O_CREAT | O_RDWR);
                vm.pwrite(fd, 0, b"mine");
                let (_, ino) = vm.fstat(fd);
                let r = match how {
                    "unlink" => vm.unlink(&format!("{by}/f")),
                    "rename" => vm.rename(&format!("{by}/f"), "/m/other/f"),
                    _ => {
                        let new = vm.open("/m/other/new", O_CREAT | O_RDWR);
                        vm.pwrite(new, 0, b"new file");
                        vm.ok(Sysno::Close, [new, 0, 0, 0, 0, 0]);
                        vm.rename("/m/other/new", &format!("{by}/f"))
                    }
                };
                assert_eq!(r, 0, "{what}");
                let links = u32::from(how == "rename");
                assert_eq!(vm.fstat(fd), (links, ino), "{what}");
                assert_eq!(vm.sys(Sysno::Fchmod, [fd, 0o640, 0, 0, 0, 0]), 0, "{what}");
                assert_eq!(vm.sys(Sysno::Ftruncate, [fd, 8, 0, 0, 0, 0]), 0, "{what}");
                vm.pwrite(fd, 4, b"file");
                assert_eq!(vm.pread(fd, 0, 99), b"minefile", "{what}");
                match how {
                    "rename" => assert_eq!(vm.read("/m/other/f", 0, 99), b"minefile", "{what}"),
                    "replace" => assert_eq!(vm.read("/m/real/f", 0, 99), b"new file", "{what}"),
                    _ => {}
                }
                vm.ok(Sysno::Close, [fd, 0, 0, 0, 0, 0]);
                assert!(vm.k.orphans.lock().unwrap().is_empty(), "{what}");
                let _ = vm.unlink("/m/other/f");
            }
        }
    });
}

#[test]
fn stores_through_a_mapping_reach_the_file_after_its_name_went() {
    on_each(|fs, vm| {
        for (via, by) in WAYS {
            for (how, close_first) in [
                ("link", false),
                ("link", true),
                ("rename", false),
                ("rename", true),
                ("replace", true),
            ] {
                let what = format!("{fs}: by {via}, {how} by {by}, closed first: {close_first}");
                let fd = vm.open(&format!("{via}/f"), O_CREAT | O_RDWR);
                vm.ok(Sysno::Ftruncate, [fd, PAGE_SIZE, 0, 0, 0, 0]);
                let at = vm.map(fd, PAGE_SIZE);
                if close_first {
                    vm.ok(Sysno::Close, [fd, 0, 0, 0, 0, 0]);
                }
                let f = format!("{by}/f");
                match how {
                    // (localedef's way: another link, then the name removed.)
                    "link" => {
                        put_str(&mut vm.mem, OLD, &f);
                        put_str(&mut vm.mem, NEW, "/m/other/f");
                        vm.ok(Sysno::Linkat, [CWD, OLD, CWD, NEW, 0, 0]);
                        assert_eq!(vm.unlink(&f), 0, "{what}");
                    }
                    "rename" => assert_eq!(vm.rename(&f, "/m/other/f"), 0, "{what}"),
                    _ => assert_eq!(vm.rename("/m/real/g", &f), 0, "{what}"),
                }
                vm.mem.write(at, b"stored").unwrap();
                vm.ok(Sysno::Munmap, [at, PAGE_SIZE, 0, 0, 0, 0]);
                if !close_first {
                    vm.ok(Sysno::Close, [fd, 0, 0, 0, 0, 0]);
                }
                if how == "replace" {
                    assert_ne!(vm.read("/m/real/f", 0, 6), b"stored", "{what}");
                    let fd = vm.open("/m/real/g", O_CREAT | O_RDWR);
                    vm.ok(Sysno::Close, [fd, 0, 0, 0, 0, 0]);
                } else {
                    assert_eq!(vm.read("/m/other/f", 0, 6), b"stored", "{what}");
                    assert_eq!(vm.unlink("/m/other/f"), 0, "{what}");
                }
                assert!(vm.k.orphans.lock().unwrap().is_empty(), "{what}");
            }
        }
    });
}

/// What takes part of a mapping away writes that part back, and leaves the
/// rest to be written back in its turn.
#[test]
fn every_way_a_mapping_ends_writes_it_back() {
    let page = PAGE_SIZE;
    on_each(|fs, vm| {
        let fd = vm.open("/m/real/f", O_RDWR);
        vm.ok(Sysno::Ftruncate, [fd, 4 * page, 0, 0, 0, 0]);
        let held = |vm: &mut Vm, i: u64| {
            // (As the filesystem has it: not from the pages in memory.)
            let mut b = [0; 1];
            let mut vfs = vm.k.vfs.lock().unwrap();
            vfs.read_at("/m/real/f", i * page, &mut b).unwrap();
            b[0]
        };
        let at = vm.map(fd, 4 * page);
        let fill = |vm: &mut Vm, at: u64, pages: u64, c: u8| {
            for i in 0..pages {
                vm.mem.write(at + i * page, &[c]).unwrap();
            }
        };
        // Unmapped in parts.
        fill(vm, at, 4, b'a');
        vm.ok(Sysno::Munmap, [at + page, page, 0, 0, 0, 0]);
        assert_eq!(held(vm, 1), b'a', "{fs}");
        vm.mem.write(at + 3 * page, b"b").unwrap();
        vm.ok(Sysno::Munmap, [at + 3 * page, page, 0, 0, 0, 0]);
        assert_eq!(held(vm, 3), b'b', "{fs}: the rest of one unmapped in part");
        // Another mapping put over it, whose bytes aren't the file's.
        vm.mem.write(at, b"c").unwrap();
        vm.ok(
            Sysno::Mmap,
            [at, page, 3, MAP_PRIVATE_FIXED_ANON, u64::MAX, 0],
        );
        assert_eq!(held(vm, 0), b'c', "{fs}: mapped over");
        vm.mem.write(at, b"X").unwrap();
        vm.ok(Sysno::Munmap, [at, 4 * page, 0, 0, 0, 0]);
        assert_eq!(held(vm, 0), b'c', "{fs}: what was mapped over it");
        // Made smaller, then larger, by `mremap`.
        let at = vm.map(fd, 4 * page);
        fill(vm, at, 4, b'd');
        vm.ok(Sysno::Mremap, [at, 4 * page, page, 0, 0, 0]);
        assert_eq!(held(vm, 3), b'd', "{fs}: made smaller");
        let at = vm.ok(Sysno::Mremap, [at, page, 4 * page, 1, 0, 0]);
        fill(vm, at, 4, b'e');
        // Not readable any more, which is no matter.
        vm.ok(Sysno::Mprotect, [at, 4 * page, 0, 0, 0, 0]);
        vm.ok(Sysno::Msync, [at, 4 * page, 4, 0, 0, 0]);
        assert_eq!(held(vm, 0), b'e', "{fs}: msync");
        assert_eq!(held(vm, 3), b'e', "{fs}: made larger");
        vm.ok(Sysno::Munmap, [at, 4 * page, 0, 0, 0, 0]);
        vm.ok(Sysno::Close, [fd, 0, 0, 0, 0, 0]);
    });
}

/// A rename the filesystem refuses leaves the open file it would have
/// replaced where it was.
#[test]
fn a_refused_rename_keeps_its_target() {
    on_each(|fs, vm| {
        let fd = vm.open("/m/real/f", O_RDWR);
        vm.pwrite(fd, 0, b"kept");
        put_str(&mut vm.mem, OLD, "/elsewhere");
        vm.ok(Sysno::Openat, [CWD, OLD, O_CREAT | O_RDWR, 0o600, 0, 0]);
        assert_eq!(
            vm.rename("/elsewhere", "/m/real/f"),
            e(Errno::EXDEV),
            "{fs}"
        );
        assert_eq!(vm.read("/m/real/f", 0, 4), b"kept", "{fs}");
        assert_eq!(vm.fstat(fd).0, 1, "{fs}");
        assert!(vm.k.orphans.lock().unwrap().is_empty(), "{fs}");
    });
}

/// What nixvm hands a client (a keymap) stays what it was in the client's
/// hands when nixvm writes the next one.
#[test]
fn a_served_file_written_again_leaves_the_open_one() {
    on_each(|fs, vm| {
        vm.k.served_write_file("/m/served", b"first", 0o444)
            .unwrap();
        let fd = vm.open("/m/served", 0);
        vm.k.served_write_file("/m/served", b"second", 0o444)
            .unwrap();
        assert_eq!(vm.pread(fd, 0, 99), b"first", "{fs}");
        assert_eq!(vm.read("/m/served", 0, 99), b"second", "{fs}");
        vm.ok(Sysno::Close, [fd, 0, 0, 0, 0, 0]);
        assert!(vm.k.orphans.lock().unwrap().is_empty(), "{fs}");
    });
}

/// A lower file opened for writing is one file from then on: what's written
/// to it shows in a mapping made before the write, and the other way round.
#[test]
fn an_overlays_copy_up_keeps_a_mapping_on_the_file() {
    let mut lower = TmpFs::new();
    lower.create("low", 0o600).unwrap();
    lower.write_at("low", 0, b"lower layer").unwrap();
    let overlay = Overlay::new(Box::new(lower), Box::new(TmpFs::new()));
    let mut vm = Vm::new(Box::new(overlay));
    let fd = vm.open("/m/low", O_RDWR);
    let (_, ino) = vm.fstat(fd);
    let at = vm.map(fd, PAGE_SIZE);
    vm.pwrite(fd, 0, b"UPPER");
    assert_eq!(vm.mem.read_vec(at, 11).unwrap(), b"UPPER layer");
    assert_eq!(vm.fstat(fd).1, ino);
    vm.mem.write(at + 6, b"LAYER").unwrap();
    assert_eq!(vm.pread(fd, 0, 99), b"UPPER LAYER");
}

/// An `O_TMPFILE` file has no links until `linkat` gives it one, which it
/// does once, and never with `O_EXCL`.
#[test]
fn an_unnamed_file_has_no_links() {
    const O_TMPFILE: u64 = 0o20_040_000;
    const O_EXCL: u64 = 0o200;
    const AT_EMPTY_PATH: u64 = 0x1000;
    on_each(|fs, vm| {
        let link = |vm: &mut Vm, fd| {
            put_str(&mut vm.mem, OLD, "");
            put_str(&mut vm.mem, NEW, "/m/real/named");
            vm.sys(Sysno::Linkat, [fd, OLD, CWD, NEW, AT_EMPTY_PATH, 0])
        };
        let fd = vm.open("/m/real", O_TMPFILE | O_RDWR);
        assert_eq!(vm.fstat(fd).0, 0, "{fs}");
        assert_eq!(link(vm, fd), 0, "{fs}");
        assert_eq!(vm.fstat(fd).0, 1, "{fs}: linked");
        assert_eq!(vm.unlink("/m/real/named"), 0, "{fs}");
        assert_eq!(vm.fstat(fd).0, 0, "{fs}: unlinked");
        assert_eq!(link(vm, fd), e(Errno::ENOENT), "{fs}: linked again");
        vm.ok(Sysno::Close, [fd, 0, 0, 0, 0, 0]);
        let fd = vm.open("/m/real", O_TMPFILE | O_EXCL | O_RDWR);
        assert_eq!(vm.fstat(fd).0, 0, "{fs}: O_EXCL");
        assert_eq!(link(vm, fd), e(Errno::ENOENT), "{fs}: O_EXCL");
        vm.ok(Sysno::Close, [fd, 0, 0, 0, 0, 0]);
        assert!(vm.k.orphans.lock().unwrap().is_empty(), "{fs}");
    });
}

/// What was stored through a shared mapping is in the file (not only in the
/// pages every reader is shown) after each call that syncs it, the mapping
/// still there.
#[test]
fn every_sync_writes_the_stores_of_a_mapping_back() {
    let page = PAGE_SIZE;
    on_each(|fs, vm| {
        let fd = vm.open("/m/real/f", O_RDWR);
        vm.ok(Sysno::Ftruncate, [fd, 3 * page, 0, 0, 0, 0]);
        let other = vm.open("/m/real/g", 0);
        put_str(&mut vm.mem, OLD, "/m/real");
        let dir = vm.ok(Sysno::Openat, [CWD, OLD, 0o40_000, 0, 0, 0]);
        let at = vm.map(fd, 3 * page);
        let held = |vm: &mut Vm, i: u64| {
            let mut b = [0; 1];
            let mut vfs = vm.k.vfs.lock().unwrap();
            vfs.read_at("/m/real/f", i * page, &mut b).unwrap();
            b[0]
        };
        let store = |vm: &mut Vm, c: u8| {
            for i in 0..3 {
                vm.mem.write(at + i * page, &[c]).unwrap();
            }
        };
        const WRITE: u64 = 2;
        for (c, call, args) in [
            (b'1', Sysno::Fsync, [fd, 0, 0, 0]),
            (b'2', Sysno::Fdatasync, [fd, 0, 0, 0]),
            (b'3', Sysno::Syncfs, [other, 0, 0, 0]),
            (b'4', Sysno::Syncfs, [dir, 0, 0, 0]),
            (b'5', Sysno::Sync, [0; 4]),
            (b'6', Sysno::SyncFileRange, [fd, 0, 0, WRITE]),
        ] {
            store(vm, c);
            // Of another file it says nothing.
            vm.ok(Sysno::Fsync, [other, 0, 0, 0, 0, 0]);
            assert_ne!(held(vm, 1), c, "{fs}: {call:?}: before");
            vm.ok(call, [args[0], args[1], args[2], args[3], 0, 0]);
            for i in 0..3 {
                assert_eq!(held(vm, i), c, "{fs}: {call:?}: page {i}");
            }
        }
        // Of the range alone, and nothing that only waits.
        store(vm, b'7');
        vm.ok(Sysno::SyncFileRange, [fd, 0, 0, 1, 0, 0]);
        assert_eq!(held(vm, 1), b'6', "{fs}");
        vm.ok(Sysno::SyncFileRange, [fd, page, page, WRITE, 0, 0]);
        assert_eq!([0, 1, 2].map(|i| held(vm, i)), *b"676", "{fs}");
        // Made writable only later, and unwritable before the call.
        vm.ok(Sysno::Munmap, [at, 3 * page, 0, 0, 0, 0]);
        let at = vm.ok(Sysno::Mmap, [0, page, 1, MAP_SHARED, fd, 0]);
        vm.ok(Sysno::Mprotect, [at, page, 3, 0, 0, 0]);
        vm.mem.write(at, b"8").unwrap();
        vm.ok(Sysno::Mprotect, [at, page, 1, 0, 0, 0]);
        vm.ok(Sysno::Fsync, [fd, 0, 0, 0, 0, 0]);
        assert_eq!(held(vm, 0), b'8', "{fs}: mprotect");
        vm.ok(Sysno::Munmap, [at, page, 0, 0, 0, 0]);
    });
}
