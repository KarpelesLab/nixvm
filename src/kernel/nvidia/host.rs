//! The host calls the proxy makes on the real device files: open, `ioctl`,
//! `mmap` and `poll`, through [`oscall`] (raw system calls,
//! so the libc-free build has them too).

use std::ffi::c_ulong;
use std::io;

use oscall::OwnedHandle;
use oscall::mem::{MapOptions, Protection, Sharing};

/// Open the host device `path` for reading and writing (close-on-exec, as
/// every oscall handle is).
pub fn open(path: &str) -> io::Result<OwnedHandle> {
    let opts = oscall::fs::OpenOptions::new().read(true).write(true);
    Ok(oscall::fs::open(path, &opts)?)
}

/// `ioctl(fd, request, arg)`: the driver's return value, or its error.
///
/// # Safety
/// `arg` must be what `request` expects of it: null, or live memory the
/// size the request reads and writes (and whatever that memory points at
/// must be live too).
pub unsafe fn ioctl(fd: &OwnedHandle, request: u32, arg: *mut u8) -> io::Result<i32> {
    // SAFETY: forwarded from the caller.
    Ok(unsafe { oscall::io::unix::ioctl(fd, c_ulong::from(request), arg.cast()) }?)
}

/// A shared mapping of a device file in this process, unmapped when dropped.
#[derive(Debug)]
pub struct HostMap {
    ptr: *mut u8,
    len: usize,
}

// SAFETY: the mapping is plain memory owned by this value; nothing about it
// is tied to the thread that made it.
unsafe impl Send for HostMap {}
// SAFETY: see above; the value itself is never written through `&self`.
unsafe impl Sync for HostMap {}

impl HostMap {
    #[must_use]
    pub fn ptr(&self) -> *mut u8 {
        self.ptr
    }
}

impl Drop for HostMap {
    fn drop(&mut self) {
        // SAFETY: `ptr`/`len` are exactly the mapping `map` made, which only
        // this value owns, unmapped once.
        let _ = unsafe { oscall::mem::unmap(self.ptr, self.len) };
    }
}

/// `mmap(at, len, prot, MAP_SHARED, fd, offset)`: anywhere when `at` is
/// `None`, else exactly at `at` and only if nothing is mapped there
/// (`MAP_FIXED_NOREPLACE`) — never over memory of this process's.
pub fn map(
    fd: &OwnedHandle,
    offset: u64,
    len: usize,
    writable: bool,
    at: Option<u64>,
) -> io::Result<HostMap> {
    let prot = if writable {
        Protection::READ_WRITE
    } else {
        Protection::READ
    };
    let mut opts = MapOptions::new().protection(prot);
    if let Some(addr) = at {
        opts = opts.at(std::ptr::without_provenance_mut(addr as usize));
    }
    let ptr = opts.map_file(fd, offset, len, Sharing::Shared)?;
    Ok(HostMap { ptr, len })
}

/// `len` bytes of fresh shared memory (a memfd's), mapped read-write: memory
/// the driver can pin that the guest maps too.
pub fn map_shared(len: usize) -> io::Result<HostMap> {
    let fd = oscall::mem::create_shared(len)?;
    map(&fd, 0, len, true, None)
}

/// The `POLLIN | POLLPRI` the driver reports when an event is waiting.
pub const POLL_EVENT: u32 = 0x3;

/// `poll` the descriptor without waiting: the `POLLIN | POLLPRI` the driver
/// reports when an event is waiting (`nvidia_poll`), `POLLERR`/`POLLHUP`.
/// The driver forgets a dataless event once `poll` has reported it.
#[must_use]
pub fn ready(fd: &OwnedHandle) -> u32 {
    use oscall::event::{Interest, Readiness};
    const POLLERR: u32 = 0x8;
    const POLLHUP: u32 = 0x10;
    let mut e = [oscall::event::unix::poll_entry(fd, Interest::READABLE)];
    if oscall::event::poll(&mut e, Some(std::time::Duration::ZERO)).is_err() {
        return 0;
    }
    let r = e[0].readiness();
    let mut m = 0;
    if r.contains(Readiness::READABLE) {
        m |= POLL_EVENT;
    }
    if r.contains(Readiness::ERROR) {
        m |= POLLERR;
    }
    if r.contains(Readiness::HANGUP) {
        m |= POLLHUP;
    }
    m
}

/// Wait up to `timeout` for any of `fds` to have an event waiting (or an
/// error): which have, by index (none if the wait timed out, was
/// interrupted or failed).
#[must_use]
pub fn wait_any(fds: &[&OwnedHandle], timeout: std::time::Duration) -> Vec<usize> {
    use oscall::event::Interest;
    let mut e: Vec<_> = fds
        .iter()
        .map(|fd| oscall::event::unix::poll_entry(fd, Interest::READABLE))
        .collect();
    if !oscall::event::poll(&mut e, Some(timeout)).is_ok_and(|n| n > 0) {
        return Vec::new();
    }
    e.iter()
        .enumerate()
        .filter(|(_, e)| e.readiness().is_readable())
        .map(|(i, _)| i)
        .collect()
}
