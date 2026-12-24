//! What the host port tells of the machine: `host_statistics` and
//! `host_statistics64` (memory, CPU time, load), `host_processor_info`,
//! the processor set through which a privileged task lists every task
//! (`host_processor_sets`, `processor_set_tasks`), the I/O Kit main port
//! and the clocks — what `vm_stat`, `top`, `iostat` and `uptime` read.
//!
//! The machine is the VM, never the host it runs on: its memory is the
//! guest's RAM as the Linux side's `/proc/meminfo` has it
//! ([`crate::resources::Resources::memory_usage`]), its CPUs the VM's, its
//! CPU time what the VM's tasks have used since it started, its tasks the
//! ones the caller's PID namespace shows. What the VM doesn't count reads
//! zero and is said so here: page-fault, copy-on-write and paging
//! counters (there is no pager and no swap), a load average, and CPU time
//! per CPU (the VM's time is told spread evenly over its CPUs) or apart
//! as system time (all of it is user time, as `task_info` has it).
//!
//! The I/O Kit registry is empty: a matching request finds no service
//! (which is success, and no iterator), anything else of it is refused.

use std::sync::atomic::{AtomicU64, Ordering};

use super::ipc::{Desc, Kmsg, Kobj, Port, Right, disp};
use super::mig::{Reply, arg};
use super::{Call, Kernel, Post, ServiceCtx};
use crate::vcpu::GuestMemory;

const KERN_INVALID_ARGUMENT: i32 = 4;
const KERN_FAILURE: i32 = 5;
const KERN_INVALID_VALUE: i32 = 18;
/// `MIG_BAD_ID`: no such routine.
const MIG_BAD_ID: i32 = -303;

/// `host_statistics` flavours.
const HOST_LOAD_INFO: u32 = 1;
const HOST_VM_INFO: u32 = 2;
const HOST_CPU_LOAD_INFO: u32 = 3;
/// `host_statistics64` flavours.
const HOST_VM_INFO64: u32 = 4;

/// `LOAD_SCALE`: a load average or Mach factor of one.
const LOAD_SCALE: u32 = 1000;
/// A CPU tick, as `HOST_CPU_LOAD_INFO` counts them: a hundredth of a
/// second.
const TICK_NS: u128 = 10_000_000;

/// `host_processor_info` flavours.
const PROCESSOR_BASIC_INFO: u32 = 1;
const PROCESSOR_CPU_LOAD_INFO: u32 = 2;

/// `IOKIT_SERVER_VERSION`: what the registry's requests are spoken in.
const IOKIT_SERVER_VERSION: u64 = 20_210_810;
/// `kIOReturnNoDevice`, `kIOReturnBadArgument`, `kIOReturnUnsupported`.
const IO_RETURN_NO_DEVICE: i32 = 0xe000_02c0_u32 as i32;
const IO_RETURN_BAD_ARGUMENT: i32 = 0xe000_02c2_u32 as i32;
const IO_RETURN_UNSUPPORTED: i32 = 0xe000_02c7_u32 as i32;
/// What a service's coming and going can be asked to be told of
/// (`kIOPublishNotification` and the rest).
const IO_NOTIFICATIONS: [&[u8]; 6] = [
    b"IOServicePublish",
    b"IOServiceFirstPublish",
    b"IOServiceMatched",
    b"IOServiceFirstMatch",
    b"IOServiceTerminate",
    b"IOServiceWillTerminate",
];

/// Whether `bytes` begin as a matching dictionary in the binary
/// serialization does: `kOSSerializeBinarySignature`, then a tag of type
/// `kOSSerializeDictionary`. (What it asks to match is not read: nothing
/// is there to match.)
fn is_matching(bytes: &[u8]) -> bool {
    let word = |i: usize| {
        bytes
            .get(4 * i..4 * i + 4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
    };
    word(0) == Some(0xd3) && word(1).is_some_and(|t| t & 0x7f00_0000 == 0x0100_0000)
}

/// `iokit` routines on the registry's main port. Nothing is in the
/// registry.
pub(super) fn iokit(req: &Kmsg) -> Reply {
    let id = req.id;
    // An array in the request: its bytes, and the word after it.
    let array = |at: usize| {
        let n = arg(req, at) as usize;
        let from = 8 + 4 * (at + 1);
        (req.data.get(from..from + n), at + 1 + n.div_ceil(4))
    };
    match id {
        // io_server_version.
        2877 => Reply::ok(id).u64(IOKIT_SERVER_VERSION),
        // io_service_get_matching_services_bin(matching): no service
        // matches, which XNU tells as success and no iterator.
        2881 => match array(0).0 {
            Some(m) if is_matching(m) => Reply::ports(id, vec![None]),
            _ => Reply::err(id, IO_RETURN_BAD_ARGUMENT),
        },
        // io_service_get_matching_services_ool: the same of a dictionary
        // out of line, with its result besides.
        2857 => {
            let result = match req.descs.first() {
                Some(Desc::Ool(m)) if is_matching(m) => 0,
                _ => IO_RETURN_BAD_ARGUMENT,
            };
            Reply {
                ports: Some(vec![Desc::Port(None)]),
                ..Reply::ok(id).u32(result as u32)
            }
        }
        // io_service_get_matching_services, the form with its dictionary
        // as a string: XNU serves it no more.
        2804 => Reply::err(id, IO_RETURN_UNSUPPORTED),
        // io_service_add_notification_bin_64(notification_type, matching,
        // wake_port, reference): an iterator over the services there
        // already (none), that would tell `wake_port` of each one coming
        // or going. None ever does, so the port is not kept.
        2884 => {
            // (A string in a request: a word MIG doesn't use, its length
            // with the NUL, its bytes.)
            let (kind, next) = array(1);
            let kind = kind.map(|k| k.split(|&c| c == 0).next().unwrap_or_default());
            match (kind, array(next).0) {
                (Some(_), Some(m)) if !is_matching(m) => Reply::err(id, IO_RETURN_BAD_ARGUMENT),
                (Some(k), Some(_)) if IO_NOTIFICATIONS.contains(&k) => Reply::ports(
                    id,
                    vec![Some(Port::new(Some(Kobj::IoIterator)).send_right())],
                ),
                (Some(_), Some(_)) => Reply::err(id, IO_RETURN_UNSUPPORTED),
                _ => Reply::err(id, IO_RETURN_BAD_ARGUMENT),
            }
        }
        _ => Reply::err(id, MIG_BAD_ID),
    }
}

/// `iokit` routines on an iterator: it has nothing.
pub(super) fn io_iterator(req: &Kmsg) -> Reply {
    let id = req.id;
    match id {
        // io_iterator_next: no object.
        2802 => Reply::err(id, IO_RETURN_NO_DEVICE),
        // io_iterator_reset.
        2803 => Reply::ok(id),
        // io_iterator_is_valid: nothing came or went under it.
        2834 => Reply::ok(id).u32(1),
        _ => Reply::err(id, MIG_BAD_ID),
    }
}

/// `SYSTEM_CLOCK` (time since boot) and `CALENDAR_CLOCK` (the date).
pub(super) const SYSTEM_CLOCK: u32 = 0;
pub(super) const CALENDAR_CLOCK: u32 = 1;
/// `TIME_RELATIVE`: a sleep for that long (`TIME_ABSOLUTE`, 0: until
/// then).
const TIME_RELATIVE: u32 = 1;

/// How a `clock_sleep` begins: with a `kern_return_t` at once, or with
/// that many nanoseconds to sleep.
///
/// The clock is the system clock when no port is named, and only that one
/// can be slept on; the kind of time is one of the two, and the
/// nanoseconds are less than a second's.
fn sleep_for(
    clock: Option<u32>,
    kind: u32,
    (sec, nsec): (u32, i32),
    now_ns: u64,
) -> Result<u64, i32> {
    match clock {
        None => return Err(KERN_INVALID_ARGUMENT),
        Some(SYSTEM_CLOCK) => {}
        Some(_) => return Err(KERN_FAILURE),
    }
    if kind & !TIME_RELATIVE != 0 || !(0..1_000_000_000).contains(&nsec) {
        return Err(KERN_INVALID_VALUE);
    }
    let at = u64::from(sec) * 1_000_000_000 + nsec as u64;
    Ok(if kind == TIME_RELATIVE {
        at
    } else {
        at.saturating_sub(now_ns)
    })
}

/// The VM's memory and CPU time, in a task's units.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Stats {
    /// Pages of the task's size: free, held by the page cache, in use
    /// otherwise.
    pub(super) free: u32,
    pub(super) cached: u32,
    pub(super) used: u32,
    pub(super) cpus: u32,
    /// CPU ticks: used by the VM's tasks, and the rest of its CPUs' time
    /// since it started.
    pub(super) busy: u32,
    pub(super) idle: u32,
}

impl Stats {
    /// From the guest's RAM (bytes), the VM's CPUs, the CPU time its tasks
    /// used and the time since it started.
    pub(super) fn new(
        ram: crate::resources::MemoryUsage,
        page: u64,
        cpus: u32,
        cpu_ns: u128,
        up_ns: u128,
    ) -> Self {
        let pages = |bytes: u64| u32::try_from(bytes / page).unwrap_or(u32::MAX);
        let cpus = cpus.max(1);
        let all = up_ns * u128::from(cpus) / TICK_NS;
        let busy = (cpu_ns / TICK_NS).min(all);
        Self {
            free: pages(ram.free),
            cached: pages(ram.cached),
            used: pages(
                ram.total
                    .saturating_sub(ram.free)
                    .saturating_sub(ram.cached),
            ),
            cpus,
            // (Ticks wrap as XNU's 32-bit counters do.)
            busy: busy as u32,
            idle: (all - busy) as u32,
        }
    }

    /// `host_statistics(flavor)`'s words for a caller with room for
    /// `count`.
    ///
    /// # Errors
    /// `KERN_FAILURE` for too little room, `KERN_INVALID_ARGUMENT` for a
    /// flavour not told.
    pub(super) fn words(&self, flavor: u32, count: u32, wide: bool) -> Result<Vec<u32>, i32> {
        let count = count as usize;
        // The largest revision of a structure that fits.
        let fit = |w: Vec<u32>, revisions: &[usize]| {
            let n = revisions.iter().copied().find(|&n| n <= count);
            n.map(|n| w[..n].to_vec()).ok_or(KERN_FAILURE)
        };
        match flavor {
            // struct host_load_info: avenrun[3], mach_factor[3]. No load
            // average is kept (the sysctl says the same): every CPU is
            // there for the next thread.
            HOST_LOAD_INFO => {
                let free = self.cpus * LOAD_SCALE;
                fit(vec![0, 0, 0, free, free, free], &[6])
            }
            // struct vm_statistics: free, active, inactive, wired, zero
            // fills, reactivations, pageins, pageouts, faults, copy-on-write
            // faults, lookups, hits, purgeable, purges, speculative.
            HOST_VM_INFO => {
                let mut w = vec![self.free, self.used, self.cached, 0];
                w.resize(15, 0);
                fit(w, &[15, 14, 12])
            }
            // struct host_cpu_load_info: user, system, idle, nice ticks.
            HOST_CPU_LOAD_INFO => fit(vec![self.busy, 0, self.idle, 0], &[4]),
            // struct vm_statistics64: the same first four, the counters
            // as 64-bit words, then (word 22) purgeable, speculative, the
            // compressor's counters, (33) throttled, file-backed and
            // anonymous pages, and the compressor's sizes.
            HOST_VM_INFO64 if wide => {
                let mut w = vec![self.free, self.used, self.cached, 0];
                w.resize(40, 0);
                w[34] = self.cached;
                w[35] = self.used;
                fit(w, &[40, 38, 24])
            }
            _ => Err(KERN_INVALID_ARGUMENT),
        }
    }

    /// `host_processor_info(flavor)`: how many words a CPU has, and all
    /// the CPUs' words.
    pub(super) fn processors(&self, flavor: u32, cpu: (u32, u32)) -> Option<(usize, Vec<u32>)> {
        let n = self.cpus;
        match flavor {
            // processor_basic_info: CPU type and subtype, running, its
            // slot, whether it is the boot CPU.
            PROCESSOR_BASIC_INFO => Some((
                5,
                (0..n)
                    .flat_map(|i| [cpu.0, cpu.1, 1, i, u32::from(i == 0)])
                    .collect(),
            )),
            // processor_cpu_load_info: user, system, idle, nice ticks —
            // the VM's, a share each.
            PROCESSOR_CPU_LOAD_INFO => Some((
                4,
                (0..n)
                    .flat_map(|_| [self.busy / n, 0, self.idle / n, 0])
                    .collect(),
            )),
            _ => None,
        }
    }
}

/// What one VM has of its machine: the I/O Kit registry's port, the
/// default processor set's name port and its control port, and the most
/// CPU time its tasks were seen to have used.
#[derive(Debug)]
pub(in crate::kernel) struct Machine {
    io_main: std::sync::Arc<Port>,
    pset: [std::sync::Arc<Port>; 2],
    cpu_ns: AtomicU64,
}

impl Default for Machine {
    fn default() -> Self {
        Self {
            io_main: Port::new(Some(Kobj::IoMain)),
            pset: [
                Port::new(Some(Kobj::ProcessorSet(false))),
                Port::new(Some(Kobj::ProcessorSet(true))),
            ],
            cpu_ns: AtomicU64::new(0),
        }
    }
}

/// A reply returning `rights` out of line, and their count.
fn port_array(id: i32, rights: Vec<Option<Right>>) -> Reply {
    let n = rights.len() as u32;
    Reply {
        ports: Some(vec![Desc::OolPorts(rights, disp::PORT_SEND)]),
        ..Reply::ok(id).u32(n)
    }
}

impl Kernel {
    /// The VM's machine.
    fn darwin_machine(&self) -> &Machine {
        &self.darwin_bootstrap.get_or_init(Default::default).machine
    }

    /// The VM's statistics, in pages of the caller's size.
    pub(super) fn darwin_host_stats(&self, cx: &ServiceCtx) -> Stats {
        // What its tasks have used: the live ones', and what each has of
        // children it waited for. A task nobody waited for takes its time
        // with it: the total told never goes back.
        let machine = self.darwin_machine();
        let cpu_ns: u128 = {
            let sh = self.shared.lock().unwrap();
            sh.procs
                .iter()
                .flatten()
                .map(|p| &p.info)
                .filter(|i| i.pid != cx.cur.pid)
                .chain([&cx.cur])
                .filter(|i| i.darwin.is_some())
                .map(|i| i.cpu_ns + i.child_cpu_ns)
                .sum()
        };
        let cpu_ns = u64::try_from(cpu_ns).unwrap_or(u64::MAX);
        let cpu_ns = machine
            .cpu_ns
            .fetch_max(cpu_ns, Ordering::Relaxed)
            .max(cpu_ns);
        Stats::new(
            self.resources.memory_usage(),
            crate::darwin::load::page_size(self.arch),
            self.resources.cpus() as u32,
            u128::from(cpu_ns),
            self.uptime(cx).as_nanos(),
        )
    }

    /// The host routines that tell the machine's state: `None` for any
    /// other.
    pub(super) fn darwin_host_routine(
        &self,
        cx: &ServiceCtx,
        req: &Kmsg,
        mem: &GuestMemory,
    ) -> Option<Reply> {
        let id = req.id;
        // The host's privileged port is root's (XNU hands a superuser's
        // task that one for its host port).
        let root = cx.cur.creds.euid == 0;
        Some(match id {
            // host_statistics(flavor, count), host_statistics64.
            216 | 219 => {
                let stats = self.darwin_host_stats(cx);
                match stats.words(arg(req, 0), arg(req, 1), id == 219) {
                    Ok(w) => {
                        let n = w.len() as u32;
                        Reply::ok(id).ints(&w, n)
                    }
                    Err(k) => Reply::err(id, k),
                }
            }
            // host_processor_info(flavor): the CPU count, then every
            // CPU's words out of line and their count.
            204 => {
                let stats = self.darwin_host_stats(cx);
                let cpu = super::mig::host_cpu(mem);
                match stats.processors(arg(req, 0), cpu) {
                    Some((_, words)) => {
                        let n = words.len() as u32;
                        let data = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                        Reply {
                            ports: Some(vec![Desc::Ool(data)]),
                            ..Reply::ok(id).u32(stats.cpus).u32(n)
                        }
                    }
                    None => Reply::err(id, KERN_INVALID_ARGUMENT),
                }
            }
            // host_get_io_main: the registry's port.
            205 => Reply::ports(id, vec![Some(self.darwin_machine().io_main.send_right())]),
            // host_get_clock_service(clock_id).
            206 => match arg(req, 0) {
                c @ (SYSTEM_CLOCK | CALENDAR_CLOCK) => {
                    Reply::ports(id, vec![Some(Port::new(Some(Kobj::Clock(c))).send_right())])
                }
                _ => Reply::err(id, KERN_INVALID_ARGUMENT),
            },
            // host_processor_sets: the one set's name port.
            419 if root => port_array(id, vec![Some(self.darwin_machine().pset[0].send_right())]),
            // host_processor_set_priv(set_name): its control port.
            420 if root => match req.descs.first() {
                Some(Desc::Port(Some(r))) if matches!(r.port.kobj, Some(Kobj::ProcessorSet(_))) => {
                    Reply::ports(id, vec![Some(self.darwin_machine().pset[1].send_right())])
                }
                _ => Reply::err(id, KERN_INVALID_ARGUMENT),
            },
            419 | 420 => Reply::err(id, KERN_INVALID_ARGUMENT),
            _ => return None,
        })
    }

    /// `processor_set` routines, on the set's name port or (`control`) its
    /// control port.
    pub(super) fn darwin_mig_pset(&self, cx: &ServiceCtx, control: bool, req: &Kmsg) -> Reply {
        let id = req.id;
        match id {
            // processor_set_tasks, processor_set_tasks_with_flavor(flavor):
            // a port for every task the caller sees and may have that port
            // of — the control port, or what the flavour says (control,
            // read, inspect, name).
            4005 | 4010 if control => {
                let access = match (id, arg(req, 0)) {
                    (4005, _) | (_, 0) => super::task::Access::Control,
                    (_, 1 | 2) => super::task::Access::Read,
                    (_, 3) => super::task::Access::Name,
                    _ => return Reply::err(id, KERN_INVALID_ARGUMENT),
                };
                let mut tgids: Vec<i32> = {
                    let sh = self.shared.lock().unwrap();
                    sh.procs
                        .iter()
                        .flatten()
                        .map(|p| &p.info)
                        .filter(|i| !i.is_thread && i.darwin.is_some() && i.pid != cx.cur.pid)
                        .map(|i| i.tgid)
                        .chain([cx.cur.tgid])
                        .collect()
                };
                tgids.sort_unstable();
                tgids.dedup();
                let rights = tgids
                    .into_iter()
                    .filter_map(|t| self.darwin_task_port_of(cx, t, access).ok())
                    .map(Some)
                    .collect();
                port_array(id, rights)
            }
            // processor_set_threads: no thread is handed out this way.
            4006 if control => port_array(id, Vec::new()),
            4005 | 4006 | 4010 => Reply::err(id, KERN_INVALID_ARGUMENT),
            _ => Reply::err(id, MIG_BAD_ID),
        }
    }

    /// What clock `which` reads now for the caller: the time since boot,
    /// or the date as its `gettimeofday` has it.
    pub(super) fn darwin_clock_now(&self, cx: &ServiceCtx, which: u32) -> std::time::Duration {
        if which == CALENDAR_CLOCK {
            self.guest_clock(crate::kernel::time::Clock::Realtime, cx)
                .unwrap_or_default()
        } else {
            crate::clock::now_monotonic()
        }
    }

    /// `clock_sleep_trap(clock, sleep_type, sec, nsec, wakeup_time *)`:
    /// sleep on the system clock for that long or until that time since
    /// boot, and tell the time it is then. (A sleep a signal or
    /// `thread_abort` ends is `KERN_ABORTED`, its time not told.)
    pub(super) fn darwin_clock_sleep(
        &self,
        cx: &mut ServiceCtx,
        a: [u64; 8],
        mem: &mut GuestMemory,
    ) -> Call {
        let clock = match a[0] as u32 {
            0 => Some(SYSTEM_CLOCK),
            name => {
                self.darwin_space(cx)
                    .and_then(|s| match s.lock().unwrap().send_port(name)?.kobj {
                        Some(Kobj::Clock(c)) => Some(c),
                        _ => None,
                    })
            }
        };
        let now = crate::clock::now_monotonic();
        let time = (a[2] as u32, a[3] as i32);
        let left = match sleep_for(clock, a[1] as u32, time, now.as_nanos() as u64) {
            Ok(left) => left,
            Err(k) => {
                Self::darwin_unpark(cx);
                return Call::done(i64::from(k), Post::Mach);
            }
        };
        let deadline = Self::darwin_deadline(cx, Some(left));
        if !Self::darwin_expired(deadline) {
            // (Nothing wakes a sleeper but its deadline.)
            static SLEEPERS: std::sync::OnceLock<crate::kernel::futex::FutexKey> =
                std::sync::OnceLock::new();
            Self::darwin_park(cx, *SLEEPERS.get_or_init(super::wait::channel));
            return Call::done(0, Post::Mach);
        }
        Self::darwin_unpark(cx);
        // A mach_timespec_t. (XNU doesn't look at how the copy went.)
        let mut b = [0u8; 8];
        b[..4].copy_from_slice(&(now.as_secs() as u32).to_le_bytes());
        b[4..].copy_from_slice(&now.subsec_nanos().to_le_bytes());
        let _ = mem.write(a[4], &b);
        Call::done(0, Post::Mach)
    }

    /// `clock` routines on clock `which`.
    pub(super) fn darwin_mig_clock(&self, cx: &ServiceCtx, which: u32, req: &Kmsg) -> Reply {
        let id = req.id;
        match id {
            // clock_get_time: a mach_timespec_t (seconds, nanoseconds).
            1000 => {
                let now = self.darwin_clock_now(cx, which);
                Reply::ok(id)
                    .u32(now.as_secs() as u32)
                    .u32(now.subsec_nanos())
            }
            // clock_get_attributes(flavor, count): the resolution of its
            // time (flavour 1) or of its alarms (3 to 5), in nanoseconds,
            // as XNU tells them: a hundredth of a second. The calendar
            // clock has no alarms.
            1001 => {
                if arg(req, 1) != 1 {
                    return Reply::err(id, KERN_FAILURE);
                }
                match (arg(req, 0), which) {
                    (1, _) | (3..=5, SYSTEM_CLOCK) => Reply::ok(id).ints(&[10_000_000], 1),
                    (3..=5, _) => Reply::ok(id).ints(&[0], 1),
                    _ => Reply::err(id, KERN_INVALID_VALUE),
                }
            }
            _ => Reply::err(id, MIG_BAD_ID),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stats() -> Stats {
        let ram = crate::resources::MemoryUsage {
            total: 1 << 30,
            free: 600 << 20,
            available: 700 << 20,
            cached: 100 << 20,
        };
        // Two CPUs, up for 10 s, 3 s of them used.
        Stats::new(ram, 16384, 2, 3_000_000_000, 10_000_000_000)
    }

    #[test]
    fn the_vms_memory_is_told_in_the_tasks_pages() {
        let s = stats();
        assert_eq!((s.free, s.cached), (600 * 64, 100 * 64));
        assert_eq!(s.free + s.cached + s.used, (1 << 30) / 16384);
        let w = s.words(HOST_VM_INFO64, 40, true).unwrap();
        assert_eq!(w.len(), 40);
        assert_eq!((w[0], w[1], w[2], w[3]), (s.free, s.used, s.cached, 0));
        assert_eq!((w[34], w[35]), (s.cached, s.used));
        // A caller of an older revision gets that one; one with room for
        // none of them is refused.
        assert_eq!(s.words(HOST_VM_INFO64, 39, true).unwrap().len(), 38);
        assert_eq!(s.words(HOST_VM_INFO64, 30, true).unwrap().len(), 24);
        assert_eq!(s.words(HOST_VM_INFO64, 23, true), Err(KERN_FAILURE));
        // host_statistics itself doesn't know the 64-bit flavour.
        assert_eq!(
            s.words(HOST_VM_INFO64, 40, false),
            Err(KERN_INVALID_ARGUMENT)
        );
        assert_eq!(s.words(HOST_VM_INFO, 15, false).unwrap()[..3], w[..3]);
        assert_eq!(s.words(99, 40, true), Err(KERN_INVALID_ARGUMENT));
    }

    /// A request `id` with `words` after its NDR record.
    fn request(id: i32, words: &[u32]) -> Kmsg {
        let mut k = Reply::ok(id).into_kmsg();
        k.id = id;
        k.data = vec![0; 8];
        k.data.extend(words.iter().flat_map(|w| w.to_le_bytes()));
        k
    }

    #[test]
    fn the_registry_matches_nothing_and_says_so() {
        let ret = |r: Reply| r.ret;
        // A dictionary, binary: its signature, a dictionary of one entry.
        let dict = [0xd3, 0x8100_0001, 0x0900_0004, 0x6c6c_756e];
        let mut find = vec![dict.len() as u32 * 4];
        find.extend(dict);
        let r = iokit(&request(2881, &find));
        assert_eq!(r.ret, 0);
        assert!(matches!(r.ports.as_deref(), Some([Desc::Port(None)])));
        // Not a dictionary (a string's tag); nothing at all.
        assert_eq!(
            ret(iokit(&request(2881, &[8, 0xd3, 0x8900_0004]))),
            IO_RETURN_BAD_ARGUMENT
        );
        assert_eq!(ret(iokit(&request(2881, &[]))), IO_RETURN_BAD_ARGUMENT);
        assert_eq!(ret(iokit(&request(2804, &[]))), IO_RETURN_UNSUPPORTED);
        assert_eq!(ret(iokit(&request(2800, &[]))), MIG_BAD_ID);
        // A notification of services to come: an iterator with none.
        let notify = |kind: &[u8], dict: &[u32]| {
            let mut name = kind.to_vec();
            name.push(0);
            let mut w = vec![0, name.len() as u32];
            name.resize(name.len().div_ceil(4) * 4, 0);
            w.extend(
                name.chunks(4)
                    .map(|c| u32::from_le_bytes(c.try_into().unwrap())),
            );
            w.push(dict.len() as u32 * 4);
            w.extend(dict);
            iokit(&request(2884, &w))
        };
        let r = notify(b"IOServiceFirstMatch", &dict);
        assert_eq!(r.ret, 0);
        let Some([Desc::Port(Some(right))]) = r.ports.as_deref() else {
            panic!("no iterator");
        };
        assert!(matches!(right.port.kobj, Some(Kobj::IoIterator)));
        assert_eq!(ret(io_iterator(&request(2802, &[]))), IO_RETURN_NO_DEVICE);
        assert_eq!(ret(io_iterator(&request(2803, &[]))), 0);
        assert_eq!(
            ret(notify(b"IOServiceSomethingElse", &dict)),
            IO_RETURN_UNSUPPORTED
        );
        assert_eq!(
            ret(notify(b"IOServiceFirstMatch", &[1, 2])),
            IO_RETURN_BAD_ARGUMENT
        );
    }

    #[test]
    fn a_sleep_is_on_the_system_clock_for_a_time_that_can_be() {
        let now = 5_000_000_000;
        // For so long, or until a time: what is left of it.
        assert_eq!(
            sleep_for(Some(0), TIME_RELATIVE, (2, 500), now),
            Ok(2_000_000_500)
        );
        assert_eq!(sleep_for(Some(0), 0, (7, 0), now), Ok(2_000_000_000));
        // A time already past: no sleep.
        assert_eq!(sleep_for(Some(0), 0, (1, 0), now), Ok(0));
        // Not a clock; a clock that can't be slept on; a kind of time
        // there isn't; nanoseconds that make no time.
        assert_eq!(sleep_for(None, 0, (1, 0), now), Err(KERN_INVALID_ARGUMENT));
        assert_eq!(
            sleep_for(Some(CALENDAR_CLOCK), 0, (1, 0), now),
            Err(KERN_FAILURE)
        );
        assert_eq!(sleep_for(Some(0), 2, (1, 0), now), Err(KERN_INVALID_VALUE));
        assert_eq!(
            sleep_for(Some(0), 1, (1, 1_000_000_000), now),
            Err(KERN_INVALID_VALUE)
        );
        assert_eq!(sleep_for(Some(0), 1, (1, -1), now), Err(KERN_INVALID_VALUE));
    }

    #[test]
    fn cpu_time_is_the_vms_tasks_and_the_rest_is_idle() {
        let s = stats();
        // Hundredths of a second: 300 used of the 2000 two CPUs had.
        assert_eq!((s.busy, s.idle), (300, 1700));
        assert_eq!(
            s.words(HOST_CPU_LOAD_INFO, 4, false).unwrap(),
            [300, 0, 1700, 0]
        );
        assert_eq!(s.words(HOST_CPU_LOAD_INFO, 3, false), Err(KERN_FAILURE));
        let (per, w) = s.processors(PROCESSOR_CPU_LOAD_INFO, (7, 3)).unwrap();
        assert_eq!((per, w), (4, vec![150, 0, 850, 0, 150, 0, 850, 0]));
        let (per, w) = s.processors(PROCESSOR_BASIC_INFO, (7, 3)).unwrap();
        assert_eq!((per, w), (5, vec![7, 3, 1, 0, 1, 7, 3, 1, 1, 0]));
        assert!(s.processors(9, (7, 3)).is_none());
        // More time used than there was (clocks read apart): no idle time
        // below zero.
        let ram = crate::resources::MemoryUsage::default();
        let s = Stats::new(ram, 4096, 1, 5_000_000_000, 1_000_000_000);
        assert_eq!((s.busy, s.idle), (100, 0));
        assert_eq!(
            s.words(HOST_LOAD_INFO, 6, false).unwrap(),
            [0, 0, 0, 1000, 1000, 1000]
        );
    }
}
