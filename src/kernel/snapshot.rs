//! Snapshots of the machine (docs/snapshot.md): bringing it to a clean stop,
//! writing its state, and building a machine from a snapshot.
//!
//! A snapshot is only ever taken with no CPU running guest code: either the
//! scheduler isn't running at all ([`Kernel::snapshot`]), or it stops at a
//! point between slices where every task is home, at a request made through
//! a [`SnapshotHandle`] from another thread. There each task is brought to a
//! restartable point (`Kernel::quiesce_tasks`): its vcpu out of the backend
//! at a user-mode instruction boundary, and a system call it is blocked in
//! rewound to be issued again, with only what Linux keeps in a
//! `restart_block` (the time a sleep has left, what a write already wrote)
//! saved beside it. So the snapshot holds guest-visible state only, in
//! architecture terms, which any backend restores.
//!
//! What isn't covered yet is refused up front (`Kernel::snapshot_blocker`),
//! naming it, before a byte is written: a snapshot never restores wrongly.

mod files;
mod fs;
mod futex;
pub(crate) mod graphics;
mod memory;
mod ns;
mod ram;
mod seccomp;
mod sound;

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::sync::{Arc, Condvar, Mutex};

use super::kms;
use super::{
    Arena, ExitCause, Fd, FdTable, FileOffset, FsCtx, GroupLife, Kernel, Pipe, ProcInfo, Process,
    QueuedSig, RLimits, RunState, SigAction, SigHand, fcntl, next_task_serial, poll, sys_misc,
};
use crate::abi::Arch;
use crate::fs::{MountTable, OpenPath, SnapRef};
use crate::snapshot::image::{self as img, CpuImage, MachineImage, Manifest};
use crate::snapshot::rec::Bytes;
use crate::snapshot::{
    Compression, SnapshotError, SnapshotWriter, container, decode_compat, kind, rec,
};
use crate::vcpu::mem::{PAGE_SIZE, SnapshotRun};
use crate::vcpu::{Backend, GuestMemory, Prot, Quiesced, Vcpu, VcpuError};

mod arm;
mod task_state;
use task_state::rlimit_index;
mod inotify;
mod ipc;

/// What descriptors refer to — open file descriptions, pipes, and the IPC
/// area's tables — gathered as their images are made.
#[derive(Default)]
struct FdCapture {
    ofds: Vec<img::OfdImage>,
    ofd_ids: BTreeMap<usize, u64>,
    /// The opens of directories met so far.
    dir_opens: BTreeMap<usize, u64>,
    pipe_map: BTreeMap<usize, u64>,
    ipc: ipc::Capture,
    inotify: inotify::Capture,
    graphics: kms::snapshot::Files,
    seccomp: seccomp::Capture,
    sound: sound::Files,
}

impl FdCapture {
    /// A descriptor's image (its number and `FD_CLOEXEC` left for the
    /// caller): what it is, and what it refers to.
    fn image(&mut self, fd: &Fd) -> Result<img::FdImage, SnapshotError> {
        let mut f = img::FdImage::default();
        match fd {
            Fd::Stdin => "stdin".clone_into(&mut f.kind),
            Fd::Stdout => "stdout".clone_into(&mut f.kind),
            Fd::Stderr => "stderr".clone_into(&mut f.kind),
            Fd::Device(super::devices::DevFile::Sound(file)) => {
                let (kind, index) = self.sound.descriptor(file);
                kind.clone_into(&mut f.kind);
                f.index = index;
            }
            Fd::Device(dev) => graphics::descriptor(&mut self.graphics, dev, &mut f)?,
            Fd::DeviceFilter(policy) => {
                "cgroup-device".clone_into(&mut f.kind);
                f.device_filter = Some(policy.clone());
            }
            Fd::File {
                path,
                offset,
                readable,
                writable,
            } => {
                "file".clone_into(&mut f.kind);
                let ofds = &mut self.ofds;
                f.index = *self.ofd_ids.entry(offset.id()).or_insert_with(|| {
                    ofds.push(img::OfdImage {
                        path: path.to_string(),
                        pos: offset.get(),
                        append: offset.append(),
                        readable: *readable,
                        writable: *writable,
                        noatime: offset.noatime(),
                    });
                    ofds.len() as u64 - 1
                });
            }
            Fd::Dir { path, pos, open } => {
                "dir".clone_into(&mut f.kind);
                f.path = path.to_string();
                f.pos = *pos as u64;
                f.path_only = open.is_none();
                f.dir_open = open.as_ref().map(|o| {
                    let n = self.dir_opens.len() as u64;
                    *self.dir_opens.entry(fcntl::dir_open_id(o)).or_insert(n)
                });
            }
            Fd::PipeRead(i, open) | Fd::PipeWrite(i, open) => {
                let read = matches!(fd, Fd::PipeRead(..));
                (if read { "pipe-r" } else { "pipe-w" }).clone_into(&mut f.kind);
                f.index = self.pipe(*i);
                if let Some(o) = open {
                    f.fifo_open = Some(self.ipc.fifo_open(o));
                }
            }
            // Its slot in `MachineImage::net`, and which end.
            Fd::Socket { sock, end } => {
                "socket".clone_into(&mut f.kind);
                f.index = *sock as u64;
                f.pos = *end as u64;
            }
            Fd::Namespace { kind, id } => {
                "namespace".clone_into(&mut f.kind);
                kind.file_name().clone_into(&mut f.path);
                f.index = u64::from(*id);
            }
            // Its listener (area seccomp).
            Fd::SeccompNotify(file) => {
                "seccomp-notify".clone_into(&mut f.kind);
                f.index = self.seccomp.descriptor(file);
            }
            other => {
                if !self.ipc.fd(other, &mut f) && !self.inotify.fd(other, &mut f) {
                    return Err(unsupported(format!("a {other:?} descriptor")));
                }
            }
        }
        Ok(f)
    }

    /// Pipe `i`'s index in the snapshot.
    fn pipe(&mut self, i: usize) -> u64 {
        let n = self.pipe_map.len() as u64;
        *self.pipe_map.entry(i).or_insert(n)
    }
}

/// What descriptors made from a snapshot refer to.
struct FdLoad<'a> {
    /// The directories opened so far, bare names until the end.
    dirs: std::cell::RefCell<Vec<OpenPath>>,
    /// Their opens, by [`img::FdImage::dir_open`].
    dir_opens: std::cell::RefCell<BTreeMap<u64, Arc<()>>>,
    ofds: Vec<(FileOffset, OpenPath, &'a img::OfdImage)>,
    pipes: usize,
    /// Which socket slots hold a socket.
    socks: Vec<bool>,
    last_ns_id: u32,
    ipc: ipc::Load,
    inotify: inotify::Load,
    graphics: graphics::Load,
    seccomp: &'a seccomp::Load,
    sound: sound::Load,
}

impl FdLoad<'_> {
    /// The descriptor an image names.
    fn fd(&self, f: &img::FdImage) -> Result<Fd, SnapshotError> {
        if (f.kind == "cgroup-device") != f.device_filter.is_some() {
            return Err(corrupt("inconsistent cgroup device descriptor"));
        }
        if let Some(policy) = &f.device_filter {
            return Ok(Fd::DeviceFilter(policy.clone()));
        }
        let pipe = || -> Result<usize, SnapshotError> {
            let i = f.index as usize;
            if i < self.pipes {
                Ok(i)
            } else {
                Err(corrupt("a descriptor of no pipe"))
            }
        };
        let fifo = || f.fifo_open.map(|n| self.ipc.fifo_open(n)).transpose();
        if let Some(dev) = self.sound.descriptor(f) {
            return Ok(Fd::Device(dev?));
        }
        Ok(match f.kind.as_str() {
            "kms" | "kms-buffer" | "evdev" | "vt" => Fd::Device(self.graphics.descriptor(f)?),
            "stdin" => Fd::Stdin,
            "stdout" => Fd::Stdout,
            "stderr" => Fd::Stderr,
            "file" => {
                let (off, file, o) = self
                    .ofds
                    .get(f.index as usize)
                    .ok_or_else(|| corrupt("a descriptor of no open file"))?;
                Fd::File {
                    path: file.clone(),
                    offset: off.clone(),
                    readable: o.readable,
                    writable: o.writable,
                }
            }
            "dir" => {
                let path = OpenPath::from(f.path.as_str());
                self.dirs.borrow_mut().push(path.clone());
                Fd::Dir {
                    path,
                    pos: f.pos as usize,
                    open: match f.dir_open {
                        _ if f.path_only => None,
                        Some(i) => Some(self.dir_opens.borrow_mut().entry(i).or_default().clone()),
                        None => Some(Arc::default()),
                    },
                }
            }
            "pipe-r" => Fd::PipeRead(pipe()?, fifo()?),
            "pipe-w" => Fd::PipeWrite(pipe()?, fifo()?),
            "socket" => {
                let sock = f.index as usize;
                if !self.socks.get(sock).copied().unwrap_or(false) || f.pos > 1 {
                    return Err(corrupt("a descriptor of no socket"));
                }
                Fd::Socket {
                    sock,
                    end: f.pos as usize,
                }
            }
            "namespace" => {
                let super::ns::NamespaceFile(kind, id) =
                    ns::pinned(&f.path, f.index, self.last_ns_id)?;
                Fd::Namespace { kind, id }
            }
            "seccomp-notify" => self.seccomp.descriptor(f.index)?,
            "inotify" => self.inotify.fd(f)?,
            other => match self.ipc.fd(f)? {
                Some(fd) => fd,
                None => {
                    return Err(SnapshotError::Incompatible(format!(
                        "a descriptor of kind `{other}`"
                    )));
                }
            },
        })
    }
}

/// The user-visible `RFLAGS` bits a snapshot keeps: CF, PF, AF, ZF, SF, TF,
/// DF, OF, NT, AC, ID.
const USER_RFLAGS: u64 = 0x24_4dd5;

/// Pages a [`img::PageRun`] or [`img::FileData`] chunk holds at most.
const PAGES_PER_CHUNK: usize = 64;

/// Filesystem nodes an [`img::FsTree`] chunk holds at most.
const NODES_PER_CHUNK: usize = 16_384;

/// How many times a snapshot request waits for a vcpu stopped inside a
/// hardware backend's trampoline before giving up.
const BUSY_TRIES: u32 = 1000;

/// The two barriers of a local process handoff. Both calls run while
/// every guest CPU is stopped. An error leaves the source in charge.
#[cfg(any(unix, nixvm_linux))]
#[doc(hidden)]
pub trait Handoff: Send + Sync + std::fmt::Debug {
    /// All guest CPUs are stopped. This may repeat after a busy retry.
    fn quiesced(&self) {}
    /// Pass live host sockets before the first byte of the snapshot.
    fn begin(&self, sockets: Vec<std::os::fd::OwnedFd>) -> std::io::Result<()>;
    /// With shared RAM the final descriptor after the sockets is the pool.
    fn begin_shared(
        &self,
        mut sockets: Vec<std::os::fd::OwnedFd>,
        ram: std::os::fd::OwnedFd,
    ) -> std::io::Result<()> {
        sockets.push(ram);
        self.begin(sockets)
    }
    /// Wait for successful restore and authorize the receiver to run.
    fn commit(&self) -> std::io::Result<()>;
}

/// How a snapshot is taken.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct SnapshotOptions {
    /// Whether chunks are compressed.
    pub compression: Compression,
    /// Why it's taken, for the manifest (`request`, `exit`, …).
    pub reason: String,
    /// Record the SHA-256 of all of every image file a filesystem is
    /// mounted from (not only of its ends, with its size and time), so a
    /// restore can check all of it ([`RestoreOptions::verify`]). Reads them
    /// whole as the snapshot is taken.
    pub image_digests: bool,
    /// End the snapshot with a SHA-256 digest of it all, which a restore
    /// and `snapshot info` check (and a damaged or altered snapshot fails).
    pub digest: bool,
    /// PID 1 died of a fault: the address and the faulting instruction.
    fault: Option<(u64, u64)>,
    /// The process whose failure it's taken for.
    failure: Option<img::FailureImage>,
    #[cfg(any(unix, nixvm_linux))]
    pub(crate) handoff: Option<Arc<dyn Handoff>>,
}

impl Default for SnapshotOptions {
    fn default() -> Self {
        Self {
            compression: Compression::Lz4,
            reason: "request".into(),
            image_digests: false,
            digest: false,
            fault: None,
            failure: None,
            #[cfg(any(unix, nixvm_linux))]
            handoff: None,
        }
    }
}

impl SnapshotOptions {
    /// Record image files' digests whole (see the field of that name).
    #[must_use]
    pub fn image_digests(mut self, yes: bool) -> Self {
        self.image_digests = yes;
        self
    }
}

/// How a snapshot is restored.
#[non_exhaustive]
#[derive(Default)]
pub struct RestoreOptions {
    #[cfg(any(unix, nixvm_linux))]
    ram_backing: ram::Backing,
    #[cfg(any(unix, nixvm_linux))]
    handoff: Option<Vec<std::os::fd::OwnedFd>>,
    /// The backend to run it on; `None`: the best one there is for the
    /// guest's architecture ([`crate::vcpu::select`]).
    pub backend: Option<Box<dyn Backend>>,
    /// Virtual CPUs online; `None`: as many as it had. The most it can be
    /// given while it runs ([`crate::resources`], through
    /// [`Kernel::resources`]) is what it had room for, or this if more.
    pub ncpus: Option<usize>,
    /// Guest RAM in bytes; `None`: as much as it had. The most it can grow
    /// to while it runs is what it had room for, or this if more.
    pub mem_bytes: Option<u64>,
    /// Restore even onto a CPU lacking a feature the guest could see, or
    /// with a host directory that changed (the guest may then crash).
    /// Also: restore a machine that had an embedder's network backend
    /// without one (loopback only). (The guest's monotonic clock carries on
    /// from the snapshot's on any host, so that never needs forcing.)
    pub force: bool,
    /// The network backend the restored machine reaches out through
    /// ([`super::egress`]). `None`: the one it had, made again — nixvm's
    /// host network or packet tunnel, and any allowlist over it with the
    /// addresses its names resolved to. A custom backend must be supplied
    /// again, unless restoring offline. Given one, it
    /// replaces what the machine had, taking what the snapshot holds of it
    /// ([`super::egress::Egress::load_state`]) but for the addresses names
    /// resolved to: its policy is the restorer's, not the snapshot's.
    pub egress: Option<Box<dyn super::egress::Egress>>,
    /// Give the restored machine no network beyond its loopback, whatever
    /// it had (its host connections are reset as on any restore). Ignored
    /// when [`RestoreOptions::egress`] gives a backend.
    pub loopback_only: bool,
    /// Check every image file a filesystem was mounted from against the
    /// digest of all of it the snapshot holds
    /// ([`SnapshotOptions::image_digests`]), reading it whole, rather than
    /// by its size, time and the digest of its ends.
    pub verify: bool,
    /// What opens the files of URLs (`urlfs`) again; `None`: a
    /// [`crate::fs::UrlClient`] with its defaults.
    #[cfg(all(feature = "fetch", not(target_arch = "wasm32")))]
    pub url_client: Option<crate::fs::UrlClient>,
    /// The images held in memory the machine was on
    /// ([`RestoreOptions::image`]).
    images: Vec<Box<dyn crate::fs::MountFs>>,
    /// What becomes of the machine's connections to the outside
    /// ([`RestoreOptions::reset_connections`]).
    connections: Connections,
}

/// What a restore does with the connections a machine had to the outside.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum Connections {
    /// Carried on where the backend can (the packet tunnel, given the
    /// saved lease), reset where it can't.
    #[default]
    Resumed,
    /// All reset.
    Reset,
}

impl RestoreOptions {
    /// Request descriptor-backed RAM so the restored guest can be updated
    /// on the same host without streaming its resident pages.
    #[cfg(any(unix, nixvm_linux))]
    #[must_use]
    pub fn shared_ram(mut self, enabled: bool) -> Self {
        self.ram_backing = if enabled {
            ram::Backing::Shareable
        } else {
            ram::Backing::Private
        };
        self
    }

    /// Adopt live connections from a trusted, local VM process.
    #[cfg(any(unix, nixvm_linux))]
    #[doc(hidden)]
    #[must_use]
    pub fn handoff(mut self, sockets: Vec<std::os::fd::OwnedFd>) -> Self {
        self.handoff = Some(sockets);
        self.ram_backing = ram::Backing::Shareable;
        self
    }

    /// Run the restored machine on `backend`.
    #[must_use]
    pub fn backend(mut self, backend: Box<dyn Backend>) -> Self {
        self.backend = Some(backend);
        self
    }

    /// Give the restored machine `n` virtual CPUs.
    #[must_use]
    pub fn ncpus(mut self, n: usize) -> Self {
        self.ncpus = Some(n);
        self
    }

    /// Give the restored machine `bytes` of RAM.
    #[must_use]
    pub fn mem_bytes(mut self, bytes: u64) -> Self {
        self.mem_bytes = Some(bytes);
        self
    }

    /// Restore despite CPU or host-directory incompatibilities.
    #[must_use]
    pub fn force(mut self, yes: bool) -> Self {
        self.force = yes;
        self
    }

    /// Reach out through `egress` (see the field of that name).
    #[must_use]
    pub fn egress(mut self, egress: Box<dyn super::egress::Egress>) -> Self {
        self.egress = Some(egress);
        self
    }

    /// Give the restored machine its loopback only (see the field of that
    /// name).
    #[must_use]
    pub fn loopback_only(mut self, yes: bool) -> Self {
        self.loopback_only = yes;
        self
    }

    /// Check image files whole (see the field of that name).
    #[must_use]
    pub fn verify(mut self, yes: bool) -> Self {
        self.verify = yes;
        self
    }

    /// Carry on none of the machine's connections to the outside, even
    /// over a backend that could: nixvm's packet tunnel resumes its TCP
    /// streams when the restored machine is given the saved lease
    /// (docs/network.md), which is right only where the transport and its
    /// peer still route that lease to it. With this the saved lease and the
    /// packets waiting on it are dropped, the tunnel given
    /// ([`RestoreOptions::egress`], or the one made again) is left as it is
    /// — down, if it was — and every connection that reached outside comes
    /// back **reset**, as on a backend that can't carry one
    /// (docs/snapshot.md § 6, network): what the guest had been shown of
    /// its unread data reads first, the rest is lost with it. For a restore
    /// whose transport isn't the one the machine was saved on: a browser
    /// page loaded again.
    #[must_use]
    pub fn reset_connections(mut self, yes: bool) -> Self {
        self.connections = if yes {
            Connections::Reset
        } else {
            Connections::Resumed
        };
        self
    }

    /// Give the restore an image held in memory that the machine was on
    /// (a root made from a tar: `FsToolMount::from_tar(..)?.by_content()`),
    /// made again the same way. A snapshot records such an image by its
    /// length and SHA-256 and holds none of it; the restore takes, of
    /// those given, the one that matches, and refuses without it (forced,
    /// it takes one that doesn't match).
    #[must_use]
    pub fn image(mut self, fs: Box<dyn crate::fs::MountFs>) -> Self {
        self.images.push(fs);
        self
    }

    /// Open URLs again with `client` (see the field of that name).
    #[cfg(all(feature = "fetch", not(target_arch = "wasm32")))]
    #[must_use]
    pub fn url_client(mut self, client: crate::fs::UrlClient) -> Self {
        self.url_client = Some(client);
        self
    }
}

impl std::fmt::Debug for RestoreOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RestoreOptions")
            .field("backend", &self.backend.as_ref().map(|b| b.name()))
            .field("ncpus", &self.ncpus)
            .field("mem_bytes", &self.mem_bytes)
            .field("force", &self.force)
            .field("egress", &self.egress)
            .field("loopback_only", &self.loopback_only)
            .field("verify", &self.verify)
            .finish_non_exhaustive()
    }
}

/// A machine built from a snapshot: run it with [`Kernel::resume`] (after
/// giving it stdio, limits, a network, … as for a new one).
#[non_exhaustive]
pub struct Restored {
    pub kernel: Kernel,
    /// The backend its vcpus are on (keep it alive while it runs).
    pub backend: Box<dyn Backend>,
    /// The snapshot's manifest.
    pub manifest: Manifest,
}

impl std::fmt::Debug for Restored {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Restored")
            .field("backend", &self.backend.name())
            .field("manifest", &self.manifest)
            .finish_non_exhaustive()
    }
}

/// A snapshot asked of a running machine.
struct Request {
    /// Where it goes; `None`: no snapshot, only `stop`
    /// ([`SnapshotHandle::stop`]).
    sink: Option<Box<dyn Write + Send>>,
    opts: SnapshotOptions,
    /// End the run once it's written.
    stop: bool,
    id: u64,
    busy: u32,
    /// The at-exit (or on-failure) snapshot: its outcome goes to
    /// `CtlState::at_exit_result`, nobody waits on it.
    at_exit: bool,
    /// A process failure's snapshot: its outcome goes to
    /// `ProcSnaps::done`, nobody waits on it.
    process: bool,
}

/// Which processes' ends leave a snapshot
/// ([`Kernel::snapshot_on_process_failure`]); each level takes in the one
/// before it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default)]
#[non_exhaustive]
pub enum ProcessFailures {
    /// A crash: a death Linux would write a core file for — a fault of the
    /// process's own (`SIGSEGV`, `SIGBUS`, `SIGILL`, `SIGFPE`) or another
    /// signal whose default action dumps core (`SIGABRT`, `SIGQUIT`,
    /// `SIGTRAP`, `SIGSYS`, `SIGXCPU`, `SIGXFSZ`) that it doesn't handle —
    /// or its out-of-memory kill as it needed a page. What a build's
    /// commands don't do as a matter of course.
    #[default]
    Crashes,
    /// Also a death by any other signal it doesn't handle (`SIGKILL`,
    /// `SIGTERM`, `SIGPIPE`, …): `yes | head` leaves one.
    Signals,
    /// Also an exit with a status other than 0: every `grep` that finds
    /// nothing, every failed `test`.
    Exits,
}

impl ProcessFailures {
    /// `crashes`, `signals` or `exits`.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Crashes => "crashes",
            Self::Signals => "signals",
            Self::Exits => "exits",
        }
    }

    /// The level [`ProcessFailures::name`] names.
    #[must_use]
    pub fn parse(name: &str) -> Option<Self> {
        [Self::Crashes, Self::Signals, Self::Exits]
            .into_iter()
            .find(|w| w.name() == name)
    }

    /// Whether a process ending as `f` says is one of these.
    fn takes(self, f: &img::FailureImage) -> bool {
        // Linux's `SIG_KERNEL_COREDUMP_MASK`: SIGQUIT, SIGILL, SIGTRAP,
        // SIGABRT, SIGBUS, SIGFPE, SIGSEGV, SIGXCPU, SIGXFSZ, SIGSYS.
        const CORE: u64 = 1 << 3
            | 1 << 4
            | 1 << 5
            | 1 << 6
            | 1 << 7
            | 1 << 8
            | 1 << 11
            | 1 << 24
            | 1 << 25
            | 1 << 31;
        match f.kind.as_str() {
            "fault" | "oom" => true,
            "signal" => {
                self >= Self::Signals
                    || f.signal
                        .is_some_and(|s| (1..64).contains(&s) && CORE & (1 << s) != 0)
            }
            _ => self >= Self::Exits && f.code != Some(0),
        }
    }
}

/// Opens the sink of the snapshot of one process failure
/// ([`Kernel::snapshot_on_process_failure`]): called with the machine's
/// snapshot controls locked, so it must not ask the machine for anything.
pub type ProcessSnapshotSink =
    Box<dyn FnMut(&img::FailureImage) -> std::io::Result<Box<dyn Write + Send>> + Send>;

/// How the snapshots of process failures went
/// ([`Kernel::process_snapshot_results`]).
#[derive(Debug, Default)]
#[non_exhaustive]
pub struct ProcessSnapshotResults {
    /// Each one asked for, in order: the failure, and whether its snapshot
    /// was written.
    pub taken: Vec<(img::FailureImage, Result<(), SnapshotError>)>,
    /// Failures of the kind asked for that left none: the run had written
    /// as many as it may.
    pub skipped: u64,
}

/// Snapshots of process failures ([`Kernel::snapshot_on_process_failure`]).
struct ProcSnaps {
    which: ProcessFailures,
    /// The most the run takes.
    limit: u32,
    open: ProcessSnapshotSink,
    opts: SnapshotOptions,
    /// Asked for so far.
    asked: u32,
    /// The one being taken: its process is held until it is.
    in_flight: Option<img::FailureImage>,
    /// Processes (thread-group ids) whose snapshot is taken and that haven't
    /// come back to end yet: they do so with no second one. A process that
    /// ends some other way first, or becomes another program, is taken off
    /// ([`Kernel::process_snapshot_over`]): its id may be another process's
    /// before long.
    released: Vec<i32>,
    results: ProcessSnapshotResults,
}

/// Run only at a scheduler boundary, with every vCPU checked in.
type SchedulerJob = Box<dyn FnOnce(&Kernel) + Send>;

#[derive(Default)]
#[allow(clippy::struct_excessive_bools)]
struct CtlState {
    request: Option<Request>,
    writing: bool,
    jobs: std::collections::VecDeque<SchedulerJob>,
    paused: bool,
    next_id: u64,
    /// Outcomes of served requests, by id, until their caller takes them.
    results: BTreeMap<u64, Result<(), SnapshotError>>,
    /// A snapshot to take when PID 1 exits ([`Kernel::snapshot_at_exit`]).
    at_exit: Option<(Box<dyn Write + Send>, SnapshotOptions)>,
    /// Only if the run fails ([`Kernel::snapshot_on_failure`]).
    at_exit_failure_only: bool,
    /// The at-exit snapshot is asked for and not taken yet: what was held
    /// for it (PID 1's exit, a fatal signal, a time-limit kill) stays held.
    at_exit_in_flight: bool,
    /// What came of it.
    at_exit_result: Option<Result<(), SnapshotError>>,
    /// An at-exit snapshot was asked for: PID 1's end is its, not one of the
    /// process failures'.
    at_exit_set: bool,
    /// Snapshots of process failures.
    procs: Option<ProcSnaps>,
    /// Where the run was with them before this process took it over (a
    /// live update): the counts go on from there.
    procs_before: ProcsBefore,
}

/// What a run's snapshots of process failures had come to when it was
/// handed to another process (`img::HandoffImage`).
#[derive(Clone, Default)]
struct ProcsBefore {
    /// [`ProcSnaps::asked`].
    asked: u32,
    /// [`ProcessSnapshotResults::skipped`].
    skipped: u64,
    /// [`ProcSnaps::released`].
    released: Vec<i32>,
}

impl ProcSnaps {
    /// What the process that takes the run over goes on from. (The
    /// results so far stay this process's to report.)
    fn carried(&self) -> ProcsBefore {
        ProcsBefore {
            asked: self.asked,
            skipped: self.results.skipped,
            released: self.released.clone(),
        }
    }
}

impl CtlState {
    /// A process failure's snapshot ended with `result` (its process goes
    /// on to end).
    fn process_snapshot_done(&mut self, result: Result<(), SnapshotError>) {
        if let Some(ps) = self.procs.as_mut()
            && let Some(f) = ps.in_flight.take()
        {
            ps.released.push(f.pid);
            ps.results.taken.push((f, result));
        }
    }
}

/// One instant on the host's two clocks: the one a snapshot is of, or the
/// one a restored machine carries on from. Every time left in a snapshot
/// (a timed wait's, a timer's) and the machine's clock are as of it, so a
/// wait with `L` ns left when the machine's clock read `M` ends when the
/// restored clock reads `M + L` — however long the host took over the rest
/// of the snapshot. (Each read where it was used, the time between two reads
/// was the machine's clock's and nobody's time left: every restored wait
/// ran that much longer, 4 ms on an idle host and far more on a busy one.)
#[derive(Clone, Copy, Debug)]
pub(super) struct HostInstant {
    /// The wall clock (ns since the epoch), which the kernel's deadlines
    /// are on.
    pub(super) wall_ns: u128,
    /// The monotonic clock, which the machine's is an offset from.
    pub(super) mono: std::time::Duration,
}

impl HostInstant {
    /// The two clocks, read back to back — and again if the host took the
    /// thread away in between (a gap under 2 µs is as close as it gets).
    /// The two readings still aren't one: `mono_last` says which side the
    /// rest of the gap falls on. A snapshot reads the monotonic clock last
    /// and a restore reads it first, so what gap is left makes a restored
    /// wait that much longer by the machine's clock, never shorter.
    fn read(mono_last: bool) -> Self {
        let mut best: Option<(std::time::Duration, Self)> = None;
        for _ in 0..8 {
            let before = crate::clock::now_monotonic();
            let wall_ns = crate::clock::now_unix().as_nanos();
            let after = crate::clock::now_monotonic();
            let gap = after.saturating_sub(before);
            if best.as_ref().is_none_or(|(g, _)| gap < *g) {
                let mono = if mono_last { after } else { before };
                best = Some((gap, Self { wall_ns, mono }));
            }
            if gap < std::time::Duration::from_micros(2) {
                break;
            }
        }
        best.expect("read at least once").1
    }

    /// The instant a snapshot being taken is of.
    fn of_snapshot() -> Self {
        Self::read(true)
    }

    /// The instant a machine being restored carries on from.
    fn of_restore() -> Self {
        Self::read(false)
    }
}

/// [`SnapCtl::at`] for the time a snapshot is being taken.
struct InstantSet<'a>(&'a SnapCtl);

impl Drop for InstantSet<'_> {
    fn drop(&mut self) {
        *self.0.at.lock().unwrap() = None;
    }
}

/// The machine's snapshot controls, shared with its [`SnapshotHandle`]s.
#[derive(Default)]
pub(super) struct SnapCtl {
    pub(super) console: std::sync::OnceLock<crate::console::Console>,
    /// The instant of the snapshot being taken, or of the restore under
    /// way ([`Kernel::snapshot_wall_ns`]).
    at: Mutex<Option<HostInstant>>,
    /// A request is waiting for the scheduler (read without the lock).
    pending: std::sync::atomic::AtomicBool,
    /// A scheduler is running the machine.
    running: std::sync::atomic::AtomicBool,
    /// The run was ended by a snapshot request.
    stopped: std::sync::atomic::AtomicBool,
    /// The machine as it is now is a snapshot's, taken of it or restored
    /// into it, which can carry on without this one: what the snapshot names
    /// on the host stays when this one goes. Not once it runs again.
    carried_on: std::sync::atomic::AtomicBool,
    /// Host input arrived since the scheduler last slept
    /// ([`SnapCtl::poke`]).
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    poked: std::sync::atomic::AtomicBool,
    /// Snapshots of process failures are wanted (read without the lock, as
    /// every process ends).
    procs_on: std::sync::atomic::AtomicBool,
    state: Mutex<CtlState>,
    cv: Condvar,
}

impl SnapCtl {
    /// Whether a request waits.
    pub(super) fn pending(&self) -> bool {
        self.pending.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Sleep up to `d` with the machine idle, or until a request comes.
    pub(super) fn idle_wait(&self, d: std::time::Duration) {
        // No threads in the browser: nobody can ask, and nothing can wait.
        #[cfg(target_arch = "wasm32")]
        std::thread::sleep(d);
        #[cfg(not(target_arch = "wasm32"))]
        {
            let st = self.state.lock().unwrap();
            if self.pending() || self.poked.swap(false, std::sync::atomic::Ordering::AcqRel) {
                return;
            }
            let _ = self.cv.wait_timeout(st, d);
            self.poked
                .store(false, std::sync::atomic::Ordering::Release);
        }
    }

    /// Whether a snapshot holds the machine as it is now.
    pub(super) fn carried_on(&self) -> bool {
        self.carried_on.load(std::sync::atomic::Ordering::Acquire)
    }

    fn carry_on(&self) {
        self.carried_on
            .store(true, std::sync::atomic::Ordering::Release);
    }

    /// A scheduler starts (`true`) or stops running the machine; when one
    /// stops, waiting requests fail.
    pub(super) fn set_running(&self, on: bool) {
        if on {
            self.carried_on
                .store(false, std::sync::atomic::Ordering::Release);
        }
        self.running.store(on, std::sync::atomic::Ordering::Release);
        if !on {
            let mut st = self.state.lock().unwrap();
            // Closing the reply channels wakes all blocked control clients.
            st.jobs.clear();
            st.paused = false;
            self.pending
                .store(false, std::sync::atomic::Ordering::Release);
            if let Some(r) = st.request.take() {
                let e = Err(SnapshotError::Busy("the machine stopped first".into()));
                if r.at_exit {
                    st.at_exit_result = Some(e);
                    st.at_exit_in_flight = false;
                } else if r.process {
                    st.process_snapshot_done(e);
                } else {
                    st.results.insert(r.id, e);
                }
            }
            self.cv.notify_all();
        }
    }

    /// Wake a scheduler sleeping with the machine idle
    /// ([`SnapCtl::idle_wait`]) to look again: host input arrived.
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(super) fn poke(&self) {
        let _st = self.state.lock().unwrap();
        self.poked.store(true, std::sync::atomic::Ordering::Release);
        self.cv.notify_all();
    }
}

/// Asks a machine that's running on another thread for a snapshot
/// ([`Kernel::snapshot_handle`]).
#[derive(Clone)]
pub struct SnapshotHandle(Arc<SnapCtl>);

impl std::fmt::Debug for SnapshotHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SnapshotHandle").finish_non_exhaustive()
    }
}

impl SnapshotHandle {
    /// Serialize short kernel operations with vCPU execution and snapshots.
    /// The scheduler never waits on a caller to collect its result.
    pub(crate) fn on_scheduler<T: Send + 'static>(
        &self,
        f: impl FnOnce(&Kernel) -> Result<T, String> + Send + 'static,
    ) -> Result<T, String> {
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        let mut st = self.0.state.lock().unwrap();
        if !self.is_running() {
            return Err("the machine isn't running".into());
        }
        if st.jobs.len() >= 128 {
            return Err("too many pending control requests".into());
        }
        st.jobs.push_back(Box::new(move |kernel| {
            let _ = tx.send(f(kernel));
        }));
        self.0
            .pending
            .store(true, std::sync::atomic::Ordering::Release);
        self.0.cv.notify_all();
        drop(st);
        rx.recv()
            .map_err(|_| "the machine stopped first".to_string())?
    }

    pub(crate) fn set_paused(&self, paused: bool) -> Result<(), String> {
        self.on_scheduler(move |k| {
            k.snap.state.lock().unwrap().paused = paused;
            Ok(())
        })
    }

    pub(crate) fn is_paused(&self) -> bool {
        self.0.state.lock().unwrap().paused
    }

    pub(crate) fn console(&self) -> Option<crate::console::Console> {
        self.0.console.get().cloned()
    }

    /// Snapshot the running machine into `sink`, and then let it carry on —
    /// or, with `stop`, end its run (which returns
    /// [`VcpuError::Stopped`]): what migrating it away does. Blocks until
    /// it's written, which takes the machine's CPUs a scheduling quantum or
    /// so to come home. An error if the machine isn't running.
    pub fn request(
        &self,
        sink: Box<dyn Write + Send>,
        opts: SnapshotOptions,
        stop: bool,
    ) -> Result<(), SnapshotError> {
        self.submit(Some(sink), opts, stop)
    }

    /// End the running machine's run, with no snapshot: [`Kernel::run`]
    /// (or [`Kernel::resume`]) returns [`VcpuError::Stopped`] at its next
    /// stop between slices. Blocks until it has stopped. An error if the
    /// machine isn't running.
    pub fn stop(&self) -> Result<(), SnapshotError> {
        self.submit(None, SnapshotOptions::default(), true)
    }

    /// Whether a scheduler runs the machine now (a request can be served).
    #[must_use]
    pub fn is_running(&self) -> bool {
        self.0.running.load(std::sync::atomic::Ordering::Acquire)
    }

    fn submit(
        &self,
        sink: Option<Box<dyn Write + Send>>,
        opts: SnapshotOptions,
        stop: bool,
    ) -> Result<(), SnapshotError> {
        use std::sync::atomic::Ordering;
        let ctl = &self.0;
        let mut st = ctl.state.lock().unwrap();
        if !ctl.running.load(Ordering::Acquire) {
            return Err(SnapshotError::Busy(
                "the machine isn't running (snapshot it with Kernel::snapshot)".into(),
            ));
        }
        if st.request.is_some() || st.writing {
            return Err(SnapshotError::Busy(
                "another snapshot is being taken".into(),
            ));
        }
        let id = st.next_id;
        st.next_id += 1;
        st.request = Some(Request {
            sink,
            opts,
            stop,
            id,
            busy: 0,
            at_exit: false,
            process: false,
        });
        ctl.pending.store(true, Ordering::Release);
        // An idle scheduler sleeping toward a timer takes it now.
        ctl.cv.notify_all();
        loop {
            if let Some(r) = st.results.remove(&id) {
                return r;
            }
            st = ctl.cv.wait(st).unwrap();
        }
    }
}

/// `(sig, info)` of a queued signal.
fn queued_image(sig: u32, q: &QueuedSig) -> img::QueuedSigImage {
    img::QueuedSigImage {
        sig,
        code: q.code,
        errno: q.errno,
        pid: q.pid,
        uid: q.uid,
        value: q.value,
    }
}

/// The record of task `p`'s process ending in the way `kind` names.
fn failure_of(p: &ProcInfo, kind: &str) -> img::FailureImage {
    img::FailureImage {
        pid: p.tgid,
        tid: p.pid,
        comm: p.comm.clone(),
        exe: p.exe.clone(),
        kind: kind.into(),
        ..img::FailureImage::default()
    }
}

fn unsupported(what: impl Into<String>) -> SnapshotError {
    SnapshotError::Unsupported(what.into())
}

fn corrupt(what: impl Into<String>) -> SnapshotError {
    SnapshotError::Corrupt(what.into())
}

fn arch_name(arch: Arch) -> &'static str {
    match arch {
        Arch::X86_64 => "x86_64",
        Arch::Aarch64 => "aarch64",
    }
}

/// What the x86-64 vDSO's image is: a restore needs the same one, since the
/// guest keeps pointers into it.
fn vdso_digest(arch: Arch) -> u32 {
    let mut c = compcol::checksum::Crc32::new();
    if arch == Arch::X86_64 {
        c.update(&crate::vcpu::vdso::build_image(crate::vcpu::ctrl::VVAR_VA));
    } else {
        c.update(&crate::vcpu::vdso::build_image_aarch64(
            crate::vcpu::ctrl::VVAR_VA,
        ));
    }
    c.finalize()
}

fn cpu_id_image(c: &crate::vcpu::CpuFeatures) -> img::CpuIdImage {
    img::CpuIdImage {
        midr: c.midr,
        id_aa64pfr0: c.id_aa64pfr0,
        id_aa64isar0: c.id_aa64isar0,
        id_aa64isar1: c.id_aa64isar1,
        id_aa64mmfr2: c.id_aa64mmfr2,
        x86_leaf1_ecx: c.x86.leaf1_ecx,
        x86_leaf1_edx: c.x86.leaf1_edx,
        x86_leaf7_ebx: c.x86.leaf7_ebx,
        x86_leaf7_ecx: c.x86.leaf7_ecx,
        x86_ext1_ecx: c.x86.ext1_ecx,
        x86_ext1_edx: c.x86.ext1_edx,
        x86_leafd1_eax: c.x86.leafd1_eax,
        x86_xcr0: c.x86.xcr0,
    }
}

/// The features `saw` names that `has` lacks, by name; empty when `has` has
/// them all.
fn missing_cpu_features(arch: Arch, saw: &img::CpuIdImage, has: &img::CpuIdImage) -> Vec<String> {
    if arch == Arch::X86_64 {
        let x86 = |c: &img::CpuIdImage| crate::vcpu::features::X86Cpuid {
            leaf1_ecx: c.x86_leaf1_ecx,
            leaf1_edx: c.x86_leaf1_edx,
            leaf7_ebx: c.x86_leaf7_ebx,
            leaf7_ecx: c.x86_leaf7_ecx,
            ext1_ecx: c.x86_ext1_ecx,
            ext1_edx: c.x86_ext1_edx,
            leafd1_eax: c.x86_leafd1_eax,
            xcr0: c.x86_xcr0,
        };
        crate::vcpu::features::x86_missing(&x86(saw), &x86(has))
    } else {
        let a64 = |c: &img::CpuIdImage| {
            let mut f = crate::vcpu::CpuFeatures::new(c.midr, c.id_aa64pfr0, c.id_aa64isar0);
            f.id_aa64isar1 = c.id_aa64isar1;
            f.id_aa64mmfr2 = c.id_aa64mmfr2;
            f
        };
        crate::vcpu::features::aarch64_missing(&a64(saw), &a64(has))
    }
}

/// A vcpu's registers, as a snapshot records them (it has been quiesced);
/// `fs_base` is the kernel's record of its thread pointer.
fn cpu_image(arch: Arch, v: &dyn Vcpu, fs_base: u64) -> CpuImage {
    match arch {
        Arch::X86_64 => {
            let mut xsave = v.simd_state();
            // The components the guest has (x87, SSE, AVX), in the standard
            // (not compacted) form, whatever the backend's own XSAVE adds.
            if xsave.len() >= 528 {
                let bv = u64::from_le_bytes(xsave[512..520].try_into().unwrap()) & 7;
                xsave[512..520].copy_from_slice(&bv.to_le_bytes());
                xsave[520..528].fill(0);
            }
            CpuImage {
                arch: "x86_64".into(),
                gpr: (0..16).map(|i| v.reg(i)).collect(),
                rip: v.pc(),
                rflags: v.rflags() & USER_RFLAGS,
                gs_base: v.gs_base(),
                fs_base: v.fs_base(),
                segs: (0..6).map(|s| u32::from(v.segment_selector(s))).collect(),
                xsave: Bytes(xsave),
                tls_desc: (0..3).map(|i| v.tls_desc(i)).collect(),
                ..CpuImage::default()
            }
        }
        Arch::Aarch64 => arm::cpu_image(v, fs_base),
    }
}

/// Put a snapshot's registers into a fresh vcpu.
fn load_cpu(
    arch: Arch,
    v: &mut dyn Vcpu,
    c: &CpuImage,
    fs_base: u64,
    backend: &str,
) -> Result<(), SnapshotError> {
    if arch == Arch::Aarch64 {
        return arm::load_cpu(v, c, fs_base, backend);
    }
    if c.arch != arch_name(arch) {
        return Err(corrupt(format!(
            "a task's registers are {}'s in an {} machine",
            c.arch,
            arch_name(arch)
        )));
    }
    match arch {
        Arch::X86_64 => {
            if c.gpr.len() != 16 || c.segs.len() != 6 {
                return Err(corrupt("x86-64 registers of the wrong shape"));
            }
            for (i, &r) in c.gpr.iter().enumerate() {
                v.set_reg(i, r);
            }
            v.set_pc(c.rip);
            v.set_rflags(c.rflags & USER_RFLAGS);
            if !c.xsave.0.is_empty() {
                v.set_simd_state(&c.xsave.0);
            }
            // The TLS descriptors (and the LDT, loaded by the caller) before
            // the selectors that name them.
            for (i, &d) in c.tls_desc.iter().enumerate() {
                if d != 0 && !v.set_tls_desc(i, d) {
                    return Err(SnapshotError::Incompatible(
                        "the backend has no TLS descriptors".into(),
                    ));
                }
            }
            // The code and stack segments: 64-bit, or an i386 task's
            // compatibility-mode ones (or an LDT's).
            let (cs, ss) = (c.segs[1] as u16, c.segs[2] as u16);
            let long_mode = (cs, ss) == (0x33, 0x2b);
            if !long_mode && !v.set_user_segments(cs, ss) {
                return Err(SnapshotError::Incompatible(format!(
                    "the code and stack segments ({cs:#x}, {ss:#x}) on this backend"
                )));
            }
            // The bases as the CPU had them: after the selectors, whose
            // loads set each register's base from its descriptor (the order
            // of Linux's `x86_fsgsbase_load`).
            if let Some(fs) = c.fs_base {
                for seg in [0, 3, 4, 5] {
                    let sel = c.segs[seg] as u16;
                    if sel != 0 && !v.load_data_segment(seg, sel) {
                        return Err(corrupt(format!("data segment {sel:#x}")));
                    }
                }
                if !v.set_segment_bases(Some(fs), Some(c.gs_base)) {
                    return Err(SnapshotError::Incompatible(format!(
                        "the FS and GS bases ({fs:#x}, {:#x}) on this backend",
                        c.gs_base
                    )));
                }
                return Ok(());
            }
            // An older snapshot. 64-bit code's `%fs`/`%gs` bases are its own
            // (`arch_prctl`), set first (they null the selector); a selector
            // load then sets its register's base from the descriptor, which
            // is all a 32-bit task has.
            if long_mode {
                if c.segs[4] != 0 {
                    return Err(SnapshotError::Incompatible(format!(
                        "a %fs selector ({:#x}) in 64-bit code",
                        c.segs[4]
                    )));
                }
                v.set_tls(fs_base);
                if c.gs_base != 0 && !v.set_gs_base(c.gs_base) {
                    return Err(SnapshotError::Incompatible(
                        "the backend has no GS base".into(),
                    ));
                }
            }
            for seg in [0, 3, 4, 5] {
                let sel = c.segs[seg] as u16;
                if sel != 0 && !v.load_data_segment(seg, sel) {
                    return Err(corrupt(format!("data segment {sel:#x}")));
                }
            }
            Ok(())
        }
        Arch::Aarch64 => unreachable!("handled above"),
    }
}

impl Kernel {
    /// A handle another thread asks this machine for a snapshot with while
    /// it runs.
    #[must_use]
    pub fn snapshot_handle(&self) -> SnapshotHandle {
        SnapshotHandle(Arc::clone(&self.snap))
    }

    /// Whether the address space task `pid` runs in is marked shared by
    /// several tasks (so the SMP scheduler runs them one at a time); `None`
    /// for no such task. A test hook.
    #[doc(hidden)]
    #[must_use]
    pub fn space_shared_for_test(&self, pid: i32) -> Option<bool> {
        let sh = self.shared.lock().unwrap();
        let mm = sh
            .procs
            .iter()
            .flatten()
            .find(|p| p.info.pid == pid)?
            .info
            .mm;
        Some(sh.spaces[mm].lock().unwrap().is_shared())
    }

    /// The wall clock (ns since the epoch) as of the snapshot being taken
    /// or the restore under way ([`HostInstant`]), which every time left is
    /// counted from and to; now, outside one.
    pub(super) fn snapshot_wall_ns(&self) -> u128 {
        self.snap
            .at
            .lock()
            .unwrap()
            .map_or_else(poll::now_ns, |at| at.wall_ns)
    }

    /// Whether the last run was ended by a snapshot request (and returned
    /// [`VcpuError::Stopped`]).
    #[must_use]
    pub fn stopped_for_snapshot(&self) -> bool {
        self.snap.stopped.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Take a snapshot into `sink` when PID 1 exits — by `exit`/`exit_group`,
    /// or killed by a signal it doesn't handle — or a VM-wide time limit
    /// ends the run, before anything of the machine is torn down: what a
    /// failed build leaves to be looked at. PID 1 is snapshotted on its way
    /// out: restored, it exits (or takes its signal) again.
    /// [`Kernel::snapshot_at_exit_result`] says how it went.
    pub fn snapshot_at_exit(&self, sink: Box<dyn Write + Send>, mut opts: SnapshotOptions) {
        "exit".clone_into(&mut opts.reason);
        let mut st = self.snap.state.lock().unwrap();
        st.at_exit = Some((sink, opts));
        st.at_exit_failure_only = false;
        st.at_exit_set = true;
    }

    /// [`Kernel::snapshot_at_exit`], only if the run fails: PID 1 exits with
    /// a status other than 0, is killed by a signal, or a VM-wide time limit
    /// (wall or CPU) ends the run. (A task the out-of-memory killer kills
    /// takes its own way out; PID 1's own failure then is the snapshot's
    /// moment. [`Kernel::snapshot_on_process_failure`] snapshots other
    /// processes' failures.) Nothing is written to `sink` if the run
    /// succeeds.
    pub fn snapshot_on_failure(&self, sink: Box<dyn Write + Send>, mut opts: SnapshotOptions) {
        "failure".clone_into(&mut opts.reason);
        let mut st = self.snap.state.lock().unwrap();
        st.at_exit = Some((sink, opts));
        st.at_exit_failure_only = true;
        st.at_exit_set = true;
    }

    /// How the snapshot [`Kernel::snapshot_at_exit`] (or
    /// [`Kernel::snapshot_on_failure`]) asked for went: `None` if it wasn't
    /// taken (PID 1 didn't exit by a system call or a signal, or, on
    /// failure only, the run succeeded).
    pub fn snapshot_at_exit_result(&self) -> Option<Result<(), SnapshotError>> {
        self.snap.state.lock().unwrap().at_exit_result.take()
    }

    /// Take a snapshot whenever a process — any, not only PID 1 — ends in
    /// one of the ways `which` names, into the sink `open` makes for it, at
    /// most `limit` times in the run. Each is taken with the machine stopped
    /// and the process held on its way out, everything of it still there
    /// (docs/snapshot.md § 8): about to issue its `exit` again (or the call
    /// its seccomp filter kills it for), the fatal signal pending (a memory
    /// cgroup's out-of-memory kill is one), or, for a fault or a breakpoint
    /// instruction, on that instruction with the registers of the fault.
    /// Its manifest says which process and why
    /// ([`Manifest::failure`]); restored, the process ends the same way
    /// again. One snapshot per process, the first `limit` of the run:
    /// further failures are counted
    /// ([`ProcessSnapshotResults::skipped`]) and go their way.
    ///
    /// PID 1's own end is [`Kernel::snapshot_at_exit`]'s (or
    /// [`Kernel::snapshot_on_failure`]'s) when one of them was asked for
    /// too, and counts here only otherwise. [`Kernel::process_snapshot_results`]
    /// says how they went.
    ///
    /// A machine taken over in a live update (docs/control.md) counts on
    /// from what its run had asked for before: `limit` is the run's, and a
    /// failure's number ([`FailureImage::seq`](img::FailureImage::seq), the
    /// `%n` of a file pattern) follows the last one's.
    pub fn snapshot_on_process_failure(
        &self,
        which: ProcessFailures,
        limit: u32,
        open: ProcessSnapshotSink,
        opts: SnapshotOptions,
    ) {
        let mut st = self.snap.state.lock().unwrap();
        let before = std::mem::take(&mut st.procs_before);
        st.procs = Some(ProcSnaps {
            which,
            limit,
            open,
            opts,
            // (More than none in the successor of a live update: the run's
            // limit and numbering, not this process's. And a process held
            // as it failed, its snapshot taken, comes back to end here.)
            asked: before.asked,
            in_flight: None,
            released: before.released,
            results: ProcessSnapshotResults {
                taken: Vec::new(),
                skipped: before.skipped,
            },
        });
        self.snap
            .procs_on
            .store(true, std::sync::atomic::Ordering::Release);
    }

    /// How the snapshots [`Kernel::snapshot_on_process_failure`] asked for
    /// went, since this was last called.
    pub fn process_snapshot_results(&self) -> ProcessSnapshotResults {
        let mut st = self.snap.state.lock().unwrap();
        st.procs
            .as_mut()
            .map(|ps| std::mem::take(&mut ps.results))
            .unwrap_or_default()
    }

    /// Whether the current task is about to end its process by `exit`
    /// (`group`: `exit_group`) with `code` and a snapshot is wanted first:
    /// then it's made a request, and the exit waits (the call is issued
    /// again once it's taken).
    pub(super) fn exit_snapshot_wanted(
        &self,
        sh: &super::Shared,
        cx: &super::ServiceCtx,
        code: i32,
        group: bool,
    ) -> bool {
        let me = &cx.cur;
        let procs = self
            .snap
            .procs_on
            .load(std::sync::atomic::Ordering::Acquire);
        if me.tgid != 1 && !procs {
            return false;
        }
        let failure = |code: i32| img::FailureImage {
            code: Some(code),
            ..failure_of(me, "exit")
        };
        // PID 1 itself (not one of its other threads leaving alone).
        if (me.pid == 1 || (group && me.tgid == 1))
            && self.hold_for_exit_snapshot(
                code != 0,
                || format!("exit {code}"),
                None,
                || (code != 0).then(|| failure(code)),
            )
        {
            return true;
        }
        if !procs {
            return false;
        }
        // A thread's `exit` ends its process only when it's the last one,
        // and then with the status its leader left, if that went first.
        let mut code = code;
        if !group {
            let gone = |p: &&Process| matches!(p.info.run, RunState::Zombie(_));
            let mut others = sh
                .procs
                .iter()
                .flatten()
                .filter(|p| p.info.tgid == me.tgid && p.info.pid != me.pid);
            if others.clone().any(|p| !gone(&p)) {
                return false;
            }
            if let Some(RunState::Zombie(cause)) =
                others.find(|p| p.info.pid == me.tgid).map(|p| p.info.run)
            {
                match cause {
                    ExitCause::Exited(c) => code = c,
                    ExitCause::Signaled(_) => return false,
                }
            }
        }
        self.hold_for_process_snapshot(|| failure(code), me.tgid)
    }

    /// Whether the current task's process is about to die of `sig` (a
    /// signal it doesn't handle) and a snapshot is wanted first: the signal
    /// is then left pending, and is acted on once the snapshot is taken.
    pub(super) fn signal_snapshot_wanted(&self, cx: &super::ServiceCtx, sig: u64) -> bool {
        let me = &cx.cur;
        // The `SIGKILL` of a memory cgroup's out-of-memory kill is that
        // kill, wherever the task was when it was picked.
        let kind = if sig == 9 && me.oom_victim {
            "oom"
        } else {
            "signal"
        };
        let failure = || img::FailureImage {
            signal: Some(sig as i32),
            ..failure_of(me, kind)
        };
        if me.tgid == 1
            && self.hold_for_exit_snapshot(
                true,
                || format!("signal {sig}"),
                None,
                || Some(failure()),
            )
        {
            return true;
        }
        self.hold_for_process_snapshot(failure, me.tgid)
    }

    /// Whether the current task is about to die of a fault — `fault`
    /// (`SIGSEGV`, `SIGBUS`, `SIGILL`, `SIGFPE`, `SIGTRAP` for a breakpoint
    /// instruction, or `SIGKILL` for its own out-of-memory kill), the
    /// faulting instruction at `pc` — and a snapshot is wanted first. Then
    /// the task is left as a core dump would see it: on the faulting
    /// instruction, its registers those of the fault, nothing pending; it's
    /// taken off the CPU, and runs that instruction (and faults, and dies)
    /// again once the snapshot is taken — as a restore of it does. (The
    /// caller puts the pc back on an x86 `int3`, which leaves it past
    /// itself, and gives a memory cgroup's kill its `SIGKILL` to keep
    /// pending: that one is decided, and isn't asked again.)
    pub(super) fn fault_snapshot_wanted(
        &self,
        cx: &mut super::ServiceCtx,
        fault: &super::signal::Fault,
        pc: u64,
    ) -> bool {
        let (sig, addr) = (fault.sig, fault.addr);
        let failure = |me: &ProcInfo| img::FailureImage {
            signal: Some(sig as i32),
            si_code: fault.code as i32,
            addr: Some(addr),
            pc: Some(pc),
            ..failure_of(me, if sig == 9 { "oom" } else { "fault" })
        };
        let held = (cx.cur.tgid == 1
            && self.hold_for_exit_snapshot(
                true,
                || format!("signal {sig}"),
                Some((addr, pc)),
                || Some(failure(&cx.cur)),
            ))
            || self.hold_for_process_snapshot(|| failure(&cx.cur), cx.cur.tgid);
        if held {
            cx.yield_now = true;
        }
        held
    }

    /// Whether a VM-wide time limit is about to end the run (`what`: `wall`
    /// or `cpu`) and a snapshot is wanted first: the kill then waits for it.
    pub(super) fn limit_snapshot_wanted(&self, what: &str) -> bool {
        self.hold_for_exit_snapshot(true, || format!("{what}-time limit"), None, || None)
    }

    /// The at-exit snapshot's trigger: a request is made for it if one is
    /// wanted (`failed`: the run is failing), and whatever is held for it
    /// stays held (`true`) until it has been taken.
    fn hold_for_exit_snapshot(
        &self,
        failed: bool,
        reason: impl FnOnce() -> String,
        fault: Option<(u64, u64)>,
        failure: impl FnOnce() -> Option<img::FailureImage>,
    ) -> bool {
        let mut st = self.snap.state.lock().unwrap();
        if st.at_exit_in_flight {
            return true;
        }
        if st.at_exit.is_none() || (st.at_exit_failure_only && !failed) {
            return false;
        }
        // Another request is being served first: hold on, and ask after it.
        if st.request.is_some() {
            return true;
        }
        let (sink, mut opts) = st.at_exit.take().expect("checked");
        opts.reason = reason();
        opts.fault = fault;
        opts.failure = failure();
        let id = st.next_id;
        st.next_id += 1;
        st.request = Some(Request {
            sink: Some(sink),
            opts,
            stop: false,
            id,
            busy: 0,
            at_exit: true,
            process: false,
        });
        st.at_exit_in_flight = true;
        // Nobody waits on this one: its outcome goes to `at_exit_result`.
        st.at_exit_result = None;
        self.snap
            .pending
            .store(true, std::sync::atomic::Ordering::Release);
        self.snap.cv.notify_all();
        true
    }

    /// Process `tgid` has ended, or has become another program (`execve`),
    /// whichever way it went: what the snapshots of process failures
    /// remember of it is dropped. Held for its snapshot, a process comes
    /// back to end the way it was going to — unless something else ends it
    /// first: another of its threads killed by a system-call policy or
    /// exiting the image by `execve`, a tracer's kill. Left marked as
    /// having had its snapshot, the next process to get its id (or the
    /// program it became) would fail with none. One whose snapshot was
    /// still to be taken gets none: it would show a process that is gone,
    /// or another program, under the failure it was asked for.
    pub(super) fn process_snapshot_over(&self, tgid: i32) {
        if !self
            .snap
            .procs_on
            .load(std::sync::atomic::Ordering::Acquire)
        {
            return;
        }
        let mut st = self.snap.state.lock().unwrap();
        let st = &mut *st;
        let Some(ps) = st.procs.as_mut() else {
            return;
        };
        ps.released.retain(|&p| p != tgid);
        // (Not while it is being written: nothing runs then.)
        if ps.in_flight.as_ref().is_some_and(|f| f.pid == tgid)
            && st.request.as_ref().is_some_and(|r| r.process)
        {
            // The sink goes unused: its file was never made.
            st.request = None;
            let f = ps.in_flight.take().expect("checked");
            ps.results.taken.push((
                f,
                Err(SnapshotError::Busy(
                    "the process ended another way before it was taken".into(),
                )),
            ));
        }
    }

    /// A process failure's trigger: process `tgid` is about to end as
    /// `failure` says. A request is made for its snapshot if one is wanted
    /// (its kind is asked for, the run hasn't had its count yet, and the
    /// process hasn't had its own), and the process is held (`true`) until
    /// it has been taken.
    fn hold_for_process_snapshot(
        &self,
        failure: impl FnOnce() -> img::FailureImage,
        tgid: i32,
    ) -> bool {
        if !self
            .snap
            .procs_on
            .load(std::sync::atomic::Ordering::Acquire)
        {
            return false;
        }
        let mut st = self.snap.state.lock().unwrap();
        // PID 1's end is the at-exit snapshot's when there is one.
        let pid1_elsewhere = tgid == 1 && st.at_exit_set;
        let busy = st.request.is_some() || st.at_exit_in_flight;
        let Some(ps) = st.procs.as_mut() else {
            return false;
        };
        // Its own, or another's: hold on (and ask after it).
        if ps.in_flight.is_some() {
            return true;
        }
        // Its snapshot is taken: it ends now, however it does.
        if let Some(i) = ps.released.iter().position(|&p| p == tgid) {
            ps.released.swap_remove(i);
            return false;
        }
        if pid1_elsewhere {
            return false;
        }
        let mut f = failure();
        if !ps.which.takes(&f) {
            return false;
        }
        if ps.asked >= ps.limit {
            ps.results.skipped += 1;
            return false;
        }
        // Another request is being served first: hold on, and ask after it.
        if busy {
            return true;
        }
        ps.asked += 1;
        f.seq = ps.asked;
        let sink = match (ps.open)(&f) {
            Ok(s) => s,
            Err(e) => {
                ps.results.taken.push((f, Err(SnapshotError::Io(e))));
                return false;
            }
        };
        let mut opts = ps.opts.clone();
        opts.reason = format!(
            "process {}: {}",
            f.pid,
            match (f.code, f.signal) {
                (Some(c), _) => format!("exit {c}"),
                (None, s) => format!("signal {}", s.unwrap_or(0)),
            }
        );
        opts.failure = Some(f.clone());
        ps.in_flight = Some(f);
        let id = st.next_id;
        st.next_id += 1;
        st.request = Some(Request {
            sink: Some(sink),
            opts,
            stop: false,
            id,
            busy: 0,
            at_exit: false,
            process: true,
        });
        self.snap
            .pending
            .store(true, std::sync::atomic::Ordering::Release);
        self.snap.cv.notify_all();
        true
    }

    /// The scheduler's side of a request: take it if one waits (every task
    /// is home). Whether the run is to end now.
    pub(super) fn serve_snapshot_request(&self) -> bool {
        use std::sync::atomic::Ordering;
        loop {
            let mut st = self.snap.state.lock().unwrap();
            // While paused we can still accept a snapshot, stop, or another
            // management request. Never sleep holding a lock the caller needs.
            let mut req = loop {
                if let Some(req) = st.request.take() {
                    st.writing = true;
                    break req;
                }
                if let Some(job) = st.jobs.pop_front() {
                    drop(st);
                    job(self);
                    st = self.snap.state.lock().unwrap();
                } else if st.paused {
                    st = self.snap.cv.wait(st).unwrap();
                } else {
                    self.snap.pending.store(false, Ordering::Release);
                    return false;
                }
            };
            drop(st);
            // The machine ends once this one is taken, and what it wrote is
            // this run's to hand to the host (as the end of the run waits
            // for): none of it is left for the restored machine to write a
            // second time. (No task runs and no kernel lock is held here.)
            if req.at_exit {
                self.host_out.drain();
            }
            let result = match req.sink.as_mut() {
                Some(sink) => self.snapshot_now(sink, &req.opts, Some(req.stop)),
                None => Ok(()),
            };
            let mut st = self.snap.state.lock().unwrap();
            st.writing = false;
            if let Err(SnapshotError::Busy(_)) = &result
                && req.busy < BUSY_TRIES
                && !st.paused
            {
                // A vcpu stopped inside a trampoline: run on a little, and try
                // again at the next stop.
                req.busy += 1;
                st.request = Some(req);
                return false;
            }
            let stop = req.stop && result.is_ok();
            // The machine carries on elsewhere, with what the host hadn't taken
            // of its output in the snapshot: it's written there, not here.
            if stop {
                self.host_out.discard();
                if req.sink.is_some() {
                    self.snap.carry_on();
                }
            }
            if req.at_exit {
                st.at_exit_result = Some(result);
                st.at_exit_in_flight = false;
            } else if req.process {
                st.process_snapshot_done(result);
            } else {
                st.results.insert(req.id, result);
            }
            // The sink is done with: a file is closed, a socket sees its end.
            drop(req);
            self.snap.cv.notify_all();
            drop(st);
            // The tasks parked when it was taken look again (their waits were
            // rewound), and PID 1's exit goes on.
            self.shared.lock().unwrap().unpark_all();
            if stop {
                self.snap.stopped.store(true, Ordering::Release);
                return true;
            }
            // Handle a pause or queued job without releasing a vCPU in between.
        }
    }

    /// Snapshot the machine into `w`. It must not be running (between
    /// [`Kernel::pump`] calls, before [`Kernel::run`] or after it returned);
    /// a running one is asked through [`Kernel::snapshot_handle`]. The
    /// machine is left as it was and can go on running.
    pub fn snapshot(&self, w: impl Write, opts: &SnapshotOptions) -> Result<(), SnapshotError> {
        if self.snap.running.load(std::sync::atomic::Ordering::Acquire) {
            return Err(SnapshotError::Busy(
                "the machine is running (ask it through Kernel::snapshot_handle)".into(),
            ));
        }
        let mut w = w;
        self.snapshot_now(&mut w, opts, None)?;
        self.snap.carry_on();
        Ok(())
    }

    /// What the machine holds that snapshots don't cover yet, if anything:
    /// checked before anything is written.
    fn snapshot_blocker(&self) -> Option<String> {
        // (The interactive terminal: its buffered input is the machine's
        // unread stdin, its size and modes the console's, with the ptys.)
        if self.has_services.load(std::sync::atomic::Ordering::Relaxed)
            && let Some(reason) = graphics::blocker(self)
        {
            return Some(reason);
        }
        #[cfg(feature = "gpu")]
        if self.gpu.get().is_some() {
            return Some("a GPU".into());
        }
        #[cfg(all(nixvm_linux, target_arch = "x86_64"))]
        if self.nvidia.get().is_some() {
            return Some("NVIDIA devices".into());
        }
        None
    }

    /// Why task `p` can't be snapshotted yet, if so.
    fn task_blocker(p: &ProcInfo) -> Option<&'static str> {
        if matches!(p.run, RunState::Zombie(_)) {
            return None;
        }
        #[cfg(feature = "darwin")]
        if p.darwin.is_some() {
            return Some("a Darwin task");
        }
        // Timers, caps, prctl, seccomp filters (and their user-notification
        // listeners), ptrace and debug registers: `TaskStateImage` (area
        // core, debug, security).
        // Futex waits of every kind: the restart record and area futex's
        // `FutexStateImage`.
        None
    }

    /// Why descriptor `fd` can't be snapshotted yet, if so.
    // (Any kind not listed is refused, a new one too: in a build without
    // the GPU and NVIDIA devices that is one kind.)
    #[allow(clippy::match_wildcard_for_single_variants)]
    fn fd_blocker(fd: &Fd) -> Option<String> {
        match fd {
            Fd::Stdin
            | Fd::Stdout
            | Fd::Stderr
            | Fd::Device(_)
            | Fd::DeviceFilter(_)
            | Fd::File { .. }
            | Fd::Dir { .. }
            | Fd::PipeRead(..)
            | Fd::PipeWrite(..)
            // Area ipc's (a socket other than `AF_UNIX` is refused as its
            // image is made).
            | Fd::Socket { .. }
            | Fd::Eventfd(_)
            | Fd::Inotify(_)
            | Fd::Signalfd(_)
            | Fd::Timerfd(_)
            | Fd::Epoll(_)
            | Fd::Pidfd(_)
            | Fd::Namespace { .. }
            | Fd::PtyMaster(_)
            | Fd::PtySlave(_)
            | Fd::Tty
            | Fd::Mqueue { .. }
            // Area seccomp's.
            | Fd::SeccompNotify(_) => None,
            other => Some(format!("a descriptor of kind {other:?}")),
        }
    }

    /// Bring every task to a restartable point (see the module docs), with
    /// the shared state locked and every task home.
    fn quiesce_tasks(sh: &mut super::Shared) -> Result<(), SnapshotError> {
        for p in sh.procs.iter_mut().flatten() {
            if matches!(p.info.run, RunState::Zombie(_)) {
                continue;
            }
            let Some(vcpu) = p.vcpu.as_mut() else {
                return Err(SnapshotError::Busy("a task is out on a CPU".into()));
            };
            // Keep a pending futex wake with the wait. A previous snapshot
            // may already have rewound the caller to the user instruction.
            // Writing a return value there would overwrite the syscall number.
            // `sigsuspend`'s temporary mask goes: the call, issued again,
            // installs it again (and saves the real one).
            if let Some(prev) = p.info.sigsuspend_prev.take() {
                p.info.blocked = prev;
            }
            // A fast i386 system call a backend left with its sixth argument
            // on the user stack: into `ebp`, where the vDSO's `int $0x80` it
            // is rewound onto takes it (Linux's `do_fast_syscall_32`).
            if vcpu.syscall_ia32() && vcpu.syscall_fast32() {
                let sp = vcpu.sp() & 0xffff_ffff;
                let arg6 = sh.spaces[p.info.mm].lock().unwrap().read_u32(sp);
                match arg6 {
                    Ok(v) => vcpu.set_reg(5, u64::from(v)),
                    Err(_) => {
                        return Err(SnapshotError::Busy(
                            "a fast i386 system call's stack is unreadable".into(),
                        ));
                    }
                }
            }
            match vcpu.quiesce() {
                Quiesced::Ready => {}
                Quiesced::Busy => {
                    return Err(SnapshotError::Busy(
                        "a vcpu stopped inside its backend".into(),
                    ));
                }
                Quiesced::Unsupported(why) => return Err(unsupported(why)),
            }
        }
        Ok(())
    }

    /// Take the snapshot: the machine is stopped (no CPU runs guest code).
    /// Non-mutating preflight, shared with snapshot-status. Check the
    /// machine before any writable image is advanced to a new layer.
    fn check_snapshot(&self) -> Result<(), SnapshotError> {
        if let Some(b) = self.snapshot_blocker() {
            return Err(unsupported(b));
        }
        let sh = self.shared.lock().unwrap();
        for p in sh.procs.iter().flatten() {
            if p.vcpu.is_none() || p.info.in_flight {
                return Err(SnapshotError::Busy("a task is out on a CPU".into()));
            }
            if let Some(why) = Self::task_blocker(&p.info) {
                return Err(unsupported(format!("{why} (task {})", p.info.pid)));
            }
        }
        // A futex waiter whose word can't be named any more.
        futex::capture(&sh, &futex::space_indexes(&sh))?;
        for t in sh.file_tables.iter().flatten() {
            for (_, fd, _) in t.entries() {
                if let Some(why) = Self::fd_blocker(fd) {
                    return Err(unsupported(why));
                }
            }
        }
        for space in &sh.spaces {
            let mem = space.lock().unwrap();
            if mem.base() != crate::vcpu::mem::DEFAULT_GUEST_BASE
                || mem.size() != crate::vcpu::mem::DEFAULT_GUEST_VSIZE
            {
                return Err(unsupported("a non-default address-space layout"));
            }
            mem.snapshot_runs().map_err(unsupported)?;
        }
        if let Some(why) = self.net.lock().unwrap().snapshot_blocker() {
            return Err(unsupported(why));
        }

        Ok(())
    }

    pub(crate) fn check_snapshot_support(&self) -> Option<String> {
        if let Err(e) = self.check_snapshot() {
            return Some(e.to_string());
        }
        let live = fs::live_mounts(self);
        let vfs = self.vfs.lock().unwrap();
        let tables = vfs.live_tables(live);
        for (point, fs) in &tables.filesystems {
            let g = fs.lock().unwrap();
            match g.snapshot_ref() {
                None => return Some(format!("a {} filesystem (at {point})", g.fs_type())),
                Some(SnapRef::GuestOverlay { layers, .. })
                    if tables.overlay_layers(layers).is_none() =>
                {
                    return Some(format!("a detached overlay layer (at {point})"));
                }
                _ => {}
            }
        }
        None
    }

    #[allow(clippy::too_many_lines)]
    fn snapshot_now(
        &self,
        w: &mut dyn Write,
        opts: &SnapshotOptions,
        stop_request: Option<bool>,
    ) -> Result<(), SnapshotError> {
        #[cfg(any(unix, nixvm_linux))]
        if let Some(handoff) = &opts.handoff {
            handoff.quiesced();
        }
        // A resize asked for while it's taken waits for it to be done; one
        // under way is done first. Never half of one.
        let _no_resize = self.resources.hold();
        self.check_snapshot()?;
        // Drop the mount table lock before taking the shared lock again.
        let (tables, fs_list, shm_fs, names, needs) = {
            let live = fs::live_mounts(self);
            let mut vfs = self.vfs.lock().unwrap();
            let tables = vfs.live_tables(live);
            let names = ipc::NodeNames::new(&mut vfs, &tables.filesystems);
            let mut fs_list = Vec::new();
            let mut needs = Vec::new();
            for (point, fs) in &tables.filesystems {
                let g = fs.lock().unwrap();
                let Some(r) = g.snapshot_ref() else {
                    return Err(unsupported(format!(
                        "a {} filesystem (at {point})",
                        g.fs_type()
                    )));
                };
                if let SnapRef::GuestOverlay { layers, .. } = &r
                    && tables.overlay_layers(layers).is_none()
                {
                    return Err(unsupported(format!(
                        "a detached overlay layer (at {point})"
                    )));
                }
                needs.extend(fs::need(point, &r));
                fs_list.push((point.clone(), fs::kind_name(&r), Arc::clone(fs)));
            }
            let shm_fs = Self::capture_shm_fs(&vfs, &fs_list)?;
            (tables, fs_list, shm_fs, names, needs)
        };

        let mut sh = self.shared.lock().unwrap();
        // Nothing stands in the way: bring the tasks to a stop.
        Self::quiesce_tasks(&mut sh)?;
        // The instant the snapshot is of, for every time left and the clock.
        let at = HostInstant::of_snapshot();
        *self.snap.at.lock().unwrap() = Some(at);
        let _at = InstantSet(&self.snap);

        // Slots, made dense: the snapshot's index of each in-use one.
        let live: Vec<&Process> = sh.procs.iter().flatten().collect();
        let mut mm_map: BTreeMap<usize, u32> = BTreeMap::new();
        let mut files_map: BTreeMap<usize, u32> = BTreeMap::new();
        let mut fs_map: BTreeMap<usize, u32> = BTreeMap::new();
        for p in &live {
            let n = mm_map.len() as u32;
            mm_map.entry(p.info.mm).or_insert(n);
            let n = files_map.len() as u32;
            files_map.entry(p.info.files).or_insert(n);
            let n = fs_map.len() as u32;
            fs_map.entry(p.info.fs).or_insert(n);
        }

        // Descriptor tables, and the open file descriptions and pipes they
        // refer to.
        let mut cap = FdCapture::default();
        let mut fd_tables = vec![None; files_map.len()];
        for (&slot, &idx) in &files_map {
            let t = sh.file_tables[slot]
                .as_ref()
                .ok_or_else(|| SnapshotError::Busy("a descriptor table is checked out".into()))?;
            let mut fds = Vec::new();
            for (n, fd, cloexec) in t.entries() {
                let mut f = cap.image(fd)?;
                f.fd = n;
                f.cloexec = cloexec;
                fds.push(f);
            }
            fd_tables[idx as usize] = Some(img::FdTableImage { fds });
        }
        // Area seccomp: the user-notification listeners, with the
        // descriptors queued on their notifications (which refer to more).
        seccomp::capture_tasks(&live, &mut cap)?;
        // Area ipc: the sockets, event descriptors, terminals and queues
        // they refer to (and what's in flight on the sockets).
        // Stop packet delivery while capturing the virtual network. On a
        // migration keep it stopped until the sink has accepted the image,
        // so no packet in the outbound queue can be sent by both machines.
        #[cfg(feature = "tunnel")]
        let tunnel = self.tunnel();
        #[cfg(feature = "tunnel")]
        let link = tunnel.as_ref().map(crate::tunnel::Tunnel::checkpoint);
        let mut ipc_part = MachineImage::default();
        #[cfg(any(unix, nixvm_linux))]
        let handoff = opts.handoff.is_some();
        #[cfg(not(any(unix, nixvm_linux)))]
        let handoff = false;
        #[cfg(any(unix, nixvm_linux))]
        let mut sockets = if handoff {
            // No old helper may consume stdin or duplicate output after
            // the new process starts using the same stdio descriptions.
            if self.host_out.busy() {
                return Err(SnapshotError::Busy("host output is still draining".into()));
            }
            self.stdin.quiesce().map_err(SnapshotError::Io)?;
            self.net.lock().unwrap().handoff_fds()?
        } else {
            Vec::new()
        };
        let shm_frames =
            ipc::capture(self, &sh, &mut cap, &names, &mm_map, &mut ipc_part, handoff)?;
        inotify::capture(self, &cap.inotify, &names, &mut ipc_part)?;
        #[cfg(feature = "tunnel")]
        let migrating = link.filter(|_| stop_request == Some(true));
        let sessions = self.attached.image(|index| cap.pipe(index))?;
        // A FIFO open waiting for its other end holds its pipe too.
        for p in &live {
            if let Some(w) = p.info.fifo_wait {
                cap.pipe(w.pipe);
            }
        }
        let services = graphics::services(self, &mut cap)?;
        let FdCapture {
            ofds,
            ofd_ids,
            dir_opens,
            graphics,
            pipe_map,
            seccomp: listeners,
            sound: sound_files,
            ..
        } = cap;
        let listeners = listeners.finish()?;
        let pipes = {
            let table = self.pipes.lock().unwrap();
            let mut out = vec![None; pipe_map.len()];
            for (&i, &idx) in &pipe_map {
                let p = &table[i];
                out[idx as usize] = Some(img::PipeImage {
                    buf: Bytes(p.buf.iter().copied().collect()),
                    read_nonblock: p.read_nonblock,
                    write_nonblock: p.write_nonblock,
                    capacity: p.capacity as u64,
                    writes: p.writes,
                    readers: p.readers as u64,
                    writers: p.writers as u64,
                    fifo: p.fifo.map(|n| names.node(n)).transpose()?,
                    read_opens: p.read_opens,
                    write_opens: p.write_opens,
                });
            }
            out
        };
        let mut fs_contexts = vec![None; fs_map.len()];
        for (&slot, &idx) in &fs_map {
            let c = sh.cwd_tables[slot]
                .as_ref()
                .ok_or_else(|| SnapshotError::Busy("a filesystem context is checked out".into()))?;
            fs_contexts[idx as usize] = Some(img::FsCtxImage {
                cwd: c.cwd.to_string(),
                umask: c.umask,
                root: c.root.to_string(),
                gone: c.cwd.removed().map_or_else(Vec::new, |a| {
                    vec![a.dev, a.inode, a.mode.into(), a.uid.into(), a.gid.into()]
                }),
                covered: c.cwd.covered().map(|p| p.to_string()).unwrap_or_default(),
            });
        }

        // The files and memory areas' state.
        let holder = |id: usize| {
            let file = ofd_ids.get(&id).map(|&i| fcntl::Holder::File(i));
            file.or_else(|| dir_opens.get(&id).map(|&i| fcntl::Holder::Dir(i)))
        };
        let files_img = self.capture_files(&sh, &files_map, holder, &tables.filesystems)?;
        let mut mem_cap = self.capture_memory(&sh, &mm_map, shm_fs)?;
        let video = graphics::capture(self, services, graphics, &mut mem_cap)?;
        let sound_img = sound::capture(self, &sound_files, &mut mem_cap)?;

        // Shared signal-handler tables and limit sets, by identity.
        let mut sighands: Vec<(SigHand, img::SigHandImage)> = Vec::new();
        let mut rlimits: Vec<(RLimits, img::RLimitsImage)> = Vec::new();
        let now_unix = at.wall_ns;
        let mut tasks = Vec::new();
        let mut summaries = Vec::new();
        for p in &live {
            let i = &p.info;
            let sighand =
                if let Some(n) = sighands.iter().position(|(h, _)| h.same_table(&i.handlers)) {
                    n
                } else {
                    let actions = (1..super::NSIG_SLOTS)
                        .filter_map(|sig| {
                            let a = i.handlers.get(sig);
                            (a != SigAction::default()).then_some(img::SigActionImage {
                                sig: sig as u32,
                                handler: a.handler,
                                flags: a.flags,
                                restorer: a.restorer,
                                mask: a.mask,
                            })
                        })
                        .collect();
                    sighands.push((i.handlers.clone(), img::SigHandImage { actions }));
                    sighands.len() - 1
                };
            let rlim = rlimit_index(&mut rlimits, &i.rlimits);
            let mut queued: Vec<img::QueuedSigImage> = i
                .queued_siginfo
                .iter()
                .enumerate()
                .filter_map(|(sig, q)| q.as_ref().map(|q| queued_image(sig as u32, q)))
                .collect();
            for (&sig, q) in &i.rt_queue {
                queued.extend(q.iter().map(|q| queued_image(sig, q)));
            }
            let (state, code, signaled) = match i.run {
                RunState::Running => ("running", 0, false),
                RunState::Stopped(s) => ("stopped", s, false),
                RunState::Zombie(ExitCause::Exited(c)) => ("zombie", c, false),
                RunState::Zombie(ExitCause::Signaled(s)) => ("zombie", s, true),
                // In a ptrace stop (`TaskExtraImage::ptrace` says which).
                RunState::Traced => ("traced", 0, false),
            };
            let zombie = state == "zombie";
            let cpu = if zombie {
                CpuImage::default()
            } else {
                cpu_image(self.arch, p.vcpu.as_deref().expect("checked"), i.fs_base)
            };
            // A `FUTEX_WAIT` on a word of its own address space; any other
            // futex wait is in the task state (area futex).
            let futex = match i.futex_wait {
                Some(super::futex::FutexKey::Private(mm, addr)) if mm == i.mm && !i.futex_pi => {
                    Some((addr, i.futex_bitset))
                }
                _ => None,
            };
            let (nr, args, sp, ret) = i.last_syscall;
            let (exe, exe_at) = self.exe_saved(i);
            tasks.push(img::TaskImage {
                pid: i.pid,
                tgid: i.tgid,
                ppid: i.ppid,
                is_thread: i.is_thread,
                exit_signal: u32::from(i.exit_signal),
                mm: mm_map[&i.mm],
                files: files_map[&i.files],
                fs: fs_map[&i.fs],
                clear_child_tid: i.clear_child_tid,
                run: img::RunImage {
                    state: state.into(),
                    code,
                    signaled,
                    continued: i.continued,
                    stop_reported: i.stop_reported,
                },
                creds: {
                    let c = &i.creds;
                    vec![
                        c.ruid, c.euid, c.suid, c.fsuid, c.rgid, c.egid, c.sgid, c.fsgid,
                    ]
                },
                groups: i.groups.clone(),
                sighand: sighand as u32,
                blocked: i.blocked,
                pending: i.pending,
                queued,
                altstack: vec![i.altstack.0, i.altstack.1, i.altstack.2],
                rlimits: rlim as u32,
                pgid: i.pgid,
                sid: i.sid,
                sched: vec![i.sched_policy, i.sched_priority, i.nice],
                oom_score_adj: i.oom_score_adj.load(std::sync::atomic::Ordering::Relaxed),
                affinity: i.affinity,
                comm: i.comm.clone(),
                exe,
                exe_at,
                cmdline: Bytes(i.cmdline.clone()),
                auxv: Bytes(i.auxv.clone()),
                // x86-64's as the CPU has it (the program may have written
                // it since the kernel did).
                fs_base: cpu.fs_base.unwrap_or(i.fs_base),
                robust_list: i.robust_list,
                rseq: i.rseq.map(|(a, l, s)| vec![a, u64::from(l), u64::from(s)]),
                restart: img::RestartImage {
                    timeout_left_ns: i.wake_deadline.map(|d| d.saturating_sub(now_unix) as u64),
                    io_progress: i.io_progress,
                    futex,
                    futex_woken: i.futex_woken,
                    retry_pc: i.retry_pc,
                    fifo_wait: i.fifo_wait.map(|w| img::FifoWaitImage {
                        pipe: pipe_map[&w.pipe],
                        write: w.write,
                        seen: w.seen,
                    }),
                },
                cpu,
                cpu_ns: i.cpu_ns,
                child_cpu_ns: i.child_cpu_ns,
                alarm: i.alarm_deadline.map(|d| {
                    (
                        d.saturating_sub(now_unix).max(1) as u64,
                        i.alarm_interval_ns as u64,
                    )
                }),
                personality: i.personality,
                dumpable: i.dumpable,
                pdeathsig: i.pdeathsig,
                no_new_privs: i.no_new_privs,
                caps: {
                    let c = &i.caps;
                    vec![
                        c.effective,
                        c.permitted,
                        c.inheritable,
                        c.bounding,
                        c.ambient,
                        u64::from(c.securebits),
                    ]
                },
                sigtramp: i.sigtramp,
                stack_limit: i.stack_limit,
                mmap_floor: i.mmap_floor,
                umask: i.umask,
                last_syscall: [
                    nr, args[0], args[1], args[2], args[3], args[4], args[5], sp, ret,
                ]
                .to_vec(),
            });
            // For inspection.
            let cwd = sh.cwd_tables[i.fs]
                .as_ref()
                .map(|c| c.cwd.to_string())
                .unwrap_or_default();
            let fds = sh.file_tables[i.files]
                .as_ref()
                .map(|t| t.entries().map(|(n, fd, _)| (n, describe_fd(fd))).collect())
                .unwrap_or_default();
            let doing = if zombie {
                "zombie".to_string()
            } else if state == "stopped" || state == "traced" {
                state.to_string()
            } else if i.blocked_step {
                format!("in {:?}", crate::abi::arch::decode(self.arch, nr))
            } else {
                "running".to_string()
            };
            summaries.push(img::TaskSummary {
                pid: i.pid,
                tgid: i.tgid,
                ppid: i.ppid,
                comm: i.comm.clone(),
                cmdline: i
                    .cmdline
                    .split(|&b| b == 0)
                    .filter(|a| !a.is_empty())
                    .map(|a| String::from_utf8_lossy(a).into_owned())
                    .collect(),
                exe: self.open_name(&i.exe_path()),
                cwd,
                state: doing,
                fds,
            });
        }
        let futexes = futex::capture(&sh, &mm_map)?;
        let task_state =
            self.task_state_image(&live, now_unix, &mut rlimits, futexes, listeners)?;
        let ns_img = self.capture_ns(&sh, &live, &tables);
        let mut spaces_out = vec![None; mm_map.len()];
        let mut space_arcs = vec![None; mm_map.len()];
        let mut mem_bytes = 0;
        for (&slot, &idx) in &mm_map {
            let mem = sh.spaces[slot].lock().unwrap();
            mem_bytes = mem.phys_len();
            let runs = mem.snapshot_runs().map_err(unsupported)?;
            let a = &sh.mmap_areas[slot];
            let (arm32, sigpage) = arm::space_marks(&mem);
            spaces_out[idx as usize] = Some(img::SpaceImage {
                regions: runs
                    .iter()
                    .map(|r| img::RegionImage {
                        start: r.start,
                        end: r.end,
                        prot: u32::from(r.prot.0),
                        file_backed: r.file_backed,
                    })
                    .collect(),
                heap: vec![mem.heap.start, mem.heap.brk, mem.heap.limit],
                arena: img::ArenaImage {
                    cursor: a.cursor,
                    floor: a.floor,
                    free: a.free.clone(),
                    top: a.top,
                },
                arm32,
                sigpage,
                vdso: Bytes(if self.arch == Arch::X86_64 {
                    mem.vdso_image()
                } else {
                    Vec::new()
                }),
                ia32: mem.ia32(),
                vdso32: mem.vdso32().unwrap_or(0),
                ldt: mem.ldt().to_vec(),
            });
            space_arcs[idx as usize] = Some((Arc::clone(&sh.spaces[slot]), runs));
        }
        let machine = MachineImage {
            inotify_unlinked: ipc_part.inotify_unlinked,
            inotify_limits: ipc_part.inotify_limits,
            inotifies: ipc_part.inotifies,
            eventfds: ipc_part.eventfds,
            timerfds: ipc_part.timerfds,
            signalfds: ipc_part.signalfds,
            pidfds: ipc_part.pidfds,
            epolls: ipc_part.epolls,
            fifo_opens: ipc_part.fifo_opens,
            ptys: ipc_part.ptys,
            mqueues: ipc_part.mqueues,
            sysv: ipc_part.sysv,
            // Older readers cannot service the extra host pipe or PTY ends.
            compat: if sessions.is_empty() {
                1
            } else {
                img::MACHINE_COMPAT
            },
            sessions,
            device_cgroups: ns::device_cgroups(ns_img.as_ref()).collect(),
            tasks,
            spaces: spaces_out,
            fd_tables,
            fs_contexts,
            ofds,
            pipes,
            // Namespace 0's (all of them, for an older reader, when there's
            // no other: then `NsImage::mounts` holds every namespace's).
            mounts: tables
                .mounts
                .iter()
                .filter(|m| m.ns == 0)
                .map(|m| img::MountImage {
                    point: m.point.clone(),
                    fs: m.fs as u32,
                })
                .collect(),
            next_pid: sh.next_pid,
            sighands: sighands.into_iter().map(|(_, i)| i).collect(),
            rlimits: rlimits.into_iter().map(|(_, i)| i).collect(),
            memfd_seq: sh.memfd_seq,
            stdin_closed: sh.stdin_closed,
            filesystems: fs_list.len() as u32,
            pids_wrapped: sh.pids_wrapped,
            uts: sh
                .uts_namespaces
                .get(&0)
                .map(|u| (u.hostname.clone(), u.domainname.clone())),
            net: ipc_part.net,
            time_used: self.time_used(),
            // The guest's input it hadn't taken yet: read from the host's
            // stdin, or fed to the interactive terminal (one or the other
            // holds any: `Kernel::set_interactive`).
            stdin_unread: Bytes(
                self.stdin
                    .unread()
                    .into_iter()
                    .chain(sh.stdin_buf.iter().copied())
                    .collect(),
            ),
            exec_env: self.exec_env.clone(),
            // A machine that goes on after the snapshot of a process's
            // failure hands what it wrote to the host itself: the snapshot
            // has none of it, where the restored machine wrote a second
            // time what the host had not taken yet.
            out_unwritten: if opts.failure.is_some() && stop_request != Some(true) {
                Vec::new()
            } else {
                self.host_out
                    .unwritten()
                    .into_iter()
                    .map(|(s, b)| (s as u32 + 1, Bytes(b)))
                    .collect()
            },
            out_nonblock: u32::from(self.host_out.nonblock(0))
                | u32::from(self.host_out.nonblock(1)) << 1,
        };
        drop(sh);

        let pool = space_arcs
            .iter()
            .flatten()
            .next()
            .map(|(s, _)| Arc::clone(s));
        #[cfg(any(unix, nixvm_linux))]
        let backing = if handoff && let Some(pool) = &pool {
            let mem = pool.lock().unwrap();
            mem.shared_fd()
                .map(|fd| fd.try_clone_to_owned().map(|fd| (fd, mem.ram_id())))
                .transpose()
                .map_err(SnapshotError::Io)?
        } else {
            None
        };
        #[cfg(any(unix, nixvm_linux))]
        let ram_id = backing.as_ref().map(|(_, id)| *id);
        #[cfg(not(any(unix, nixvm_linux)))]
        let ram_id = None;
        let shared = ram_id.is_some();
        #[cfg(any(unix, nixvm_linux))]
        let tmpfs_id = if handoff {
            let vfs = self.vfs.lock().unwrap();
            if let Some(fd) = vfs.tmpfs_fd() {
                sockets.push(fd.try_clone_to_owned().map_err(SnapshotError::Io)?);
            }
            vfs.tmpfs_id()
        } else {
            None
        };
        #[cfg(not(any(unix, nixvm_linux)))]
        let tmpfs_id: Option<u128> = None;

        // Which pages to write, each once.
        let plan = {
            let guards: Vec<_> = space_arcs
                .iter()
                .enumerate()
                .filter_map(|(i, e)| {
                    e.as_ref()
                        .map(|(s, runs)| (i as u32, s.lock().unwrap(), runs))
                })
                .collect();
            let spaces: Vec<(u32, &GuestMemory, &[SnapshotRun])> = guards
                .iter()
                .map(|(i, g, runs)| (*i, &**g, runs.as_slice()))
                .collect();
            memory::plan_pages(&spaces, shared)
        };
        let mut frames = Vec::new();
        if shared {
            frames = ram::private_runs(&plan);
            memory::capture_objects(&mem_cap, &mut frames)?;
            ipc::capture_segments(&shm_frames, &mut frames)?;
        }

        // Roll persistent volumes only after every refusal above. A disk
        // checkpoint remains valid even if writing the VM stream then fails.
        #[cfg(all(feature = "fstool", not(target_arch = "wasm32")))]
        let (needs, mut checkpoints) = {
            let mut needs = needs;
            let mut checkpoints = BTreeMap::new();
            for (i, (point, kind, mount)) in fs_list.iter().enumerate() {
                if kind == "qcow2" {
                    let mut g = mount.lock().unwrap();
                    let disk = fs::checkpoint(g.as_mut(), opts.image_digests)?;
                    needs.extend(disk.layers.iter().map(|layer| img::NeedSummary {
                        point: point.clone(),
                        kind: "qcow2".into(),
                        what: fs::describe(layer),
                    }));
                    checkpoints.insert(i, disk);
                }
            }
            (needs, checkpoints)
        };

        let manifest = Manifest {
            compat: img::MANIFEST_COMPAT,
            writer: format!("nixvm {}", env!("CARGO_PKG_VERSION")),
            created_ns: crate::clock::now_unix().as_nanos() as u64,
            arch: arch_name(self.arch).into(),
            backend: self.backend_name.into(),
            ncpus: self.resources.cpus() as u32,
            mem_bytes,
            max_cpus: self.resources.max_cpus() as u32,
            memory: self.resources.memory(),
            max_memory: self.resources.max_memory(),
            cpu: cpu_id_image(&self.guest_cpu),
            clock: img::ClockImage {
                // The machine's, which a restore carries on from.
                monotonic_ns: self.mono.at(at.mono).as_nanos() as u64,
                realtime_ns: now_unix as u64,
            },
            tasks: summaries,
            mounts: fs_list
                .iter()
                .map(|(point, kind, _)| img::MountSummary {
                    point: point.clone(),
                    fs_type: kind.clone(),
                })
                .collect(),
            vdso_digest: vdso_digest(self.arch),
            reason: opts.reason.clone(),
            exit_code: opts
                .reason
                .strip_prefix("exit ")
                .and_then(|c| c.parse().ok()),
            digest: opts.digest,
            fault_addr: opts.fault.map(|f| f.0),
            fault_pc: opts.fault.map(|f| f.1),
            failure: opts.failure.clone(),
            resident_bytes: if shared {
                ram::resident_bytes(&frames)
            } else {
                (plan.pages()
                    + mem_cap.resident_pages()
                    + shm_frames.iter().map(|(_, f)| f.len() as u64).sum::<u64>())
                    * PAGE_SIZE
            },
            needs,
        };

        // Now write it all, streaming the bulk.
        #[cfg(any(unix, nixvm_linux))]
        if let Some(h) = &opts.handoff {
            match backing {
                Some((fd, _)) => h.begin_shared(sockets, fd),
                None => h.begin(sockets),
            }
            .map_err(SnapshotError::Io)?;
        }
        let mut out = SnapshotWriter::with_digest(w, opts.compression, opts.digest)?;
        out.record(kind::MANIFEST, true, &manifest)?;
        // Ordinary restores, including older readers, must reject a
        // snapshot whose sockets travel outside the byte stream.
        if handoff {
            // (Read before the record is put together: a lock taken inside
            // it is held to its end.)
            let (paused, procs) = {
                let st = self.snap.state.lock().unwrap();
                let procs = st
                    .procs
                    .as_ref()
                    .map_or_else(|| st.procs_before.clone(), ProcSnaps::carried);
                (st.paused, procs)
            };
            let state = img::HandoffImage {
                compat: if tmpfs_id.is_some() {
                    3
                } else if shared {
                    2
                } else {
                    1
                },
                tmpfs_id,
                ram_id,
                paused,
                cpu_ns: self.total_cpu_ns.load(std::sync::atomic::Ordering::Relaxed),
                elapsed_ns: self.started_at.lock().unwrap().map(|start| {
                    self.prior_wall
                        .saturating_add(crate::clock::now_monotonic().saturating_sub(start))
                        .as_nanos() as u64
                }),
                disk_bytes: self.disk_quota.used(),
                process_snapshots: procs.asked,
                process_failures_skipped: procs.skipped,
                process_snapshots_taken_of: procs.released,
            };
            out.record(kind::HANDOFF, true, &state)?;
            for run in frames {
                out.record(kind::FRAME_RUN, true, &run)?;
            }
        }
        out.record(kind::MACHINE, true, &machine)?;
        if let Some(ts) = &task_state {
            out.record(kind::TASK_STATE, true, ts)?;
        }
        if let Some(n) = &ns_img {
            out.record(kind::NAMESPACES, true, n)?;
        }
        if let Some(state) = &video {
            out.record(kind::GRAPHICS, true, state)?;
        }
        if let Some(state) = &sound_img {
            out.record(kind::SOUND, true, state)?;
        }
        for (index, (point, kind_name, fs)) in fs_list.iter().enumerate() {
            let g = fs.lock().unwrap();
            let mut tree = img::FsTree {
                compat: img::FS_COMPAT,
                index: index as u32,
                kind: kind_name.clone(),
                ..img::FsTree::default()
            };
            match g.snapshot_ref() {
                Some(SnapRef::Tmpfs(t)) => {
                    write_tmpfs(&mut out, tree, t, point, tmpfs_id.is_some())?;
                }
                Some(SnapRef::Overlay { lower, upper }) => {
                    tree.host_id = host_id(&lower);
                    tree.host_path = lower.to_string_lossy().into_owned();
                    tree.read_only = true;
                    write_tmpfs(&mut out, tree, upper, point, tmpfs_id.is_some())?;
                }
                Some(SnapRef::Host { root, read_only }) => {
                    tree.host_id = host_id(&root);
                    tree.host_path = root.to_string_lossy().into_owned();
                    tree.read_only = read_only;
                    out.record(kind::FS_TREE, true, &tree)?;
                }
                Some(SnapRef::HostProtected {
                    root,
                    read_only,
                    protected,
                }) => {
                    tree.host_id = host_id(&root);
                    tree.host_path = root.to_string_lossy().into_owned();
                    tree.read_only = read_only;
                    tree.protected = protected;
                    out.record(kind::FS_TREE, true, &tree)?;
                }
                Some(SnapRef::Synthetic(_)) => out.record(kind::FS_TREE, true, &tree)?,
                Some(SnapRef::DevTmpfs { extra }) => {
                    tree.dev_nodes = extra
                        .into_iter()
                        .map(|(path, inode, rdev)| img::DevNodeImage { path, inode, rdev })
                        .collect();
                    out.record(kind::FS_TREE, true, &tree)?;
                }
                Some(SnapRef::Namespace { kind, id }) => {
                    tree.namespace = Some((kind.into(), id));
                    out.record(kind::FS_TREE, true, &tree)?;
                }
                Some(SnapRef::Cgroup { root }) => {
                    tree.cgroup_root = Some(root);
                    out.record(kind::FS_TREE, true, &tree)?;
                }
                #[cfg(all(feature = "fstool", not(target_arch = "wasm32")))]
                Some(SnapRef::Qcow2 { .. }) => {
                    tree.qcow2 = checkpoints.remove(&index);
                    out.record(kind::FS_TREE, true, &tree)?;
                }
                Some(SnapRef::Source(src)) => {
                    tree.source = Some(fs::source_image_digested(&src, opts.image_digests));
                    out.record(kind::FS_TREE, true, &tree)?;
                }
                Some(SnapRef::OverlayOf { lower, upper }) => {
                    tree.source = Some(fs::source_image_digested(&lower, opts.image_digests));
                    tree.read_only = true;
                    write_tmpfs(&mut out, tree, upper, point, tmpfs_id.is_some())?;
                }
                Some(SnapRef::GuestOverlay { layers, read_only }) => {
                    tree.guest_layers = tables
                        .overlay_layers(layers)
                        .ok_or_else(|| unsupported("a detached overlay layer"))?;
                    tree.read_only = read_only;
                    out.record(kind::FS_TREE, true, &tree)?;
                }
                Some(SnapRef::Persistent { lower, upper }) => {
                    tree.host_id = host_id(&upper);
                    tree.host_path = upper.to_string_lossy().into_owned();
                    tree.source = Some(fs::source_image_digested(&lower, opts.image_digests));
                    out.record(kind::FS_TREE, true, &tree)?;
                }
                _ => return Err(unsupported(format!("the filesystem at {point}"))),
            }
        }
        Self::write_memory(&mut out, &mem_cap, shared)?;
        if let Some(f) = &files_img {
            out.record(kind::FILES, true, f)?;
        }
        if !shared {
            for (idx, entry) in space_arcs.into_iter().enumerate() {
                let Some((space, _)) = entry else {
                    continue;
                };
                let mem = space.lock().unwrap();
                memory::write_planned_pages(&mut out, &plan, idx as u32, &mem)?;
            }
        }
        memory::write_page_refs(&mut out, &plan)?;
        if !shared && let Some(pool) = pool {
            ipc::write_shm_pages(&mut out, &shm_frames, &pool.lock().unwrap())?;
        }
        let sink = out.finish()?;
        if stop_request.is_some() {
            sink.flush().map_err(SnapshotError::Io)?;
        }
        #[cfg(any(unix, nixvm_linux))]
        if let Some(h) = &opts.handoff {
            h.commit().map_err(SnapshotError::Io)?;
            // The resize lock is still held. Retire the old pool before
            // a pending shrink could discard frames the successor owns.
            self.resources.detach();
        }
        #[cfg(feature = "tunnel")]
        if let Some(link) = migrating {
            link.retire();
        }
        Ok(())
    }

    /// Run a restored machine: the scheduler drives its tasks until PID 1
    /// exits, as [`Kernel::run`] does a new one's. Returns PID 1's exit code.
    pub fn resume(&mut self) -> Result<i32, VcpuError> {
        self.resume_ready(|| {})
    }

    /// Ready a restored machine for the incremental driver, as
    /// [`Kernel::boot`] does a new one: call it once (in place of
    /// [`Kernel::resume`]), then [`Kernel::pump`] it, feeding its terminal
    /// in between ([`Kernel::set_interactive`], [`Kernel::feed_stdin`]).
    /// The pump runs one task at a time: restore the machine with one CPU.
    pub fn boot_restored(&mut self) {
        self.resume_prepare();
    }

    /// What a restored machine needs before any of its tasks runs.
    fn resume_prepare(&mut self) {
        #[cfg(any(unix, nixvm_linux))]
        self.vfs.lock().unwrap().publish_tmpfs();
        if let Some(devs) = self.console_devices() {
            devs.input.resume_input();
        }
        let pool = self.shared.get_mut().unwrap().spaces.first().map(|s| {
            let m = s.lock().unwrap();
            // The receiver reaches resume only after the source commits.
            // Apply its private setup writes before any backend runs.
            #[cfg(any(unix, nixvm_linux))]
            m.publish_shared();
            (m.allocator(), m.phys_arc())
        });
        if let Some((fa, phys)) = pool {
            self.resources.attach(&fa, &phys);
        }
    }

    pub(crate) fn resume_ready(&mut self, published: impl FnOnce()) -> Result<i32, VcpuError> {
        self.resume_prepare();
        let smp = self.resources.max_cpus() > 1;
        // What the host hadn't taken of the guest's output before the
        // snapshot goes out first, to the stdout and stderr given since.
        self.host_out.release();
        published();
        let code = if smp {
            self.schedule_smp()
        } else {
            self.schedule_serial()
        };
        self.resources.detach();
        self.run_over(&code);
        super::stats::report(self.arch);
        code
    }

    /// Build a machine from the snapshot `r` holds (see [`RestoreOptions`]).
    #[allow(clippy::too_many_lines)]
    pub fn restore(r: impl Read, mut opts: RestoreOptions) -> Result<Restored, SnapshotError> {
        let src_opts = fs::SourceOpts::of(&mut opts);
        #[cfg_attr(not(feature = "tunnel"), allow(unused_variables))]
        let reset_connections = opts.connections == Connections::Reset;
        #[cfg(any(unix, nixvm_linux))]
        let local = opts.handoff.is_some();
        #[cfg(not(any(unix, nixvm_linux)))]
        let local = false;
        let mut reader = container::Reader::new(r)?;
        let mut next = || -> Result<container::Chunk, SnapshotError> {
            loop {
                let c = reader
                    .next_chunk()?
                    .ok_or_else(|| corrupt("it ends early"))?;
                if (local && matches!(c.kind, kind::HANDOFF | kind::FRAME_RUN | kind::FILE_SLOTS))
                    || matches!(
                        c.kind,
                        kind::MANIFEST
                            | kind::MACHINE
                            | kind::TASK_STATE
                            | kind::NAMESPACES
                            | kind::GRAPHICS
                            | kind::SOUND
                            | kind::FS_TREE
                            | kind::FILE_DATA
                            | kind::PAGES
                            | kind::MEMORY
                            | kind::OBJ_PAGES
                            | kind::PAGE_REFS
                            | kind::FILES
                            | kind::SYSV_SHM_PAGES
                            | kind::END
                    )
                {
                    return Ok(c);
                }
                if c.critical {
                    return Err(SnapshotError::Incompatible(format!(
                        "it holds state of a kind this nixvm doesn't know (chunk {})",
                        c.kind
                    )));
                }
            }
        };
        let c = next()?;
        if c.kind != kind::MANIFEST {
            return Err(corrupt("it doesn't start with a manifest"));
        }
        let manifest: Manifest =
            decode_compat(&c.data, "manifest", img::MANIFEST_COMPAT, |m: &Manifest| {
                m.compat
            })?;
        let arch = match manifest.arch.as_str() {
            "x86_64" => Arch::X86_64,
            "aarch64" => Arch::Aarch64,
            other => {
                return Err(SnapshotError::Incompatible(format!(
                    "a guest of architecture {other}"
                )));
            }
        };
        #[cfg(any(unix, nixvm_linux))]
        let mut endpoints = opts.handoff;
        #[cfg(any(unix, nixvm_linux))]
        let handoff = if endpoints.is_some() {
            let c = next()?;
            if c.kind != kind::HANDOFF || !c.critical || !manifest.digest {
                return Err(corrupt("expected a local handoff with a digest"));
            }
            Some(decode_compat(
                &c.data,
                "handoff",
                3,
                |h: &img::HandoffImage| h.compat,
            )?)
        } else {
            None
        };
        #[cfg(any(unix, nixvm_linux))]
        let backing = if let Some(state) = &handoff
            && state.ram_id.is_some()
        {
            let fd = endpoints
                .as_mut()
                .and_then(Vec::pop)
                .ok_or_else(|| corrupt("missing shared RAM descriptor"))?;
            if state.compat < 2 {
                return Err(corrupt("invalid shared RAM handoff version"));
            }
            Some(fd)
        } else {
            None
        };
        #[cfg(any(unix, nixvm_linux))]
        let tmp_pool = if let Some(state) = &handoff
            && let Some(id) = state.tmpfs_id
        {
            if state.compat != 3 {
                return Err(corrupt("invalid shared tmpfs handoff version"));
            }
            let fd = endpoints
                .as_mut()
                .and_then(Vec::pop)
                .ok_or_else(|| corrupt("missing shared tmpfs descriptor"))?;
            let pool = crate::fs::TmpPool::stage(fd).map_err(SnapshotError::Io)?;
            if pool.id() != id {
                return Err(corrupt("wrong shared tmpfs descriptor"));
            }
            Some(pool)
        } else {
            None
        };
        #[cfg(any(unix, nixvm_linux))]
        let shared = backing.is_some();
        #[cfg(not(any(unix, nixvm_linux)))]
        let shared = false;
        let mut frames = Vec::new();
        let mut c = next()?;
        if shared {
            while c.kind == kind::FRAME_RUN {
                if !c.critical {
                    return Err(corrupt("non-critical shared RAM frame run"));
                }
                let run = rec::from_slice(&c.data)?;
                ram::validate(&run)?;
                frames.push(run);
                c = next()?;
            }
            if ram::resident_bytes(&frames) != manifest.resident_bytes {
                return Err(corrupt("wrong shared RAM frame count"));
            }
        }
        if c.kind != kind::MACHINE {
            return Err(corrupt("no machine state after the manifest"));
        }
        let machine: MachineImage = decode_compat(
            &c.data,
            "machine state",
            img::MACHINE_COMPAT,
            |m: &MachineImage| m.compat,
        )?;
        // A 32-bit ARM task needs a backend that runs AArch32 code.
        let aarch32 = machine.tasks.iter().any(|t| arm::is_aarch32(&t.cpu));
        let backend = match opts.backend {
            Some(b) => b,
            None => crate::vcpu::select_for(arch, aarch32).map_err(|e| {
                SnapshotError::Incompatible(format!("no backend for its guest: {e}"))
            })?,
        };
        if backend.guest_arch() != arch {
            return Err(SnapshotError::Incompatible(format!(
                "a {} guest on a {} backend",
                manifest.arch,
                arch_name(backend.guest_arch())
            )));
        }
        let cpu = backend.guest_cpu();
        let missing = missing_cpu_features(arch, &manifest.cpu, &cpu_id_image(&cpu));
        if !missing.is_empty() && !opts.force {
            return Err(SnapshotError::Incompatible(format!(
                "the guest could see CPU features the {} backend lacks: {} (restore with force; \
                 a guest booted with NIXVM_CPU=baseline restores anywhere)",
                backend.name(),
                missing.join(", ")
            )));
        }

        // The vDSO the guest holds pointers into: carried in the snapshot
        // (mapped for the restored processes below), or, in an older one,
        // named by its digest, which must then be this nixvm's.
        let carried =
            |s: &Option<img::SpaceImage>| s.as_ref().is_some_and(|s| !s.vdso.0.is_empty());
        if arch == Arch::X86_64
            && !machine.spaces.iter().all(carried)
            && manifest.vdso_digest != vdso_digest(arch)
        {
            return Err(SnapshotError::Incompatible(
                "it was taken with a different vDSO than this nixvm's, which the guest holds pointers into"
                    .into(),
            ));
        }
        // Its CPUs and memory: as it had them, or as asked; the most they
        // can be changed to while it runs is what it had room for, or what's
        // asked if more.
        let ncpus = opts.ncpus.unwrap_or(manifest.ncpus as usize).clamp(1, 256);
        let max_cpus = (manifest.max_cpus as usize).max(manifest.ncpus as usize);
        let ram = opts
            .mem_bytes
            .unwrap_or(if manifest.memory != 0 {
                manifest.memory
            } else {
                manifest.mem_bytes
            })
            .max(16 << 20);
        // (What the manifest says is only a number: more than a guest may
        // be given on this machine is refused here, before anything is
        // sized by it, and the room to grow it asks for is no more than
        // that either.)
        let ceiling = crate::limits::guest_memory_ceiling();
        if opts.mem_bytes.is_none() && ram > ceiling {
            return Err(SnapshotError::Incompatible(format!(
                "it had {} MiB of guest memory, more than the {} MiB a guest may be given on this machine (restore it with less, or set NIXVM_LIMIT_GUEST_MEMORY)",
                ram >> 20,
                ceiling >> 20
            )));
        }
        let resources = crate::resources::Resources::new(ncpus, ram)
            .with_max_cpus(max_cpus.max(ncpus))
            .with_max_memory(manifest.max_memory.min(ceiling).max(ram));
        let egress = if opts.loopback_only && opts.egress.is_none() {
            None
        } else {
            Self::restore_egress(&machine, opts.egress, opts.force)?
        };

        // The filesystems, then the mount table over them.
        // (By index as their chunks come: the count is only a number until
        // every one of them has been read.)
        let nfs = machine.filesystems as usize;
        let mut found: BTreeMap<u32, img::FsTree> = BTreeMap::new();
        let mut tmpfs: BTreeMap<u32, crate::fs::TmpFs> = BTreeMap::new();
        // Each filesystem's tree comes whole before its files' data.
        let in_memory = |t: &img::FsTree| fs::in_memory(&t.kind);
        // What the filesystems' trees and files' data come to in memory,
        // all told, held to the most a guest may be given here: each chunk
        // is bounded, but not how many of them there are.
        let mut fs_room = FsRoom::new(ceiling);
        let mut c = next()?;
        // Timers, seccomp, ptrace (areas core, debug, security), if any.
        let task_state = if c.kind == kind::TASK_STATE {
            let ts: img::TaskStateImage = decode_compat(
                &c.data,
                "task state",
                img::TASK_STATE_COMPAT,
                |t: &img::TaskStateImage| t.compat,
            )?;
            c = next()?;
            Some(ts)
        } else {
            None
        };
        // Namespaces and cgroups (area namespaces), if any.
        let ns_img = if c.kind == kind::NAMESPACES {
            let n: img::NsImage =
                decode_compat(&c.data, "namespaces", img::NS_COMPAT, |n: &img::NsImage| {
                    n.compat
                })?;
            if !machine.device_cgroups.is_empty() && (!c.critical || n.compat < 2) {
                return Err(corrupt("unguarded cgroup device policies"));
            }
            c = next()?;
            Some(n)
        } else {
            None
        };
        if !ns::device_cgroups(ns_img.as_ref()).eq(machine.device_cgroups.iter().copied()) {
            return Err(corrupt("missing or inconsistent cgroup device policies"));
        }
        let video = if c.kind == kind::GRAPHICS {
            let state = decode_compat(
                &c.data,
                "graphics",
                graphics::COMPAT,
                |g: &graphics::Image| g.compat,
            )?;
            c = next()?;
            Some(state)
        } else {
            None
        };
        let sound_img = if c.kind == kind::SOUND {
            let state = decode_compat(
                &c.data,
                "sound card",
                img::SOUND_COMPAT,
                |s: &img::SoundImage| s.compat,
            )?;
            c = next()?;
            Some(state)
        } else {
            None
        };
        while matches!(c.kind, kind::FS_TREE | kind::FILE_DATA | kind::FILE_SLOTS) {
            if c.kind == kind::FS_TREE {
                let t: img::FsTree =
                    decode_compat(&c.data, "filesystem", img::FS_COMPAT, |t: &img::FsTree| {
                        t.compat
                    })?;
                if t.index as usize >= nfs {
                    return Err(corrupt("a filesystem out of range"));
                }
                fs_room.take(
                    (c.data.len() as u64).saturating_add(
                        (t.nodes.len() as u64)
                            .saturating_mul(std::mem::size_of::<img::FsNode>() as u64),
                    ),
                )?;
                match found.entry(t.index) {
                    std::collections::btree_map::Entry::Occupied(mut have) => {
                        have.get_mut().nodes.extend(t.nodes);
                    }
                    std::collections::btree_map::Entry::Vacant(slot) => {
                        slot.insert(t);
                    }
                }
            } else {
                let (index, data, slots) = if c.kind == kind::FILE_SLOTS {
                    if !c.critical {
                        return Err(corrupt("non-critical file slots"));
                    }
                    let d: img::FileSlots = rec::from_slice(&c.data)?;
                    (d.fs, None, Some(d))
                } else {
                    let d: img::FileData = rec::from_slice(&c.data)?;
                    (d.fs, Some(d), None)
                };
                let fs = match tmpfs.entry(index) {
                    std::collections::btree_map::Entry::Occupied(e) => e.into_mut(),
                    std::collections::btree_map::Entry::Vacant(v) => {
                        let t = found
                            .get(&index)
                            .filter(|t| in_memory(t))
                            .ok_or_else(|| corrupt("file data for no tmpfs"))?;
                        v.insert(
                            crate::fs::TmpFs::from_snapshot(&t.nodes, t.next_inode)
                                .map_err(corrupt)?,
                        )
                    }
                };
                if let Some(d) = data {
                    // (A page held for each page or part of one given.)
                    fs_room.take((d.data.0.len() as u64).div_ceil(PAGE_SIZE) * PAGE_SIZE)?;
                    fs.restore_file_data(d.ino, d.offset, &d.data.0)
                        .map_err(corrupt)?;
                }
                #[cfg(any(unix, nixvm_linux))]
                if let Some(d) = slots {
                    tmp_pool
                        .as_ref()
                        .ok_or_else(|| corrupt("file slots without a shared pool"))?
                        .import(fs, d.ino, d.offset, &d.slots)
                        .map_err(corrupt)?;
                }
                #[cfg(not(any(unix, nixvm_linux)))]
                if slots.is_some() {
                    return Err(corrupt("unexpected file slots"));
                }
            }
            c = next()?;
        }
        // Each below the count and no two alike: as many as the count, then,
        // they are all of them.
        if found.len() != nfs {
            return Err(corrupt("a filesystem is missing"));
        }
        let trees: Vec<Option<img::FsTree>> = found.into_values().map(Some).collect();
        // Every tree holds only what its kind does, before anything on the
        // host is looked at.
        fs::check_graph(&trees)?;
        for (i, t) in trees.iter().enumerate() {
            let t = t
                .as_ref()
                .ok_or_else(|| corrupt("a filesystem is missing"))?;
            // A host directory (a bind's, or an overlay's layer) must be the
            // one the snapshot was taken on, by identity: one recorded
            // without it doesn't match either. Forcing the restore
            // (`RestoreOptions::force`) is the one thing that waives it;
            // the same holds for an overlay's or a qcow2 volume's lower
            // layer on the host (`fs::open_sources`).
            if fs::on_host_path(&t.kind) {
                let here = host_id(std::path::Path::new(&t.host_path));
                if here.is_empty() {
                    return Err(SnapshotError::Incompatible(format!(
                        "its host directory {} isn't here",
                        t.host_path
                    )));
                }
                if here != t.host_id && !opts.force {
                    return Err(SnapshotError::Incompatible(format!(
                        "its host directory {} is another one than it was (restore with force)",
                        t.host_path
                    )));
                }
            }
            if in_memory(t) && !tmpfs.contains_key(&(i as u32)) {
                let fs =
                    crate::fs::TmpFs::from_snapshot(&t.nodes, t.next_inode).map_err(corrupt)?;
                tmpfs.insert(i as u32, fs);
            }
        }
        // What's mounted by reference (images, packages, URLs), each
        // checked to be what it was.
        let mut sources = fs::open_sources(&trees, &src_opts)?;
        // The memory area's state, which the shared-memory filesystems are
        // part of.
        let mem_img: Option<img::MemoryImage> = if c.kind == kind::MEMORY {
            let m = decode_compat(
                &c.data,
                "memory state",
                img::MEMORY_COMPAT,
                |m: &img::MemoryImage| m.compat,
            )?;
            c = next()?;
            Some(m)
        } else {
            None
        };
        let cgroups = crate::fs::CgroupTree::shared();
        let last_ns_id = ns_img.as_ref().map_or(0, |n| n.next_ns_id);
        let mut mounts = MountTable::new();
        let mut nodes = crate::fs::devnodes::DevNodes::default();
        // Every namespace's mounts (area namespaces), else namespace 0's.
        let ns_mounts: Vec<(u32, &str)> = match ns_img.as_ref().filter(|n| !n.mounts.is_empty()) {
            Some(n) => n.mounts.iter().map(|m| (m.fs, m.point.as_str())).collect(),
            None => machine
                .mounts
                .iter()
                .map(|m| (m.fs, m.point.as_str()))
                .collect(),
        };
        // Each filesystem once, made where it's first mounted.
        let mut made: Vec<Option<Box<dyn crate::fs::MountFs>>> = (0..nfs).map(|_| None).collect();
        let mut overlays = Vec::new();
        let mut seen = vec![false; nfs];
        for &(index, point) in &ns_mounts {
            let slot = seen
                .get_mut(index as usize)
                .ok_or_else(|| corrupt("a mount of no filesystem"))?;
            if std::mem::replace(slot, true) {
                continue;
            }
            let m = img::MountImage {
                point: point.to_string(),
                fs: index,
            };
            let t = trees
                .get(m.fs as usize)
                .and_then(Option::as_ref)
                .ok_or_else(|| corrupt("a mount of no filesystem"))?;
            let fs: Box<dyn crate::fs::MountFs> = match t.kind.as_str() {
                "guest-overlay" => {
                    overlays.push(crate::fs::mount::GuestOverlayMount {
                        index: index as usize,
                        layers: t.guest_layers.clone(),
                        read_only: t.read_only,
                    });
                    continue;
                }
                "tmpfs" => Box::new(
                    tmpfs
                        .remove(&m.fs)
                        .ok_or_else(|| corrupt("a tmpfs mounted twice"))?,
                ),
                "proc" => Box::new(crate::fs::ProcFs::with_resources(resources.clone())),
                "nsfs" => {
                    let (name, id) = t
                        .namespace
                        .as_ref()
                        .ok_or_else(|| corrupt("missing nsfs target"))?;
                    Box::new(ns::pinned(name, u64::from(*id), last_ns_id)?)
                }
                "console-nodes"
                    if video.as_ref().is_some_and(|v| v.kms.is_some()) || sound_img.is_some() =>
                {
                    Box::new(
                        nodes
                            .add(&m.point, Vec::new())
                            .ok_or_else(|| corrupt("duplicate display mount"))?,
                    )
                }
                "sysfs" => Box::new(crate::fs::SysFs::with_resources(resources.clone())),
                "devtmpfs" | fs::DEVTMPFS_NODES => {
                    if (t.kind == "devtmpfs") != t.dev_nodes.is_empty() {
                        return Err(corrupt("a devtmpfs's added nodes don't fit its kind"));
                    }
                    // (Directories and what is in them come in the order
                    // they were added.)
                    let mut dev = crate::fs::DevFs::new();
                    for n in &t.dev_nodes {
                        dev = match n.rdev {
                            Some(rdev) => dev.with_char_device(n.path.as_str(), rdev, n.inode),
                            None => dev.with_dir(n.path.as_str(), n.inode),
                        };
                    }
                    let mut d: Box<dyn crate::fs::MountFs> = Box::new(dev);
                    if let Some(mi) = &mem_img {
                        Self::restore_devshm(mi, &m.point, d.as_mut())?;
                    }
                    d
                }
                "cgroup2" => Box::new(crate::fs::CgroupFs::new(
                    Arc::clone(&cgroups),
                    t.cgroup_root.unwrap_or(crate::fs::cgroupfs::ROOT),
                )),
                #[cfg(any(unix, nixvm_linux))]
                "overlay" => Box::new(crate::fs::Overlay::new(
                    Box::new(crate::fs::Passthrough::read_only(&t.host_path)),
                    Box::new(
                        tmpfs
                            .remove(&m.fs)
                            .ok_or_else(|| corrupt("an overlay mounted twice"))?,
                    ),
                )),
                #[cfg(any(unix, nixvm_linux))]
                "bind" | fs::BIND_PROTECTED => {
                    if (t.kind == "bind") != t.protected.is_empty() {
                        return Err(corrupt("a bind's protected paths don't fit its kind"));
                    }
                    let bind = if t.read_only {
                        crate::fs::Passthrough::read_only(&t.host_path)
                    } else {
                        crate::fs::Passthrough::new(&t.host_path)
                    };
                    Box::new(bind.protect(&t.protected))
                }
                k if k.starts_with("overlay+") => Box::new(crate::fs::Overlay::new(
                    sources
                        .remove(&m.fs)
                        .ok_or_else(|| corrupt("an overlay of nothing, or mounted twice"))?,
                    Box::new(
                        tmpfs
                            .remove(&m.fs)
                            .ok_or_else(|| corrupt("an overlay mounted twice"))?,
                    ),
                )),
                #[cfg(any(unix, nixvm_linux))]
                "persistent-overlay" => Box::new(
                    crate::fs::Overlay::persistent(
                        sources
                            .remove(&m.fs)
                            .ok_or_else(|| corrupt("an overlay of nothing, or mounted twice"))?,
                        &t.host_path,
                    )
                    .map_err(|e| {
                        SnapshotError::Incompatible(format!(
                            "its persistent overlay's upper layer {} can't be used: {e}",
                            t.host_path
                        ))
                    })?,
                ),
                // (Only the kinds that are a filesystem by reference as it
                // is: `fs::check_graph` held each to its source.)
                "qcow2" | "empty" | "oci" | "image" | "apkg" | "urlfs" | "memory-image" => sources
                    .remove(&m.fs)
                    .ok_or_else(|| corrupt("a filesystem mounted twice"))?,
                other => {
                    return Err(SnapshotError::Incompatible(format!(
                        "a {other} filesystem (at {})",
                        m.point
                    )));
                }
            };
            made[index as usize] = Some(fs);
        }
        match ns_img.as_ref().filter(|n| !n.mounts.is_empty()) {
            Some(n) => {
                let counters = |i: usize| n.mount_counters.get(i).copied().unwrap_or(0);
                mounts
                    .restore_tables(
                        made,
                        &ns::mount_records(&n.mounts),
                        [counters(0), counters(1), counters(2)],
                        overlays,
                    )
                    .map_err(corrupt)?;
            }
            None => {
                for m in &machine.mounts {
                    let fs = made
                        .get_mut(m.fs as usize)
                        .and_then(Option::take)
                        .ok_or_else(|| corrupt("a filesystem mounted twice"))?;
                    mounts.mount(m.point.clone(), fs);
                }
            }
        }

        #[cfg(any(unix, nixvm_linux))]
        if let Some(pool) = tmp_pool {
            mounts.attach_tmp_pool(pool);
        } else if matches!(opts.ram_backing, ram::Backing::Shareable) {
            mounts.share_tmpfs();
        }

        let mut kernel = Kernel::new(arch, mounts);
        *kernel.devnodes.get_mut().unwrap() = nodes;
        kernel.set_resources(resources.clone());
        if let Some(mi) = &mem_img {
            kernel.restore_global_shm(mi)?;
        }
        kernel.set_cpu_features(backend.cpu_features());
        kernel.set_guest_cpu(backend.name(), cpu);

        // Address spaces, all over one pool of RAM.
        // What it holds must fit, with room for page tables.
        // (A manifest can claim any size: the sum saturates.)
        let need = manifest.resident_bytes;
        let need = need.saturating_add(need / 64 + (4 << 20));
        let have = resources.memory();
        // The shared allocator checks exact frame occupancy and reserves
        // space for tables. Only streamed restores need an estimate.
        if !shared && manifest.resident_bytes != 0 && have < need {
            return Err(SnapshotError::Incompatible(format!(
                "it needs at least {} MiB of guest memory, more than the {} MiB it's restored with",
                need.div_ceil(1 << 20),
                have >> 20
            )));
        }
        let mut base = ram::pool(
            &resources,
            #[cfg(any(unix, nixvm_linux))]
            opts.ram_backing,
            #[cfg(any(unix, nixvm_linux))]
            backing.map(|fd| (fd, frames.as_slice())),
        )?;
        #[cfg(any(unix, nixvm_linux))]
        if shared && handoff.as_ref().and_then(|h| h.ram_id) != Some(base.ram_id()) {
            return Err(corrupt("wrong shared RAM descriptor"));
        }
        base.set_guest_arch(arch)
            .map_err(|e| corrupt(format!("guest memory: {e:?}")))?;
        // Shared memory and mapped files, and their pages.
        let objs = match &mem_img {
            Some(mi) => kernel.restore_objs(mi, &base, shared)?,
            None => Vec::new(),
        };
        memory::restore_objects(&objs, &frames)?;
        while !shared && c.kind == kind::OBJ_PAGES {
            let p: img::ObjPages = rec::from_slice(&c.data)?;
            Self::restore_obj_pages(&objs, &p)?;
            c = next()?;
        }
        let files_img: Option<img::FilesImage> = if c.kind == kind::FILES {
            let f = decode_compat(
                &c.data,
                "file state",
                img::FILES_COMPAT,
                |f: &img::FilesImage| f.compat,
            )?;
            c = next()?;
            Some(f)
        } else {
            None
        };
        let mut spaces: Vec<GuestMemory> = Vec::new();
        for (n, s) in machine.spaces.iter().enumerate() {
            let s = s
                .as_ref()
                .ok_or_else(|| corrupt("an address space is missing"))?;
            let mut mem = if n == 0 {
                std::mem::replace(
                    &mut base,
                    GuestMemory::new(0, PAGE_SIZE), // placeholder, never used
                )
            } else {
                let mut m = spaces[0]
                    .try_fork()
                    .ok_or_else(|| corrupt("out of guest memory"))?;
                m.exec_reset();
                m
            };
            for r in &s.regions {
                if r.start >= r.end || !(r.start | r.end).is_multiple_of(PAGE_SIZE) {
                    return Err(corrupt("a mapping that isn't whole pages"));
                }
                let run = SnapshotRun {
                    start: r.start,
                    end: r.end,
                    prot: Prot(r.prot as u8),
                    file_backed: r.file_backed,
                };
                mem.restore_run(&run)
                    .map_err(|e| corrupt(format!("a mapping: {e:?}")))?;
            }
            if let Some(mi) = &mem_img {
                kernel.restore_space_mem(mi, &objs, n as u32, &mut mem, &s.regions)?;
            }
            if let [start, brk, limit] = s.heap[..] {
                mem.heap = crate::vcpu::mem::Heap { start, brk, limit };
            }
            arm::restore_space(&mut mem, s);
            if !s.vdso.0.is_empty() {
                mem.carry_vdso(&s.vdso.0)
                    .map_err(|e| corrupt(format!("its vDSO: {e:?}")))?;
            }
            // An i386 program's: its 32-bit vDSO is among its pages; its
            // LDT is its own.
            mem.set_ia32(s.ia32);
            mem.set_vdso32(s.vdso32);
            if !s.ldt.is_empty() {
                if s.ldt.len() > 8192 {
                    return Err(corrupt("an LDT of more than 8192 entries"));
                }
                mem.set_ldt(Arc::from(s.ldt.as_slice()));
            }
            spaces.push(mem);
        }
        #[cfg(any(unix, nixvm_linux))]
        ram::restore_private(&mut spaces, &frames)?;
        while !shared && c.kind == kind::PAGES {
            let run: img::PageRun = rec::from_slice(&c.data)?;
            let mem = spaces
                .get_mut(run.space as usize)
                .ok_or_else(|| corrupt("pages of no address space"))?;
            for (k, page) in run.data.0.chunks(PAGE_SIZE as usize).enumerate() {
                let addr = run
                    .addr
                    .checked_add(k as u64 * PAGE_SIZE)
                    .ok_or_else(|| corrupt("pages past the end of the address space"))?;
                mem.restore_page(addr, page).map_err(|e| match e {
                    crate::vcpu::mem::MemError::NoMemory(_) => memory::out_of_memory(),
                    e => corrupt(format!("a page: {e:?}")),
                })?;
            }
            c = next()?;
        }
        while c.kind == kind::PAGE_REFS {
            let refs: img::PageRefs = rec::from_slice(&c.data)?;
            memory::restore_page_refs(&mut spaces, &refs)?;
            c = next()?;
        }
        // System V shared memory (area ipc), mapped where it's attached.
        let shm_frames =
            ipc::restore_shm_frames(&machine, &mut spaces, shared.then_some(frames.as_slice()))?;
        while !shared && c.kind == kind::SYSV_SHM_PAGES {
            let p: img::SysvShmPages = rec::from_slice(&c.data)?;
            let pool = spaces
                .first()
                .ok_or_else(|| corrupt("shared memory with no address space"))?;
            ipc::fill_shm_pages(&shm_frames, &p, pool)?;
            c = next()?;
        }
        if c.kind != kind::END {
            return Err(corrupt("state out of order"));
        }
        // The `[vvar]` page under a 32-bit vDSO is this machine's clock page
        // (what the snapshot holds there was the old one's).
        for (mem, s) in spaces.iter_mut().zip(&machine.spaces) {
            if let Some(s) = s.as_ref().filter(|s| s.vdso32 != 0) {
                let vvar = s
                    .vdso32
                    .checked_sub(crate::vcpu::vdso32::VVAR_BELOW)
                    .filter(|a| a.is_multiple_of(PAGE_SIZE))
                    .ok_or_else(|| corrupt("a 32-bit vDSO that is not on a page of its own"))?;
                mem.map_vvar(vvar)
                    .map_err(|e| corrupt(format!("the [vvar] page: {e:?}")))?;
            }
        }

        // The guest's monotonic clock carries on from the snapshot's reading,
        // whatever this host's says (behind it included): stopped time doesn't
        // count, as for a paused VM. CLOCK_REALTIME is this host's.
        // (Every time left is counted from the same instant: the state is
        // all read by now, however long that took.)
        let at = HostInstant::of_restore();
        *kernel.snap.at.lock().unwrap() = Some(at);
        kernel
            .mono
            .set_offset_ns(super::time::GuestClock::offset_to_read(
                manifest.clock.monotonic_ns,
                at.mono,
            ));
        // (The card first: a restored console carries its sound.)
        let sound = sound::restore(&kernel, sound_img.as_ref(), &objs)?;
        let video = (graphics::restore(&kernel, video, &objs)?, sound);
        let listeners = seccomp::Load::new(task_state.as_ref())?;
        kernel.load_machine(
            &machine,
            spaces,
            backend.as_ref(),
            mem_img.as_ref(),
            files_img.as_ref(),
            last_ns_id,
            video,
            (task_state.as_ref(), &listeners),
        )?;
        kernel.load_task_state(&machine, task_state.as_ref(), &listeners)?;
        ipc::load_shm(&mut kernel, &machine, shm_frames)?;
        kernel.load_ns(ns_img.as_ref())?;
        kernel.hold_programs(&machine.tasks);
        // A cgroup2 mount shows the hierarchy from one of its cgroups down.
        {
            let tree = kernel.cgroups.lock().unwrap();
            if trees
                .iter()
                .flatten()
                .any(|t| t.kind == "cgroup2" && t.cgroup_root.is_some_and(|r| !tree.exists(r)))
            {
                return Err(corrupt("a cgroup2 mount of a cgroup that isn't there"));
            }
        }
        kernel.net.lock().unwrap().reattach(egress);
        #[cfg(any(unix, nixvm_linux))]
        if let Some((fds, state)) = endpoints.zip(handoff) {
            let saved = machine
                .net
                .as_ref()
                .ok_or_else(|| corrupt("missing network state in handoff"))?;
            kernel.net.lock().unwrap().restore_handoff(saved, fds)?;
            kernel
                .total_cpu_ns
                .store(state.cpu_ns, std::sync::atomic::Ordering::Relaxed);
            // A monotonic clock can have a process-local origin.
            kernel.prior_wall = std::time::Duration::from_nanos(state.elapsed_ns.unwrap_or(0));
            kernel
                .disk_quota
                .force_charge(state.disk_bytes.saturating_sub(kernel.disk_quota.used()));
            // The run's snapshots of process failures go on from where
            // they were ([`Kernel::snapshot_on_process_failure`]).
            kernel.snap.state.lock().unwrap().procs_before = ProcsBefore {
                asked: state.process_snapshots,
                skipped: state.process_failures_skipped,
                released: state.process_snapshots_taken_of.clone(),
            };
            if state.paused {
                kernel.snap.state.lock().unwrap().paused = true;
                kernel
                    .snap
                    .pending
                    .store(true, std::sync::atomic::Ordering::Release);
            }
        }
        #[cfg(feature = "tunnel")]
        if let Some(net) = &machine.net {
            let mut sockets = kernel.net.lock().unwrap();
            if reset_connections {
                sockets.reset_tunnel(net);
            } else {
                sockets.restore_tunnel(net)?;
            }
        }
        // A restore can still fail after opening disk branches (for
        // example on a bad stream digest). Keep them only on success.
        #[cfg(all(feature = "fstool", not(target_arch = "wasm32")))]
        for (_, fs) in kernel.vfs.get_mut().unwrap().snapshot_tables().filesystems {
            if let Some(disk) = fs.lock().unwrap().as_qcow2_mut() {
                disk.accept_restore();
            }
        }
        *kernel.snap.at.lock().unwrap() = None;
        Ok(Restored {
            kernel,
            backend,
            manifest,
        })
    }

    /// The network backend a restored machine gets (area network): the one
    /// the restorer gave (taking what the snapshot holds of it, but for
    /// the addresses names resolved to), else the
    /// one it had, made again. A machine that had an embedder's own backend
    /// is refused without one, unless forced (then it's loopback only).
    fn restore_egress(
        m: &MachineImage,
        given: Option<Box<dyn super::egress::Egress>>,
        force: bool,
    ) -> Result<Option<Box<dyn super::egress::Egress>>, SnapshotError> {
        let state =
            match m.net.as_ref().and_then(|n| n.egress.as_ref()) {
                Some(e) => Some(super::net::egress_state(e).map_err(|e| {
                    SnapshotError::Incompatible(format!("its network allowlist: {e}"))
                })?),
                None => None,
            };
        if let Some(e) = given {
            if let Some(s) = &state {
                e.load_state(&Self::given_egress_state(s));
            }
            return Ok(Some(e));
        }
        let Some(state) = state else {
            return Ok(None);
        };
        match super::egress::from_state(&state) {
            Some(e) => Ok(Some(e)),
            None if force => Ok(None),
            None => Err(SnapshotError::Incompatible(format!(
                "it had a network backend {} (give one in RestoreOptions::egress, or restore \
                 with force for loopback only)",
                match state.backend.as_deref() {
                    Some(b) => format!("(`{b}`) this nixvm can't make"),
                    None => "of its embedder's".into(),
                }
            ))),
        }
    }

    /// What a backend the restorer gave takes of what the snapshot holds:
    /// not the addresses allowed names resolved to, which an allowlist the
    /// restorer set would then let the guest reach (the snapshot is
    /// untrusted, and the restorer's policy is its own); the guest resolves
    /// them again.
    fn given_egress_state(s: &super::egress::EgressState) -> super::egress::EgressState {
        let mut s = s.clone();
        s.remembered.clear();
        s
    }

    /// Put a snapshot's tasks, descriptors and pipes into this new machine.
    #[allow(clippy::too_many_lines, clippy::too_many_arguments)]
    fn load_machine(
        &mut self,
        m: &MachineImage,
        spaces: Vec<GuestMemory>,
        backend: &dyn Backend,
        mem_img: Option<&img::MemoryImage>,
        files_img: Option<&img::FilesImage>,
        last_ns_id: u32,
        (graphics, sound): (graphics::Load, sound::Load),
        (task_state, listeners): (Option<&img::TaskStateImage>, &seccomp::Load),
    ) -> Result<(), SnapshotError> {
        let now_unix = self.snapshot_wall_ns();
        // Sockets.
        let socks: Vec<bool> = match &m.net {
            Some(n) => {
                self.net.lock().unwrap().load_image(n)?;
                n.socks.iter().map(Option::is_some).collect()
            }
            None => Vec::new(),
        };
        // Pipes.
        {
            let mut fifos = Vec::new();
            for p in &m.pipes {
                let p = p.as_ref().ok_or_else(|| corrupt("a pipe is missing"))?;
                fifos.push(
                    p.fifo
                        .as_ref()
                        .map(|n| ipc::fifo_node(self, n))
                        .transpose()?,
                );
            }
            let pipes = self.pipes.get_mut().unwrap();
            for (p, fifo) in m.pipes.iter().flatten().zip(fifos) {
                let mut pipe = Pipe::new(p.capacity as usize, false, fifo);
                pipe.read_opens = p.read_opens;
                pipe.write_opens = p.write_opens;
                pipe.buf = p.buf.0.iter().copied().collect();
                pipe.read_nonblock = p.read_nonblock;
                pipe.write_nonblock = p.write_nonblock;
                pipe.writes = p.writes;
                pipe.readers = p.readers as usize;
                pipe.writers = p.writers as usize;
                pipes.push(pipe);
            }
        }
        // Open file descriptions, pinned open as `open` pins them.
        let ofds: Vec<(FileOffset, OpenPath, &img::OfdImage)> = {
            let mut vfs = self.vfs.lock().unwrap();
            m.ofds
                .iter()
                .map(|o| {
                    let off = FileOffset::new(o.pos);
                    off.set_append(o.append);
                    off.set_noatime(o.noatime);
                    let path = vfs.open_path(&o.path);
                    if o.writable
                        && super::memfd_display(&o.path).is_none()
                        && let Some(a) = vfs.stat_open(&path)
                    {
                        self.count_writer(&path, &a);
                    }
                    (off, path, o)
                })
                .collect()
        };
        // Area ipc's tables (but sockets, which come once the tasks are).
        let mut fd_load = FdLoad {
            dirs: std::cell::RefCell::default(),
            dir_opens: std::cell::RefCell::default(),
            ofds,
            pipes: m.pipes.len(),
            socks,
            last_ns_id,
            ipc: ipc::load_tables(self, m)?,
            inotify: inotify::load(self, m)?,
            graphics,
            seccomp: listeners,
            sound,
        };
        graphics::restore_display(self, m, &mut fd_load)?;
        let mut tables: Vec<FdTable> = Vec::new();
        for t in &m.fd_tables {
            let t = t
                .as_ref()
                .ok_or_else(|| corrupt("a descriptor table is missing"))?;
            let mut table = FdTable::default();
            for f in &t.fds {
                let fd = fd_load.fd(f)?;
                table.insert(f.fd, fd);
                table.set_cloexec(f.fd, f.cloexec);
            }
            tables.push(table);
        }
        if let Some(f) = files_img {
            let holder = |h| match h {
                fcntl::Holder::File(i) => fd_load.ofds.get(i as usize).map(|(o, ..)| o.id()),
                fcntl::Holder::Dir(i) => {
                    let opens = fd_load.dir_opens.borrow();
                    opens.get(&i).map(fcntl::dir_open_id)
                }
            };
            self.restore_files(f, holder, &mut tables)?;
        }
        let sighands: Vec<SigHand> = m
            .sighands
            .iter()
            .map(|h| {
                let table = SigHand::default();
                for a in &h.actions {
                    if (1..super::NSIG_SLOTS as u32).contains(&a.sig) {
                        table.set(
                            a.sig,
                            SigAction {
                                handler: a.handler,
                                flags: a.flags,
                                restorer: a.restorer,
                                mask: a.mask,
                            },
                        );
                    }
                }
                table
            })
            .collect();
        let rlimits: Vec<RLimits> = m
            .rlimits
            .iter()
            .map(|r| {
                let mut limits = sys_misc::default_rlimits();
                for (n, &l) in r.limits.iter().enumerate().take(limits.len()) {
                    limits[n] = l;
                }
                let set = RLimits::with_limits(limits);
                set.0
                    .cpu_ns
                    .store(r.cpu_ns, std::sync::atomic::Ordering::Relaxed);
                set
            })
            .collect();
        let mut lives: BTreeMap<i32, GroupLife> = BTreeMap::new();
        let fifo_nodes: Vec<Option<(u64, u64)>> = self
            .pipes
            .get_mut()
            .unwrap()
            .iter()
            .map(|p| p.fifo)
            .collect();

        let sh = self.shared.get_mut().unwrap();
        for (n, mem) in spaces.into_iter().enumerate() {
            let a = m.spaces[n].as_ref().map(|s| &s.arena);
            sh.mmap_areas.push(Arena {
                cursor: a.map_or(0, |a| a.cursor),
                floor: a.map_or(0, |a| a.floor),
                top: a.map_or(0, |a| a.top),
                free: a.map(|a| a.free.clone()).unwrap_or_default(),
            });
            sh.spaces.push(Arc::new(Mutex::new(mem)));
        }
        for t in tables {
            sh.file_tables.push(Some(t));
        }
        for c in &m.fs_contexts {
            let c = c
                .as_ref()
                .ok_or_else(|| corrupt("a filesystem context is missing"))?;
            // (Held once it's known whose they are.)
            sh.cwd_tables.push(Some(FsCtx {
                cwd: dir_named(&c.cwd),
                umask: c.umask,
                root: dir_named(&c.root),
            }));
        }
        // A counter at the end of its range overflows at its next use: no
        // machine counts that far.
        if m.next_pid > super::Shared::PID_MAX {
            return Err(corrupt("a next task id past the largest there is"));
        }
        if m.memfd_seq > u64::MAX / 2 {
            return Err(corrupt("a memfd counter that has run out"));
        }
        sh.next_pid = m.next_pid.max(2);
        sh.pids_wrapped = m.pids_wrapped;
        sh.memfd_seq = m.memfd_seq;
        sh.stdin_closed = m.stdin_closed;
        self.stdin.preload(&m.stdin_unread.0);
        self.exec_env.clone_from(&m.exec_env);
        // What the host hadn't taken of the guest's output: first out.
        let out: Vec<(usize, Vec<u8>)> = m
            .out_unwritten
            .iter()
            .filter(|(s, _)| matches!(s, 1 | 2))
            .map(|(s, b)| (*s as usize - 1, b.0.clone()))
            .collect();
        self.host_out.preload(out);
        self.host_out.set_nonblock(0, m.out_nonblock & 1 != 0);
        self.host_out.set_nonblock(1, m.out_nonblock & 2 != 0);
        if let Some((hostname, domainname)) = &m.uts {
            sh.uts_namespaces.insert(
                0,
                super::ns::UtsNs {
                    hostname: hostname.clone(),
                    domainname: domainname.clone(),
                },
            );
        }
        let mut calibrated = false;
        // Each i386 space's vDSO32 fast entry, made this CPU's: whether it
        // changed (`None`: not looked at yet).
        let mut repatched: BTreeMap<usize, bool> = BTreeMap::new();
        let mut oom_scores = BTreeMap::new();
        for t in &m.tasks {
            let get = |v: &[u32], n: usize| v.get(n).copied().unwrap_or(0);
            let mm = t.mm as usize;
            if mm >= sh.spaces.len()
                || t.files as usize >= sh.file_tables.len()
                || t.fs as usize >= sh.cwd_tables.len()
            {
                return Err(corrupt("a task of no address space or table"));
            }
            let run = match (t.run.state.as_str(), t.run.signaled) {
                ("running", _) => RunState::Running,
                ("stopped", _) => RunState::Stopped(t.run.code),
                // Its ptrace stop comes with the task state.
                ("traced", _) => RunState::Traced,
                ("zombie", false) => RunState::Zombie(ExitCause::Exited(t.run.code)),
                ("zombie", true) => RunState::Zombie(ExitCause::Signaled(t.run.code)),
                (other, _) => {
                    return Err(SnapshotError::Incompatible(format!(
                        "a task in state `{other}`"
                    )));
                }
            };
            let zombie = matches!(run, RunState::Zombie(_));
            let mut info = ProcInfo {
                fds: FdTable::default(),
                oom_score_adj: Arc::clone(oom_scores.entry(t.tgid).or_insert_with(|| {
                    Arc::new(std::sync::atomic::AtomicI32::new(t.oom_score_adj))
                })),
                pid: t.pid,
                ppid: t.ppid,
                tgid: t.tgid,
                is_thread: t.is_thread,
                exit_signal: t.exit_signal as u8,
                mm,
                files: t.files as usize,
                fs: t.fs as usize,
                clear_child_tid: t.clear_child_tid,
                run,
                continued: t.run.continued,
                stop_reported: t.run.stop_reported,
                handlers: sighands
                    .get(t.sighand as usize)
                    .ok_or_else(|| corrupt("a task of no signal table"))?
                    .clone(),
                rlimits: rlimits
                    .get(t.rlimits as usize)
                    .ok_or_else(|| corrupt("a task of no limits"))?
                    .clone(),
                blocked: t.blocked,
                pending: t.pending,
                pgid: t.pgid,
                sid: t.sid,
                comm: t.comm.clone(),
                exe: t.exe.clone(),
                cmdline: t.cmdline.0.clone(),
                auxv: t.auxv.0.clone(),
                fs_base: t.fs_base,
                robust_list: t.robust_list,
                rseq: t.rseq.as_ref().and_then(|v| match v[..] {
                    [a, l, s] => Some((a, l as u32, s as u32)),
                    _ => None,
                }),
                cpu_ns: t.cpu_ns,
                child_cpu_ns: t.child_cpu_ns,
                personality: t.personality,
                dumpable: t.dumpable,
                pdeathsig: t.pdeathsig,
                no_new_privs: t.no_new_privs,
                sigtramp: t.sigtramp,
                stack_limit: t.stack_limit,
                mmap_floor: t.mmap_floor,
                umask: t.umask,
                groups: t.groups.clone(),
                affinity: t.affinity,
                io_progress: t.restart.io_progress,
                futex_woken: t.restart.futex_woken,
                retry_pc: t.restart.retry_pc,
                wake_deadline: t.restart.timeout_left_ns.map(|l| now_unix + u128::from(l)),
                serial: next_task_serial(),
                ..ProcInfo::default()
            };
            info.creds = super::Creds {
                ruid: get(&t.creds, 0),
                euid: get(&t.creds, 1),
                suid: get(&t.creds, 2),
                fsuid: get(&t.creds, 3),
                rgid: get(&t.creds, 4),
                egid: get(&t.creds, 5),
                sgid: get(&t.creds, 6),
                fsgid: get(&t.creds, 7),
            };
            if let [base, size, flags] = t.altstack[..] {
                info.altstack = (base, size, flags);
            }
            if let [policy, priority, nice] = t.sched[..] {
                info.sched_policy = policy;
                info.sched_priority = priority;
                info.nice = nice;
            }
            if let Some(w) = &t.restart.fifo_wait {
                let pipe = w.pipe as usize;
                let node = fifo_nodes
                    .get(pipe)
                    .copied()
                    .flatten()
                    .ok_or_else(|| corrupt("a FIFO open waiting on no FIFO"))?;
                info.fifo_wait = Some(super::FifoWait {
                    pipe,
                    node,
                    write: w.write,
                    seen: w.seen,
                });
            }
            if let Some((addr, bitset)) = t.restart.futex {
                info.futex_wait = Some(super::futex::FutexKey::Private(mm, addr));
                info.futex_bitset = bitset;
            }
            if let Some((left, interval)) = t.alarm {
                info.alarm_deadline = Some(now_unix + u128::from(left));
                info.alarm_interval_ns = u128::from(interval);
            }
            if let Some(ls) = t.last_syscall.get(..9) {
                info.last_syscall = (
                    ls[0],
                    [ls[1], ls[2], ls[3], ls[4], ls[5], ls[6]],
                    ls[7],
                    ls[8],
                );
            }
            for q in &t.queued {
                let qs = QueuedSig {
                    code: q.code,
                    errno: q.errno,
                    pid: q.pid,
                    uid: q.uid,
                    value: q.value,
                };
                if u64::from(q.sig) >= super::SIGRTMIN {
                    info.rt_queue.entry(q.sig).or_default().push_back(qs);
                } else if (q.sig as usize) < super::NSIG_SLOTS {
                    info.queued_siginfo[q.sig as usize] = Some(qs);
                }
            }
            info.life = lives.entry(t.tgid).or_default().clone();
            let (pc, sp) = match self.arch {
                Arch::X86_64 => (t.cpu.rip, t.cpu.gpr.get(4).copied().unwrap_or(0)),
                Arch::Aarch64 => (t.cpu.pc, t.cpu.sp),
            };
            let mut vcpu = backend
                .new_vcpu(pc, sp)
                .map_err(|e| SnapshotError::Incompatible(format!("a vcpu: {e}")))?;
            if !zombie {
                let changed = {
                    let mut mem = sh.spaces[mm].lock().unwrap();
                    vcpu.load_ldt(&mem);
                    mem.ia32()
                        && *repatched
                            .entry(mm)
                            .or_insert_with(|| repatch_vdso32(&mut mem, vcpu.as_ref()))
                };
                load_cpu(self.arch, vcpu.as_mut(), &t.cpu, t.fs_base, backend.name())?;
                // Stopped between the fast entry's two instructions: back
                // over the first (its `mov` into `%ebp`, now this CPU's), as
                // the second has changed.
                let vdso32 = sh.spaces[mm].lock().unwrap().vdso32();
                if let Some(base) = vdso32.filter(|_| changed)
                    && t.cpu.rip == base + crate::vcpu::vdso32::FAST_ENTRY + 2
                {
                    vcpu.set_pc(base + crate::vcpu::vdso32::FAST_ENTRY);
                }
                if !calibrated {
                    // The vDSO's clock, for this backend.
                    sh.spaces[mm]
                        .lock()
                        .unwrap()
                        .calibrate_vdso_at(vcpu.as_ref(), self.mono.offset_ns());
                    calibrated = true;
                }
            }
            sh.procs.push(Some(Process {
                vcpu: Some(vcpu),
                info,
            }));
        }
        // A group whose tasks are all zombies has exited.
        for (tgid, life) in &lives {
            let alive = sh
                .procs
                .iter()
                .flatten()
                .any(|p| p.info.tgid == *tgid && !matches!(p.info.run, RunState::Zombie(_)));
            if !alive {
                life.end();
            }
        }
        if !sh.procs.iter().flatten().any(|p| p.info.pid == 1) {
            return Err(corrupt("it has no PID 1"));
        }
        // An address space several tasks run in (`CLONE_VM` threads and
        // processes) is marked shared, as `clone` marks it: the SMP
        // scheduler then runs its tasks one at a time, which stands in for
        // a cross-CPU TLB flush (a thread's `munmap` would otherwise leave a
        // sibling's TLB on another CPU stale).
        let mut users = vec![0usize; sh.spaces.len()];
        for p in sh.procs.iter().flatten() {
            users[p.info.mm] += 1;
        }
        for (space, &n) in sh.spaces.iter().zip(&users) {
            if n > 1 {
                space.lock().unwrap().mark_shared();
            }
        }
        if let Some(mi) = mem_img {
            Self::restore_space_state(sh, mi);
        }
        ipc::load_sockets(self, m, &lives, &mut |f| fd_load.fd(f))?;
        // Area seccomp: the descriptors queued on notifications in flight.
        listeners.load_files(task_state, &mut |f| fd_load.fd(f))?;
        // Every descriptor is made: the directories among them are held.
        let vfs = self.vfs.get_mut().unwrap();
        for dir in fd_load.dirs.borrow().iter() {
            vfs.hold(dir);
        }
        // So are the tasks' own, in the mount namespace each is in.
        let sh = self.shared.get_mut().unwrap();
        let home = vfs.current_namespace();
        for (i, (ctx, c)) in sh.cwd_tables.iter_mut().zip(&m.fs_contexts).enumerate() {
            let of = sh.procs.iter().flatten().find(|p| p.info.fs == i);
            let (Some(ctx), Some(c), Some(task)) = (ctx, c, of) else {
                continue;
            };
            vfs.enter(task.info.ns.mnt, "/");
            if &*ctx.root.get() != "/" {
                vfs.hold(&ctx.root);
            }
            if let [dev, inode, mode, uid, gid, ..] = c.gone[..] {
                let attrs = crate::fs::Attrs {
                    uid: uid as u32,
                    gid: gid as u32,
                    inode,
                    dev,
                    nlink: 0,
                    ..crate::fs::Attrs::new(crate::fs::NodeKind::Dir, mode as u32)
                };
                ctx.cwd = OpenPath::gone(&c.cwd, attrs);
            } else if &*ctx.cwd.get() != "/" {
                vfs.hold(&ctx.cwd);
                if !c.covered.is_empty() {
                    ctx.cwd.cover(&c.covered);
                }
            }
        }
        vfs.enter(home, "/");
        self.attached.restore(m).map_err(corrupt)?;
        Ok(())
    }
}

/// Make an i386 space's vDSO32 enter the kernel as `vcpu`'s CPU does (a
/// snapshot from a CPU of the other vendor has the other instruction: an
/// Intel CPU has no `syscall` in compatibility mode, an AMD one no
/// `sysenter`), as `execve` would have made it. Whether its fast entry
/// changed.
fn repatch_vdso32(mem: &mut GuestMemory, vcpu: &dyn Vcpu) -> bool {
    let entry = vcpu.fast_syscall32();
    mem.set_fast32(entry);
    let Some(base) = mem.vdso32() else {
        return false;
    };
    let at = base + crate::vcpu::vdso32::FAST_ENTRY;
    let mut b = [0u8; 4];
    if mem.read(at, &mut b).is_err() {
        return false;
    }
    match crate::vcpu::vdso32::repatch_fast_entry(&mut b, entry) {
        Some(true) => mem.write_init(at, &b).is_ok(),
        _ => false,
    }
}

/// A task's directory at `path`, by name for now.
fn dir_named(path: &str) -> OpenPath {
    match path {
        "" | "/" => OpenPath::root(),
        _ => path.into(),
    }
}

/// A host directory's identity (device, inode); empty if it isn't there.
/// What a restore's filesystems may still take of host memory (their
/// trees' nodes, their files' pages), as their chunks are read.
struct FsRoom {
    left: u64,
    ceiling: u64,
}

impl FsRoom {
    fn new(ceiling: u64) -> Self {
        Self {
            left: ceiling,
            ceiling,
        }
    }

    /// Take `bytes`, or refuse the restore if that's more than is left.
    fn take(&mut self, bytes: u64) -> Result<(), SnapshotError> {
        self.left = self.left.checked_sub(bytes).ok_or_else(|| {
            SnapshotError::Incompatible(format!(
                "its filesystems hold more than the {} MiB a guest may be given on this \
                 machine (set NIXVM_LIMIT_GUEST_MEMORY)",
                self.ceiling >> 20
            ))
        })?;
        Ok(())
    }
}

fn host_id(path: &std::path::Path) -> Vec<u64> {
    #[cfg(any(unix, nixvm_linux))]
    {
        use std::os::unix::fs::MetadataExt;
        std::fs::metadata(path)
            .ok()
            .filter(std::fs::Metadata::is_dir)
            .map(|m| vec![m.dev(), m.ino()])
            .unwrap_or_default()
    }
    #[cfg(not(any(unix, nixvm_linux)))]
    {
        let _ = path;
        Vec::new()
    }
}

/// Write an in-memory filesystem's nodes (into `tree`, in as many chunks as
/// it takes) and its files' pages.
fn write_tmpfs<W: Write>(
    out: &mut SnapshotWriter<W>,
    mut tree: img::FsTree,
    t: &crate::fs::TmpFs,
    point: &str,
    shared_files: bool,
) -> Result<(), SnapshotError> {
    let (nodes, next) = t
        .snapshot_nodes()
        .map_err(|e| unsupported(format!("{e} (in {point})")))?;
    tree.next_inode = next;
    let mut chunks = nodes.chunks(NODES_PER_CHUNK).peekable();
    if chunks.peek().is_none() {
        out.record(kind::FS_TREE, true, &tree)?;
    }
    for c in chunks {
        tree.nodes = c.to_vec();
        out.record(kind::FS_TREE, true, &tree)?;
    }
    let mut seen = std::collections::BTreeSet::new();
    for n in nodes.iter().filter(|n| n.kind == "file") {
        if !seen.insert(n.ino) {
            continue;
        }
        #[cfg(any(unix, nixvm_linux))]
        if shared_files && let Some(pages) = t.snapshot_slots(n.ino) {
            let mut pages = pages.into_iter().peekable();
            while let Some((idx, slot)) = pages.next() {
                let mut slots = vec![slot];
                while slots.len() < memory::FRAMES_PER_RUN
                    && pages
                        .peek()
                        .is_some_and(|(next, _)| *next == idx + slots.len() as u64)
                {
                    slots.push(pages.next().unwrap().1);
                }
                out.record(
                    kind::FILE_SLOTS,
                    true,
                    &img::FileSlots {
                        fs: tree.index,
                        ino: n.ino,
                        offset: idx * PAGE_SIZE,
                        slots,
                    },
                )?;
            }
            continue;
        }
        #[cfg(not(any(unix, nixvm_linux)))]
        let _ = shared_files;
        write_file_pages(out, tree.index, n.ino, t)?;
    }
    Ok(())
}

/// What `snapshot info` says a descriptor is.
fn describe_fd(fd: &Fd) -> String {
    match fd {
        Fd::Stdin => "stdin".into(),
        Fd::Stdout => "stdout".into(),
        Fd::Stderr => "stderr".into(),
        Fd::DeviceFilter(_) => "anon_inode:bpf-prog".into(),
        Fd::File { path, offset, .. } => format!("{path} (at {})", offset.get()),
        Fd::Dir { path, .. } => format!("{path} (directory)"),
        Fd::PipeRead(i, _) => format!("pipe:[{i}] (read end)"),
        Fd::PipeWrite(i, _) => format!("pipe:[{i}] (write end)"),
        Fd::Socket { sock, .. } => format!("socket:[{sock}]"),
        Fd::Namespace { kind, id } => kind.link(*id),
        other => format!("{other:?}"),
    }
}

/// Write the pages tmpfs file `ino` holds.
fn write_file_pages<W: Write>(
    out: &mut SnapshotWriter<W>,
    fs: u32,
    ino: u64,
    t: &crate::fs::TmpFs,
) -> Result<(), SnapshotError> {
    let mut pending: Option<img::FileData> = None;
    let mut result = Ok(());
    t.snapshot_pages(ino, |idx, page| {
        if result.is_err() {
            return;
        }
        let off = idx * PAGE_SIZE;
        let contiguous = pending.as_ref().is_some_and(|p| {
            p.offset + p.data.0.len() as u64 == off
                && p.data.0.len() < PAGES_PER_CHUNK * PAGE_SIZE as usize
        });
        if !contiguous {
            if let Some(d) = pending.take() {
                result = out.record(kind::FILE_DATA, true, &d);
            }
            pending = Some(img::FileData {
                fs,
                ino,
                offset: off,
                data: Bytes(Vec::new()),
            });
        }
        pending
            .as_mut()
            .expect("just made")
            .data
            .0
            .extend_from_slice(page);
    });
    result?;
    if let Some(d) = pending {
        out.record(kind::FILE_DATA, true, &d)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(any(unix, nixvm_linux))]
    #[test]
    fn host_directory_identity_is_available_on_every_passthrough_host() {
        use std::os::unix::fs::MetadataExt;
        let dir = std::env::current_dir().unwrap();
        let metadata = dir.metadata().unwrap();
        assert_eq!(host_id(&dir), vec![metadata.dev(), metadata.ino()]);
        assert_eq!(
            host_id(&std::env::current_exe().unwrap()),
            Vec::<u64>::new()
        );
    }

    #[test]
    fn a_given_egress_backend_takes_no_remembered_addresses_from_a_snapshot() {
        let s = crate::kernel::egress::EgressState {
            backend: Some("host".into()),
            remembered: vec![crate::kernel::egress::Remembered::new(
                "allowed.test",
                std::net::IpAddr::from([192, 0, 2, 1]),
                std::time::Duration::from_secs(60),
            )],
            ..Default::default()
        };
        let given = Kernel::given_egress_state(&s);
        assert_eq!(given.remembered, []);
        assert_eq!(given.backend, s.backend);
    }

    #[test]
    fn what_a_restore_reads_of_filesystems_is_held_to_the_memory_ceiling_all_told() {
        let mut room = FsRoom::new(3 * PAGE_SIZE);
        room.take(2 * PAGE_SIZE).unwrap();
        room.take(PAGE_SIZE).unwrap();
        assert!(matches!(room.take(1), Err(SnapshotError::Incompatible(_))));
        assert!(FsRoom::new(1).take(u64::MAX).is_err());
    }

    /// A kernel that snapshots process failures (as `ps` says), and a way
    /// to make a process of it: its context and its memory.
    fn failing_processes(
        ps: &crate::sandbox::ProcessSnapshots,
    ) -> (
        Kernel,
        impl Fn(&Kernel, i32) -> (super::super::ServiceCtx, GuestMemory),
    ) {
        let mut mounts = MountTable::new();
        mounts.mount("/", Box::new(crate::fs::TmpFs::new()));
        let k = Kernel::new(Arch::X86_64, mounts);
        ps.install(&k);
        let process = |k: &Kernel, pid: i32| {
            let mut cx = super::super::ServiceCtx::default();
            (cx.cur.pid, cx.cur.tgid, cx.cur.ppid) = (pid, pid, 1);
            "prog".clone_into(&mut cx.cur.comm);
            let mut sh = k.shared.lock().unwrap();
            cx.cur.mm = sh.mmap_areas.len();
            sh.mmap_areas
                .push(super::super::Arena::new(0x1_8000, 0x1_5000));
            (cx, GuestMemory::new(0x1_0000, 16 * PAGE_SIZE))
        };
        (k, process)
    }

    /// The scheduler's side of the request a failing process made, as far
    /// as its bookkeeping goes: `written` into its sink, and done.
    fn serve_process_request(k: &Kernel, written: &[u8]) {
        let mut st = k.snap.state.lock().unwrap();
        let mut r = st.request.take().expect("a request");
        assert!(r.process);
        r.sink.as_mut().unwrap().write_all(written).unwrap();
        r.sink.as_mut().unwrap().flush().unwrap();
        st.process_snapshot_done(Ok(()));
    }

    /// A process held for the snapshot of its failure and then ended some
    /// other way never comes back to say so. Its id must not stay marked as
    /// having had its snapshot: the next process to get that id fails with
    /// one, like any other.
    #[test]
    fn a_process_ended_another_way_leaves_its_id_free_for_the_next_failure() {
        let dir = std::env::temp_dir().join(format!("nixvm-procsnap-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let ps = crate::sandbox::ProcessSnapshots::new(dir.join("crash-%p.nxs")).limit(8);
        let (k, process) = failing_processes(&ps);
        let pending = |k: &Kernel| k.snap.state.lock().unwrap().request.is_some();

        // Process 7 dies of SIGSEGV: held, its snapshot asked for and taken.
        let (mut cx, mut mem) = process(&k, 7);
        assert!(k.signal_snapshot_wanted(&cx, 11));
        serve_process_request(&k, b"first");
        // Before it comes back to die, something else ends it (a policy's
        // kill of another of its threads, say): the common end of every
        // death, with no word to the snapshots' trigger.
        k.die_of_signal(&mut cx, 9, &mut mem);
        assert!(matches!(cx.cur.run, RunState::Zombie(_)));
        // The next process 7 fails in turn: it gets its snapshot. (It
        // ended "with no second one" before, having had none.)
        let (mut cx, mut mem) = process(&k, 7);
        assert!(k.signal_snapshot_wanted(&cx, 11), "a snapshot of its own");
        assert!(pending(&k));
        serve_process_request(&k, b"second");
        // This one comes back, and dies with no second one.
        assert!(!k.signal_snapshot_wanted(&cx, 11));
        k.die_of_signal(&mut cx, 11, &mut mem);

        // Process 9 is held, and ended another way before its snapshot is
        // taken: none is (it would show a process that is gone), and the
        // run says so.
        let (mut cx, mut mem) = process(&k, 9);
        assert!(k.signal_snapshot_wanted(&cx, 11));
        assert!(pending(&k));
        k.die_of_signal(&mut cx, 9, &mut mem);
        assert!(!pending(&k), "its request is dropped");
        // The next process 9 has its own, into the file of the same name.
        let (mut cx, mut mem) = process(&k, 9);
        assert!(k.signal_snapshot_wanted(&cx, 11));
        serve_process_request(&k, b"of the second 9");
        assert!(!k.signal_snapshot_wanted(&cx, 11));
        k.die_of_signal(&mut cx, 11, &mut mem);

        // A program that goes on as another (`execve` by another thread
        // than the one held) is no longer the one that had its snapshot.
        let (mut cx, mut mem) = process(&k, 11);
        assert!(k.signal_snapshot_wanted(&cx, 11));
        serve_process_request(&k, b"eleven");
        k.process_snapshot_over(11);
        assert!(k.signal_snapshot_wanted(&cx, 6), "the new program's own");
        serve_process_request(&k, b"eleven again");
        assert!(!k.signal_snapshot_wanted(&cx, 6));
        k.die_of_signal(&mut cx, 6, &mut mem);

        let (taken, skipped) = ps.finish(&k, false);
        let said: Vec<(i32, u32, bool)> = taken
            .iter()
            .map(|t| (t.failure.pid, t.failure.seq, t.result.is_ok()))
            .collect();
        assert_eq!(
            said,
            [
                (7, 1, true),
                (7, 2, true),
                (9, 3, false),
                (9, 4, true),
                (11, 5, true),
                (11, 6, true)
            ]
        );
        assert_eq!(skipped, 0);
        assert!(
            taken[2]
                .result
                .as_ref()
                .unwrap_err()
                .contains("another way")
        );
        // The snapshot that wasn't taken doesn't take the file of the one
        // that was, though they have one name.
        assert_eq!(taken[2].path, taken[3].path);
        assert_eq!(std::fs::read(&taken[3].path).unwrap(), b"of the second 9");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The process that takes a run over in a live update goes on from
    /// where its snapshots of process failures were: the number asked for
    /// (the limit is the run's, and a failure's number follows the last),
    /// the failures that left none, and the processes that had theirs and
    /// are still to end.
    #[test]
    fn process_snapshots_go_on_from_where_a_handed_over_run_was() {
        let dir = std::env::temp_dir().join(format!("nixvm-procsnap-on-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let ps = crate::sandbox::ProcessSnapshots::new(dir.join("crash-%n.nxs")).limit(3);
        let (k, process) = failing_processes(&ps);
        // What the handoff brought (`Kernel::restore`), before the run's
        // options are set on the machine again.
        k.snap.state.lock().unwrap().procs_before = ProcsBefore {
            asked: 2,
            skipped: 0,
            released: vec![7],
        };
        ps.install(&k);
        // Process 7 had its snapshot in the other process, held as it
        // failed: it ends here with no second one.
        let (mut cx, mut mem) = process(&k, 7);
        assert!(!k.signal_snapshot_wanted(&cx, 11));
        k.die_of_signal(&mut cx, 11, &mut mem);
        // The next failure is the run's third, and its last.
        let (cx8, _mem8) = process(&k, 8);
        assert!(k.signal_snapshot_wanted(&cx8, 11));
        serve_process_request(&k, b"third");
        let (mut cx, mut mem) = process(&k, 9);
        assert!(!k.signal_snapshot_wanted(&cx, 11), "past the run's limit");
        k.die_of_signal(&mut cx, 11, &mut mem);
        // Handed over again, with process 8 still to end.
        let on = k
            .snap
            .state
            .lock()
            .unwrap()
            .procs
            .as_ref()
            .unwrap()
            .carried();
        assert_eq!((on.asked, on.skipped, on.released), (3, 1, vec![8]));
        let (taken, skipped) = ps.finish(&k, false);
        assert_eq!(skipped, 1);
        let [third] = &taken[..] else {
            panic!("one snapshot here: {taken:?}");
        };
        assert_eq!((third.failure.pid, third.failure.seq), (8, 3));
        assert_eq!(third.path, dir.join("crash-3.nxs"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_futex_wake_between_snapshots_survives_a_second_rewind() {
        check_wake(crate::vcpu::interpreter(Arch::X86_64).unwrap().as_ref());
        #[cfg(all(nixvm_linux, target_arch = "x86_64"))]
        if let Ok(kvm) = crate::vcpu::kvm::KvmBackend::new() {
            check_wake(&kvm);
        }
    }

    fn check_wake(backend: &dyn Backend) {
        use crate::vcpu::mem::{DEFAULT_GUEST_BASE, DEFAULT_GUEST_VSIZE};
        let entry = 0x1_0000;
        let word = entry + PAGE_SIZE;
        let mut mem = GuestMemory::new_split(DEFAULT_GUEST_BASE, DEFAULT_GUEST_VSIZE, 16 << 20);
        mem.set_guest_arch(Arch::X86_64).unwrap();
        mem.map(entry, PAGE_SIZE, Prot::rx()).unwrap();
        mem.map(word, PAGE_SIZE, Prot::rw()).unwrap();
        // syscall; mov edi, eax; mov eax, SYS_exit; syscall
        mem.write_init(entry, &[0x0f, 5, 0x89, 0xc7, 0xb8, 60, 0, 0, 0, 0x0f, 5])
            .unwrap();
        let mut vcpu = backend.new_vcpu(entry, word + PAGE_SIZE).unwrap();
        vcpu.set_reg(0, 202); // SYS_futex
        vcpu.set_reg(7, word);
        vcpu.set_reg(6, 128); // FUTEX_WAIT_PRIVATE
        assert!(matches!(
            vcpu.run(&mut mem).unwrap(),
            crate::vcpu::Exit::Syscall
        ));
        let mut mounts = MountTable::new();
        mounts.mount("/", Box::new(crate::fs::TmpFs::new()));
        let mut k = Kernel::new(Arch::X86_64, mounts);
        k.set_resources(crate::Resources::new(1, 16 << 20));
        k.set_guest_cpu(backend.name(), backend.guest_cpu());
        k.set_cpu_features(backend.cpu_features());
        k.boot(vcpu, mem);
        let key = super::super::futex::FutexKey::Private(0, word);
        {
            let sh = k.shared.get_mut().unwrap();
            let waiter = &mut sh.procs[0].as_mut().unwrap().info;
            waiter.futex_wait = Some(key);
            waiter.futex_bitset = u32::MAX;
            waiter.parked = true;
            waiter.retry_pc = Some(entry);
        }
        let opts = SnapshotOptions::default();
        k.snapshot(std::io::sink(), &opts).unwrap();
        // A sibling changes the word and wakes us before we run again.
        // Losing the wake would now cause EAGAIN on the reissued wait.
        {
            let sh = k.shared.get_mut().unwrap();
            sh.spaces[0]
                .lock()
                .unwrap()
                .write(word, &1u32.to_le_bytes())
                .unwrap();
            assert_eq!(Kernel::futex_wake_key(sh, key, 1, u32::MAX), 1);
        }
        let mut bytes = Vec::new();
        k.snapshot(&mut bytes, &opts).unwrap();
        assert_eq!(k.resume().unwrap(), 0, "source on {}", backend.name());
        let opts =
            RestoreOptions::default().backend(crate::vcpu::interpreter(Arch::X86_64).unwrap());
        let mut restored = Kernel::restore(&bytes[..], opts).unwrap();
        let sh = restored.kernel.shared.get_mut().unwrap();
        assert_eq!(sh.procs[0].as_ref().unwrap().info.retry_pc, Some(entry));
        assert_eq!(restored.kernel.resume().unwrap(), 0, "restored");
    }
}
