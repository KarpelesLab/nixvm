//! The public entry point: build a sandbox, then run a command in it.
//!
//! Two ways to run:
//!
//! * [`Sandbox::run`] is the `nixvm run` command line's: the guest gets the
//!   host's terminal as its stdio, the host's working directory at `/work`,
//!   starts in `/root`, kernel notices go to stderr, and the result is the
//!   exit code.
//! * [`Sandbox::execute`] is for embedding: the guest's stdio is what the
//!   builder was given ([`SandboxBuilder::stdin`], [`SandboxBuilder::stdout`],
//!   [`SandboxBuilder::stderr`]; nothing in, output discarded otherwise),
//!   nothing is printed, and the result is a [`RunOutcome`] — exit status,
//!   the limit that ended the run if one did, unsupported syscalls, the
//!   kernel's notices.
//!
//! Both honour the same configuration: the working directory
//! ([`SandboxBuilder::cwd`]), binds and filesystems at arbitrary guest paths
//! ([`SandboxBuilder::bind`], [`SandboxBuilder::mount`]) with or without the
//! implicit `/work` ([`SandboxBuilder::no_work_dir`]), the network
//! ([`SandboxBuilder::network`]), limits, the CPU backend.
//!
//! ```no_run
//! use nixvm::sandbox::{Capture, Network, Sandbox};
//!
//! let out = Capture::new();
//! let outcome = Sandbox::builder()
//!     .root_dir("/srv/alpine")
//!     .no_work_dir()
//!     .bind("/home/me/project", "/project")
//!     .cwd("/project")
//!     .network(Network::None)
//!     .wall_time(std::time::Duration::from_secs(30))
//!     .stdout(out.writer())
//!     .shell("echo hi; pwd")
//!     .execute()?;
//! assert_eq!(out.text(), "hi\n/project\n");
//! assert!(outcome.success());
//! # Ok::<(), nixvm::Error>(())
//! ```
//!
//! Either wires the pipeline end to end:
//!
//! 1. resolve + open the guest root image ([`crate::image`]),
//! 2. assemble the [`MountTable`]: overlay(squashfs root) + `/work` passthrough
//!    + tmpfs/proc/dev ([`crate::fs`]),
//! 3. create the guest address space and load the target ELF ([`crate::loader`]),
//! 4. select an execution backend and create the first vcpu ([`crate::vcpu`]),
//! 5. hand the vcpu to the [`Kernel`] run/serve loop ([`crate::kernel`]).
//!
//! Nothing here reads the process environment: the `NIXVM_*` switches come
//! from the settings installed in [`crate::env`] (none, unless the embedder
//! installs some), and everything else from the builder.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

pub mod control;
mod embed;
mod process_snapshots;
mod publish;
mod restore;
pub use crate::kernel::ProcessFailures;
pub use control::Controller;
pub use embed::{
    Capture, EgressFactory, FsFactory, LimitHit, Mount, Network, RunOutcome, Unsupported,
};
use embed::{FromShared, Io, SharedWriter, ToShared};
pub use process_snapshots::{ProcessSnapshot, ProcessSnapshots};
pub use publish::{Publish, Published};
pub use restore::RestoredSandbox;

use crate::Error;
use crate::abi::Arch;
#[cfg(any(unix, nixvm_linux))]
use crate::fs::Passthrough;
use crate::fs::{DevFs, MountFs, MountTable, Overlay, ProcFs, SysFs, TmpFs};
use crate::image::{ImageRef, ImageStore};
use crate::kernel::Kernel;
use crate::kernel::notice::{Notice, NoticeSink};
use crate::loader::{ProcessSpec, interp_path, load_dynamic_for_cpu, load_static_for_cpu};
use crate::timing::Phase;
use crate::vcpu::mem::PAGE_SIZE;
use crate::vcpu::{self, Backend, GuestMemory};

/// How the container comes up.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RunMode {
    /// The shell (or the given command) is PID 1. Network, `/etc`, and the
    /// environment are preconfigured host-side; there is no init and no service
    /// manager. The quickest way in.
    #[default]
    Nude,
    /// PID 1 is an init that runs the boot sequence (mounts, hostname, bring up
    /// loopback, then a login shell). Falls back to the shell if the root has no
    /// runnable init. (In-guest OpenRC/service scripts await dynamic linking; the
    /// boot-time host preconfiguration is applied in both modes today.)
    Booted,
}

/// Where the guest root filesystem (the overlay's read-only lower layer) comes
/// from.
#[derive(Debug, Clone, Default)]
pub enum RootSource {
    /// No root image: `/` is a bare writable tmpfs.
    #[default]
    Empty,
    /// A host directory used read-only as the lower layer (works without the
    /// `fstool` feature; the realistic "point me at an extracted rootfs" path).
    Dir(PathBuf),
    /// A host directory used directly as `/`, read-write: what the guest
    /// changes is changed on the host (to install packages into a root).
    DirWritable(PathBuf),
    /// A squashfs image file used read-only as the lower layer (needs `fstool`).
    Squashfs(PathBuf),
    /// A named image resolved through the [`ImageStore`] (squashfs; needs
    /// `fstool` and a cached image).
    Image(ImageRef),
    /// A Docker/OCI image (needs the `oci` feature): a registry name
    /// (`alpine:3.20`, `ghcr.io/o/i@sha256:…`, pulled with the `fetch`
    /// feature, blobs cached), or the path of a `docker save` archive or an
    /// OCI image layout (a tar or a directory). It's run as `docker run`
    /// would: [`Config::command`], when given, replaces its `Cmd`.
    Oci(String),
}

/// Default guest RAM ceiling: 8 GiB, reduced on a host without that much to spare
/// (see [`crate::limits::guest_memory_ceiling`]). The address space's layout is
/// [`GuestMemory::with_default_layout`]'s.
const DEFAULT_MEM_BYTES: u64 = 8 * 1024 * 1024 * 1024;

/// A fully-specified sandbox run.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone)]
pub struct Config {
    /// argv of the command to run inside the sandbox.
    pub command: Vec<String>,
    /// Host directory mounted at `/work` (defaults to the current dir), unless
    /// [`Config::mount_work`] is off.
    pub work_dir: PathBuf,
    /// Whether [`Config::work_dir`] is mounted at `/work` (the default).
    pub mount_work: bool,
    /// The guest working directory of the first process; `None` is `/root`
    /// (`/` when booted, the image's own for an image). Made if missing.
    pub cwd: Option<String>,
    /// The guest root image (used when `root` is [`RootSource::Image`]).
    pub image: ImageRef,
    /// Where the read-only root filesystem comes from.
    pub root: RootSource,
    /// How the container boots.
    pub mode: RunMode,
    /// Explicit init binary for [`RunMode::Booted`] (default `/sbin/init`).
    pub init: Option<String>,
    /// Number of virtual CPUs (host worker threads); `1` is single-threaded.
    /// What the VM boots with: [`Sandbox::resources`] changes it as it runs.
    pub ncpus: usize,
    /// The most CPUs the VM can be given while it runs
    /// ([`SandboxBuilder::max_cpus`]); `None` is [`Config::ncpus`].
    pub max_cpus: Option<usize>,
    /// Guest memory ceiling in bytes. What the VM boots with:
    /// [`Sandbox::resources`] changes it as it runs.
    pub mem_bytes: u64,
    /// The most guest memory the VM can be given while it runs
    /// ([`SandboxBuilder::max_mem_bytes`]); `None` is [`Config::mem_bytes`].
    pub max_mem_bytes: Option<u64>,
    #[cfg(any(unix, nixvm_linux))]
    shared_ram: bool,
    /// VM-wide resource ceilings.
    pub limits: crate::limits::Limits,
    /// Guest architecture (defaults to the host's native arch). Unless set
    /// explicitly ([`Config::arch_explicit`]), the PID-1 binary's ELF header
    /// decides: an x86-64 root runs as x86-64 on any host.
    pub arch: Arch,
    /// Whether [`Config::arch`] was chosen explicitly
    /// ([`SandboxBuilder::arch`]); then a PID-1 binary for another
    /// architecture is an error instead of switching the guest arch.
    pub arch_explicit: bool,
    /// For an image root ([`RootSource::Oci`]): the platform whose build to
    /// take; `None` is [`Config::arch`]'s ([`SandboxBuilder::platform`]).
    #[cfg(feature = "oci")]
    pub platform: Option<crate::oci::Platform>,
    /// For an image root named by tag: whether the registry is asked what
    /// the tag names ([`SandboxBuilder::pull_policy`]); `None` is
    /// `NIXVM_PULL`'s, else [`PullPolicy::Missing`](crate::oci::PullPolicy).
    #[cfg(feature = "oci")]
    pub pull: Option<crate::oci::PullPolicy>,
    /// Force the software interpreter instead of the best hardware backend.
    /// Used by CI, the browser (wasm) target, and for portability.
    pub prefer_interp: bool,
    /// The engine a software CPU runs on ([`SandboxBuilder::engine`]);
    /// `None` is what `NIXVM_JIT` names, its interpreter by default.
    pub engine: Option<vcpu::rsemu::Engine>,
    /// Extra host directories shared into the sandbox ("holes"): specific,
    /// chosen paths — never the whole home.
    pub binds: Vec<Bind>,
    /// Filesystems of the embedder's, at guest paths (after the binds).
    pub mounts: Vec<Mount>,
    /// Native ext4 volumes, opened afresh for each run.
    qcow2: Vec<Qcow2Mount>,
    /// Files read from URLs, at guest paths ([`SandboxBuilder::url_file`]).
    #[cfg(all(feature = "fetch", not(target_arch = "wasm32")))]
    pub url_files: Vec<(String, crate::fs::UrlFile)>,
    /// What the guest's sockets can reach; `None` leaves it to the installed
    /// `NIXVM_NET` setting ([`crate::env`]), which is loopback only unless
    /// set.
    pub network: Option<Network>,
    /// Extra `KEY=VALUE` entries appended to the guest environment, overriding
    /// the preconfigured defaults on a key collision.
    pub env: Vec<String>,
    /// Directories appended to colon-separated guest environment variables
    /// (`PATH`, `LD_LIBRARY_PATH`): `(key, dir)`, after [`Config::env`] and
    /// an image's own environment ([`SandboxBuilder::env_path`]).
    pub env_paths: Vec<(String, String)>,
    /// The host's NVIDIA driver, given to the guest: off unless asked for
    /// ([`SandboxBuilder::nvidia`]; read [`crate::nvidia`] first).
    pub nvidia: Option<crate::nvidia::NvidiaHost>,
    /// Syscalls refused to every guest task; `None` leaves the kernel's own
    /// default (`NIXVM_DENY_SYSCALLS`).
    pub syscall_policy: Option<crate::policy::SyscallPolicy>,
    /// For an image root ([`RootSource::Oci`]): replaces its entrypoint.
    pub entrypoint: Option<Vec<String>>,
    /// The user PID 1 runs as (`user`, `uid`, `user:group`), looked up in the
    /// root's `/etc/passwd`; for an image root it replaces the image's user.
    pub user: Option<String>,
    /// The built-in Wayland display the guest gets, if any (see
    /// [`SandboxBuilder::display`]).
    pub display: Option<crate::display::Display>,
    /// Whether the display also runs X11 apps, through the guest's Xwayland
    /// (see [`SandboxBuilder::x11`]).
    pub x11: bool,
    /// The KMS display and input devices the guest gets, if any (see
    /// [`SandboxBuilder::kms`]).
    pub kms: Option<crate::kernel::ConsoleDevices>,
    /// The sound card the guest gets, if any (see
    /// [`SandboxBuilder::sound`]).
    pub sound: Option<crate::kernel::sound::Sound>,
    /// The virtual GPU the guest gets (see [`SandboxBuilder::gpu`]); `None`
    /// leaves it to `NIXVM_GPU`.
    #[cfg(feature = "gpu")]
    pub gpu: Option<crate::gpu::GpuDevice>,
    /// Where to write a snapshot of the machine as PID 1 exits, if anywhere
    /// ([`SandboxBuilder::snapshot_on_exit`]).
    pub snapshot_on_exit: Option<PathBuf>,
    /// Where to write a snapshot of the machine if the run fails
    /// ([`SandboxBuilder::snapshot_on_failure`]).
    pub(crate) snapshot_on_failure: Option<SnapSink>,
    /// Which process failures leave a snapshot, and where
    /// ([`SandboxBuilder::snapshot_on_process_failure`]).
    pub process_snapshots: Option<ProcessSnapshots>,
    /// Stdio and the notice sink (see [`SandboxBuilder::stdout`] and co).
    pub(crate) io: Io,
    /// The ports published to the host ([`SandboxBuilder::publish`]): none
    /// by default.
    pub published: Vec<Publish>,
    /// Whether the embedder connects into the guest itself
    /// ([`SandboxBuilder::inbound`]).
    pub inbound: bool,
}

#[derive(Debug, Clone)]
struct Qcow2Mount {
    guest: String,
    path: PathBuf,
    max_bytes: Option<u64>,
    overlay: bool,
}

impl Qcow2Mount {
    fn open(&self) -> Result<Box<dyn MountFs>, Error> {
        #[cfg(all(feature = "fstool", not(target_arch = "wasm32")))]
        {
            let fs = if self.guest == "/" && !self.overlay {
                crate::fs::FsToolMount::open_existing_qcow2(&self.path, self.max_bytes)
            } else {
                crate::fs::FsToolMount::open_qcow2(&self.path, self.max_bytes)
            }
            .map_err(|e| {
                Error::Config(format!(
                    "qcow2 {} at {}: {e}",
                    self.path.display(),
                    self.guest
                ))
            })?;
            Ok(Box::new(fs))
        }
        #[cfg(not(all(feature = "fstool", not(target_arch = "wasm32"))))]
        {
            let _ = (&self.path, self.max_bytes);
            Err(Error::Config(
                "qcow2 requires a native build with the fstool feature".into(),
            ))
        }
    }
}

/// A host directory shared into the sandbox at a guest mount point.
#[derive(Debug, Clone)]
pub struct Bind {
    pub host: PathBuf,
    pub guest: String,
    pub read_only: bool,
}

impl Config {
    fn guest_arch_default() -> Arch {
        Arch::host_native().unwrap_or(Arch::Aarch64)
    }
}

/// Builder for a [`Sandbox`].
#[derive(Debug, Clone)]
pub struct SandboxBuilder {
    config: Config,
}

impl Default for SandboxBuilder {
    fn default() -> Self {
        let arch = Config::guest_arch_default();
        Self {
            config: Config {
                command: Vec::new(),
                work_dir: std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
                mount_work: true,
                cwd: None,
                image: ImageRef::default_for(arch),
                root: RootSource::Empty,
                mode: RunMode::Nude,
                init: None,
                // NIXVM_CPUS=N runs guest compute on N host worker threads (the
                // SMP scheduler); unset or unparseable means 1 (serial). An
                // explicit `.ncpus()` on the builder still overrides this.
                ncpus: crate::env::var("NIXVM_CPUS")
                    .and_then(|s| s.trim().parse::<usize>().ok())
                    .map_or(1, |n| n.max(1)),
                max_cpus: None,
                mem_bytes: DEFAULT_MEM_BYTES,
                max_mem_bytes: None,
                #[cfg(any(unix, nixvm_linux))]
                shared_ram: false,
                limits: crate::limits::Limits::for_this_host(),
                arch,
                arch_explicit: false,
                #[cfg(feature = "oci")]
                platform: None,
                #[cfg(feature = "oci")]
                pull: None,
                prefer_interp: false,
                engine: None,
                binds: Vec::new(),
                mounts: Vec::new(),
                qcow2: Vec::new(),
                #[cfg(all(feature = "fetch", not(target_arch = "wasm32")))]
                url_files: Vec::new(),
                network: None,
                env: Vec::new(),
                env_paths: Vec::new(),
                nvidia: None,
                syscall_policy: None,
                entrypoint: None,
                user: None,
                display: None,
                x11: false,
                kms: None,
                sound: None,
                #[cfg(feature = "gpu")]
                gpu: None,
                snapshot_on_exit: None,
                snapshot_on_failure: None,
                process_snapshots: None,
                io: Io::default(),
                published: Vec::new(),
                inbound: false,
            },
        }
    }
}

impl SandboxBuilder {
    /// Request descriptor-backed guest RAM for same-host live updates.
    /// Falls back to private RAM and streamed transfer when unavailable.
    #[cfg(any(unix, nixvm_linux))]
    #[must_use]
    pub fn shared_ram(mut self, enabled: bool) -> Self {
        self.config.shared_ram = enabled;
        self
    }

    /// Set the command (argv) to run in the sandbox.
    #[must_use]
    pub fn command<I, S>(mut self, argv: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.config.command = argv.into_iter().map(Into::into).collect();
        self
    }

    /// Run `script` with `/bin/sh -c` (sets the [command](Self::command)).
    #[must_use]
    pub fn shell(self, script: impl Into<String>) -> Self {
        self.command(["/bin/sh".to_string(), "-c".to_string(), script.into()])
    }

    /// Set the host directory exposed as `/work`, read-write
    /// ([`bind_ro`](Self::bind_ro) to `/work` after
    /// [`no_work_dir`](Self::no_work_dir) for a read-only one). As in any
    /// [`bind`](Self::bind), nixvm's own cache directory is read-only for
    /// the guest if `dir` holds it.
    #[must_use]
    pub fn work_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.config.work_dir = dir.into();
        self.config.mount_work = true;
        self
    }

    /// Don't mount anything at `/work`: the guest sees only the root and what
    /// is bound or mounted explicitly.
    #[must_use]
    pub fn no_work_dir(mut self) -> Self {
        self.config.mount_work = false;
        self
    }

    /// Start the first process in guest directory `dir` (absolute; made, with
    /// its parents, if the root lacks it). `PWD` follows unless set with
    /// [`env`](Self::env).
    #[must_use]
    pub fn cwd(mut self, dir: impl Into<String>) -> Self {
        self.config.cwd = Some(dir.into());
        self
    }

    /// Mount a filesystem of one's own at guest path `guest` (made, with its
    /// parents, if missing), e.g. a host directory behind a policy layer.
    /// `make` is called once per run.
    #[must_use]
    pub fn mount<F>(mut self, guest: impl Into<String>, make: F) -> Self
    where
        F: Fn() -> Box<dyn MountFs> + Send + Sync + 'static,
    {
        self.config.mounts.push(Mount {
            guest: guest.into(),
            fs: Arc::new(make),
        });
        self
    }

    /// Give the guest `file` — a URL opened with
    /// [`UrlClient::open`](crate::fs::UrlClient::open) — as the read-only
    /// regular file at guest path `guest` (absolute): its reads are served
    /// by the host from the URL ([`crate::fs::urlfs`]), the guest needs no
    /// network. The file's directory becomes a read-only directory of the
    /// URL files given in it, hiding what the root had there (`/in` is a
    /// good place). A path with no usable file name, or not in a directory
    /// below `/`, is ignored; a path given
    /// twice gets the last file.
    ///
    /// ```no_run
    /// use nixvm::{Sandbox, fs::UrlClient};
    /// let client = UrlClient::new().max_fetch(256 << 20);
    /// let video = client.open("https://example.com/clip.mp4")?;
    /// Sandbox::builder()
    ///     .url_file("/in/clip.mp4", video)
    ///     .command(["ffprobe", "/in/clip.mp4"])
    ///     .run()?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[cfg(all(feature = "fetch", not(target_arch = "wasm32")))]
    #[must_use]
    pub fn url_file(mut self, guest: impl Into<String>, file: crate::fs::UrlFile) -> Self {
        let guest = guest.into();
        self.config.url_files.retain(|(g, _)| *g != guest);
        self.config.url_files.push((guest, file));
        self
    }

    /// What the guest's sockets can reach: [`Network::None`] (loopback only),
    /// [`Network::Host`], or an egress backend of one's own. Without this, the
    /// installed `NIXVM_NET` setting decides ([`crate::env`]; loopback only
    /// unless the embedder installed `NIXVM_NET=host`).
    #[must_use]
    pub fn network(mut self, network: Network) -> Self {
        self.config.network = Some(network);
        self
    }

    /// Publish a TCP port of the guest's on the host: connections to the
    /// host's port go to whatever in the guest listens on
    /// [`Publish::guest_port`]. Off unless called (nothing outside connects
    /// in otherwise), once for each port. The host's side is its loopback
    /// addresses unless the port names another, and a port the system
    /// chooses unless it names one: [`Sandbox::publish_ports`] says which.
    /// It changes nothing of what the guest itself can reach
    /// ([`SandboxBuilder::network`]). See `docs/publish.md`.
    ///
    /// ```no_run
    /// use nixvm::sandbox::{Publish, Sandbox};
    ///
    /// let sandbox = Sandbox::builder()
    ///     .root_dir("/srv/alpine")
    ///     .publish(Publish::tcp(80).on_port(8080))
    ///     .shell("echo hello | nc -l -p 80")
    ///     .build();
    /// // Bound before anything runs: 127.0.0.1:8080 and [::1]:8080.
    /// for port in sandbox.publish_ports()? {
    ///     println!("{port}");
    /// }
    /// sandbox.run()?;
    /// # Ok::<(), nixvm::Error>(())
    /// ```
    #[must_use]
    pub fn publish(mut self, port: Publish) -> Self {
        self.config.published.push(port);
        self
    }

    /// Say that the embedder will connect to the guest's listening sockets
    /// itself, with no port of the host involved: through
    /// [`Controller::ingress`] once the machine runs
    /// ([`crate::kernel::Ingress`]). The run then keeps that way in open
    /// from its start, so that a guest with nothing left to do but wait for
    /// a connection waits for one; without this (and with no port
    /// published) nothing outside could ever make one, and the run ends as
    /// deadlocked.
    #[must_use]
    pub fn inbound(mut self) -> Self {
        self.config.inbound = true;
        self
    }

    /// Feed the guest's stdin (fd 0) from `r`. Without this
    /// [`Sandbox::execute`] gives it an empty stdin, and [`Sandbox::run`]
    /// the host's. Clones of the builder share `r`.
    #[must_use]
    pub fn stdin(mut self, r: impl std::io::Read + Send + 'static) -> Self {
        self.config.io.stdin = Some(Arc::new(Mutex::new(r)));
        self
    }

    /// Send the guest's stdout (fd 1) to `w`. Without this
    /// [`Sandbox::execute`] discards it, and [`Sandbox::run`] writes it to the
    /// host's. Clones of the builder share `w`.
    #[must_use]
    pub fn stdout(mut self, w: impl std::io::Write + Send + 'static) -> Self {
        self.config.io.stdout = Some(Arc::new(Mutex::new(w)));
        self
    }

    /// Send the guest's stderr (fd 2) to `w` (see [`stdout`](Self::stdout)).
    #[must_use]
    pub fn stderr(mut self, w: impl std::io::Write + Send + 'static) -> Self {
        self.config.io.stderr = Some(Arc::new(Mutex::new(w)));
        self
    }

    /// Call `f` with each [notice](Notice) the kernel makes, as it's made —
    /// faults, limits, policy denials, traces. Without this
    /// [`Sandbox::execute`] prints nothing (the notices are in its
    /// [`RunOutcome`]), and [`Sandbox::run`] prints them on stderr.
    #[must_use]
    pub fn on_notice<F>(mut self, f: F) -> Self
    where
        F: Fn(&Notice) + Send + Sync + 'static,
    {
        self.config.io.notices = Some(Arc::new(f));
        self
    }

    /// Kill the guest once it has run for `limit` of wall-clock time (sets
    /// [`Limits::wall_time`](crate::limits::Limits::wall_time)).
    #[must_use]
    pub fn wall_time(mut self, limit: std::time::Duration) -> Self {
        self.config.limits.wall_time = Some(limit);
        self
    }

    /// Set the guest memory ceiling in bytes.
    #[must_use]
    pub fn mem_bytes(mut self, bytes: u64) -> Self {
        self.config.mem_bytes = bytes;
        self
    }

    /// Reserve room for the guest's memory to grow to `bytes` while it runs
    /// ([`Resources::set_memory`](crate::resources::Resources::set_memory)
    /// on [`Sandbox::resources`]). The reservation is host address space,
    /// not memory: only what the guest is given costs anything.
    #[must_use]
    pub fn max_mem_bytes(mut self, bytes: u64) -> Self {
        self.config.max_mem_bytes = Some(bytes);
        self
    }

    /// Set the VM-wide resource ceilings. The default is
    /// [`Limits::for_this_host`](crate::limits::Limits::for_this_host).
    #[must_use]
    pub fn limits(mut self, limits: crate::limits::Limits) -> Self {
        self.config.limits = limits;
        self
    }

    /// Refuse syscalls to every guest task (see [`crate::policy`]). The default
    /// is what `NIXVM_DENY_SYSCALLS` says, or nothing.
    #[must_use]
    pub fn syscall_policy(mut self, policy: crate::policy::SyscallPolicy) -> Self {
        self.config.syscall_policy = Some(policy);
        self
    }

    /// Force the software interpreter backend (portable / wasm / CI).
    #[must_use]
    pub fn prefer_interp(mut self, yes: bool) -> Self {
        self.config.prefer_interp = yes;
        self
    }

    /// Run the software CPU, when the guest gets one (a 32-bit ARM guest, a
    /// guest of another architecture than the host's, a host without
    /// hardware virtualization, [`SandboxBuilder::prefer_interp`]), on
    /// `engine` instead of what `NIXVM_JIT` names. The translating engines
    /// need a build with the `rsemu-jit` feature (starting the sandbox
    /// fails without), and
    /// [`Engine::JitHost`](vcpu::rsemu::Engine::JitHost) writes executable
    /// host code made from guest code into this process: see
    /// docs/rsemu-parity.md, "Translating engines", for what they run and
    /// what they don't yet do as the interpreter does.
    #[must_use]
    pub fn engine(mut self, engine: vcpu::rsemu::Engine) -> Self {
        self.config.engine = Some(engine);
        self
    }

    /// Share a specific host directory into the sandbox at `guest`, read-write.
    ///
    /// If the directory holds nixvm's own cache (`~/.nixvm`, or what
    /// `NIXVM_CACHE` names: a share of the home directory does), the images
    /// and packages kept there stay read-only for the guest
    /// ([`Passthrough::protect`](crate::fs::Passthrough::protect)): what a
    /// later run starts from is never a guest's to write.
    #[must_use]
    pub fn bind(mut self, host: impl Into<PathBuf>, guest: impl Into<String>) -> Self {
        self.config.binds.push(Bind {
            host: host.into(),
            guest: guest.into(),
            read_only: false,
        });
        self
    }

    /// Share a specific host directory into the sandbox at `guest`, read-only.
    #[must_use]
    pub fn bind_ro(mut self, host: impl Into<PathBuf>, guest: impl Into<String>) -> Self {
        self.config.binds.push(Bind {
            host: host.into(),
            guest: guest.into(),
            read_only: true,
        });
        self
    }

    /// Add a `KEY=VALUE` entry to the guest environment (overrides the
    /// preconfigured default for that key).
    #[must_use]
    pub fn env(mut self, kv: impl Into<String>) -> Self {
        self.config.env.push(kv.into());
        self
    }

    /// Append `dir` to the guest's colon-separated variable `key` (`PATH`,
    /// `LD_LIBRARY_PATH`): `key=dir` if nothing else sets it. Applied after
    /// [`SandboxBuilder::env`] and an image's environment.
    #[must_use]
    pub fn env_path(mut self, key: impl Into<String>, dir: impl Into<String>) -> Self {
        self.config.env_paths.push((key.into(), dir.into()));
        self
    }

    /// Give the guest the host's NVIDIA GPU (CUDA, NVENC, NVDEC): its device
    /// nodes, proxied to the host's driver (see [`crate::nvidia`], and
    /// [`crate::nvidia::probe`] for `host`). **This exposes the host's NVIDIA
    /// kernel driver to the guest**: a large attack surface, so a weaker
    /// sandbox for hostile input. The guest needs the userspace driver of
    /// exactly the loaded module's version: `azusa::Azusa::nvidia` sets
    /// that up, for any root. Needs KVM on an x86-64 Linux host: running
    /// fails otherwise.
    #[must_use]
    pub fn nvidia(mut self, host: crate::nvidia::NvidiaHost) -> Self {
        self.config.nvidia = Some(host);
        self
    }

    /// Whether [`SandboxBuilder::mount`] put a filesystem at `guest`.
    #[must_use]
    pub fn mounts_at(&self, guest: &str) -> bool {
        self.config.mounts.iter().any(|m| m.guest == guest)
            || self.config.qcow2.iter().any(|m| m.guest == guest)
    }

    /// Use a host directory (an extracted rootfs) read-only as the guest root.
    #[must_use]
    pub fn root_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.config.root = RootSource::Dir(dir.into());
        self
    }

    /// Write a snapshot of the machine to `path` as PID 1 exits, before
    /// anything of it is torn down (docs/snapshot.md): every process, its
    /// memory and descriptors, the in-memory filesystems — what a failed run
    /// leaves to be inspected (`nixvm snapshot info`) or restored. If the
    /// machine holds state snapshots don't cover yet, the run still goes on
    /// and [`RunOutcome::snapshot`] says why there is none.
    #[must_use]
    pub fn snapshot_on_exit(mut self, path: impl Into<PathBuf>) -> Self {
        self.config.snapshot_on_exit = Some(path.into());
        self
    }

    /// Write a snapshot of the machine to `path` if the run fails — PID 1
    /// exits with a status other than 0, is killed by a signal it doesn't
    /// handle, or a VM-wide time limit ([`SandboxBuilder::wall_time`],
    /// [`crate::limits::Limits::cpu_time`]) ends the run — taken before
    /// anything of the machine is torn down: the failed build, every
    /// process still there, its files in `/tmp` and on the overlay, to be
    /// looked at offline (`nixvm snapshot info`, `ls`, `extract`) or
    /// restored. Nothing is written (the file isn't made) if the run
    /// succeeds. [`RunOutcome::snapshot`] says how it went. (A process the
    /// out-of-memory killer kills takes its own way out; the snapshot is
    /// taken when PID 1 fails because of it. PID 1 itself dying of a fault
    /// — `SIGSEGV`, `SIGBUS`, its own out-of-memory kill — is snapshotted
    /// on the faulting instruction, the fault's address in the manifest.)
    #[must_use]
    pub fn snapshot_on_failure(mut self, path: impl Into<PathBuf>) -> Self {
        self.config.snapshot_on_failure = Some(SnapSink::Path(path.into()));
        self
    }

    /// Write a snapshot of the machine whenever a process of it — any, not
    /// only PID 1 — crashes: the `cc1` that segfaults in the middle of a
    /// build, the test that aborts, long before PID 1 fails because of it
    /// (docs/snapshot.md § 8). `to` is a [`ProcessSnapshots`], or just the
    /// file name pattern (`"crash-%p.nxs"`: `%p` the pid, `%e` the command
    /// name, `%s` the signal, `%n` the snapshot's number): then crashes
    /// only ([`ProcessFailures::Crashes`]) and the run's first
    /// [`ProcessSnapshots::DEFAULT_LIMIT`].
    ///
    /// Each is taken with the machine stopped and the process held on its
    /// way out — on the faulting instruction for a fault, the signal
    /// pending for another signal, about to issue its `exit` again for an
    /// exit status — everything of it still there: `nixvm snapshot info`
    /// says which process and why, `nixvm snapshot core` makes a core file
    /// of it for a debugger, and restored it ends the same way again.
    /// [`RunOutcome::process_snapshots`] lists what was written. With
    /// [`SandboxBuilder::snapshot_on_failure`] (or `_on_exit`) as well,
    /// PID 1's own end is that one's.
    #[must_use]
    pub fn snapshot_on_process_failure(mut self, to: impl Into<ProcessSnapshots>) -> Self {
        self.config.process_snapshots = Some(to.into());
        self
    }

    /// [`SandboxBuilder::snapshot_on_failure`] into `w` (clones of the
    /// builder share it: each failed run writes a snapshot into it).
    #[must_use]
    pub fn snapshot_on_failure_to(mut self, w: impl std::io::Write + Send + 'static) -> Self {
        self.config.snapshot_on_failure = Some(SnapSink::Writer(Arc::new(Mutex::new(w))));
        self
    }

    /// Use a host directory as the guest root, read-write: the guest's
    /// changes land on the host ([`RootSource::DirWritable`]).
    #[must_use]
    pub fn root_dir_writable(mut self, dir: impl Into<PathBuf>) -> Self {
        self.config.root = RootSource::DirWritable(dir.into());
        self
    }

    /// Mount a persistent writable ext4 disk. A new file is formatted
    /// as a growing qcow2 volume. At `/` an existing bootable disk is
    /// required. The optional cap is in virtual bytes, including ext4's
    /// metadata. See docs/qcow2.md. Requires the native `fstool` feature.
    #[must_use]
    pub fn mount_qcow2(
        mut self,
        guest: impl Into<String>,
        path: impl Into<PathBuf>,
        max_bytes: Option<u64>,
    ) -> Self {
        self.config.qcow2.push(Qcow2Mount {
            guest: guest.into(),
            path: path.into(),
            max_bytes,
            overlay: false,
        });
        self
    }

    /// Boot a prepopulated whole ext4 qcow2 disk read-write.
    #[must_use]
    pub fn root_qcow2(self, path: impl Into<PathBuf>, max_bytes: Option<u64>) -> Self {
        self.mount_qcow2("/", path, max_bytes)
    }

    /// Persist changes to the configured read-only root in an auto-growing
    /// ext4 qcow2 upper. The root itself stays unchanged.
    #[must_use]
    pub fn overlay_qcow2(mut self, path: impl Into<PathBuf>, max_bytes: Option<u64>) -> Self {
        self.config.qcow2.push(Qcow2Mount {
            guest: "/".into(),
            path: path.into(),
            max_bytes,
            overlay: true,
        });
        self
    }

    /// Use a squashfs image file read-only as the guest root (needs `fstool`).
    #[must_use]
    pub fn root_squashfs(mut self, path: impl Into<PathBuf>) -> Self {
        self.config.root = RootSource::Squashfs(path.into());
        self
    }

    /// Resolve the guest root through the image store (needs `fstool` + cache).
    #[must_use]
    pub fn root_image(mut self, image: ImageRef) -> Self {
        self.config.root = RootSource::Image(image);
        self
    }

    /// Choose the boot mode ([`RunMode::Nude`] or [`RunMode::Booted`]).
    #[must_use]
    pub fn mode(mut self, mode: RunMode) -> Self {
        self.config.mode = mode;
        self
    }

    /// Set an explicit init binary for [`RunMode::Booted`].
    #[must_use]
    pub fn init(mut self, path: impl Into<String>) -> Self {
        self.config.init = Some(path.into());
        self
    }

    /// Set the number of virtual CPUs (host worker threads for guest compute).
    #[must_use]
    pub fn ncpus(mut self, n: usize) -> Self {
        self.config.ncpus = n.max(1);
        self
    }

    /// Let the VM have up to `n` CPUs while it runs
    /// ([`Resources::set_cpus`](crate::resources::Resources::set_cpus) on
    /// [`Sandbox::resources`]): the guest's `possible` CPUs. More than one
    /// runs the SMP scheduler, even while only one CPU is online.
    #[must_use]
    pub fn max_cpus(mut self, n: usize) -> Self {
        self.config.max_cpus = Some(n.max(1));
        self
    }

    /// Set the guest architecture (and the default root image's). Without
    /// this, the architecture follows the PID-1 binary's ELF header.
    #[must_use]
    pub fn arch(mut self, arch: Arch) -> Self {
        self.config.arch = arch;
        self.config.arch_explicit = true;
        self.config.image.arch = arch;
        #[cfg(feature = "oci")]
        {
            self.config.platform = None;
        }
        self
    }

    /// Take `platform`'s build of the image ([`SandboxBuilder::image`]), and
    /// run the guest as its architecture ([`SandboxBuilder::arch`] with
    /// [`Platform::arch`](crate::oci::Platform::arch)): `linux/arm/v7`'s
    /// boots on [`Arch::Aarch64`], its 32-bit programs run as such.
    #[cfg(feature = "oci")]
    #[must_use]
    pub fn platform(self, platform: crate::oci::Platform) -> Self {
        let mut b = self.arch(platform.arch());
        b.config.platform = Some(platform);
        b
    }

    /// Whether the registry is asked what the image's tag names
    /// ([`SandboxBuilder::image`]), as `docker run --pull` says:
    /// [`PullPolicy::Missing`](crate::oci::PullPolicy::Missing) (the
    /// default) starts a tag resolved before from the image cache with no
    /// request at all, `Always` asks at every start, `Never` starts only
    /// what the cache holds. Without this, `NIXVM_PULL` says.
    #[cfg(feature = "oci")]
    #[must_use]
    pub fn pull_policy(mut self, policy: crate::oci::PullPolicy) -> Self {
        self.config.pull = Some(policy);
        self
    }

    /// Run a Docker/OCI image: a registry name or an archive path (see
    /// [`RootSource::Oci`]).
    #[must_use]
    pub fn image(mut self, name: impl Into<String>) -> Self {
        self.config.root = RootSource::Oci(name.into());
        self
    }

    /// Replace the image's entrypoint (`docker run --entrypoint`).
    #[must_use]
    pub fn entrypoint<I, S>(mut self, argv: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.config.entrypoint = Some(argv.into_iter().map(Into::into).collect());
        self
    }

    /// Run PID 1 as `user` (`docker run --user`), any root, not just an image.
    #[must_use]
    pub fn user(mut self, user: impl Into<String>) -> Self {
        self.config.user = Some(user.into());
        self
    }

    /// Give the guest a `width` × `height` Wayland display that nixvm
    /// composites itself ([`crate::display`]): its socket is
    /// [`crate::display::DEFAULT_SOCKET`], and the guest's environment gets
    /// `WAYLAND_DISPLAY` and an `XDG_RUNTIME_DIR` unless they're set. Read
    /// its frames through [`Sandbox::display`].
    #[must_use]
    pub fn display(mut self, width: u32, height: u32) -> Self {
        self.config.display = Some(crate::display::Display::new(width, height));
        self
    }

    /// Run X11 apps on the display too (a 1024×768 one if none was asked
    /// for): the guest's own Xwayland (which the root must have, as
    /// `/usr/bin/Xwayland`), rootless, with nixvm as its window manager —
    /// X windows follow the display's window policy and share its
    /// clipboard. nixvm makes the X socket (`/tmp/.X11-unix/X0`), sets
    /// `DISPLAY=:0` unless it is set, and runs the command under `/bin/sh`,
    /// which starts Xwayland in the background first (see
    /// [`crate::display::x11_command`]).
    #[must_use]
    pub fn x11(mut self) -> Self {
        if self.config.display.is_none() {
            self = self.display(1024, 768);
        }
        self.config.x11 = true;
        self
    }

    /// Give the guest a KMS display and input devices — `/dev/dri/card0`
    /// with one connector preferring `width` × `height`, a keyboard
    /// `/dev/input/event0` and an absolute pointer `event1` — for an X
    /// server or Wayland compositor of its own to drive (see
    /// [`crate::kernel::kms`]). The guest's environment gets an
    /// `XDG_RUNTIME_DIR` unless it sets one. Show it and send it input
    /// through [`Sandbox::kms`]. Instead of [`Self::display`]: one or the
    /// other makes the picture.
    #[must_use]
    pub fn kms(mut self, width: u32, height: u32) -> Self {
        self.config.kms = Some(crate::kernel::ConsoleDevices::new(width, height));
        self
    }

    /// Give the guest a sound card — ALSA's `/dev/snd/controlC0` and a PCM
    /// device to play to (`pcmC0D0p`) and record from (`pcmC0D0c`), found
    /// through `/proc/asound`, sysfs and udev as a real card is (see
    /// [`crate::kernel::sound`]). What plays and what to record go through
    /// [`Sandbox::sound`], and the [`Sandbox::console`] a frontend serves
    /// carries them. Not implied by a display: ask for it.
    #[must_use]
    pub fn sound(mut self) -> Self {
        self.config.sound = Some(crate::kernel::sound::Sound::new());
        self
    }

    /// Give the guest the virtual GPU `dev` (`/dev/dri/renderD128`) instead
    /// of whatever `NIXVM_GPU` asks for.
    #[cfg(feature = "gpu")]
    #[must_use]
    pub fn gpu(mut self, dev: crate::gpu::GpuDevice) -> Self {
        self.config.gpu = Some(dev);
        self
    }

    /// Finish building.
    #[must_use]
    pub fn build(self) -> Sandbox {
        let c = &self.config;
        let resources = crate::resources::Resources::new(c.ncpus, c.mem_bytes)
            .with_max_cpus(c.max_cpus.unwrap_or(c.ncpus))
            .with_max_memory(c.max_mem_bytes.unwrap_or(c.mem_bytes));
        Sandbox {
            config: self.config,
            resources,
            slot: Arc::new(Mutex::new(None)),
            published: Arc::new(Mutex::new(None)),
        }
    }

    /// Build and run in one step; returns the guest exit code (see
    /// [`Sandbox::run`]).
    pub fn run(self) -> Result<i32, Error> {
        self.build().run()
    }

    /// Build and run in one step for an embedder (see [`Sandbox::execute`]).
    pub fn execute(self) -> Result<RunOutcome, Error> {
        self.build().execute()
    }
}

/// Start handing the connections the published ports take to `kernel`'s
/// guest; they close when the result is dropped.
fn serve_published(
    bound: Option<publish::Bound>,
    kernel: &Kernel,
) -> Result<Option<impl Sized + use<>>, Error> {
    bound
        .map(|b| b.start(kernel.ingress()))
        .transpose()
        .map_err(|e| Error::Config(format!("published ports: {e}")))
}

/// A configured sandbox, ready to run a command.
#[derive(Debug, Clone)]
pub struct Sandbox {
    config: Config,
    resources: crate::resources::Resources,
    /// The running machine's snapshot handle, while it runs.
    slot: control::Slot,
    /// The host's sockets of the published ports, when bound ahead of the
    /// run ([`Sandbox::publish_ports`]); the run takes them.
    published: Arc<Mutex<Option<publish::Bound>>>,
}

impl Sandbox {
    #[must_use]
    pub fn builder() -> SandboxBuilder {
        SandboxBuilder::default()
    }

    /// Bind the published ports ([`SandboxBuilder::publish`]) now, ahead of
    /// the run, and say where each listens: the port the system chose where
    /// none was named, and both loopback addresses where no address was.
    /// The next [`Sandbox::run`] or [`Sandbox::execute`] serves them, and
    /// closes them when it ends; a connection made before then waits in
    /// the host's queue. Without this call the run binds them itself as it
    /// starts. With no port published, the list is empty.
    ///
    /// # Errors
    /// A port that can't be bound (in use, not this host's address, not
    /// allowed), named in the message; published ports together with a
    /// snapshot on exit, on failure or of process failures, which would
    /// be refused when its time came (a snapshot doesn't record the ports).
    pub fn publish_ports(&self) -> Result<Vec<Published>, Error> {
        if self.config.published.is_empty() {
            return Ok(Vec::new());
        }
        let c = &self.config;
        if c.snapshot_on_exit.is_some()
            || c.snapshot_on_failure.is_some()
            || c.process_snapshots.is_some()
        {
            return Err(Error::Config(
                "published ports (-p) and a snapshot on exit or on failure can't be had \
                 together: a snapshot doesn't record the ports"
                    .into(),
            ));
        }
        let mut bound = self
            .published
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if bound.is_none() {
            *bound = Some(publish::Bound::bind(&self.config.published).map_err(Error::Config)?);
        }
        Ok(bound
            .as_ref()
            .map(publish::Bound::ports)
            .unwrap_or_default())
    }

    /// The published ports' sockets for a run that starts: bound now,
    /// unless they already are.
    fn take_published(&self) -> Result<Option<publish::Bound>, Error> {
        self.publish_ports()?;
        Ok(self
            .published
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take())
    }

    #[must_use]
    pub fn config(&self) -> &Config {
        &self.config
    }

    /// The VM's CPUs and memory: a handle to change them from another
    /// thread while [`Sandbox::run`] runs (see [`crate::resources`]). Set
    /// before a run, they are what it boots with. Clones of this sandbox
    /// share it.
    #[must_use]
    pub fn resources(&self) -> crate::resources::Resources {
        self.resources.clone()
    }

    /// A handle to snapshot, stop or resize this sandbox's run from another
    /// thread while [`Sandbox::run`] (or [`Sandbox::execute`]) runs. Clones
    /// of this sandbox share it.
    #[must_use]
    pub fn controller(&self) -> Controller {
        Controller::new(Arc::clone(&self.slot), self.resources.clone())
    }

    /// Snapshot the running sandbox into `w` from another thread (see
    /// [`Controller::snapshot`]); it carries on.
    pub fn snapshot(
        &self,
        w: impl std::io::Write + Send + 'static,
    ) -> Result<(), crate::snapshot::SnapshotError> {
        self.controller().snapshot(w)
    }

    /// Build a sandbox from the snapshot `r` holds, to carry on its machine
    /// where it was (docs/snapshot.md): in this process or another, on any
    /// backend, with the CPUs, memory and network `opts` give it. Give the
    /// result its stdio, limits, … and run it.
    ///
    /// ```no_run
    /// use nixvm::kernel::RestoreOptions;
    /// use nixvm::sandbox::{Capture, Sandbox};
    ///
    /// let out = Capture::new();
    /// let file = std::io::BufReader::new(std::fs::File::open("build.nxs")?);
    /// let outcome = Sandbox::restore(file, RestoreOptions::default().ncpus(2))?
    ///     .stdout(out.writer())
    ///     .execute()?;
    /// println!("{} -> {}", out.text(), outcome.exit_code);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn restore(
        r: impl std::io::Read,
        opts: crate::kernel::RestoreOptions,
    ) -> Result<RestoredSandbox, crate::snapshot::SnapshotError> {
        RestoredSandbox::restore(r, opts)
    }

    /// The guest's display, if it has one ([`SandboxBuilder::display`]): a
    /// handle to read frames from and send input to, from another thread
    /// while [`Sandbox::run`] runs.
    #[must_use]
    pub fn display(&self) -> Option<crate::display::Display> {
        self.config.display.clone()
    }

    /// The VM's console (its screen, input, clipboard and sound) for a
    /// frontend such as a VNC server (`nixvm::vnc::serve`, feature `vnc`)
    /// to serve from another thread while [`Sandbox::run`] runs; `None` if
    /// the VM has no screen.
    ///
    /// That is the built-in display ([`SandboxBuilder::display`]), or the
    /// KMS display and input devices a guest's own X server or Wayland
    /// compositor drives ([`SandboxBuilder::kms`]).
    ///
    /// With a sound card ([`SandboxBuilder::sound`]) the console carries
    /// its sound both ways.
    #[must_use]
    pub fn console(&self) -> Option<crate::console::Console> {
        let mut console = if let Some(devs) = &self.config.kms {
            devs.console()
        } else {
            self.config
                .display
                .as_ref()
                .map(crate::display::Display::console)?
        };
        if let Some(sound) = &self.config.sound {
            console.audio_out = Some(sound.audio_out());
            console.audio_in = Some(sound.audio_in());
        }
        Some(console)
    }

    /// The guest's sound card, if it has one ([`SandboxBuilder::sound`]):
    /// what it plays ([`crate::console::AudioOut`]) and what it records
    /// ([`crate::console::AudioIn`]).
    #[must_use]
    pub fn sound(&self) -> Option<crate::kernel::sound::Sound> {
        self.config.sound.clone()
    }

    /// The guest's KMS display and input devices, if it has them
    /// ([`SandboxBuilder::kms`]): its [`console`](crate::kernel::ConsoleDevices::console)
    /// is what a frontend serves.
    #[must_use]
    pub fn kms(&self) -> Option<crate::kernel::ConsoleDevices> {
        self.config.kms.clone()
    }

    /// Boot the container and run PID 1 on the host's terminal, returning its
    /// exit code: what `nixvm run` does.
    ///
    /// Stdio not set on the builder is the host process's own (with terminal
    /// ioctls forwarded to the host tty when none is set), and kernel notices
    /// go to stderr unless [`SandboxBuilder::on_notice`] takes them. See
    /// [`Sandbox::execute`] for embedding.
    ///
    /// Assembles the root (overlay of the read-only image over a writable
    /// tmpfs), preconfigures `/etc` + the environment host-side, then loads and
    /// runs PID 1 — the shell in [`RunMode::Nude`], or init in
    /// [`RunMode::Booted`] (falling back to the shell if no init is present).
    /// The PID-1 binary is read out of the assembled guest root, so this needs a
    /// root that actually contains it (see [`SandboxBuilder::root_dir`] /
    /// `root_squashfs`). The binary must be a static ELF today — dynamic linking
    /// is not yet wired.
    pub fn run(&self) -> Result<i32, Error> {
        Ok(self.launch(true)?.exit_code)
    }

    /// Boot the container and run PID 1 for an embedder, returning how it
    /// went.
    ///
    /// Nothing is printed and nothing of the host process is used that the
    /// builder wasn't given: stdin is empty and stdout/stderr discarded
    /// unless set ([`SandboxBuilder::stdin`], [`SandboxBuilder::stdout`],
    /// [`SandboxBuilder::stderr`]), and the kernel's notices are collected in
    /// the [`RunOutcome`] (and passed to [`SandboxBuilder::on_notice`]'s
    /// callback). Otherwise as [`Sandbox::run`].
    pub fn execute(&self) -> Result<RunOutcome, Error> {
        self.launch(false)
    }

    /// [`Sandbox::run`] (`terminal`) or [`Sandbox::execute`].
    fn launch(&self, terminal: bool) -> Result<RunOutcome, Error> {
        // First of all: a port that can't be had fails the start before
        // anything of the guest is loaded, let alone run.
        let published = self.take_published()?;
        #[cfg(feature = "oci")]
        let (image, lower) = match &self.config.root {
            RootSource::Oci(name) => {
                let phase = Phase::start("image root");
                let (config, root) = self.load_image(name)?;
                phase.end();
                (Some(config), Some(root))
            }
            _ => (None, self.resolve_lower()?),
        };
        #[cfg(not(feature = "oci"))]
        let lower = self.resolve_lower()?;
        let phase = Phase::start("mounts");
        let mut mounts = self.build_mounts(lower)?;
        preconfigure(&mut mounts, self.network_enabled());
        phase.end();

        let (_, argv) = self.pid1_program(&mut mounts);
        #[cfg_attr(not(feature = "oci"), allow(unused_mut))]
        let mut start = Pid1 {
            env: self.env(),
            cwd: self.cwd(),
            argv,
            uid: 0,
            gid: 0,
            groups: Vec::new(),
        };
        if let Some(user) = &self.config.user {
            let (uid, gid, home, groups) =
                resolve_user(user, &mut mounts).map_err(Error::Config)?;
            if !self.config.env.iter().any(|e| e.starts_with("HOME=")) {
                start.env.retain(|e| !e.starts_with("HOME="));
                start.env.push(format!("HOME={home}"));
            }
            start.uid = uid;
            start.gid = gid;
            start.groups = groups;
        }
        #[cfg(feature = "oci")]
        if let Some(config) = &image {
            let opts = crate::oci::RunOptions {
                entrypoint: self.config.entrypoint.clone(),
                cmd: self.config.command.clone(),
                env: self.config.env.clone(),
                user: self.config.user.clone(),
                working_dir: self.config.cwd.clone(),
            };
            let l = config.launch(&opts, &mut mounts)?;
            start = Pid1 {
                argv: l.argv,
                env: l.env,
                cwd: l.cwd,
                uid: l.uid,
                gid: l.gid,
                groups: l.groups,
            };
        }
        let Pid1 {
            argv,
            mut env,
            cwd,
            uid,
            gid,
            groups,
        } = start;
        apply_env_paths(&mut env, &self.config.env_paths);
        if mounts.stat(&cwd).is_none() {
            mkdir_all(&mut mounts, &cwd);
        }
        if self.config.display.is_some() && self.config.kms.is_some() {
            return Err(Error::Config(
                "a KMS display and the built-in display both make the picture: choose one".into(),
            ));
        }
        if self.config.display.is_some() {
            display_env(&mut mounts, &mut env, uid, gid);
        } else if self.config.kms.is_some() {
            runtime_dir_env(&mut mounts, &mut env, uid, gid);
        }
        let x11 = self.config.x11 && self.config.display.is_some();
        let argv = if x11 {
            x11_env(&mut mounts, &mut env, argv).map_err(Error::Config)?
        } else {
            argv
        };
        let phase = Phase::start("pid 1 lookup and read");
        let argv = crate::vm::resolve_script(&mut mounts, argv).map_err(Error::Config)?;
        let path = argv[0].clone();
        let elf = mounts.read_file(&path).ok_or_else(|| {
            Error::Config(format!(
                "cannot read PID 1 `{path}` from the guest root (is the root populated?)"
            ))
        })?;
        phase.end();

        // A Mach-O PID 1 is a Darwin program (docs/darwin.md).
        #[cfg(feature = "darwin")]
        let darwin = crate::darwin::macho::is_macho(&elf);
        #[cfg(not(feature = "darwin"))]
        let darwin = false;
        #[cfg(feature = "darwin")]
        if darwin {
            crate::darwin::stand_in_master_passwd(&mut mounts);
        }
        let arch = if darwin {
            self.darwin_arch(&elf, &path)?
        } else {
            self.guest_arch(&elf, &path)?
        };
        // The backend first: PID 1's hwcaps describe the CPU it runs on.
        let phase = Phase::start("vm");
        let backend = if darwin {
            self.darwin_backend(arch)?
        } else {
            self.backend(arch, &elf)?
        };
        let cpu = backend.cpu_features();
        phase.end();
        let phase = Phase::start("guest memory and load");
        let mut mem = self.guest_memory();
        // Page tables in the guest's own format, for its hardware MMU.
        mem.set_guest_arch(arch)
            .map_err(|e| Error::Config(format!("guest memory: {e:?}")))?;
        let spec = ProcessSpec::new(argv.clone(), env.iter().map(String::as_bytes));
        // Dynamic executables name their linker in PT_INTERP; load it alongside.
        // A Darwin program may authenticate pointers, with its keys.
        let mut pauth = None;
        let img = if darwin {
            let (img, e) = self.load_darwin(
                arch,
                &mut mounts,
                &mut mem,
                &elf,
                &path,
                &spec,
                backend.pauth(),
            )?;
            // (An x86-64 program reads its CPU from the commpage.)
            #[cfg(feature = "darwin")]
            crate::darwin::load::set_commpage_cpu(
                &mem,
                &cpu,
                u32::try_from(self.config.ncpus).unwrap_or(1),
            );
            pauth = e;
            img
        } else if let Some(interp) = interp_path(&elf) {
            let interp_elf = mounts.read_file(&interp).ok_or_else(|| {
                Error::Config(format!(
                    "{path}: dynamic linker `{interp}` not found in the guest root"
                ))
            })?;
            load_dynamic_for_cpu(&mut mem, &elf, &interp_elf, &spec, &cpu)
                .map_err(|e| Error::Config(format!("{path}: dynamic load failed: {e}")))?
        } else {
            load_static_for_cpu(&mut mem, &elf, &spec, &cpu)
                .map_err(|e| Error::Config(format!("{path}: load failed: {e}")))?
        };
        let mid = page_align_down(img.program_break + (img.stack_bottom - img.program_break) / 2);

        phase.end();

        let phase = Phase::start("vcpu");
        let mut vcpu = backend.new_vcpu(img.entry, img.stack_pointer)?;
        Self::check_aarch32(&elf, vcpu.as_mut(), &path)?;
        if let Some(keys) = pauth {
            Self::darwin_pauth(vcpu.as_mut(), keys)?;
        }
        phase.end();

        let mut kernel = Kernel::new(arch, mounts);
        kernel.set_control_context(env, self.console());
        kernel.set_cpu_features(cpu);
        kernel.set_guest_cpu(backend.name(), backend.guest_cpu());
        #[cfg(feature = "darwin")]
        if darwin {
            kernel.set_darwin();
        }
        if let Some(path) = &self.config.snapshot_on_exit {
            let file = std::fs::File::create(path)
                .map_err(|e| Error::Config(format!("{}: {e}", path.display())))?;
            kernel.snapshot_at_exit(
                Box::new(std::io::BufWriter::new(file)),
                crate::kernel::SnapshotOptions::default(),
            );
        }
        kernel.set_limits(self.config.limits);
        if let Some(policy) = &self.config.syscall_policy {
            kernel.set_syscall_policy(policy);
        }
        if let Some(sink) = &self.config.snapshot_on_failure
            && self.config.snapshot_on_exit.is_none()
        {
            kernel.snapshot_on_failure(
                sink.writer(true)?,
                crate::kernel::SnapshotOptions::default(),
            );
        }
        if let Some(ps) = &self.config.process_snapshots {
            ps.install(&kernel);
        }
        kernel.set_resources(self.resources.clone());
        let notices = install_io(&self.config.io, &mut kernel, terminal);
        kernel.set_cwd(cwd);
        kernel.set_creds(uid, gid, &groups);
        kernel.set_exe(&path); // /proc/self/exe for pid 1
        kernel.set_cmdline(argv); // /proc/self/cmdline + comm for pid 1
        kernel.set_heap(img.program_break, mid);
        kernel.set_mmap_area(img.stack_bottom, mid);
        if let Some(display) = &self.config.display {
            let socket = crate::display::DEFAULT_SOCKET;
            let err = |e: i64| Error::Config(format!("the display's sockets: errno {}", -e));
            if x11 {
                for (n, fd) in display.attach_x11(&kernel, socket).map_err(err)? {
                    kernel.served_seed_fd(n, fd);
                }
            } else {
                display.attach(&kernel, socket).map_err(err)?;
            }
        }
        self.install_network(&mut kernel);
        self.install_gpu(&kernel);
        if let Some(devs) = &self.config.kms {
            kernel
                .attach_console_devices(devs)
                .map_err(|e| Error::Config(format!("the KMS display: errno {}", -e)))?;
        }
        if let Some(sound) = &self.config.sound {
            kernel
                .attach_sound(sound)
                .map_err(|e| Error::Config(format!("the sound card: errno {}", -e)))?;
        }
        self.install_nvidia(&kernel, arch, backend.name())?;
        mem.calibrate_vdso(vcpu.as_ref());
        let published = serve_published(published, &kernel)?;
        let way_in = self.config.inbound.then(|| kernel.ingress());
        let phase = Phase::start("guest run");
        *self
            .slot
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(kernel.snapshot_handle());
        let exit_code = kernel.run(vcpu, mem);
        *self
            .slot
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        // The run is over: nothing is left listening on the host.
        drop((published, way_in));
        let exit_code = exit_code?;
        phase.end();
        let mut out = outcome(
            &self.config.io,
            &kernel,
            exit_code,
            &notices,
            backend.name(),
        );
        out.snapshot = finish_exit_snapshot(
            &kernel,
            &out,
            self.config.snapshot_on_exit.is_some(),
            self.config.snapshot_on_failure.is_some(),
            terminal,
        );
        if let Some(ps) = &self.config.process_snapshots {
            (out.process_snapshots, out.process_failures_skipped) = ps.finish(&kernel, terminal);
        }
        // On KVM, the host kernel's VM teardown (an RCU barrier) — unless the
        // nixvm command hands it to a throwaway process
        // (`vcpu::kvm::set_detached_teardown`): then a fork and an unmap.
        let phase = Phase::start("vm teardown");
        drop(kernel);
        drop(backend);
        phase.end();
        Ok(out)
    }

    /// Whether the guest gets more than its loopback.
    fn network_enabled(&self) -> bool {
        match &self.config.network {
            Some(n) => n.is_enabled() && egress_possible(n),
            None => crate::vm::egress_enabled(),
        }
    }

    /// Give `kernel` the network the builder asked for, else the one the
    /// installed `NIXVM_NET` names.
    fn install_network(&self, kernel: &mut Kernel) {
        match &self.config.network {
            None => crate::vm::install_egress(kernel),
            Some(Network::None) => {}
            Some(Network::Host) => {
                #[cfg(not(target_arch = "wasm32"))]
                kernel.set_egress(Box::new(crate::kernel::egress::HostEgress));
            }
            Some(Network::Egress(make)) => kernel.set_egress(make()),
        }
    }

    /// Load the image a [`RootSource::Oci`] names — its config, and its root
    /// to mount: an archive or layout on disk, flattened in memory, else an
    /// image of a registry, whose root is taken from the image cache
    /// ([`crate::image::pull_image_platform`]: flattened once, then opened
    /// from its file) and pulled only if it isn't there. Takes
    /// [`Config::platform`]'s build when set. Unless the guest architecture
    /// was set explicitly, an image without one for this host's runs as the
    /// other (on the interpreter).
    #[cfg(feature = "oci")]
    fn load_image(&self, name: &str) -> Result<ImageRoot, Error> {
        use crate::oci::{Image, OciError, Platform, PullPolicy};
        let arch = self.config.arch;
        let policy = match self.config.pull {
            Some(p) => p,
            None => PullPolicy::from_env()
                .map_err(Error::Config)?
                .unwrap_or_default(),
        };
        let other = match arch {
            Arch::X86_64 => Arch::Aarch64,
            Arch::Aarch64 => Arch::X86_64,
        };
        let local = Path::new(name);
        let in_memory = |img: Image| -> Result<ImageRoot, OciError> {
            let fs = img.root_fs(name)?;
            Ok((img.config, Box::new(fs)))
        };
        let load = |p: Platform| -> Result<ImageRoot, OciError> {
            if local.is_dir() || local.is_file() {
                #[cfg(all(feature = "fetch", not(target_arch = "wasm32")))]
                match local_image_root(local, p) {
                    Ok(Some(root)) => return Ok(root),
                    // Nothing pins its layers, or the cache can't be
                    // written or read: a slower start, the image in memory.
                    Ok(None) | Err(OciError::Io(_)) => {}
                    Err(e) => return Err(e),
                }
                return in_memory(Image::from_path_for(local, p)?);
            }
            #[cfg(all(feature = "fetch", not(target_arch = "wasm32")))]
            {
                match cached_image_root(name, p, policy) {
                    // A cache that can't be written or read is only a
                    // slower start: the image as pulled, in memory.
                    Err(OciError::Io(_)) if policy != PullPolicy::Never => {
                        in_memory(crate::oci::pull_platform(name, p)?)
                    }
                    r => r,
                }
            }
            #[cfg(not(all(feature = "fetch", not(target_arch = "wasm32"))))]
            {
                let _ = policy;
                Err(OciError::Fetch(format!(
                    "{name} isn't a file, and pulling it from a registry needs the `fetch` feature"
                )))
            }
        };
        match load(self.config.platform.unwrap_or(arch.into())) {
            Err(OciError::Platform(_)) if !self.config.arch_explicit => Ok(load(other.into())?),
            r => Ok(r?),
        }
    }

    /// PID 1's path and argv. Booted mode runs init (config override, else
    /// `/sbin/init`) when the root provides it, otherwise falls back to the
    /// shell/command like nude mode.
    fn pid1_program(&self, mounts: &mut MountTable) -> (String, Vec<String>) {
        let shell = || {
            if self.config.command.is_empty() {
                vec!["/bin/sh".to_string()]
            } else {
                self.config.command.clone()
            }
        };
        if self.config.mode == RunMode::Booted {
            let init = self
                .config
                .init
                .clone()
                .unwrap_or_else(|| "/sbin/init".to_string());
            if mounts.stat(&init).is_some() {
                return (init.clone(), vec![init]);
            }
            // No runnable init: fall back to the shell (still "booted" env).
        }
        let argv = shell();
        (argv[0].clone(), argv)
    }

    /// PID 1's working directory: the configured one, else `/` when booted
    /// and `/root` otherwise.
    fn cwd(&self) -> String {
        match &self.config.cwd {
            Some(dir) => dir.clone(),
            None if self.config.mode == RunMode::Booted => "/".into(),
            None => "/root".into(),
        }
    }

    /// The guest environment. Preconfigured so the shell is usable immediately
    /// in either mode (network is a virtual loopback that is always up).
    fn env(&self) -> Vec<String> {
        let mut env = vec![
            "PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin".to_string(),
            "HOME=/root".to_string(),
            "TERM=xterm".to_string(),
            "HOSTNAME=nixvm".to_string(),
            "PS1=nixvm:\\w\\$ ".to_string(),
            format!("PWD={}", self.cwd()),
        ];
        if self.config.mode == RunMode::Booted {
            env.push("RUNLEVEL=3".to_string());
            env.push("PREVLEVEL=N".to_string());
        }
        // Caller-supplied entries win: drop any default sharing their key.
        for kv in &self.config.env {
            let key = kv.split('=').next().unwrap_or(kv);
            env.retain(|e| e.split('=').next() != Some(key));
            env.push(kv.clone());
        }
        env
    }

    /// Load and run a statically-linked ELF64 image, returning its exit code.
    ///
    /// This is the full pipeline — loader → backend → kernel run/serve loop —
    /// that [`Sandbox::run`] will call once image/filesystem resolution reads
    /// the target binary out of the guest root. Exposed now so it's testable
    /// and embeddable ahead of that.
    pub fn exec_elf(&self, elf: &[u8]) -> Result<i32, Error> {
        let arch = self.guest_arch(elf, "ELF image")?;
        let mut mem = self.guest_memory();
        // Page tables in the guest's own format, for its hardware MMU.
        mem.set_guest_arch(arch)
            .map_err(|e| Error::Config(format!("guest memory: {e:?}")))?;

        let argv = if self.config.command.is_empty() {
            vec!["prog".to_string()]
        } else {
            self.config.command.clone()
        };
        let spec = ProcessSpec::new(argv.clone(), self.env());
        let backend = self.backend(arch, elf)?;
        let cpu = backend.cpu_features();
        let img = load_static_for_cpu(&mut mem, elf, &spec, &cpu)?;

        // Lay out heap and mmap in the gap between the image and the stack: the
        // heap grows up from the program break, mmap grows down from the stack,
        // meeting at a midpoint so the two arenas can't collide.
        let mid = page_align_down(img.program_break + (img.stack_bottom - img.program_break) / 2);

        let mut vcpu = backend.new_vcpu(img.entry, img.stack_pointer)?;
        Self::check_aarch32(elf, vcpu.as_mut(), "ELF image")?;

        let mut kernel = Kernel::new(arch, self.build_mounts(self.resolve_lower()?)?);
        kernel.set_cpu_features(cpu);
        kernel.set_resources(self.resources.clone());
        let _ = install_io(&self.config.io, &mut kernel, true);
        kernel.set_cwd(self.config.cwd.as_deref().unwrap_or("/work"));
        kernel.set_cmdline(argv);
        kernel.set_heap(img.program_break, mid);
        kernel.set_mmap_area(img.stack_bottom, mid);
        self.install_network(&mut kernel);
        self.install_gpu(&kernel);
        self.install_nvidia(&kernel, arch, backend.name())?;
        mem.calibrate_vdso(vcpu.as_ref());
        let _published = serve_published(self.take_published()?, &kernel)?;
        let _way_in = self.config.inbound.then(|| kernel.ingress());
        Ok(kernel.run(vcpu, mem)?)
    }

    /// The first process's address space. With the NVIDIA driver, 64 TiB:
    /// CUDA reserves its unified address range at 1 TiB and up, past nixvm's
    /// usual 1 TiB (and the top of the 47-bit half is nixvm's control block).
    fn guest_memory(&self) -> GuestMemory {
        #[cfg(any(unix, nixvm_linux))]
        if self.config.shared_ram && self.config.nvidia.is_none() {
            return GuestMemory::new_growable_shared(
                crate::vcpu::mem::DEFAULT_GUEST_BASE,
                crate::vcpu::mem::DEFAULT_GUEST_VSIZE,
                self.resources.memory(),
                self.resources.max_memory(),
            );
        }
        if self.config.nvidia.is_some() {
            const NVIDIA_VSIZE: u64 = 1 << 46;
            GuestMemory::new_growable(
                crate::vcpu::mem::DEFAULT_GUEST_BASE,
                NVIDIA_VSIZE,
                self.resources.memory(),
                self.resources.max_memory(),
            )
        } else {
            GuestMemory::new_growable(
                crate::vcpu::mem::DEFAULT_GUEST_BASE,
                crate::vcpu::mem::DEFAULT_GUEST_VSIZE,
                self.resources.memory(),
                self.resources.max_memory(),
            )
        }
    }

    /// The host's NVIDIA driver, if the builder was given it: only for an
    /// x86-64 guest on KVM (the proxy maps device memory into the VM as
    /// memory slots of its own).
    #[cfg_attr(
        not(all(nixvm_linux, target_arch = "x86_64")),
        allow(clippy::unused_self, unused_variables)
    )]
    fn install_nvidia(&self, kernel: &Kernel, arch: Arch, backend: &str) -> Result<(), Error> {
        let Some(host) = &self.config.nvidia else {
            return Ok(());
        };
        if arch != Arch::X86_64 || backend != "kvm" {
            return Err(Error::Config(format!(
                "NVIDIA passthrough needs an x86-64 guest on KVM (this run: {arch:?} on {backend})"
            )));
        }
        #[cfg(all(nixvm_linux, target_arch = "x86_64"))]
        {
            kernel
                .attach_nvidia(host.clone())
                .map_err(|e| Error::Config(format!("NVIDIA passthrough: errno {}", -e)))
        }
        #[cfg(not(all(nixvm_linux, target_arch = "x86_64")))]
        {
            let _ = host;
            Err(Error::Config(
                "NVIDIA passthrough needs a Linux x86-64 host".into(),
            ))
        }
    }

    /// The GPU the builder was given, else the one `NIXVM_GPU` asks for.
    #[cfg_attr(not(feature = "gpu"), allow(clippy::unused_self))]
    fn install_gpu(&self, kernel: &Kernel) {
        #[cfg(feature = "gpu")]
        if let Some(dev) = &self.config.gpu {
            let _ = kernel.attach_gpu(dev.clone());
            return;
        }
        crate::vm::install_gpu(kernel);
    }

    /// Select the execution backend per config: the interpreter when forced,
    /// otherwise the best hardware backend for the host — for a guest whose
    /// PID 1 (`elf`) is a 32-bit ARM program, or whose image is a `linux/arm`
    /// one, the backend that runs AArch32 code ([`vcpu::select_for`]).
    fn backend(&self, arch: Arch, elf: &[u8]) -> Result<Box<dyn Backend>, Error> {
        #[cfg(feature = "oci")]
        let arm_image = self
            .config
            .platform
            .is_some_and(crate::oci::Platform::is_arm32);
        #[cfg(not(feature = "oci"))]
        let arm_image = false;
        let aarch32 = arm_image || crate::loader::is_arm32(elf);
        let backend = match self.config.engine {
            Some(engine) => vcpu::select_on(arch, aarch32, self.config.prefer_interp, engine)?,
            None => vcpu::select_or_interpreter_for(arch, aarch32, self.config.prefer_interp)?,
        };
        if crate::timing::enabled() {
            crate::timing::note(&backend_note(
                arch,
                backend.name(),
                self.config.prefer_interp,
            ));
        }
        Ok(backend)
    }

    /// The guest architecture of Darwin program `file`: of a universal one,
    /// the architecture the configuration fixed, when it has that slice.
    #[cfg_attr(not(feature = "darwin"), allow(clippy::unnecessary_wraps))]
    fn darwin_arch(&self, file: &[u8], what: &str) -> Result<Arch, Error> {
        #[cfg(feature = "darwin")]
        {
            let want = self.config.arch_explicit.then_some(self.config.arch);
            crate::darwin::load::arch_for(file, want)
                .ok_or_else(|| Error::Config(format!("{what}: no Mach-O slice nixvm runs")))
        }
        #[cfg(not(feature = "darwin"))]
        {
            let _ = (file, what, &self.config);
            Ok(Arch::Aarch64)
        }
    }

    /// The CPU backend for a Darwin program of `arch`
    /// ([`crate::darwin::backend`], or a software CPU when one was asked
    /// for).
    fn darwin_backend(&self, arch: Arch) -> Result<Box<dyn Backend>, Error> {
        #[cfg(feature = "darwin")]
        {
            if self.config.prefer_interp {
                return Ok(vcpu::interpreter(arch)?);
            }
            crate::darwin::backend(arch).map_err(Error::Config)
        }
        #[cfg(not(feature = "darwin"))]
        {
            let _ = (arch, &self.config);
            Err(Error::Config("built without the `darwin` feature".into()))
        }
    }

    /// Load Darwin program `file` as PID 1 (an arm64e slice if `pauth`):
    /// the image, and the pointer authentication it wants.
    #[allow(clippy::too_many_arguments)]
    fn load_darwin(
        &self,
        arch: Arch,
        mounts: &mut MountTable,
        mem: &mut GuestMemory,
        file: &[u8],
        path: &str,
        spec: &ProcessSpec,
        pauth: bool,
    ) -> Result<(crate::loader::LoadedImage, Option<vcpu::PauthKeys>), Error> {
        #[cfg(feature = "darwin")]
        {
            crate::darwin::load_pid1_as(
                arch,
                mounts,
                mem,
                file,
                path,
                spec,
                self.config.ncpus,
                pauth,
            )
            .map_err(Error::Config)
        }
        #[cfg(not(feature = "darwin"))]
        {
            let _ = (arch, mounts, mem, file, path, spec, &self.config, pauth);
            Err(Error::Config("built without the `darwin` feature".into()))
        }
    }

    /// Turn pointer authentication on for a Darwin PID 1, with `keys`.
    fn darwin_pauth(vcpu: &mut dyn vcpu::Vcpu, keys: vcpu::PauthKeys) -> Result<(), Error> {
        if vcpu.set_pauth(Some(keys)) {
            return Ok(());
        }
        Err(Error::Config(
            "an arm64e program needs pointer authentication, which this vcpu lacks".into(),
        ))
    }

    /// Put the vcpu of 32-bit ARM program `elf` in AArch32 state, or refuse
    /// to start it if the vcpu can't run AArch32 code.
    fn check_aarch32(elf: &[u8], vcpu: &mut dyn vcpu::Vcpu, what: &str) -> Result<(), Error> {
        if crate::loader::is_arm32(elf) && !vcpu.set_aarch32(true) {
            return Err(Error::Config(format!(
                "{what} is a 32-bit ARM program: {}",
                vcpu::aarch32_unavailable()
            )));
        }
        Ok(())
    }

    /// The guest architecture for PID 1's `elf`: its ELF machine, unless the
    /// configuration fixed one explicitly — then a mismatch is an error (an
    /// x86-64 binary can't run as an aarch64 guest). An unrecognised header
    /// keeps the configured arch (the loader reports the real problem).
    fn guest_arch(&self, elf: &[u8], what: &str) -> Result<Arch, Error> {
        match Arch::from_elf(elf) {
            Some(a) if a != self.config.arch && self.config.arch_explicit => {
                Err(Error::Config(format!(
                    "{what} is an {} binary, but the guest architecture is set to {}",
                    a.as_str(),
                    self.config.arch.as_str()
                )))
            }
            Some(a) => Ok(a),
            None => Ok(self.config.arch),
        }
    }

    /// Assemble the sandbox mount layout.
    ///
    /// `/` is `Overlay::new(root_lower, tmpfs_upper)` — the read-only root image
    /// (a host dir or squashfs) under a writable in-memory upper, so many
    /// instances share one read-only lower — or a bare tmpfs when the root is
    /// [`RootSource::Empty`]. `/tmp` is its own tmpfs; `/dev`, `/proc`, `/sys`
    /// are synthetic; `/work` and any binds are host passthroughs ("holes").
    fn build_mounts(&self, lower: Option<Box<dyn MountFs>>) -> Result<MountTable, Error> {
        let mut mounts = MountTable::new();
        let mut points = std::collections::BTreeSet::new();
        for m in &self.config.qcow2 {
            if !m.guest.starts_with('/')
                || (m.guest != "/"
                    && m.guest[1..]
                        .split('/')
                        .any(|c| matches!(c, "" | "." | "..")))
                || !points.insert(&m.guest)
            {
                return Err(Error::Config(format!(
                    "invalid or duplicate qcow2 mount point {:?}",
                    m.guest
                )));
            }
        }
        if let Some(m) = self.config.qcow2.iter().find(|m| m.guest == "/") {
            if matches!(self.config.root, RootSource::DirWritable(_))
                || (!m.overlay && lower.is_some())
            {
                return Err(Error::Config("qcow2 root conflicts with another root, use overlay_qcow2 with a read-only lower".into()));
            }
            let disk = m.open()?;
            if m.overlay {
                let base = lower.unwrap_or_else(|| Box::new(TmpFs::new()));
                mounts.mount("/", Box::new(Overlay::new(base, disk)));
            } else {
                mounts.mount("/", disk);
            }
        } else {
            match lower {
                #[cfg(any(unix, nixvm_linux))]
                Some(lower) if matches!(self.config.root, RootSource::DirWritable(_)) => {
                    mounts.mount("/", lower);
                }
                Some(lower) => {
                    mounts.mount("/", Box::new(Overlay::new(lower, Box::new(TmpFs::new()))));
                }
                None => mounts.mount("/", Box::new(TmpFs::new())),
            }
        }
        mounts.mount("/tmp", Box::new(TmpFs::new()));
        let mut dev = DevFs::new();
        if let Some(host) = &self.config.nvidia {
            dev = dev.with_nvidia(host);
        }
        mounts.mount("/dev", Box::new(dev));
        mounts.mount(
            "/proc",
            Box::new(ProcFs::with_resources(self.resources.clone())),
        );
        mounts.mount(
            "/sys",
            Box::new(SysFs::with_resources(self.resources.clone())),
        );
        mounts.mount(
            "/sys/fs/cgroup",
            Box::new(crate::fs::CgroupFs::new(
                crate::fs::CgroupTree::shared(),
                crate::fs::cgroupfs::ROOT,
            )),
        );

        #[cfg(any(unix, nixvm_linux))]
        {
            if self.config.mount_work {
                mounts.mount("/work", Box::new(writable_share(&self.config.work_dir)));
            }
            for b in &self.config.binds {
                let pt = if b.read_only {
                    Passthrough::read_only(b.host.clone())
                } else {
                    writable_share(&b.host)
                };
                mkdir_all(&mut mounts, &b.guest);
                mounts.mount(b.guest.clone(), Box::new(pt));
            }
        }
        for m in self.config.qcow2.iter().filter(|m| m.guest != "/") {
            let disk = m.open()?;
            mkdir_all(&mut mounts, &m.guest);
            mounts.mount(m.guest.clone(), disk);
        }
        for m in &self.config.mounts {
            mkdir_all(&mut mounts, &m.guest);
            mounts.mount(m.guest.clone(), (m.fs)());
        }
        #[cfg(all(feature = "fetch", not(target_arch = "wasm32")))]
        for (dir, fs) in url_dirs(&self.config.url_files) {
            mkdir_all(&mut mounts, &dir);
            mounts.mount(dir, Box::new(fs));
        }
        #[cfg(any(unix, nixvm_linux))]
        if self.config.shared_ram {
            mounts.share_tmpfs();
        }
        Ok(mounts)
    }

    /// Resolve the overlay's read-only lower layer from the configured
    /// [`RootSource`], or `None` for a bare-tmpfs root.
    fn resolve_lower(&self) -> Result<Option<Box<dyn MountFs>>, Error> {
        match &self.config.root {
            RootSource::Empty => Ok(None),
            RootSource::DirWritable(dir) => {
                #[cfg(any(unix, nixvm_linux))]
                {
                    Ok(Some(Box::new(Passthrough::new(dir.clone()))))
                }
                #[cfg(not(any(unix, nixvm_linux)))]
                {
                    let _ = dir;
                    Err(Error::Config("a host-directory root requires unix".into()))
                }
            }
            RootSource::Dir(dir) => {
                #[cfg(any(unix, nixvm_linux))]
                {
                    let fs = Passthrough::read_only(dir.clone());
                    // A macOS root's dyld shared cache is read as it's
                    // touched, slid page by page (docs/darwin.md).
                    #[cfg(feature = "darwin")]
                    let fs = fs.with_darwin_cache();
                    Ok(Some(Box::new(fs)))
                }
                #[cfg(not(any(unix, nixvm_linux)))]
                {
                    let _ = dir;
                    Err(Error::Config("a host-directory root requires unix".into()))
                }
            }
            RootSource::Squashfs(path) => open_squashfs(path),
            // Loaded by `run`, which needs the image's config too.
            RootSource::Oci(name) => Err(Error::Config(format!(
                "running the image {name} needs the `oci` feature"
            ))),
            RootSource::Image(image) => {
                let store = ImageStore::default_location();
                let path = store
                    .ensure(image)
                    .map_err(|e| Error::Config(e.to_string()))?;
                open_squashfs(&path)
            }
        }
    }
}

/// An image to run: its config and its root, to mount under a writable
/// layer.
#[cfg(feature = "oci")]
type ImageRoot = (crate::oci::ImageConfig, Box<dyn MountFs>);

/// The image `name` of a registry for `platform`, its root from the image
/// cache (see [`crate::image::pull_image_platform`]): pulled and flattened
/// if it isn't there, opened from its file otherwise — with no request at
/// all for a reference by digest. A snapshot records the root as any
/// image's, by its manifest's digest.
#[cfg(all(feature = "oci", feature = "fetch", not(target_arch = "wasm32")))]
fn cached_image_root(
    name: &str,
    platform: crate::oci::Platform,
    policy: crate::oci::PullPolicy,
) -> Result<ImageRoot, crate::oci::OciError> {
    let opts = crate::image::PullOptions {
        credentials: crate::env::var("NIXVM_REGISTRY_USER")
            .zip(crate::env::var("NIXVM_REGISTRY_PASSWORD")),
        policy,
        ..crate::image::PullOptions::default()
    };
    let cache = ImageStore::default_location();
    let pulled = crate::image::pull_image_platform(name, platform, cache.root(), opts)?;
    let root = pulled.open()?.with_origin(crate::fs::FsSource::Oci {
        reference: name.to_string(),
        digest: pulled.manifest_digest,
        platform: pulled.config.architecture.clone(),
    });
    Ok((pulled.config, Box::new(root)))
}

/// The image at `path` (an archive or an image directory) for `platform`,
/// its root from the image cache (see [`crate::image::local_image`]):
/// flattened there the first time, opened from its file after that without
/// reading a layer. `None` for an image nothing keys a root by.
#[cfg(all(feature = "oci", feature = "fetch", not(target_arch = "wasm32")))]
fn local_image_root(
    path: &Path,
    platform: crate::oci::Platform,
) -> Result<Option<ImageRoot>, crate::oci::OciError> {
    let cache = ImageStore::default_location();
    let Some(image) = crate::image::local_image(path, platform, cache.root())? else {
        return Ok(None);
    };
    let root = image.open()?;
    Ok(Some((image.config, Box::new(root))))
}

/// Give `kernel` the builder's stdio and a notice sink that keeps what it
/// sees (but traces) in the returned list and forwards it to the
/// builder's callback — else, on the `terminal`, to stderr.
pub(crate) fn install_io(io: &Io, kernel: &mut Kernel, terminal: bool) -> Arc<Mutex<Vec<Notice>>> {
    match &io.stdin {
        Some(r) => kernel.set_stdin(Box::new(FromShared(Arc::clone(r)))),
        None if !terminal => kernel.set_stdin(Box::new(std::io::empty())),
        None => {}
    }
    match &io.stdout {
        Some(w) => kernel.set_stdout(Box::new(ToShared(Arc::clone(w)))),
        None if !terminal => kernel.set_stdout(Box::new(std::io::sink())),
        None => {}
    }
    match &io.stderr {
        Some(w) => kernel.set_stderr(Box::new(ToShared(Arc::clone(w)))),
        None if !terminal => kernel.set_stderr(Box::new(std::io::sink())),
        None => {}
    }
    // Terminal ioctls reach the host tty only when the guest's stdio is
    // the host's own.
    kernel
        .set_host_tty(terminal && io.stdin.is_none() && io.stdout.is_none() && io.stderr.is_none());
    let kept = Arc::new(Mutex::new(Vec::new()));
    let forward: Option<NoticeSink> = io
        .notices
        .clone()
        .or_else(|| terminal.then(crate::kernel::notice::stderr_sink));
    let keep = Arc::clone(&kept);
    kernel.set_notice_sink(Arc::new(move |n: &Notice| {
        if !matches!(n, Notice::Trace(_)) {
            keep.lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(n.clone());
        }
        if let Some(f) = &forward {
            f(n);
        }
    }));
    kept
}

/// How the run went, once [`Kernel::run`] returned `exit_code`.
pub(crate) fn outcome(
    io: &Io,
    kernel: &Kernel,
    exit_code: i32,
    notices: &Mutex<Vec<Notice>>,
    backend: &'static str,
) -> RunOutcome {
    for w in [&io.stdout, &io.stderr].into_iter().flatten() {
        let _ = w
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .flush();
    }
    let notices = std::mem::take(
        &mut *notices
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner),
    );
    let signal = kernel.pid1_signal();
    let mut unsupported: Vec<Unsupported> = kernel
        .unsupported()
        .into_iter()
        .map(|(nr, count)| Unsupported::Syscall { nr, count })
        .collect();
    unsupported.extend(kernel.unsupported_subcommands().into_iter().map(
        |((syscall, sub), count)| Unsupported::Subcommand {
            syscall,
            sub,
            count,
        },
    ));
    RunOutcome {
        exit_code,
        signal,
        limit: RunOutcome::limit_from_notices(&notices, signal),
        unsupported,
        notices,
        backend,
        snapshot: None,
        process_snapshots: Vec::new(),
        process_failures_skipped: 0,
    }
}
/// Where a snapshot the run takes by itself (on exit, on failure) goes.
#[derive(Clone)]
pub(crate) enum SnapSink {
    /// A file, made when the snapshot is written.
    Path(PathBuf),
    /// The embedder's writer.
    Writer(SharedWriter),
}

impl std::fmt::Debug for SnapSink {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Path(p) => f.debug_tuple("Path").field(p).finish(),
            Self::Writer(_) => f.write_str("Writer"),
        }
    }
}

impl SnapSink {
    /// The kernel's sink: a file made now, or (`lazy`) only once something
    /// is written to it.
    pub(crate) fn writer(&self, lazy: bool) -> Result<Box<dyn std::io::Write + Send>, Error> {
        Ok(match self {
            Self::Path(p) if lazy => Box::new(LazyFile::new(p.clone())),
            Self::Path(p) => {
                let file = std::fs::File::create(p)
                    .map_err(|e| Error::Config(format!("{}: {e}", p.display())))?;
                Box::new(std::io::BufWriter::new(file))
            }
            Self::Writer(w) => Box::new(ToShared(Arc::clone(w))),
        })
    }
}

/// A file made on the first write.
pub(crate) struct LazyFile {
    path: PathBuf,
    file: Option<std::io::BufWriter<std::fs::File>>,
    /// Made anew, never opened through a link (see [`LazyFile::fresh`]).
    fresh: bool,
}

impl LazyFile {
    pub(crate) fn new(path: PathBuf) -> Self {
        Self {
            path,
            file: None,
            fresh: false,
        }
    }

    /// A file whose name the guest has a say in (a process failure's
    /// snapshot, `%e`): what is there is removed and a new file made with
    /// `O_CREAT|O_EXCL`, which follows no symbolic link, as Linux does for
    /// a core file.
    pub(crate) fn fresh(path: PathBuf) -> Self {
        Self {
            fresh: true,
            ..Self::new(path)
        }
    }
}

impl std::io::Write for LazyFile {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        if self.file.is_none() {
            let file = if self.fresh {
                let _ = std::fs::remove_file(&self.path);
                std::fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&self.path)?
            } else {
                std::fs::File::create(&self.path)?
            };
            self.file = Some(std::io::BufWriter::new(file));
        }
        self.file.as_mut().expect("made").write(buf)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.file.as_mut().map_or(Ok(()), std::io::Write::flush)
    }
}

/// [`RunOutcome::snapshot`] for a run that asked for one at exit
/// (`on_exit`) or on failure (`on_failure`), once it's over.
pub(crate) fn finish_exit_snapshot(
    kernel: &Kernel,
    out: &RunOutcome,
    on_exit: bool,
    on_failure: bool,
    terminal: bool,
) -> Option<Result<(), String>> {
    if !on_exit && !on_failure {
        return None;
    }
    let r = match kernel.snapshot_at_exit_result() {
        Some(Ok(())) => Ok(()),
        Some(Err(e)) => Err(e.to_string()),
        // On failure only, and it didn't fail: none wanted.
        None if !on_exit && out.success() && out.limit.is_none() => return None,
        None if on_exit => Err("PID 1 didn't exit by a system call or a signal".into()),
        None => Err(format!(
            "the run failed in a way that isn't snapshotted (exit code {}{})",
            out.exit_code,
            match out.signal {
                Some(s) => format!(", PID 1 died of signal {s}"),
                None => String::new(),
            }
        )),
    };
    if terminal && let Err(e) = &r {
        eprintln!("nixvm: no snapshot: {e}");
    }
    Some(r)
}

/// `user[:group]` → (uid, gid, home, supplementary groups), names looked up
/// in the root's `/etc/passwd` and `/etc/group`. A numeric uid needn't be
/// listed; its gid is then its passwd entry's, or 0.
pub(crate) fn resolve_user(
    spec: &str,
    root: &mut MountTable,
) -> Result<(u32, u32, String, Vec<u32>), String> {
    let read = |root: &mut MountTable, p: &str| {
        root.read_file(p)
            .map(|b| String::from_utf8_lossy(&b).into_owned())
            .unwrap_or_default()
    };
    let passwd = read(root, "/etc/passwd");
    let group = read(root, "/etc/group");
    let (u, g) = match spec.split_once(':') {
        Some((u, g)) => (u, Some(g)),
        None => (spec, None),
    };
    let u = if u.is_empty() { "0" } else { u };
    // name:x:uid:gid:gecos:home:shell
    let entry = passwd
        .lines()
        .map(|l| l.split(':').collect::<Vec<_>>())
        .find(|f| f.len() >= 4 && (f[0] == u || (u.parse::<u32>().is_ok() && f[2] == u)));
    let uid = match (u.parse::<u32>(), &entry) {
        (Ok(n), _) => n,
        (Err(_), Some(f)) => f[2].parse().unwrap_or(0),
        (Err(_), None) => {
            return Err(format!("user {u:?} isn't in the root's /etc/passwd"));
        }
    };
    let name = entry.as_ref().map(|f| f[0].to_string());
    let home = entry
        .as_ref()
        .and_then(|f| f.get(5).filter(|h| !h.is_empty()).map(|h| (*h).to_string()))
        .unwrap_or_else(|| if uid == 0 { "/root".into() } else { "/".into() });
    let primary = entry.as_ref().and_then(|f| f[3].parse().ok()).unwrap_or(0);
    let gid = match g {
        None | Some("") => primary,
        Some(g) => match g.parse::<u32>() {
            Ok(n) => n,
            Err(_) => group
                .lines()
                .map(|l| l.split(':').collect::<Vec<_>>())
                .find(|f| f.len() >= 3 && f[0] == g)
                .and_then(|f| f[2].parse().ok())
                .ok_or_else(|| format!("group {g:?} isn't in the root's /etc/group"))?,
        },
    };
    // name:x:gid:member,member
    let mut groups: Vec<u32> = match &name {
        Some(n) => group
            .lines()
            .map(|l| l.split(':').collect::<Vec<_>>())
            .filter(|f| f.len() >= 4 && f[3].split(',').any(|m| m == n))
            .filter_map(|f| f[2].parse().ok())
            .collect(),
        None => Vec::new(),
    };
    if !groups.contains(&gid) {
        groups.insert(0, gid);
    }
    Ok((uid, gid, home, groups))
}

/// How PID 1 starts.
struct Pid1 {
    /// `argv[0]` is the program's path in the root.
    argv: Vec<String>,
    env: Vec<String>,
    cwd: String,
    uid: u32,
    gid: u32,
    groups: Vec<u32>,
}

/// Open a squashfs image as an overlay lower layer (needs the `fstool` feature).
fn open_squashfs(path: &Path) -> Result<Option<Box<dyn MountFs>>, Error> {
    #[cfg(feature = "fstool")]
    {
        let fs = crate::fs::FsToolMount::open_squashfs(path)
            .map_err(|e| Error::Config(format!("open squashfs {}: {e}", path.display())))?;
        Ok(Some(Box::new(fs)))
    }
    #[cfg(not(feature = "fstool"))]
    {
        let _ = path;
        Err(Error::Config(
            "a squashfs root requires the `fstool` feature".into(),
        ))
    }
}

/// Seed the writable upper layer with the handful of `/etc` files a shell
/// expects, and create `/root`. Existing files (from a real root image) are
/// never clobbered — this only fills gaps. This is the host-side stand-in for
/// boot-time service configuration until in-guest init can run.
/// The [`SandboxBuilder::url_file`]s grouped by directory: `(dir, its
/// files)`.
#[cfg(all(feature = "fetch", not(target_arch = "wasm32")))]
fn url_dirs(files: &[(String, crate::fs::UrlFile)]) -> Vec<(String, crate::fs::UrlFs)> {
    let mut dirs: Vec<(String, crate::fs::UrlFs)> = Vec::new();
    for (path, file) in files {
        let parts: Vec<&str> = path.split('/').filter(|p| !p.is_empty()).collect();
        let Some((name, dir)) = parts.split_last() else {
            continue;
        };
        if dir.is_empty() || dir.iter().any(|p| matches!(*p, "." | "..")) {
            continue;
        }
        let dir = format!("/{}", dir.join("/"));
        let i = dirs.iter().position(|(d, _)| *d == dir).unwrap_or_else(|| {
            dirs.push((dir, crate::fs::UrlFs::new()));
            dirs.len() - 1
        });
        let _ = dirs[i].1.add(*name, file.clone());
    }
    dirs
}

/// Append each `(key, dir)` of `paths` to `env`'s colon-separated `key`
/// (`key=dir` when it has none).
pub(crate) fn apply_env_paths(env: &mut Vec<String>, paths: &[(String, String)]) {
    for (key, dir) in paths {
        let prefix = format!("{key}=");
        match env.iter_mut().find(|e| e.starts_with(&prefix)) {
            Some(e) if e.len() > prefix.len() => {
                e.push(':');
                e.push_str(dir);
            }
            Some(e) => e.push_str(dir),
            None => env.push(format!("{prefix}{dir}")),
        }
    }
}

/// Host directory `dir` shared read-write: `/work`, a bind.
///
/// nixvm's own caches stay read-only for the guest where they lie inside the
/// share (a run from the home directory shares `~/.nixvm`), by
/// [`Passthrough::protect`]: the images and packages a later run starts from
/// are never a guest's to write, to rename away or to put its own in place
/// of. A share that is itself inside one of them is read-only whole.
#[cfg(any(unix, nixvm_linux))]
fn writable_share(dir: &Path) -> Passthrough {
    let share = Passthrough::new(dir);
    // Not there: mounting it says so.
    let Ok(real) = std::fs::canonicalize(dir) else {
        return share;
    };
    // The temporary directory's cache is looked for only from a share that
    // holds that directory, or is inside a `nixvm-…` of it.
    let in_tmp = |tmp: &Path| {
        let tmp = followed(tmp);
        tmp.starts_with(&real)
            || real
                .strip_prefix(&tmp)
                .ok()
                .and_then(|rest| rest.components().next())
                .is_some_and(|c| c.as_os_str().to_string_lossy().starts_with("nixvm-"))
    };
    share.protect(caches_in(&real, &crate::cachedir::places(&in_tmp)))
}

/// What of the cache roots `places` lies inside directory `share`
/// (canonical), as paths from it; an empty one is all of it.
#[cfg(any(unix, nixvm_linux))]
fn caches_in(share: &Path, places: &[PathBuf]) -> Vec<String> {
    let mut inside = Vec::new();
    for place in places {
        let place = std::path::absolute(place).unwrap_or_else(|_| place.clone());
        // The directory it is in, wherever links lead it, and the name
        // itself: a link there must stay the link it is.
        let named = match (place.parent(), place.file_name()) {
            (Some(dir), Some(name)) => followed(dir).join(name),
            _ => place.clone(),
        };
        for kept in crate::cachedir::KEPT {
            // By its names, and where each of them leads.
            for cache in [
                named.join(kept),
                followed(&place).join(kept),
                followed(&place.join(kept)),
            ] {
                let path = match cache.strip_prefix(share) {
                    Ok(rel) => rel.to_string_lossy().into_owned(),
                    Err(_) if share.starts_with(&cache) => String::new(),
                    Err(_) => continue,
                };
                if !inside.contains(&path) {
                    inside.push(path);
                }
            }
        }
    }
    inside
}

/// `path` with its symbolic links followed, as far along as it exists.
#[cfg(any(unix, nixvm_linux))]
fn followed(path: &Path) -> PathBuf {
    let mut rest = Vec::new();
    let mut at = path;
    loop {
        if let Ok(real) = std::fs::canonicalize(at) {
            return rest.iter().rev().fold(real, |p, name| p.join(name));
        }
        match (at.parent(), at.file_name()) {
            (Some(parent), Some(name)) => {
                rest.push(name.to_owned());
                at = parent;
            }
            _ => return path.to_path_buf(),
        }
    }
}

/// Make directory `path` and its missing parents (best effort: what can't be
/// made shows up as an error when it's used).
fn mkdir_all(mounts: &mut MountTable, path: &str) {
    let mut at = String::new();
    for part in path.split('/').filter(|p| !p.is_empty()) {
        at.push('/');
        at.push_str(part);
        if mounts.stat(&at).is_none() {
            let _ = mounts.mkdir(&at, 0o755);
        }
    }
}

/// Whether `network` can be had in this build (no host sockets on wasm).
fn egress_possible(network: &Network) -> bool {
    !(cfg!(target_arch = "wasm32") && matches!(network, Network::Host))
}

/// What a guest with a display needs: `WAYLAND_DISPLAY` naming its socket,
/// and an `XDG_RUNTIME_DIR` (made, `0700` and owned by the user PID 1 runs
/// as) — unless the environment already sets them.
fn display_env(mounts: &mut MountTable, env: &mut Vec<String>, uid: u32, gid: u32) {
    let has = |env: &[String], key: &str| env.iter().any(|e| e.split('=').next() == Some(key));
    let _ = mounts.mkdir("/tmp", 0o1777);
    if !has(env, "WAYLAND_DISPLAY") {
        env.push(format!(
            "WAYLAND_DISPLAY={}",
            crate::display::DEFAULT_SOCKET
        ));
    }
    runtime_dir_env(mounts, env, uid, gid);
}

/// An `XDG_RUNTIME_DIR` (made, `0700` and owned by the user PID 1 runs
/// as), unless the environment sets one: what a compositor needs.
fn runtime_dir_env(mounts: &mut MountTable, env: &mut Vec<String>, uid: u32, gid: u32) {
    let has = |env: &[String], key: &str| env.iter().any(|e| e.split('=').next() == Some(key));
    if !has(env, "XDG_RUNTIME_DIR") {
        let dir = format!("/run/user/{uid}");
        let _ = mounts.mkdir("/run", 0o755);
        let _ = mounts.mkdir("/run/user", 0o755);
        let _ = mounts.mkdir(&dir, 0o700);
        let _ = mounts.set_owner(&dir, Some(uid), Some(gid));
        env.push(format!("XDG_RUNTIME_DIR={dir}"));
    }
}

/// What a guest running X11 apps needs: `DISPLAY` (unless set), the X
/// sockets' directory, and Xwayland — started by the shell `argv` now runs
/// under (see [`crate::display::x11_command`]).
fn x11_env(
    mounts: &mut MountTable,
    env: &mut Vec<String>,
    argv: Vec<String>,
) -> Result<Vec<String>, String> {
    let xwayland = ["/usr/bin/Xwayland", "/usr/local/bin/Xwayland"]
        .into_iter()
        .find(|p| mounts.stat(p).is_some())
        .ok_or(
            "--x11 needs Xwayland in the guest root (/usr/bin/Xwayland; Alpine: apk add xwayland)",
        )?;
    if mounts.stat("/bin/sh").is_none() {
        return Err("--x11 needs /bin/sh in the guest root, to start Xwayland".into());
    }
    let _ = mounts.mkdir("/tmp", 0o1777);
    let _ = mounts.mkdir("/tmp/.X11-unix", 0o1777);
    if !env.iter().any(|e| e.split('=').next() == Some("DISPLAY")) {
        env.push(format!("DISPLAY={}", crate::display::X11_DISPLAY));
    }
    let log = crate::env::var("NIXVM_X11_LOG").is_some_and(|v| v != "0");
    Ok(crate::display::x11_command(xwayland, argv, log))
}

fn preconfigure(mounts: &mut MountTable, network: bool) {
    let _ = mounts.mkdir("/etc", 0o755);
    let _ = mounts.mkdir("/root", 0o700);
    // With host egress the guest resolver must reach a real (routable)
    // nameserver; the loopback-only default (Docker's embedded 127.0.0.11) would
    // get ENETUNREACH. A root that ships its own resolv.conf is never clobbered
    // — but an empty one is no resolv.conf: an image made by Docker has
    // empty `/etc/resolv.conf`, `/etc/hosts` and `/etc/hostname`, the
    // places Docker mounts its own files over at each run.
    let resolv = crate::kernel::egress::default_resolver(network);
    let files: &[(&str, &str)] = &[
        ("/etc/hostname", "nixvm\n"),
        (
            "/etc/hosts",
            "127.0.0.1\tlocalhost nixvm\n::1\tlocalhost ip6-localhost\n",
        ),
        ("/etc/resolv.conf", resolv),
        (
            "/etc/os-release",
            "NAME=nixvm\nID=nixvm\nPRETTY_NAME=\"nixvm sandbox\"\nVERSION_ID=0\n",
        ),
        ("/etc/passwd", "root:x:0:0:root:/root:/bin/sh\n"),
        ("/etc/group", "root:x:0:\n"),
    ];
    for (path, content) in files {
        let placeholder = matches!(*path, "/etc/resolv.conf" | "/etc/hosts" | "/etc/hostname")
            && mounts
                .stat(path)
                .is_some_and(|a| a.kind == crate::fs::NodeKind::File && a.size == 0);
        if placeholder || (mounts.stat(path).is_none() && mounts.create(path, 0o644).is_ok()) {
            let _ = mounts.write_at(path, 0, content.as_bytes());
        }
    }
}

fn page_align_down(v: u64) -> u64 {
    v - v % PAGE_SIZE
}

/// `NIXVM_TIMING`'s line naming the CPU backend a run got — and, for an
/// x86-64 guest on a Linux/x86-64 host that didn't get KVM, why not (most
/// often a `/dev/kvm` this user can't open, which makes a run 10–30× slower).
fn backend_note(arch: Arch, name: &str, prefer_interp: bool) -> String {
    if name == "kvm" || arch != Arch::X86_64 || !cfg!(all(nixvm_linux, target_arch = "x86_64")) {
        return format!("backend: {name}");
    }
    let forced = prefer_interp || vcpu::interp_forced();
    let why = if forced {
        "the interpreter was asked for".to_string()
    } else {
        match vcpu::kvm_status() {
            vcpu::KvmStatus::Usable => "kvm: making a VM failed".to_string(),
            s => format!("kvm: {s}"),
        }
    };
    format!("backend: {name} ({why})")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// nixvm's caches are found inside a share by every name that leads to
    /// them, and nowhere else.
    #[cfg(unix)]
    #[test]
    fn a_share_knows_the_caches_inside_it() {
        let top = std::env::temp_dir().join(format!("nixvm-share-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&top);
        for d in [
            "home/.nixvm/images",
            "home/project",
            "elsewhere/store",
            "other",
        ] {
            std::fs::create_dir_all(top.join(d)).unwrap();
        }
        let top = std::fs::canonicalize(&top).unwrap();
        let home = top.join("home");
        let cache = [home.join(".nixvm")];
        let found = |share: &Path, places: &[PathBuf]| {
            let mut v = caches_in(share, places);
            v.sort();
            v
        };
        // The home directory shares its cache: both of its parts, made or
        // not yet.
        assert_eq!(found(&home, &cache), [".nixvm/apkg", ".nixvm/images"]);
        assert_eq!(
            found(&top, &cache),
            ["home/.nixvm/apkg", "home/.nixvm/images"]
        );
        // A project beside it shares none of it; nor does another place.
        assert_eq!(found(&home.join("project"), &cache), [""; 0]);
        assert_eq!(found(&top.join("other"), &cache), [""; 0]);
        // The cache root itself, and a share inside one of its parts (all
        // of which is then the cache's).
        assert_eq!(found(&home.join(".nixvm"), &cache), ["apkg", "images"]);
        assert_eq!(found(&home.join(".nixvm/images"), &cache), [""]);
        std::fs::create_dir_all(home.join(".nixvm/images/roots")).unwrap();
        assert_eq!(found(&home.join(".nixvm/images/roots"), &cache), [""]);
        // A root that isn't there yet is kept from being made.
        assert_eq!(
            found(&home, &[home.join("later")]),
            ["later/apkg", "later/images"]
        );
        // A cache reached through a link: the link's own name is kept (it
        // can't be put elsewhere), and so is where it leads.
        std::os::unix::fs::symlink(top.join("elsewhere/store"), home.join("linked")).unwrap();
        let linked = [home.join("linked")];
        assert_eq!(found(&home, &linked), ["linked/apkg", "linked/images"]);
        assert_eq!(
            found(&top, &linked),
            [
                "elsewhere/store/apkg",
                "elsewhere/store/images",
                "home/linked/apkg",
                "home/linked/images"
            ]
        );
        assert_eq!(
            found(&top.join("elsewhere"), &linked),
            ["store/apkg", "store/images"]
        );
        // The home directory itself reached through a link.
        std::os::unix::fs::symlink(&home, top.join("alias")).unwrap();
        assert_eq!(
            found(&home, &[top.join("alias/.nixvm")]),
            [".nixvm/apkg", ".nixvm/images"]
        );
        // Several places, one answer each.
        assert_eq!(
            found(&home, &[home.join(".nixvm"), home.join(".nixvm")]),
            [".nixvm/apkg", ".nixvm/images"]
        );
        std::fs::remove_dir_all(&top).unwrap();
    }

    /// `movz x0,#code ; movz x8,#93 ; svc #0` — the guest `exit(code)`.
    fn exit_words(code: u16) -> Vec<u8> {
        let words: [u32; 3] = [
            0xD280_0000 | (u32::from(code) << 5),
            0xD280_0BA8,
            0xD400_0001,
        ];
        let mut b = Vec::new();
        for w in words {
            b.extend_from_slice(&w.to_le_bytes());
        }
        b
    }

    /// A minimal aarch64 ELF: an optional `PT_INTERP` header plus one `PT_LOAD`
    /// mapping the whole file (headers included). `e_type` is ET_EXEC (2) or
    /// ET_DYN (3, a PIE with `p_vaddr = 0` that the loader biases). Entry points
    /// at the code, which follows the (optional) interpreter path string.
    fn build_elf(e_type: u16, vaddr: u64, interp: Option<&str>, code: &[u8]) -> Vec<u8> {
        let (ehsize, phsize) = (64usize, 56usize);
        let nph = if interp.is_some() { 2 } else { 1 };
        let mut interp_bytes = interp.map(|s| s.as_bytes().to_vec()).unwrap_or_default();
        if interp.is_some() {
            interp_bytes.push(0);
        }
        let interp_off = ehsize + nph * phsize;
        let code_off = (interp_off + interp_bytes.len()) as u64;
        let file_len = code_off + code.len() as u64;
        let entry = vaddr + code_off;

        let mut e = vec![0u8; interp_off];
        e[0..8].copy_from_slice(&[0x7f, b'E', b'L', b'F', 2, 1, 1, 0]);
        e[16..18].copy_from_slice(&e_type.to_le_bytes());
        e[18..20].copy_from_slice(&183u16.to_le_bytes()); // AArch64
        e[20..24].copy_from_slice(&1u32.to_le_bytes());
        e[24..32].copy_from_slice(&entry.to_le_bytes());
        e[32..40].copy_from_slice(&(ehsize as u64).to_le_bytes()); // e_phoff
        e[52..54].copy_from_slice(&(ehsize as u16).to_le_bytes());
        e[54..56].copy_from_slice(&(phsize as u16).to_le_bytes());
        e[56..58].copy_from_slice(&(nph as u16).to_le_bytes());

        let mut p = ehsize;
        if let Some(_s) = interp {
            e[p..p + 4].copy_from_slice(&3u32.to_le_bytes()); // PT_INTERP
            e[p + 4..p + 8].copy_from_slice(&4u32.to_le_bytes()); // PF_R
            e[p + 8..p + 16].copy_from_slice(&(interp_off as u64).to_le_bytes());
            e[p + 32..p + 40].copy_from_slice(&(interp_bytes.len() as u64).to_le_bytes());
            e[p + 40..p + 48].copy_from_slice(&(interp_bytes.len() as u64).to_le_bytes());
            p += phsize;
        }
        e[p..p + 4].copy_from_slice(&1u32.to_le_bytes()); // PT_LOAD
        e[p + 4..p + 8].copy_from_slice(&5u32.to_le_bytes()); // R+X
        e[p + 16..p + 24].copy_from_slice(&vaddr.to_le_bytes()); // p_vaddr
        e[p + 24..p + 32].copy_from_slice(&vaddr.to_le_bytes()); // p_paddr
        e[p + 32..p + 40].copy_from_slice(&file_len.to_le_bytes());
        e[p + 40..p + 48].copy_from_slice(&file_len.to_le_bytes());
        e[p + 48..p + 56].copy_from_slice(&0x1000u64.to_le_bytes());

        e.extend_from_slice(&interp_bytes);
        e.extend_from_slice(code);
        e
    }

    /// A static ET_EXEC `exit(code)` at the fixed guest base.
    fn build_exit_elf(code: u16) -> Vec<u8> {
        build_elf(2, 0x1_0000, None, &exit_words(code))
    }

    #[cfg(any(unix, nixvm_linux))]
    fn temp_root(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("nixvm-sb-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[cfg(any(unix, nixvm_linux))]
    #[test]
    fn nude_mode_boots_the_command_from_a_host_dir_root() {
        let dir = temp_root("nude");
        std::fs::write(dir.join("init"), build_exit_elf(42)).unwrap();
        let code = Sandbox::builder()
            .arch(Arch::Aarch64)
            .prefer_interp(true)
            .root_dir(&dir)
            .command(["/init"])
            .run()
            .unwrap();
        std::fs::remove_dir_all(&dir).ok();
        assert_eq!(
            code, 42,
            "PID 1 read from the root and run to its exit code"
        );
    }

    /// PID 1 named through an *absolute* symlink (`/bin/sh -> /bin/busybox`)
    /// resolves inside the guest root, not on the host.
    #[cfg(any(unix, nixvm_linux))]
    #[test]
    fn pid1_through_an_absolute_symlink_resolves_in_the_root() {
        let dir = temp_root("symlink");
        std::fs::create_dir_all(dir.join("bin")).unwrap();
        std::fs::write(dir.join("bin/real"), build_exit_elf(42)).unwrap();
        std::os::unix::fs::symlink("/bin/real", dir.join("bin/sh")).unwrap();
        let code = Sandbox::builder()
            .prefer_interp(true)
            .root_dir(&dir)
            .command(["/bin/sh"])
            .run()
            .unwrap();
        std::fs::remove_dir_all(&dir).ok();
        assert_eq!(code, 42);
    }

    /// Without `.arch()`, the guest arch follows PID 1's ELF header; pinning
    /// a different one is a clear error.
    #[cfg(any(unix, nixvm_linux))]
    #[test]
    fn guest_arch_follows_the_elf_unless_pinned() {
        let dir = temp_root("arch");
        std::fs::write(dir.join("init"), build_exit_elf(7)).unwrap();
        let code = Sandbox::builder()
            .prefer_interp(true)
            .root_dir(&dir)
            .command(["/init"])
            .run()
            .unwrap();
        assert_eq!(code, 7, "an aarch64 PID 1 runs as aarch64 on any host");
        let err = Sandbox::builder()
            .arch(Arch::X86_64)
            .prefer_interp(true)
            .root_dir(&dir)
            .command(["/init"])
            .run()
            .unwrap_err();
        std::fs::remove_dir_all(&dir).ok();
        assert!(matches!(err, Error::Config(m) if m.contains("aarch64 binary")));
        assert_eq!(Arch::from_name("AMD64"), Some(Arch::X86_64));
        assert_eq!(Arch::from_name("arm64"), Some(Arch::Aarch64));
        assert_eq!(Arch::from_name("riscv64"), None);
    }

    #[cfg(any(unix, nixvm_linux))]
    #[test]
    fn boots_a_dynamic_pid1_via_its_interpreter() {
        let dir = temp_root("dyn");
        std::fs::create_dir_all(dir.join("lib")).unwrap();
        // PID 1 /init is a dynamic ET_DYN naming interpreter /lib/ld; its own
        // code never runs (control goes to the interpreter's entry).
        std::fs::write(
            dir.join("init"),
            build_elf(3, 0, Some("/lib/ld"), &exit_words(0)),
        )
        .unwrap();
        // The "interpreter" is a PIE that just exits 55 — standing in for the
        // real ld-musl, which would instead relocate and jump to the exe.
        std::fs::write(dir.join("lib/ld"), build_elf(3, 0, None, &exit_words(55))).unwrap();

        let code = Sandbox::builder()
            .arch(Arch::Aarch64)
            .prefer_interp(true)
            .root_dir(&dir)
            .command(["/init"])
            .run()
            .unwrap();
        std::fs::remove_dir_all(&dir).ok();
        assert_eq!(code, 55, "control transferred to the interpreter's entry");
    }

    #[cfg(any(unix, nixvm_linux))]
    #[test]
    fn dynamic_pid1_missing_interpreter_is_a_clear_error() {
        let dir = temp_root("dyn-noint");
        std::fs::write(
            dir.join("init"),
            build_elf(3, 0, Some("/lib/ld"), &exit_words(0)),
        )
        .unwrap();
        let err = Sandbox::builder()
            .arch(Arch::Aarch64)
            .prefer_interp(true)
            .root_dir(&dir)
            .command(["/init"])
            .run()
            .unwrap_err();
        std::fs::remove_dir_all(&dir).ok();
        assert!(matches!(err, Error::Config(m) if m.contains("dynamic linker")));
    }

    #[cfg(any(unix, nixvm_linux))]
    #[test]
    fn booted_mode_runs_sbin_init() {
        let dir = temp_root("booted");
        std::fs::create_dir_all(dir.join("sbin")).unwrap();
        std::fs::write(dir.join("sbin/init"), build_exit_elf(7)).unwrap();
        let code = Sandbox::builder()
            .arch(Arch::Aarch64)
            .prefer_interp(true)
            .root_dir(&dir)
            .mode(RunMode::Booted)
            .run()
            .unwrap();
        std::fs::remove_dir_all(&dir).ok();
        assert_eq!(code, 7, "booted mode runs /sbin/init as PID 1");
    }

    #[cfg(any(unix, nixvm_linux))]
    #[test]
    fn same_result_on_four_cpus() {
        let dir = temp_root("smp");
        std::fs::write(dir.join("init"), build_exit_elf(19)).unwrap();
        let code = Sandbox::builder()
            .arch(Arch::Aarch64)
            .prefer_interp(true)
            .root_dir(&dir)
            .command(["/init"])
            .ncpus(4)
            .run()
            .unwrap();
        std::fs::remove_dir_all(&dir).ok();
        assert_eq!(code, 19);
    }

    #[test]
    fn preconfigure_seeds_etc_and_defaults_to_shell() {
        let sb = Sandbox::builder().build();
        let mut mounts = sb.build_mounts(sb.resolve_lower().unwrap()).unwrap();
        preconfigure(&mut mounts, false);
        assert!(
            mounts.stat("/etc/hostname").is_some(),
            "/etc/hostname seeded"
        );
        assert!(mounts.stat("/etc/resolv.conf").is_some_and(|a| a.size > 0));
        let (path, argv) = sb.pid1_program(&mut mounts);
        assert_eq!(path, "/bin/sh", "nude mode defaults PID 1 to the shell");
        assert_eq!(argv, vec!["/bin/sh".to_string()]);
    }

    #[test]
    fn preconfigure_fills_the_empty_files_a_docker_image_has() {
        let sb = Sandbox::builder().build();
        let mut mounts = sb.build_mounts(sb.resolve_lower().unwrap()).unwrap();
        mounts.mkdir("/etc", 0o755).unwrap();
        mounts.create("/etc/resolv.conf", 0o644).unwrap();
        mounts.create("/etc/hosts", 0o644).unwrap();
        mounts.create("/etc/passwd", 0o644).unwrap();
        preconfigure(&mut mounts, true);
        assert!(mounts.stat("/etc/resolv.conf").is_some_and(|a| a.size > 0));
        assert!(mounts.stat("/etc/hosts").is_some_and(|a| a.size > 0));
        // Any other file the root has is the root's, empty or not.
        assert_eq!(mounts.stat("/etc/passwd").map(|a| a.size), Some(0));
        // One with something in it stays as it is.
        let mut mounts = sb.build_mounts(sb.resolve_lower().unwrap()).unwrap();
        mounts.mkdir("/etc", 0o755).unwrap();
        mounts.create("/etc/resolv.conf", 0o644).unwrap();
        mounts
            .write_at("/etc/resolv.conf", 0, b"nameserver 10.0.0.1\n")
            .unwrap();
        preconfigure(&mut mounts, true);
        assert_eq!(mounts.stat("/etc/resolv.conf").map(|a| a.size), Some(20));
    }

    #[test]
    fn missing_pid1_is_a_clear_error() {
        // Empty root, no shell present -> a descriptive error, not a panic.
        let err = Sandbox::builder()
            .arch(Arch::Aarch64)
            .prefer_interp(true)
            .command(["/bin/sh"])
            .run()
            .unwrap_err();
        assert!(matches!(err, Error::Config(_)));
    }
}
