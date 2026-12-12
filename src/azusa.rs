//! AzusaOS userlands: a root made from signed AzusaOS packages, booted fully
//! virtualized. Built with the `apkg` feature (native only).
//!
//! Three pieces:
//!
//! 1. [`open`] opens the AzusaOS package database (`main`, for x86-64 or
//!    arm64 Linux: [`OpenOptions::arch`])
//!    through the [`apkg`] crate, kept in a cache directory
//!    ([`default_cache_dir`]) so a second run fetches nothing: the signed
//!    index, and each package's SquashFS image, downloaded block by block as
//!    the guest reads it.
//! 2. [`Azusa::pkg_fs`] is that database as a filesystem, mounted at
//!    `/pkg/main` (see [`ApkgFs`]): `/pkg/main/dev-lang.python.core` resolves
//!    to the newest Python, and so on.
//! 3. A writable root next to it — a tmpfs, or a host directory that keeps
//!    what the guest writes ([`Root`]) — initialized by AzusaOS's own
//!    `azusa/makeroot.sh` (from the `azusa.symlinks.core` package), run
//!    *inside the guest* by the busybox of `sys-apps.busybox.core` before the
//!    command starts: `/bin`, `/lib64`, `/usr/…` become links into
//!    `/pkg/main`, and `/etc` is populated from `azusa.baselayout.core`. A
//!    root already initialized is left alone. A [`Root::Tmpfs`] doesn't run
//!    it each time: it starts as a copy of a root `makeroot.sh` initialized
//!    once, in a run of its own (no command, no input, no network), and
//!    kept in the package cache (`roots/<platform>.root`, keyed on the
//!    packages it's made of, so a new version of one makes it again).
//!
//! [`Azusa::sandbox`] puts the three together on a [`SandboxBuilder`];
//! [`Vm::boot_azusa`](crate::vm::Vm::boot_azusa) does the same for an
//! interactive [`Vm`](crate::vm::Vm).
//!
//! ```no_run
//! use nixvm::{Sandbox, azusa};
//!
//! let az = azusa::open(&azusa::default_cache_dir())?;
//! let sandbox = az
//!     .sandbox(
//!         Sandbox::builder(),
//!         &azusa::Root::Tmpfs,
//!         vec!["sh".into(), "-c".into(), "python3 --version".into()],
//!     )?
//!     .build();
//! std::process::exit(sandbox.run()?);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # The host's own `/pkg/main`
//!
//! On a host running the apkg daemon (its FUSE mount at `/pkg/main`), a
//! guest of the host's architecture gets that mount, read-only, instead:
//! [`open_with`] then opens no index at all (see [`host`] and
//! [`OpenOptions::host_pkg`]; `NIXVM_HOST_PKG=0` turns it off). The root
//! snapshot is keyed on the package versions the host's links name.
//!
//! `makeroot.sh` names x86-64 packages (`linux.amd64`) throughout; for an
//! arm64 root the guest runs the x86-64 package's script with `amd64`
//! replaced by `arm64` (the arm64 package's own is an older bash script).

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub use ::apkg;

#[cfg(any(unix, nixvm_linux))]
pub mod host;
pub(crate) mod snapshot;

#[cfg(any(unix, nixvm_linux))]
pub use host::HostPkg;

use crate::Arch;
use crate::fs::{ApkgFs, MountFs, Overlay, TmpFs};
use crate::sandbox::SandboxBuilder;
use crate::timing::Phase;

/// Where `/pkg/main` is mounted in the guest.
pub const PKG_MAIN: &str = "/pkg/main";

/// The x86-64 busybox the root is initialized with (its `bin/` holds the
/// applet links `makeroot.sh` runs); [`busybox`] for either architecture.
pub const BUSYBOX: &str = "/pkg/main/sys-apps.busybox.core.linux.amd64/bin/busybox";

/// AzusaOS's root-initialization script.
pub const MAKEROOT: &str = "/pkg/main/azusa.symlinks.core/azusa/makeroot.sh";

/// The x86-64 package's `makeroot.sh`, which an arm64 root is made with
/// (`amd64` replaced by `arm64`): the arm64 `azusa.symlinks.core` holds an
/// older script, written for bash, that busybox's `sh` can't run.
pub const MAKEROOT_AMD64: &str = "/pkg/main/azusa.symlinks.core.linux.amd64/azusa/makeroot.sh";

/// The platform of the x86-64 packages, what `makeroot.sh` links the root
/// to; [`platform`] for either architecture.
pub const PLATFORM: &str = "linux.amd64";

/// The package platform of guest architecture `arch`.
#[must_use]
pub fn platform(arch: Arch) -> &'static str {
    match arch {
        Arch::X86_64 => "linux.amd64",
        Arch::Aarch64 => "linux.arm64",
    }
}

/// The busybox that initializes a root for `arch` (see [`BUSYBOX`]).
#[must_use]
pub fn busybox(arch: Arch) -> String {
    format!(
        "/pkg/main/sys-apps.busybox.core.{}/bin/busybox",
        platform(arch)
    )
}

/// The package database's name.
pub const DATABASE: &str = "main";

/// How old the local index may get before [`open`] asks for a newer one —
/// the apkg daemon checks hourly too.
pub const UPDATE_AFTER: Duration = Duration::from_secs(3600);

/// The script PID 1 runs (`busybox sh -c`, the command following as `$@`):
/// initialize the root unless it already is, then `exec` the command.
///
/// Sandbox setup writes a stand-in `/etc` (`passwd`, `group`, `hosts`,
/// `os-release`) into an empty root before the guest starts; makeroot.sh
/// copies only what is missing, so those are dropped first to let
/// baselayout's in. `resolv.conf` (networking's) and `hostname` stay.
///
/// The command is then looked up in `PATH` here rather than by `exec`: this
/// busybox prefers its own applets, so a bare `sh` or `ls` would be busybox's
/// instead of the root's.
const INIT_SCRIPT: &str = r#"P=$PATH
BB=${0%/*}
PATH=$BB
if [ ! -x /usr/azusa/busybox ]; then
	if grep -qx ID=nixvm /etc/os-release 2>/dev/null; then
		rm -f /etc/passwd /etc/group /etc/hosts /etc/os-release
	fi
	$RUN_MAKEROOT / >/tmp/.makeroot.log 2>&1
	if [ ! -x /usr/azusa/busybox ] || [ ! -f /etc/passwd ]; then
		cat /tmp/.makeroot.log >&2
		echo "nixvm: $MAKEROOT did not initialize the root" >&2
		exit 1
	fi
	rm -f /tmp/.makeroot.log /tmp/.makeroot.sh
fi
PATH=$P
case $1 in
*/*) exec "$@" ;;
esac
IFS=:
for d in $PATH; do
	if [ -f "$d/$1" ] && [ -x "$d/$1" ]; then
		unset IFS
		c=$d/$1
		shift
		exec "$c" "$@"
	fi
done
echo "nixvm: $1: not found in PATH=$PATH" >&2
exit 127
"#;

/// The default package cache: `$NIXVM_CACHE/apkg`, else `~/.nixvm/apkg`
/// (next to the image cache) — or, without a usable home directory,
/// `$XDG_CACHE_HOME/nixvm/apkg`, else a private `nixvm-<uid>/apkg` in the
/// temporary directory (made mode 0700 and used only if it's this user's
/// alone). May create `~/.nixvm` (or that fallback) itself.
#[must_use]
pub fn default_cache_dir() -> PathBuf {
    crate::cachedir::root().join("apkg")
}

/// How [`open_with`] opens the database.
#[derive(Debug, Clone)]
pub struct OpenOptions {
    /// Release channel resolving partial names (`stable`, `latest`, …).
    pub channel: String,
    /// Ask the repository for a newer index when the local one was last
    /// checked longer ago than this; `None` never does. A failed check is
    /// not an error: the local index is used.
    pub update_after: Option<Duration>,
    /// Download nothing at all: only the cached index and the package
    /// blocks already cached are used (a package not cached reads as an
    /// I/O error).
    pub offline: bool,
    /// Repository URL prefix, ending in `/`.
    pub prefix: String,
    /// The guest architecture: which platform's packages (and index).
    pub arch: Arch,
    /// Whether to use the host's own `/pkg/main` (an apkg daemon's mount)
    /// rather than the index, for a guest of the host's architecture with
    /// the default channel and repository ([`host`]). By default,
    /// `NIXVM_HOST_PKG`'s ([`HostPkg::from_env`]).
    #[cfg(any(unix, nixvm_linux))]
    pub host_pkg: HostPkg,
}

impl Default for OpenOptions {
    fn default() -> Self {
        Self {
            channel: apkg::DEFAULT_CHANNEL.to_string(),
            update_after: Some(UPDATE_AFTER),
            offline: false,
            prefix: apkg::DEFAULT_PREFIX.to_string(),
            arch: Arch::X86_64,
            #[cfg(any(unix, nixvm_linux))]
            host_pkg: HostPkg::from_env(),
        }
    }
}

/// The AzusaOS packages, opened: the package database, or the host's own
/// `/pkg/main` ([`host`]). Cheap to clone.
#[derive(Debug, Clone)]
pub struct Azusa {
    pkgs: Pkgs,
    arch: Arch,
    /// The package cache: where the root snapshot is kept.
    cache: PathBuf,
}

#[derive(Debug, Clone)]
enum Pkgs {
    Db(apkg::Db),
    /// The host's `/pkg/main` at `dir`; `key` is the root snapshot's
    /// (what the host's links name, read when it was opened).
    #[cfg_attr(not(any(unix, nixvm_linux)), allow(dead_code))]
    Host {
        dir: PathBuf,
        key: String,
    },
}

/// [`open_with`] with the default options.
///
/// # Errors
/// As [`open_with`].
pub fn open(cache_dir: &Path) -> Result<Azusa, apkg::Error> {
    open_with(cache_dir, &OpenOptions::default())
}

/// Open the AzusaOS package database kept in `cache_dir`, downloading its
/// signed index first if there's no local copy (and refreshing one older
/// than [`OpenOptions::update_after`]).
///
/// # Errors
/// No local index and it can't be downloaded or doesn't verify.
pub fn open_with(cache_dir: &Path, opts: &OpenOptions) -> Result<Azusa, apkg::Error> {
    #[cfg(any(unix, nixvm_linux))]
    if let Some(az) = try_host(cache_dir, opts)? {
        return Ok(az);
    }
    let mut cfg = apkg::Config::new(DATABASE, cache_dir);
    cfg.archos = apkg::ArchOs::parse(platform(opts.arch)).expect("a valid platform");
    cfg.channel.clone_from(&opts.channel);
    cfg.prefix.clone_from(&opts.prefix);
    cfg.offline = opts.offline;
    let index = cache_dir.join(format!("{DATABASE}.{}.apkgdb", cfg.archos));
    // Several runs starting at once with no index would each download it;
    // one at a time, the others then find it there. (apkg installs an
    // index atomically, so this only saves the duplicate downloads.)
    let phase = Phase::start("index lock");
    let _lock = crate::fs::apkgfs::lock_cache(cache_dir)?;
    phase.end();
    let had_index = index.is_file();
    let phase = Phase::start("index open");
    let db = apkg::Db::open(cfg)?;
    phase.end();
    let _phase = Phase::start("index update check");
    if had_index
        && !opts.offline
        && let Some(max) = opts.update_after
        && db
            .last_checked()
            .is_none_or(|t| t.elapsed().is_ok_and(|age| age > max))
        && db.update().is_err()
    {
        // Unreachable is fine: the local index stays in use. Mark it
        // checked anyway (apkg does on a successful check), so an
        // unreachable repository isn't asked again on every run.
        if let Ok(f) = std::fs::File::options().append(true).open(&index) {
            let _ = f.set_modified(std::time::SystemTime::now());
        }
    }
    Ok(Azusa {
        pkgs: Pkgs::Db(db),
        arch: opts.arch,
        cache: cache_dir.to_path_buf(),
    })
}

/// [`open_with`]'s use of the host's `/pkg/main`: the packages there if
/// `opts` asks for them and they're usable, `None` for the index. A mount
/// that is there but doesn't answer (its daemon died or is wedged) or lacks
/// what the root needs is the index's to serve, with a note under
/// `NIXVM_TIMING` or `NIXVM_HOST_PKG_DEBUG` — or an error with
/// [`HostPkg::On`].
#[cfg(any(unix, nixvm_linux))]
fn try_host(cache_dir: &Path, opts: &OpenOptions) -> Result<Option<Azusa>, apkg::Error> {
    try_host_with(cache_dir, opts, host::detect)
}

/// [`try_host`], the host's mount found by `detect`.
#[cfg(any(unix, nixvm_linux))]
fn try_host_with(
    cache_dir: &Path,
    opts: &OpenOptions,
    detect: impl FnOnce(Arch) -> Option<PathBuf>,
) -> Result<Option<Azusa>, apkg::Error> {
    if opts.host_pkg == HostPkg::Off || Arch::host_native() != Some(opts.arch) {
        return Ok(None);
    }
    let required = opts.host_pkg == HostPkg::On;
    let refuse = |why: String| -> Result<Option<Azusa>, apkg::Error> {
        if required {
            return Err(apkg::Error::Io(std::io::Error::other(format!(
                "NIXVM_HOST_PKG=1: {why}"
            ))));
        }
        if crate::timing::enabled() || crate::env::var("NIXVM_HOST_PKG_DEBUG").is_some() {
            eprintln!("nixvm: not using the host's {}: {why}", host::HOST_PKG_MAIN);
        }
        Ok(None)
    };
    if opts.channel != apkg::DEFAULT_CHANNEL || opts.prefix != apkg::DEFAULT_PREFIX {
        return refuse("another channel or repository than the host's".into());
    }
    let phase = Phase::start("host pkg detect");
    let dir = detect(opts.arch);
    phase.end();
    let Some(dir) = dir else {
        if required {
            return refuse(format!("no apkg mount at {}", host::HOST_PKG_MAIN));
        }
        return Ok(None);
    };
    match Azusa::host_at(&dir, cache_dir, opts.arch) {
        Ok(az) => Ok(Some(az)),
        Err(e) => refuse(format!("{}: {e}", dir.display())),
    }
}

impl Azusa {
    /// A handle on an already opened database.
    #[must_use]
    pub fn from_db(db: apkg::Db) -> Self {
        Self::from_db_for(db, Arch::X86_64)
    }

    /// A handle on an already opened database of `arch`'s packages.
    #[must_use]
    pub fn from_db_for(db: apkg::Db, arch: Arch) -> Self {
        let cache = db.config().path.clone();
        Self {
            pkgs: Pkgs::Db(db),
            arch,
            cache,
        }
    }

    /// The packages of `dir`, an apkg daemon's mount on the host (the host's
    /// `/pkg/main`, see [`host::detect`]), for a guest of `arch`, the root
    /// snapshot kept in `cache_dir`.
    ///
    /// The mount is probed first: a `stat` of its `ld.so.cache` must answer
    /// within [`host::PROBE_TIMEOUT`] (a dead daemon's mount fails it,
    /// `ENOTCONN`; a wedged one's never answers). Then the names the root is
    /// made of must resolve (they key its snapshot), and its busybox and
    /// `makeroot.sh` be there, within the same time.
    ///
    /// # Errors
    /// The mount doesn't answer in time, fails, or lacks one of those.
    #[cfg(any(unix, nixvm_linux))]
    pub fn host_at(dir: &Path, cache_dir: &Path, arch: Arch) -> std::io::Result<Self> {
        let phase = Phase::start("host pkg probe");
        let ldso = dir.join("ld.so.cache");
        host::within(host::PROBE_TIMEOUT, move || {
            std::fs::metadata(&ldso)
                .map(drop)
                .map_err(|e| std::io::Error::new(e.kind(), format!("{}: {e}", ldso.display())))
        })?;
        phase.end();
        let _phase = Phase::start("host pkg resolve");
        let probe_dir = dir.to_path_buf();
        let key = host::within(host::PROBE_TIMEOUT, move || {
            let key = snapshot::key_with(arch, |n| host::full_name(&probe_dir, n))?;
            for need in [busybox(arch).as_str(), MAKEROOT, MAKEROOT_AMD64] {
                let rel = need.strip_prefix(PKG_MAIN).unwrap_or(need);
                let rel = rel.trim_start_matches('/');
                std::fs::metadata(probe_dir.join(rel))
                    .map_err(|e| std::io::Error::new(e.kind(), format!("{need}: {e}")))?;
            }
            Ok(key)
        })?;
        Ok(Self {
            pkgs: Pkgs::Host {
                dir: dir.to_path_buf(),
                key,
            },
            arch,
            cache: cache_dir.to_path_buf(),
        })
    }

    /// The host directory serving `/pkg/main`, if these are the host's own
    /// packages ([`Azusa::host_at`]) rather than the database's.
    #[must_use]
    pub fn host_dir(&self) -> Option<&Path> {
        match &self.pkgs {
            Pkgs::Host { dir, .. } => Some(dir),
            Pkgs::Db(_) => None,
        }
    }

    /// The package cache (where the root snapshot is kept).
    #[must_use]
    pub fn cache_dir(&self) -> &Path {
        &self.cache
    }

    /// The guest architecture the packages are for.
    #[must_use]
    pub fn arch(&self) -> Arch {
        self.arch
    }

    /// PID 1's argv for running `command` in a root of this database's
    /// architecture (see [`pid1_for`]).
    #[must_use]
    pub fn pid1(&self, command: Vec<String>) -> Vec<String> {
        pid1_for(self.arch, command)
    }

    /// The database; `None` for the host's own packages
    /// ([`Azusa::host_at`]).
    #[must_use]
    pub fn db(&self) -> Option<&apkg::Db> {
        match &self.pkgs {
            Pkgs::Db(db) => Some(db),
            Pkgs::Host { .. } => None,
        }
    }

    /// The root snapshot's key, if worked out already (the host's).
    pub(crate) fn known_key(&self) -> Option<&str> {
        match &self.pkgs {
            Pkgs::Host { key, .. } => Some(key),
            Pkgs::Db(_) => None,
        }
    }

    /// `/pkg/main`: the package tree as a filesystem — the database's
    /// ([`ApkgFs`]), or the host's mount, read-only.
    #[must_use]
    pub fn pkg_fs(&self) -> Box<dyn MountFs> {
        match &self.pkgs {
            Pkgs::Db(db) => Box::new(ApkgFs::new(db.clone())),
            #[cfg(any(unix, nixvm_linux))]
            Pkgs::Host { dir, .. } => {
                Box::new(host::mount(dir).snapshot_as_apkg(crate::fs::ApkgRef {
                    cache_dir: self.cache.clone(),
                    platform: platform(self.arch).to_string(),
                    channel: apkg::DEFAULT_CHANNEL.to_string(),
                    prefix: apkg::DEFAULT_PREFIX.to_string(),
                    ..crate::fs::ApkgRef::default()
                }))
            }
            #[cfg(not(any(unix, nixvm_linux)))]
            Pkgs::Host { .. } => unreachable!("no host packages off unix"),
        }
    }

    /// `builder` set up to run `command` (a shell, `/bin/sh`, if empty) in
    /// an AzusaOS root: `root` at `/` (initialized on first use, see the
    /// [module docs](self)) and [`Azusa::pkg_fs`] at [`PKG_MAIN`].
    /// The command is looked up in the root's `PATH`.
    ///
    /// # Errors
    /// A [`Root::Persistent`] directory that can't be made, or is in use by
    /// another run (`EBUSY`); for a [`Root::Tmpfs`], the initialized root
    /// can't be made (its packages aren't there, `makeroot.sh` failed).
    pub fn sandbox(
        &self,
        builder: SandboxBuilder,
        root: &Root,
        command: Vec<String>,
    ) -> std::io::Result<SandboxBuilder> {
        let make_root = self.root_factory(root)?;
        let az = self.clone();
        Ok(builder
            .arch(self.arch)
            .mount("/", move || make_root())
            .mount(PKG_MAIN, move || az.pkg_fs())
            .command(self.pid1(command)))
    }

    /// `builder` given the host's NVIDIA GPU (see [`crate::nvidia`] — **this
    /// exposes the host's NVIDIA kernel driver to the guest**) with the
    /// userspace driver of exactly the loaded kernel module's version, from
    /// these packages: [`Azusa::nvidia_driver`] and
    /// [`NvidiaDriver::sandbox`]. Any root: an AzusaOS one
    /// ([`Azusa::sandbox`]), an image's, a directory.
    ///
    /// # Errors
    /// As [`Azusa::nvidia_driver`].
    pub fn nvidia(
        &self,
        builder: SandboxBuilder,
        host: crate::nvidia::NvidiaHost,
    ) -> Result<SandboxBuilder, String> {
        Ok(self.nvidia_driver(host)?.sandbox(builder))
    }

    /// The NVIDIA userspace driver of exactly the loaded kernel module's
    /// version (`host`'s): the libraries of [`crate::nvidia::libs_package`]
    /// and, when that package is there too, `nvidia-smi` of
    /// [`crate::nvidia::core_package`]. Never another version's libraries
    /// (the module refuses them), never the host's own.
    ///
    /// # Errors
    /// Not x86-64 packages, or no package of the loaded module's version.
    pub fn nvidia_driver(&self, host: crate::nvidia::NvidiaHost) -> Result<NvidiaDriver, String> {
        if self.arch != Arch::X86_64 {
            return Err("NVIDIA passthrough needs x86-64 packages".into());
        }
        let version = host.version().to_string();
        let libs = crate::nvidia::libs_package(&version);
        let core = crate::nvidia::core_package(&version);
        let mut pkgs = self.pkg_fs();
        if pkgs.stat(&format!("{libs}/lib64")).is_none() {
            return Err(format!(
                "NVIDIA passthrough: the host runs NVIDIA kernel module {version}, and its \
                 userspace driver must be that exact version, but the AzusaOS package {libs} \
                 isn't there"
            ));
        }
        let mut env_paths = vec![(
            "LD_LIBRARY_PATH".to_string(),
            format!("{PKG_MAIN}/{libs}/lib64"),
        )];
        if pkgs.stat(&format!("{core}/sbin")).is_some() {
            env_paths.push(("PATH".to_string(), format!("{PKG_MAIN}/{core}/sbin")));
        }
        Ok(NvidiaDriver {
            az: self.clone(),
            host,
            env_paths,
        })
    }

    /// `root`'s filesystem for a guest of these packages: as
    /// [`Root::open`], but a [`Root::Tmpfs`] already initialized (see the
    /// [module docs](self)).
    ///
    /// # Errors
    /// As [`Azusa::sandbox`].
    pub fn open_root(&self, root: &Root) -> std::io::Result<Box<dyn MountFs>> {
        match root {
            Root::Tmpfs => Ok(with_mount_points(Box::new(snapshot::get(self)?.to_tmpfs()))),
            Root::Persistent(_) => root.open(),
        }
    }

    /// Makes `root`'s filesystem, once per run: a [`Root::Tmpfs`] from the
    /// initialized root's snapshot.
    fn root_factory(&self, root: &Root) -> std::io::Result<RootFactory> {
        match root {
            Root::Tmpfs => {
                let image = snapshot::get(self)?;
                Ok(Arc::new(move || {
                    with_mount_points(Box::new(image.to_tmpfs()))
                }))
            }
            Root::Persistent(_) => root.factory(),
        }
    }
}

/// The guest root an AzusaOS userland runs in.
#[derive(Debug, Clone, Default)]
pub enum Root {
    /// A fresh tmpfs each run, gone afterwards. Through [`Azusa::sandbox`]
    /// or [`Azusa::open_root`] it starts initialized (a copy of the cached
    /// initialized root); [`Root::open`] gives an empty one, which the guest
    /// initializes itself.
    #[default]
    Tmpfs,
    /// A host directory holding what the guest writes (an
    /// [`Overlay::persistent`] upper over an empty lower): initialized on the
    /// first run, kept for the next.
    Persistent(PathBuf),
}

type RootFactory = Arc<dyn Fn() -> Box<dyn MountFs> + Send + Sync>;

impl Root {
    /// Makes this root's filesystem, once per run. A persistent root is
    /// opened now, so that a bad directory is reported here; a later run
    /// opens it again.
    fn factory(&self) -> std::io::Result<RootFactory> {
        Ok(match self {
            Self::Tmpfs => Arc::new(|| with_mount_points(Box::new(TmpFs::new()))),
            Self::Persistent(dir) => {
                let first = Mutex::new(Some(with_mount_points(Self::open_persistent(dir)?)));
                let dir = dir.clone();
                Arc::new(move || {
                    if let Some(fs) = first.lock().unwrap().take() {
                        return fs;
                    }
                    // Still held by an earlier run that hasn't ended: what
                    // this one writes is then lost, not mixed in.
                    with_mount_points(
                        Self::open_persistent(&dir)
                            .unwrap_or_else(|_| Box::new(TmpFs::new()) as Box<dyn MountFs>),
                    )
                })
            }
        })
    }

    #[cfg(any(unix, nixvm_linux))]
    fn open_persistent(dir: &Path) -> std::io::Result<Box<dyn MountFs>> {
        Ok(Box::new(Overlay::persistent(Box::new(TmpFs::new()), dir)?))
    }

    #[cfg(not(any(unix, nixvm_linux)))]
    fn open_persistent(_dir: &Path) -> std::io::Result<Box<dyn MountFs>> {
        let _ = Overlay::new;
        Err(std::io::Error::other("a persistent root needs a unix host"))
    }

    /// The root's filesystem: a new, empty tmpfs (see
    /// [`Azusa::open_root`] for an initialized one), or the persistent
    /// directory opened.
    ///
    /// # Errors
    /// As [`Azusa::sandbox`].
    pub fn open(&self) -> std::io::Result<Box<dyn MountFs>> {
        match self {
            Self::Tmpfs => Ok(with_mount_points(Box::new(TmpFs::new()))),
            Self::Persistent(dir) => Ok(with_mount_points(Self::open_persistent(dir)?)),
        }
    }
}

/// `fs` with the directories the synthetic filesystems are mounted on, so
/// that `ls /` shows them as in any Linux root (`makeroot.sh` skips what
/// already looks like a directory: a mount point).
fn with_mount_points(mut fs: Box<dyn MountFs>) -> Box<dyn MountFs> {
    for dir in ["dev", "proc", "sys", "tmp", "pkg", "pkg/main"] {
        if fs.stat(dir).is_none() {
            let _ = fs.mkdir(dir, 0o755);
        }
    }
    if fs.stat("tmp").is_some() {
        let _ = fs.set_mode("tmp", 0o1777);
    }
    fs
}

/// The host's NVIDIA driver with its userspace half from the AzusaOS
/// packages ([`Azusa::nvidia_driver`]), for a guest of any root: the
/// package tree at `/pkg/main` (read-only, where the root has none of its
/// own), the libraries on the guest's `LD_LIBRARY_PATH` and `nvidia-smi` on
/// its `PATH`. The libraries are glibc's: a musl root (Alpine) can load
/// them only with a glibc compatibility layer.
#[derive(Debug, Clone)]
pub struct NvidiaDriver {
    az: Azusa,
    host: crate::nvidia::NvidiaHost,
    env_paths: Vec<(String, String)>,
}

impl NvidiaDriver {
    /// The host's driver.
    #[must_use]
    pub fn host(&self) -> &crate::nvidia::NvidiaHost {
        &self.host
    }

    /// The guest variables to append a directory to: `(LD_LIBRARY_PATH,
    /// <libs>/lib64)`, `(PATH, <core>/sbin)`.
    #[must_use]
    pub fn env_paths(&self) -> &[(String, String)] {
        &self.env_paths
    }

    /// The package tree to mount at [`PKG_MAIN`] (where the driver's files
    /// are, and the C library `nvidia-smi` is linked against).
    #[must_use]
    pub fn pkg_fs(&self) -> Box<dyn MountFs> {
        self.az.pkg_fs()
    }

    /// `builder` given the driver: the host's device nodes, the package tree
    /// at [`PKG_MAIN`] unless `builder` mounts one there already (an AzusaOS
    /// root), and the guest's `LD_LIBRARY_PATH` and `PATH`.
    #[must_use]
    pub fn sandbox(&self, builder: SandboxBuilder) -> SandboxBuilder {
        let mut builder = builder.nvidia(self.host.clone());
        if !builder.mounts_at(PKG_MAIN) {
            let az = self.az.clone();
            builder = builder.mount(PKG_MAIN, move || az.pkg_fs());
        }
        for (key, dir) in &self.env_paths {
            builder = builder.env_path(key.clone(), dir.clone());
        }
        builder
    }
}

/// [`pid1_for`] an x86-64 root.
#[must_use]
pub fn pid1(command: Vec<String>) -> Vec<String> {
    pid1_for(Arch::X86_64, command)
}

/// PID 1's argv for running `command` (`/bin/sh` if empty) in an AzusaOS
/// root for `arch`: busybox initializing the root if it isn't yet, then
/// `exec`ing the command. Mount [`Azusa::pkg_fs`] at [`PKG_MAIN`] for it.
#[must_use]
pub fn pid1_for(arch: Arch, command: Vec<String>) -> Vec<String> {
    let command = if command.is_empty() {
        vec!["/bin/sh".to_string()]
    } else {
        command
    };
    // makeroot.sh names amd64 packages: for arm64, a copy of the current
    // (amd64) one with the platform swapped (see MAKEROOT_AMD64).
    let run = match arch {
        Arch::X86_64 => format!("sh {MAKEROOT}"),
        Arch::Aarch64 => {
            format!(
                "sed s/amd64/arm64/g {MAKEROOT_AMD64} >/tmp/.makeroot.sh && sh /tmp/.makeroot.sh"
            )
        }
    };
    let script = INIT_SCRIPT
        .replace("$RUN_MAKEROOT", &run)
        .replace("$MAKEROOT", MAKEROOT);
    let busybox = busybox(arch);
    // `$0`: busybox's directory, its applets, comes from it.
    let zero = format!("{}/sh", busybox.rsplit_once('/').map_or("", |p| p.0));
    let mut argv = vec![busybox, "sh".into(), "-c".into(), script];
    argv.push(zero);
    argv.extend(command);
    argv
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pid1_runs_the_init_script_then_the_command() {
        let argv = pid1(vec!["sh".into(), "-c".into(), "echo hi".into()]);
        assert_eq!(argv[0], BUSYBOX);
        assert_eq!(&argv[1..3], ["sh", "-c"]);
        assert!(argv[3].contains(MAKEROOT));
        assert!(argv[3].contains("exec \"$c\" \"$@\""));
        assert_eq!(
            argv[4],
            "/pkg/main/sys-apps.busybox.core.linux.amd64/bin/sh"
        );
        assert_eq!(&argv[5..], ["sh", "-c", "echo hi"]);
        assert_eq!(pid1(Vec::new())[5..], ["/bin/sh"]);
    }

    #[test]
    fn an_arm64_root_runs_makeroot_with_arm64_packages() {
        let argv = pid1_for(Arch::Aarch64, vec!["true".into()]);
        assert_eq!(
            argv[0],
            "/pkg/main/sys-apps.busybox.core.linux.arm64/bin/busybox"
        );
        assert!(argv[3].contains(&format!(
            "sed s/amd64/arm64/g {MAKEROOT_AMD64} >/tmp/.makeroot.sh"
        )));
        assert!(!argv[3].contains("$RUN_MAKEROOT"));
        assert_eq!(
            argv[4],
            "/pkg/main/sys-apps.busybox.core.linux.arm64/bin/sh"
        );
        assert_eq!(platform(Arch::Aarch64), "linux.arm64");
        assert!(pid1(vec![])[3].contains(&format!("sh {MAKEROOT} / >")));
    }

    #[test]
    fn root_factories_make_writable_roots() {
        let mut fs = (Root::Tmpfs.factory().unwrap())();
        assert!(!fs.read_only());
        fs.mkdir("etc", 0o755).unwrap();
        assert!(fs.stat("etc").is_some());
        for dir in ["dev", "proc", "sys", "tmp", "pkg/main"] {
            assert_eq!(
                fs.stat(dir).unwrap().kind,
                crate::fs::NodeKind::Dir,
                "{dir}"
            );
        }
    }

    /// A host mount that's there but unusable — a dead daemon's (every
    /// access fails), or one without the root's packages — is left for the
    /// index, unless `NIXVM_HOST_PKG=1` asked for it.
    #[cfg(any(unix, nixvm_linux))]
    #[test]
    fn an_unusable_host_mount_falls_back_to_the_index() {
        let Some(arch) = Arch::host_native() else {
            return;
        };
        let empty = std::env::temp_dir().join(format!("nixvm-deadpkg-{}", std::process::id()));
        std::fs::create_dir_all(&empty).unwrap();
        let cache = std::env::temp_dir();
        for (dir, why) in [
            (empty.clone(), "no packages"),
            (empty.join("gone"), "not there"),
        ] {
            let mut opts = OpenOptions {
                arch,
                host_pkg: HostPkg::Auto,
                ..OpenOptions::default()
            };
            let got = try_host_with(&cache, &opts, |_| Some(dir.clone())).unwrap();
            assert!(got.is_none(), "{why}: falls back");
            opts.host_pkg = HostPkg::On;
            let err = try_host_with(&cache, &opts, |_| Some(dir.clone())).unwrap_err();
            assert!(err.to_string().contains("NIXVM_HOST_PKG=1"), "{why}: {err}");
            opts.host_pkg = HostPkg::Off;
            let off = try_host_with(&cache, &opts, |_| panic!("not even looked for"));
            assert!(off.unwrap().is_none());
        }
        // Another channel than the host's is the index's too.
        let opts = OpenOptions {
            arch,
            host_pkg: HostPkg::Auto,
            channel: "no-such-channel".into(),
            ..OpenOptions::default()
        };
        assert!(
            try_host_with(&cache, &opts, |_| panic!("not looked for"))
                .unwrap()
                .is_none()
        );
        let _ = std::fs::remove_dir_all(&empty);
    }

    #[test]
    fn default_cache_is_under_apkg() {
        assert!(default_cache_dir().ends_with("apkg"));
    }
}
