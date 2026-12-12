//! The `nixvm` command-line tool.
//!
//! A deliberately small, std-only argument handler for the scaffold. A richer
//! parser (clap) and structured logging arrive with the `cli` feature deps in a
//! later phase. Usage:
//!
//! ```text
//! nixvm run [--mem <bytes>] [--cpus <n>] [--workdir <dir>] [--root <dir>] [--arch <arch>] -- <cmd> [args...]
//! nixvm run --root <dir> --display 1024x768 [--display-png <path>] -- <gui app> [args...]
//! nixvm run --image <name|archive> [--entrypoint <prog>] [--user <user>] [-- <args>...]
//! nixvm run --image <name> --arch armv7|armv6 [-- <args>...]   (32-bit ARM)
//! nixvm run --azusa [--azusa-root <dir>] [--azusa-channel <name>] [--no-host-pkg] [-- <cmd> [args...]]
//! nixvm run --azusa --nvidia -- <cmd> [args...]   (the host's NVIDIA GPU: CUDA, NVENC, NVDEC)
//! nixvm run --image <name> --nvidia [-- <args>...]  (the same, in an image)
//! nixvm run ... [--url-file <guest path>=<url>]... [--max-fetch <size>] -- <cmd> [args...]
//! nixvm pull <name> [--arch <arch>]
//! nixvm convert|magick [--timeout <dur>] [--mem <size>] [--cpus <n>] [--max-output <size>] [--max-fetch <size>] [--] <args...> <output>
//! nixvm ffprobe [--timeout <dur>] [--mem <size>] [--cpus <n>] [--max-fetch <size>] [--] <args...>
//! nixvm shell
//! nixvm version
//! nixvm update [--check]
//! ```

use std::process::ExitCode;

use nixvm::kernel::egress::NameAllowlist;
use nixvm::{Arch, Sandbox};

/// The platform of the release archive this binary ships in (`linux-x86_64`,
/// `linux-aarch64`, `macos-universal`), set by the release workflow
/// (.github/workflows/release-binaries.yml) at compile time; `None` for a
/// build from source.
const RELEASE_TARGET: Option<&str> = match option_env!("NIXVM_RELEASE_TARGET") {
    Some(t) if !t.is_empty() => Some(t),
    _ => None,
};
const VERSION: &str = env!("CARGO_PKG_VERSION");

/// `nixvm --version`: `nixvm 0.0.11 (linux-x86_64)` for an official build,
/// `nixvm 0.0.11 (built from source)` otherwise. `nixvm update` checks a new
/// binary prints exactly what it should here, so keep the two in step
/// (`nixvm::update::version_line`).
fn version_line() -> String {
    match RELEASE_TARGET {
        Some(t) => format!("nixvm {VERSION} ({t})"),
        None => format!("nixvm {VERSION} (built from source)"),
    }
}

/// `nixvm update [--check]`: on demand only (nixvm never checks by itself).
/// Replaces this executable with the latest release's, verified first.
fn cmd_update(args: &[String]) -> ExitCode {
    let mut check = false;
    for a in args {
        match a.as_str() {
            "--check" => check = true,
            other => {
                eprintln!("nixvm update: unknown option `{other}` (usage: nixvm update [--check])");
                return ExitCode::from(2);
            }
        }
    }
    #[cfg(all(feature = "oci", feature = "fetch"))]
    {
        use nixvm::update;
        let api = std::env::var("NIXVM_UPDATE_API")
            .ok()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| update::DEFAULT_API.to_string());
        let fail = |e: &str| {
            eprintln!("nixvm update: {e}");
            ExitCode::FAILURE
        };
        if check {
            let current = update::Version::parse(VERSION);
            return match update::latest_release(&api) {
                Ok(latest) if current.is_some_and(|c| latest.version <= c) => {
                    println!(
                        "nixvm {VERSION} is up to date (latest release: {})",
                        latest.tag
                    );
                    ExitCode::SUCCESS
                }
                Ok(latest) if RELEASE_TARGET.is_some() => {
                    println!(
                        "nixvm {} is available (this is {VERSION}): run `nixvm update` to install it",
                        latest.version
                    );
                    ExitCode::SUCCESS
                }
                Ok(latest) => {
                    println!(
                        "nixvm {} is released (this is {VERSION}, built from source)",
                        latest.version
                    );
                    ExitCode::SUCCESS
                }
                Err(e) => fail(&e),
            };
        }
        let Some(target) = RELEASE_TARGET else {
            return fail(&format!(
                "this nixvm ({VERSION}) was built from source, so it doesn't update itself: \
                 no release archive matches it, and swapping a release in for your own build \
                 would be a surprise. Rebuild from an updated checkout, or install a release \
                 from https://github.com/{}/releases",
                update::REPO
            ));
        };
        let exe = match std::env::current_exe().and_then(std::fs::canonicalize) {
            Ok(p) => p,
            Err(e) => return fail(&format!("locating this executable: {e}")),
        };
        match update::update(&api, target, VERSION, &exe, &mut |s| {
            eprintln!("nixvm update: {s}");
        }) {
            Ok(update::Outcome::UpToDate { latest }) => {
                println!(
                    "nixvm {VERSION} is up to date (latest release: {})",
                    latest.tag
                );
                ExitCode::SUCCESS
            }
            Ok(update::Outcome::Installed { latest }) => {
                println!(
                    "updated {} from nixvm {VERSION} to {} \
                     (only nixvm was replaced, not run-elf / run-elf-x86)",
                    exe.display(),
                    latest.version
                );
                ExitCode::SUCCESS
            }
            Err(e) => fail(&e),
        }
    }
    #[cfg(not(all(feature = "oci", feature = "fetch")))]
    {
        let _ = check;
        eprintln!(
            "nixvm update: this nixvm was built without the `oci` and `fetch` features, \
             so it has no updater"
        );
        ExitCode::FAILURE
    }
}

/// `--allow-host NAME`: `name` added to `list` (a new one if none yet).
fn allow_host(
    list: Option<NameAllowlist>,
    name: Option<&String>,
) -> Result<NameAllowlist, ExitCode> {
    let Some(name) = name else {
        eprintln!("nixvm: --allow-host needs a host name (example.com, *.example.com)");
        return Err(ExitCode::FAILURE);
    };
    list.unwrap_or_default().allow(name).map_err(|e| {
        eprintln!("nixvm: --allow-host: {e}");
        ExitCode::FAILURE
    })
}

fn main() -> ExitCode {
    // The library reads no environment itself: hand it our NIXVM_* settings
    // (NIXVM_NET, NIXVM_CPUS, NIXVM_LIMIT_*, traces, ...).
    nixvm::env::Env::from_process().install();
    // We exit right after our VM: leave the host kernel's slow VM teardown
    // to a throwaway process rather than make our caller wait for it.
    #[cfg(all(nixvm_linux, target_arch = "x86_64"))]
    nixvm::vcpu::kvm::set_detached_teardown(true);
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("run") => cmd_run(&args[1..]),
        Some("pull") => cmd_pull(&args[1..]),
        Some(tool @ ("convert" | "magick" | "ffprobe")) => cmd_oneshot(tool, &args[1..]),
        Some("shell") => cmd_run(&["--".into(), "/bin/sh".into()]),
        Some("version" | "--version" | "-V") => {
            println!("{}", version_line());
            ExitCode::SUCCESS
        }
        Some("update" | "--update") => cmd_update(&args[1..]),
        Some("snapshot") => cmd_snapshot(&args[1..]),
        Some("restore") => cmd_restore(&args[1..]),
        Some("help" | "--help" | "-h") | None => {
            print_usage();
            ExitCode::SUCCESS
        }
        Some(other) => {
            eprintln!("nixvm: unknown subcommand `{other}`\n");
            print_usage();
            ExitCode::FAILURE
        }
    }
}

fn cmd_run(args: &[String]) -> ExitCode {
    let mut builder = Sandbox::builder();
    let mut image = false;
    let mut azusa = Azusa::default();
    let mut display_png: Option<String> = None;
    let mut url_files: Vec<(String, String)> = Vec::new();
    let mut max_fetch: Option<u64> = None;
    let mut allow: Option<NameAllowlist> = None;
    let mut i = 0;
    // Parse options until the `--` separator, then the rest is the command.
    let command: Vec<String> = loop {
        match args.get(i).map(String::as_str) {
            Some("--") => break args[i + 1..].to_vec(),
            Some("--snapshot-on-exit") => {
                let Some(path) = args.get(i + 1) else {
                    eprintln!("nixvm: --snapshot-on-exit needs a file to write");
                    return ExitCode::FAILURE;
                };
                builder = builder.snapshot_on_exit(path);
                i += 2;
            }
            Some("--mem") => {
                let Some(v) = args.get(i + 1).and_then(|s| parse_size(s)) else {
                    eprintln!("nixvm: --mem needs a size (e.g. 512M, 2G)");
                    return ExitCode::FAILURE;
                };
                builder = builder.mem_bytes(v);
                i += 2;
            }
            Some("--cpus") => {
                let Some(n) = args.get(i + 1).and_then(|s| parse_cpus(s)) else {
                    eprintln!("nixvm: --cpus needs a count from 1 to {MAX_CPUS}");
                    return ExitCode::FAILURE;
                };
                builder = builder.ncpus(n);
                i += 2;
            }
            Some("--workdir") => {
                let Some(dir) = args.get(i + 1) else {
                    eprintln!("nixvm: --workdir needs a path");
                    return ExitCode::FAILURE;
                };
                builder = builder.work_dir(dir);
                i += 2;
            }
            Some("--root") => {
                let Some(dir) = args.get(i + 1) else {
                    eprintln!("nixvm: --root needs a directory");
                    return ExitCode::FAILURE;
                };
                builder = builder.root_dir(dir);
                i += 2;
            }
            Some("--arch") => {
                let Some(arch) = args.get(i + 1).and_then(|s| parse_arch(s)) else {
                    eprintln!("{ARCH_NEEDED}");
                    return ExitCode::FAILURE;
                };
                builder = with_arch(builder, arch);
                azusa.arch = Some(arch);
                i += 2;
            }
            Some("--env" | "-e") => {
                let Some(kv) = args.get(i + 1) else {
                    eprintln!("nixvm: --env needs KEY=VALUE");
                    return ExitCode::FAILURE;
                };
                builder = builder.env(kv);
                i += 2;
            }
            Some("--image") => {
                let Some(name) = args.get(i + 1) else {
                    eprintln!("nixvm: --image needs an image name or archive path");
                    return ExitCode::FAILURE;
                };
                builder = builder.image(name);
                image = true;
                i += 2;
            }
            Some("--azusa") => {
                azusa.enabled = true;
                i += 1;
            }
            Some("--azusa-root") => {
                let Some(dir) = args.get(i + 1) else {
                    eprintln!("nixvm: --azusa-root needs a directory");
                    return ExitCode::FAILURE;
                };
                azusa.enabled = true;
                azusa.root = Some(dir.into());
                i += 2;
            }
            Some("--no-host-pkg") => {
                azusa.enabled = true;
                azusa.no_host_pkg = true;
                i += 1;
            }
            Some("--nvidia") => {
                azusa.nvidia = true;
                i += 1;
            }
            Some("--azusa-channel") => {
                let Some(name) = args.get(i + 1) else {
                    eprintln!("nixvm: --azusa-channel needs a channel (stable, latest, ...)");
                    return ExitCode::FAILURE;
                };
                azusa.enabled = true;
                azusa.channel = Some(name.clone());
                i += 2;
            }
            Some("--entrypoint") => {
                let Some(prog) = args.get(i + 1) else {
                    eprintln!("nixvm: --entrypoint needs a program");
                    return ExitCode::FAILURE;
                };
                builder = builder.entrypoint([prog.clone()]);
                i += 2;
            }
            Some("--display") => {
                let Some((w, h)) = args.get(i + 1).and_then(|s| parse_dims(s)) else {
                    eprintln!("nixvm: --display needs a size (e.g. 1024x768)");
                    return ExitCode::FAILURE;
                };
                builder = builder.display(w, h);
                i += 2;
            }
            Some("--display-png") => {
                let Some(path) = args.get(i + 1) else {
                    eprintln!("nixvm: --display-png needs a path");
                    return ExitCode::FAILURE;
                };
                display_png = Some(path.clone());
                i += 2;
            }
            Some("--url-file") => {
                let Some((guest, url)) = args.get(i + 1).and_then(|s| s.split_once('=')) else {
                    eprintln!("nixvm: --url-file needs <guest path>=<http(s) URL>");
                    return ExitCode::FAILURE;
                };
                url_files.push((guest.to_string(), url.to_string()));
                i += 2;
            }
            Some("--max-fetch") => {
                let Some(v) = args.get(i + 1).and_then(|s| parse_size(s)) else {
                    eprintln!("nixvm: --max-fetch needs a size (e.g. 512M, 2G)");
                    return ExitCode::FAILURE;
                };
                max_fetch = Some(v);
                i += 2;
            }
            Some("--allow-host") => {
                match allow_host(allow.take(), args.get(i + 1)) {
                    Ok(list) => allow = Some(list),
                    Err(code) => return code,
                }
                i += 2;
            }
            Some("--user" | "-u") => {
                let Some(user) = args.get(i + 1) else {
                    eprintln!("nixvm: --user needs a user (name, uid, user:group)");
                    return ExitCode::FAILURE;
                };
                builder = builder.user(user);
                i += 2;
            }
            Some(_) => break args[i..].to_vec(), // no `--`: rest is the command
            None => break Vec::new(),
        }
    };

    if let Some(list) = allow {
        builder = builder.network(nixvm::Network::allowlist(list));
    }
    if !url_files.is_empty() {
        builder = match open_url_files(builder, &url_files, max_fetch) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("nixvm: {e}");
                return ExitCode::FAILURE;
            }
        };
    }

    let guest_arch = azusa.arch;
    // NIXVM_NVIDIA=1 is the same opt-in as --nvidia.
    azusa.nvidia |= std::env::var("NIXVM_NVIDIA").is_ok_and(|v| !v.is_empty() && v != "0");
    if azusa.enabled {
        if image {
            eprintln!("nixvm run: --azusa and --image are different roots; pick one");
            return ExitCode::FAILURE;
        }
        if azusa.arch.is_some_and(|a| a.arm32.is_some()) {
            eprintln!("nixvm run: --azusa: {AZUSA_NO_ARM32}");
            return ExitCode::FAILURE;
        }
        builder = match azusa.configure(builder, command) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("nixvm: {e}");
                return ExitCode::FAILURE;
            }
        };
    } else if command.is_empty() && !image {
        // An image brings its own command; anything given replaces its Cmd.
        eprintln!("nixvm run: no command given");
        return ExitCode::FAILURE;
    } else {
        builder = builder.command(command);
        // Any other root: the driver's userspace half still comes from the
        // AzusaOS package of the loaded module's version.
        if azusa.nvidia {
            builder = match azusa.nvidia_any_root(builder) {
                Ok(b) => b,
                Err(e) => {
                    eprintln!("nixvm: --nvidia: {e}");
                    return ExitCode::FAILURE;
                }
            };
        }
    }

    if display_png.is_some() && builder.clone().build().display().is_none() {
        builder = builder.display(1024, 768);
    }
    warn_if_no_kvm(guest_arch);
    let sandbox = builder.build();
    if let (Some(path), Some(display)) = (display_png, sandbox.display()) {
        snapshot_display(display, path);
    }
    match sandbox.run() {
        Ok(code) => ExitCode::from(u8::try_from(code & 0xff).unwrap_or(1)),
        Err(e) => {
            eprintln!("nixvm: {e}");
            ExitCode::FAILURE
        }
    }
}

/// Warn, once, on stderr when an x86-64 guest is about to run on the
/// software interpreter only because `/dev/kvm` is there but this user can't
/// open it (not in the `kvm` group): 10–30× slower, and otherwise silent.
/// Not when `NIXVM_INTERP` asks for an interpreter anyway, for another
/// guest architecture than x86-64, or without a `/dev/kvm` at all (a
/// container, a VM without nested virtualization: `NIXVM_TIMING=1` says so).
fn warn_if_no_kvm(arch: Option<GuestArch>) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    if std::env::var_os("NIXVM_INTERP").is_some()
        || arch.is_some_and(|a| a.arch != nixvm::Arch::X86_64)
    {
        return;
    }
    ONCE.call_once(|| {
        if let Some(w) = kvm_warning(&nixvm::vcpu::kvm_status()) {
            eprintln!("{w}");
        }
    });
}

/// [`warn_if_no_kvm`]'s line for `status`, if it warrants one.
fn kvm_warning(status: &nixvm::vcpu::KvmStatus) -> Option<String> {
    status.is_inaccessible().then(|| {
        format!(
            "nixvm: warning: {status}: running on the software interpreter, \
             10-30x slower; add this user to the `kvm` group \
             (usermod -aG kvm <user>, then log in again), or set NIXVM_INTERP=1 \
             to silence this"
        )
    })
}

/// `--url-file`s: each URL opened (one request), given to the guest at its
/// path.
#[cfg(feature = "fetch")]
fn open_url_files(
    mut builder: nixvm::sandbox::SandboxBuilder,
    files: &[(String, String)],
    max_fetch: Option<u64>,
) -> Result<nixvm::sandbox::SandboxBuilder, String> {
    let client = nixvm::fs::UrlClient::new()
        .max_fetch(max_fetch.unwrap_or(nixvm::fs::urlfs::DEFAULT_MAX_FETCH));
    for (guest, url) in files {
        let ok = guest.starts_with('/')
            && guest.rsplit_once('/').is_some_and(|(dir, name)| {
                !dir.is_empty() && !name.is_empty() && name != "." && name != ".."
            });
        if !ok {
            return Err(format!(
                "--url-file {guest}: give an absolute path in a directory (/in/x.mp4)"
            ));
        }
        let file = client
            .open(url)
            .map_err(|e| format!("--url-file {url}: {e}"))?;
        builder = builder.url_file(guest.clone(), file);
    }
    Ok(builder)
}

#[cfg(not(feature = "fetch"))]
fn open_url_files(
    _builder: nixvm::sandbox::SandboxBuilder,
    _files: &[(String, String)],
    _max_fetch: Option<u64>,
) -> Result<nixvm::sandbox::SandboxBuilder, String> {
    Err("--url-file: this nixvm was built without the `fetch` feature".into())
}

/// `--azusa`: an AzusaOS root of signed apkg packages.
#[derive(Default)]
struct Azusa {
    enabled: bool,
    /// `--azusa-root`: keep the root in this host directory.
    root: Option<std::path::PathBuf>,
    channel: Option<String>,
    /// `--arch`: the packages' architecture (the host's by default).
    arch: Option<GuestArch>,
    /// `--no-host-pkg`: the package index even on a host with its own
    /// `/pkg/main`.
    no_host_pkg: bool,
    /// `--nvidia` (`NIXVM_NVIDIA=1`): the host's NVIDIA GPU, through the
    /// driver proxy (weaker isolation: see `nixvm::nvidia`).
    nvidia: bool,
}

impl Azusa {
    /// Open the package database and set `builder` up to run `command` in
    /// the root.
    #[cfg(feature = "apkg")]
    fn configure(
        self,
        builder: nixvm::sandbox::SandboxBuilder,
        command: Vec<String>,
    ) -> Result<nixvm::sandbox::SandboxBuilder, String> {
        let root = self
            .root
            .clone()
            .map_or(nixvm::azusa::Root::Tmpfs, nixvm::azusa::Root::Persistent);
        // The driver first: no point setting up a root it can't run in.
        let nvidia = if self.nvidia {
            Some(nixvm::nvidia::probe().map_err(|e| e.to_string())?)
        } else {
            None
        };
        let az = self.open()?;
        let builder = az
            .sandbox(builder, &root, command)
            .map_err(|e| format!("the AzusaOS root: {e}"))?;
        match nvidia {
            Some(host) => az.nvidia(builder, host),
            None => Ok(builder),
        }
    }

    /// `--nvidia` for a root that isn't AzusaOS's (`--image`, `--root`):
    /// the host's driver, its userspace half from the AzusaOS packages
    /// mounted read-only at `/pkg/main`.
    #[cfg(feature = "apkg")]
    fn nvidia_any_root(
        &self,
        builder: nixvm::sandbox::SandboxBuilder,
    ) -> Result<nixvm::sandbox::SandboxBuilder, String> {
        if self.arch.is_some_and(|a| a.arch != nixvm::Arch::X86_64) {
            return Err("NVIDIA passthrough needs an x86-64 guest".into());
        }
        let host = nixvm::nvidia::probe().map_err(|e| e.to_string())?;
        // The x86-64 packages, whatever the host.
        let az = self.open_arch(nixvm::Arch::X86_64)?;
        az.nvidia(builder, host)
    }

    #[cfg(not(feature = "apkg"))]
    #[allow(clippy::unused_self)]
    fn nvidia_any_root(
        &self,
        _builder: nixvm::sandbox::SandboxBuilder,
    ) -> Result<nixvm::sandbox::SandboxBuilder, String> {
        Err(
            "this nixvm was built without the `apkg` feature (the guest's NVIDIA userspace \
             driver comes from the AzusaOS package of the host's loaded driver version)"
                .into(),
        )
    }

    /// Open the package database (`--azusa-channel`, `--arch`).
    #[cfg(feature = "apkg")]
    fn open(&self) -> Result<nixvm::azusa::Azusa, String> {
        // The host's own architecture unless --arch says otherwise: its
        // packages run on the hardware backend.
        self.open_arch(
            self.arch
                .map(|a| a.arch)
                .or_else(nixvm::Arch::host_native)
                .unwrap_or(nixvm::Arch::X86_64),
        )
    }

    /// Open the package database of `arch`'s packages (`--azusa-channel`).
    #[cfg(feature = "apkg")]
    fn open_arch(&self, arch: nixvm::Arch) -> Result<nixvm::azusa::Azusa, String> {
        use nixvm::azusa;
        // apkg logs every download and package it opens; that's for
        // NIXVM_APKG_LOG=1.
        azusa::apkg::set_quiet(std::env::var_os("NIXVM_APKG_LOG").is_none());
        let mut opts = azusa::OpenOptions::default();
        if let Some(c) = &self.channel {
            opts.channel.clone_from(c);
        }
        opts.arch = arch;
        if self.no_host_pkg {
            opts.host_pkg = azusa::HostPkg::Off;
        }
        let cache = azusa::default_cache_dir();
        azusa::open_with(&cache, &opts)
            .map_err(|e| format!("the AzusaOS package database ({}): {e}", cache.display()))
    }

    #[cfg(not(feature = "apkg"))]
    fn configure(
        self,
        _builder: nixvm::sandbox::SandboxBuilder,
        _command: Vec<String>,
    ) -> Result<nixvm::sandbox::SandboxBuilder, String> {
        let _ = (
            self.root,
            self.channel,
            self.arch,
            self.no_host_pkg,
            self.nvidia,
        );
        Err("--azusa: this nixvm was built without the `apkg` feature".into())
    }
}

/// `nixvm convert|magick|ffprobe [options] [--] <tool args>`: the tool run
/// once on the host files its arguments name (and standard input, for `-`),
/// in a throwaway AzusaOS root that holds only those inputs; only the named
/// outputs come back.
#[cfg(feature = "apkg")]
fn cmd_oneshot(tool: &str, args: &[String]) -> ExitCode {
    use nixvm::oneshot::{self, args as plan};
    let mut timeout = oneshot::DEFAULT_TIMEOUT;
    let mut mem = oneshot::DEFAULT_MEM;
    let mut max_output = oneshot::DEFAULT_MAX_OUTPUT;
    let mut max_input = oneshot::DEFAULT_MAX_OUTPUT;
    let mut max_fetch = oneshot::DEFAULT_MAX_FETCH;
    let mut cpus = None;
    let mut azusa = Azusa::default();
    let mut allow: Option<NameAllowlist> = None;
    let mut i = 0;
    // nixvm's own options come first; the tool's (single-dash) follow.
    while let Some(a) = args.get(i) {
        let size = |what: &str| {
            let v = args.get(i + 1).and_then(|s| parse_size(s));
            if v.is_none() {
                eprintln!("nixvm: {what} needs a size (e.g. 512M, 2G)");
            }
            v
        };
        match a.as_str() {
            "--" => {
                i += 1;
                break;
            }
            "--timeout" => {
                let Some(t) = args.get(i + 1).and_then(|s| parse_duration(s)) else {
                    eprintln!("nixvm: --timeout needs a duration (e.g. 30, 30s, 2m)");
                    return ExitCode::FAILURE;
                };
                timeout = t;
            }
            "--mem" => match size("--mem") {
                Some(v) => mem = v,
                None => return ExitCode::FAILURE,
            },
            "--max-output" => match size("--max-output") {
                Some(v) => max_output = v,
                None => return ExitCode::FAILURE,
            },
            "--max-input" => match size("--max-input") {
                Some(v) => max_input = v,
                None => return ExitCode::FAILURE,
            },
            "--max-fetch" => match size("--max-fetch") {
                Some(v) => max_fetch = v,
                None => return ExitCode::FAILURE,
            },
            "--cpus" => {
                let Some(n) = args.get(i + 1).and_then(|s| parse_cpus(s)) else {
                    eprintln!("nixvm: --cpus needs a count from 1 to {MAX_CPUS}");
                    return ExitCode::FAILURE;
                };
                cpus = Some(n);
            }
            "--arch" => {
                let Some(arch) = args.get(i + 1).and_then(|s| parse_arch(s)) else {
                    eprintln!("{ARCH_NEEDED}");
                    return ExitCode::FAILURE;
                };
                if arch.arm32.is_some() {
                    eprintln!("nixvm {tool}: {AZUSA_NO_ARM32}");
                    return ExitCode::FAILURE;
                }
                azusa.arch = Some(arch);
            }
            "--azusa-channel" => {
                let Some(name) = args.get(i + 1) else {
                    eprintln!("nixvm: --azusa-channel needs a channel (stable, latest, ...)");
                    return ExitCode::FAILURE;
                };
                azusa.channel = Some(name.clone());
            }
            "--no-host-pkg" => {
                azusa.no_host_pkg = true;
                i += 1;
                continue;
            }
            "--allow-host" => match allow_host(allow.take(), args.get(i + 1)) {
                Ok(list) => allow = Some(list),
                Err(code) => return code,
            },
            _ => break,
        }
        i += 2;
    }
    let rest = &args[i..];
    let is_file = |p: &std::path::Path| p.is_file();
    let planned = if tool == "ffprobe" {
        plan::ffprobe(rest, &is_file)
    } else {
        plan::imagemagick(tool, rest, &is_file)
    };
    let plan = match planned {
        Ok(p) => p,
        Err(e) => {
            eprintln!("nixvm: {e}");
            return ExitCode::FAILURE;
        }
    };
    let job = match plan.job(max_input) {
        Ok(j) => j,
        Err(e) => {
            eprintln!("nixvm: {e}");
            return ExitCode::FAILURE;
        }
    };
    let az = match azusa.open() {
        Ok(az) => az,
        Err(e) => {
            eprintln!("nixvm: {e}");
            return ExitCode::FAILURE;
        }
    };
    let job = match cpus {
        Some(n) => job.ncpus(n),
        None => job,
    };
    let job = match allow {
        Some(list) => job.allowlist(list),
        None => job,
    };
    warn_if_no_kvm(azusa.arch);
    let outcome = job
        .timeout(timeout)
        .mem_bytes(mem)
        .max_output(max_output)
        .max_fetch(max_fetch)
        .stdout(std::io::stdout())
        .stderr(std::io::stderr())
        .run(&az);
    let outcome = match outcome {
        Ok(o) => o,
        Err(e) => {
            eprintln!("nixvm {tool}: {e}; nothing written");
            return ExitCode::FAILURE;
        }
    };
    if let Some(limit) = outcome.limit {
        eprintln!("nixvm {tool}: stopped: {limit:?} limit reached; nothing written");
    }
    if let Some(why) = &outcome.fetch_error {
        eprintln!("nixvm {tool}: reading a URL input failed: {why}");
    }
    if std::env::var_os("NIXVM_FETCH_STATS").is_some() && !plan.urls.is_empty() {
        eprintln!(
            "nixvm {tool}: {} bytes fetched in {} requests",
            outcome.fetched, outcome.fetch_requests
        );
    }
    if !outcome.success() {
        return ExitCode::from(u8::try_from(outcome.exit_code & 0xff).unwrap_or(1).max(1));
    }
    if !outcome.ignored.is_empty() {
        let names: Vec<_> = outcome.ignored.iter().map(|(n, _)| n.as_str()).collect();
        eprintln!(
            "nixvm {tool}: left behind in {}: {}",
            oneshot::OUT_DIR,
            names.join(", ")
        );
    }
    let dests = plan.dests();
    if !dests.is_empty()
        && let Err(e) = oneshot::write_outputs_to(&dests, &outcome.files)
    {
        eprintln!("nixvm {tool}: {e}; nothing written");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

#[cfg(not(feature = "apkg"))]
fn cmd_oneshot(tool: &str, _args: &[String]) -> ExitCode {
    eprintln!("nixvm {tool}: this nixvm was built without the `apkg` feature");
    ExitCode::FAILURE
}

/// Parse a duration: seconds, or with an `s`/`m`/`h` suffix.
#[cfg_attr(not(feature = "apkg"), allow(dead_code))]
fn parse_duration(s: &str) -> Option<std::time::Duration> {
    let s = s.trim();
    let (num, mult) = match s.chars().last()? {
        's' => (&s[..s.len() - 1], 1),
        'm' => (&s[..s.len() - 1], 60),
        'h' => (&s[..s.len() - 1], 3600),
        _ => (s, 1),
    };
    let n: u64 = num.trim().parse().ok()?;
    (n > 0).then(|| std::time::Duration::from_secs(n * mult))
}

/// `nixvm pull <name>`: fetch an image into the cache.
fn cmd_pull(args: &[String]) -> ExitCode {
    #[cfg(all(feature = "oci", feature = "fetch"))]
    {
        let mut name = None;
        let host = nixvm::Arch::host_native().unwrap_or(nixvm::Arch::X86_64);
        let mut platform = nixvm::oci::Platform::from(host);
        let mut i = 0;
        while let Some(a) = args.get(i) {
            if a == "--arch" {
                let Some(x) = args.get(i + 1).and_then(|s| parse_arch(s)) else {
                    eprintln!("{ARCH_NEEDED}");
                    return ExitCode::FAILURE;
                };
                platform = x
                    .arm32
                    .and_then(nixvm::oci::Platform::from_name)
                    .unwrap_or(x.arch.into());
                i += 2;
            } else {
                name = Some(a.clone());
                i += 1;
            }
        }
        let Some(name) = name else {
            eprintln!("nixvm pull: no image named");
            return ExitCode::FAILURE;
        };
        match nixvm::oci::pull_platform(&name, platform) {
            Ok(img) => {
                let bytes: usize = img.layers.iter().map(Vec::len).sum();
                println!(
                    "{name}: {} ({}, {} layers, {} MiB uncompressed)",
                    img.digest.as_deref().unwrap_or("?"),
                    img.config.architecture,
                    img.layers.len(),
                    bytes >> 20
                );
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("nixvm: {e}");
                ExitCode::FAILURE
            }
        }
    }
    #[cfg(not(all(feature = "oci", feature = "fetch")))]
    {
        let _ = args;
        eprintln!("nixvm pull: this nixvm was built without the `oci` and `fetch` features");
        ExitCode::FAILURE
    }
}

/// Parse `WIDTHxHEIGHT`.
fn parse_dims(s: &str) -> Option<(u32, u32)> {
    let (w, h) = s.split_once(['x', 'X'])?;
    let (w, h) = (w.trim().parse().ok()?, h.trim().parse().ok()?);
    (w > 0 && h > 0 && w <= 8192 && h <= 8192).then_some((w, h))
}

/// Write the display's frame to `path` as a PNG whenever it changes (at
/// most once a second) while a client is connected, so a long-running app
/// can be looked at — and the last such frame stays there after the run.
fn snapshot_display(display: nixvm::display::Display, path: String) {
    std::thread::spawn(move || {
        let mut written = 0;
        loop {
            std::thread::sleep(std::time::Duration::from_secs(1));
            let generation = display.generation();
            if generation == written || display.clients() == 0 {
                continue;
            }
            let tmp = format!("{path}.tmp");
            if std::fs::write(&tmp, display.png()).is_ok() && std::fs::rename(&tmp, &path).is_ok() {
                written = generation;
            }
        }
    });
}

/// Parse a byte size with an optional K/M/G suffix.
fn parse_size(s: &str) -> Option<u64> {
    let s = s.trim();
    let (num, mult) = match s.chars().last()? {
        'k' | 'K' => (&s[..s.len() - 1], 1024),
        'm' | 'M' => (&s[..s.len() - 1], 1024 * 1024),
        'g' | 'G' => (&s[..s.len() - 1], 1024 * 1024 * 1024),
        _ => (s, 1),
    };
    num.trim().parse::<u64>().ok().map(|n| n * mult)
}

/// What `--arch` says when its value isn't one.
const ARCH_NEEDED: &str = "nixvm: --arch needs aarch64 (arm64), x86_64 (amd64), \
     or 32-bit ARM: armv7 (armhf, arm) or armv6";

/// What `--azusa` (and the one-shot tools) say to a 32-bit ARM `--arch`.
const AZUSA_NO_ARM32: &str = "AzusaOS has no 32-bit ARM packages (only linux.amd64 and \
     linux.arm64): run a 32-bit ARM image with --image <name> --arch armv7";

/// An `--arch` value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct GuestArch {
    /// The guest architecture: 32-bit ARM runs on aarch64.
    arch: Arch,
    /// For 32-bit ARM, the image platform to take: `linux/arm/v7` or
    /// `linux/arm/v6`.
    arm32: Option<&'static str>,
}

/// Parse `--arch`'s value: `aarch64`/`arm64`, `x86_64`/`amd64`, or 32-bit
/// ARM's `armv7` (`armhf`, `arm`, `arm/v7`) and `armv6` (`arm/v6`).
fn parse_arch(s: &str) -> Option<GuestArch> {
    let lower = s.to_ascii_lowercase();
    let arm32 = match lower.strip_prefix("linux/").unwrap_or(&lower) {
        "arm" | "armv7" | "armv7l" | "armhf" | "arm/v7" => Some("linux/arm/v7"),
        "armv6" | "armv6l" | "arm/v6" => Some("linux/arm/v6"),
        _ => None,
    };
    match arm32 {
        Some(_) => Some(GuestArch {
            arch: Arch::Aarch64,
            arm32,
        }),
        None => Arch::from_name(s).map(|arch| GuestArch { arch, arm32: None }),
    }
}

/// Have `builder` run `arch`'s guests, and take its build of an `--image`.
fn with_arch(
    builder: nixvm::sandbox::SandboxBuilder,
    arch: GuestArch,
) -> nixvm::sandbox::SandboxBuilder {
    #[cfg(feature = "oci")]
    if let Some(p) = arch.arm32.and_then(nixvm::oci::Platform::from_name) {
        return builder.platform(p);
    }
    builder.arch(arch.arch)
}

/// The most virtual CPUs `--cpus` takes.
const MAX_CPUS: usize = 256;

/// A `--cpus` count: 1 to [`MAX_CPUS`].
fn parse_cpus(s: &str) -> Option<usize> {
    s.parse::<usize>()
        .ok()
        .filter(|n| (1..=MAX_CPUS).contains(n))
}

/// `nixvm snapshot info|extract`: look into a snapshot without restoring it.
fn cmd_snapshot(args: &[String]) -> ExitCode {
    let open = |p: &String| match std::fs::File::open(p) {
        Ok(f) => Ok(std::io::BufReader::new(f)),
        Err(e) => {
            eprintln!("nixvm snapshot: {p}: {e}");
            Err(ExitCode::FAILURE)
        }
    };
    match (args.first().map(String::as_str), args.get(1)) {
        (Some("info"), Some(path)) => {
            let r = match open(path) {
                Ok(r) => r,
                Err(c) => return c,
            };
            match nixvm::snapshot::info(r) {
                Ok(info) => {
                    print_snapshot_info(&info);
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("nixvm snapshot: {path}: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        (Some("extract"), Some(path)) => {
            let Some(guest) = args.get(2) else {
                eprintln!("nixvm snapshot extract: which guest file?");
                return ExitCode::FAILURE;
            };
            let r = match open(path) {
                Ok(r) => r,
                Err(c) => return c,
            };
            match nixvm::snapshot::extract_file(r, guest) {
                Ok(Some(bytes)) => {
                    let wrote = match args.get(3) {
                        Some(out) => std::fs::write(out, &bytes),
                        None => std::io::Write::write_all(&mut std::io::stdout(), &bytes),
                    };
                    if let Err(e) = wrote {
                        eprintln!("nixvm snapshot extract: {e}");
                        return ExitCode::FAILURE;
                    }
                    ExitCode::SUCCESS
                }
                Ok(None) => {
                    eprintln!(
                        "nixvm snapshot extract: the snapshot holds no file {guest} \
                         (only in-memory filesystems' files are in it)"
                    );
                    ExitCode::FAILURE
                }
                Err(e) => {
                    eprintln!("nixvm snapshot extract: {path}: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        _ => {
            eprintln!(
                "usage: nixvm snapshot info <file> | extract <file> <guest path> [<host file>]"
            );
            ExitCode::FAILURE
        }
    }
}

/// `nixvm snapshot info`'s report.
fn print_snapshot_info(info: &nixvm::snapshot::Info) {
    use nixvm::snapshot::kind;
    let m = &info.manifest;
    println!(
        "snapshot by {} (container v{})",
        m.writer, info.container_version
    );
    println!(
        "  taken:   {} s after the epoch, {}",
        m.created_ns / 1_000_000_000,
        m.reason
    );
    if let Some(code) = m.exit_code {
        println!("  exit:    PID 1 exiting with {code}");
    }
    println!(
        "  machine: {} on {}, {} CPU(s), {} MiB of RAM",
        m.arch,
        m.backend,
        m.ncpus,
        m.mem_bytes >> 20
    );
    let total = |k: u32| info.chunks.get(&k).map_or(0, |c| c.1);
    println!(
        "  holds:   {} KiB of memory pages, {} KiB of file data",
        total(kind::PAGES) >> 10,
        total(kind::FILE_DATA) >> 10
    );
    println!("mounts:");
    for mt in &m.mounts {
        println!("  {:<20} {}", mt.point, mt.fs_type);
    }
    println!("tasks:");
    for t in &m.tasks {
        let thread = if t.pid == t.tgid {
            String::new()
        } else {
            format!(" (thread of {})", t.tgid)
        };
        println!(
            "  pid {}{thread}, parent {}: {} — {}",
            t.pid, t.ppid, t.comm, t.state
        );
        println!("    cmdline: {}", t.cmdline.join(" "));
        if !t.exe.is_empty() {
            println!("    exe:     {}", t.exe);
        }
        println!("    cwd:     {}", t.cwd);
        for (fd, what) in &t.fds {
            println!("    fd {fd:<3}  {what}");
        }
    }
}

/// `nixvm restore`: carry on a machine from a snapshot, with this process's
/// stdio.
fn cmd_restore(args: &[String]) -> ExitCode {
    let mut opts = nixvm::kernel::RestoreOptions::default();
    let mut interp = false;
    let mut path = None;
    let mut i = 0;
    while let Some(a) = args.get(i) {
        match a.as_str() {
            "--interp" => interp = true,
            "--force" => opts = opts.force(true),
            "--cpus" => {
                let Some(n) = args.get(i + 1).and_then(|s| parse_cpus(s)) else {
                    eprintln!("nixvm restore: --cpus needs a number");
                    return ExitCode::FAILURE;
                };
                opts = opts.ncpus(n);
                i += 1;
            }
            "--mem" => {
                let Some(v) = args.get(i + 1).and_then(|s| parse_size(s)) else {
                    eprintln!("nixvm restore: --mem needs a size (e.g. 512M, 2G)");
                    return ExitCode::FAILURE;
                };
                opts = opts.mem_bytes(v);
                i += 1;
            }
            p if path.is_none() && !p.starts_with("--") => path = Some(p.to_string()),
            other => {
                eprintln!("nixvm restore: unexpected `{other}`");
                return ExitCode::FAILURE;
            }
        }
        i += 1;
    }
    let Some(path) = path else {
        eprintln!("usage: nixvm restore [--interp] [--cpus <n>] [--mem <size>] [--force] <file>");
        return ExitCode::FAILURE;
    };
    let file = match std::fs::File::open(&path) {
        Ok(f) => std::io::BufReader::new(f),
        Err(e) => {
            eprintln!("nixvm restore: {path}: {e}");
            return ExitCode::FAILURE;
        }
    };
    if interp {
        // The architecture is the snapshot's: peek at it first.
        let arch = match nixvm::snapshot::info(std::io::BufReader::new(
            std::fs::File::open(&path).expect("opened above"),
        )) {
            Ok(i) if i.manifest.arch == "aarch64" => Arch::Aarch64,
            Ok(_) => Arch::X86_64,
            Err(e) => {
                eprintln!("nixvm restore: {path}: {e}");
                return ExitCode::FAILURE;
            }
        };
        match nixvm::vcpu::interpreter(arch) {
            Ok(b) => opts = opts.backend(b),
            Err(e) => {
                eprintln!("nixvm restore: {e}");
                return ExitCode::FAILURE;
            }
        }
    }
    let mut restored = match nixvm::kernel::Kernel::restore(file, opts) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("nixvm restore: {path}: {e}");
            return ExitCode::FAILURE;
        }
    };
    restored
        .kernel
        .set_notice_sink(nixvm::kernel::notice::stderr_sink());
    match restored.kernel.resume() {
        Ok(code) => ExitCode::from(u8::try_from(code & 0xff).unwrap_or(1)),
        Err(e) => {
            eprintln!("nixvm restore: {e}");
            ExitCode::FAILURE
        }
    }
}

fn print_usage() {
    eprintln!(
        "nixvm — a portable Linux syscall sandbox\n\n\
         USAGE:\n    \
         nixvm run [--mem <size>] [--cpus <n>] [--workdir <dir>] [--root <dir>]\n              \
                   [--arch <arch>] [--env KEY=VAL]... [--display WxH [--display-png PATH]]\n              \
                   -- <cmd> [args...]\n    \
         nixvm run --image <name|archive> [--entrypoint <prog>] [--user <user>]\n              \
                   [--env KEY=VAL]... [--nvidia] [-- <args>...]\n    \
         nixvm run --azusa [--azusa-root <dir>] [--azusa-channel <name>]\n              \
                   [--no-host-pkg] [--nvidia] [-- <cmd> [args...]]\n    \
         nixvm run ... [--url-file <guest path>=<url>]... [--max-fetch <size>] -- <cmd>\n    \
         nixvm run ... [--allow-host <name>]... -- <cmd>\n    \
         nixvm pull <name> [--arch <arch>]\n    \
         nixvm convert|magick [--timeout <dur>] [--mem <size>] [--cpus <n>]\n              \
                   [--max-input <size>] [--max-output <size>]\n              \
                   [--max-fetch <size>] [--] <imagemagick args...> <output>\n    \
         nixvm ffprobe [--timeout <dur>] [--mem <size>] [--cpus <n>] [--max-input <size>]\n              \
                   [--max-fetch <size>] [--] <ffprobe args...>\n    \
         nixvm shell\n    \
         nixvm run --snapshot-on-exit <file> ... -- <cmd> [args...]\n    \
         nixvm snapshot info <file>\n    \
         nixvm snapshot extract <file> <guest path> [<host file>]\n    \
         nixvm restore [--interp] [--cpus <n>] [--mem <size>] [--force] <file>\n    \
         nixvm version\n    \
         nixvm update [--check]\n\n\
         The current directory is exposed inside the sandbox at /work.\n\
         --cpus N runs the guest on N virtual CPUs (host threads; nproc shows N);\n\
         the default is NIXVM_CPUS, else 1.\n\
         --root uses an extracted host rootfs directory as the guest root.\n\
         --display WxH gives the guest a Wayland display nixvm composites itself\n\
         (WAYLAND_DISPLAY is set); --display-png PATH saves its frame there.\n\
         The guest architecture follows the command's ELF binary (an x86_64\n\
         root runs as x86_64 on any host); --arch aarch64|x86_64 pins it.\n\
         --arch armv7 (armhf, arm) or armv6 runs 32-bit ARM: an --image's\n\
         linux/arm/v7 (or v6) build, whose programs run as 32-bit tasks of an\n\
         aarch64 guest on rsemu's ARMv7-A core, chosen automatically (an\n\
         interpreter: slower; needs a build with the rsemu feature). A 64-bit\n\
         guest that execs a 32-bit ARM program needs NIXVM_INTERP=rsemu. --azusa\n\
         has no 32-bit ARM packages.\n\
         --image runs a Docker/OCI image (a registry name such as alpine:3.20, or a\n\
         `docker save` / OCI layout archive) as `docker run` would: arguments\n\
         replace its Cmd. Set NIXVM_NET=host for network access.\n\
         --allow-host NAME (repeatable; *.example.com for every name under it)\n\
         gives the guest the network for those host names only: only they\n\
         resolve, and a TCP connection must go to an address one resolved to\n\
         and name it (TLS SNI, HTTP Host) first; no other UDP. Also for\n\
         convert/magick/ffprobe.\n\
         --azusa runs an AzusaOS userland: signed packages at /pkg/main (cached in\n\
         ~/.nixvm/apkg), a root set up by AzusaOS's makeroot.sh; --azusa-root DIR\n\
         keeps that root in DIR. On a host running the apkg daemon, its own\n\
         /pkg/main is used instead (read-only, no index opened), for a guest of the\n\
         host's architecture; --no-host-pkg (or NIXVM_HOST_PKG=0) turns that off,\n\
         NIXVM_HOST_PKG=1 makes it an error when the host's can't be used.\n\
         --nvidia (or NIXVM_NVIDIA=1) gives the guest the host's NVIDIA GPU (CUDA,\n\
         NVENC, NVDEC) through a proxy of its driver, with the AzusaOS userspace\n\
         driver of the loaded module's exact version: with --azusa, or any other\n\
         x86-64 root (--image, --root), which gets the AzusaOS packages read-only\n\
         at /pkg/main and the driver's libraries on LD_LIBRARY_PATH (glibc ones).\n\
         It exposes the host's NVIDIA kernel driver to the guest: weaker isolation,\n\
         so not for input you wouldn't run on the host's GPU directly. KVM only.\n\
         convert/magick/ffprobe run the tool once on possibly hostile input, in a\n\
         throwaway AzusaOS root with no network and no host files: the files named\n\
         are copied in read-only (`-`: standard input, read whole), and only the\n\
         outputs (the last argument of convert/magick and each -write file, with\n\
         their numbered frames) are written back. convert runs IM7's magick. An\n\
         http(s) URL input is read by the host as the tool reads it (byte ranges,\n\
         public addresses only, at most --max-fetch, 1G by default), the guest\n\
         offline; an ffprobe stream URL (rtsp, rtmp) gets the run internet access.\n\
         --url-file /in/x.mp4=https://... does the same for nixvm run.\n\
         update replaces this nixvm (a release build) with the latest GitHub release's,\n\
         verified against its SHA256SUMS and test-run first; --check only reports.\n\
         nixvm never checks for updates by itself.\n\
         Caches live in NIXVM_CACHE, else ~/.nixvm; without a usable home, in\n\
         $XDG_CACHE_HOME/nixvm, else a private (0700) $TMPDIR/nixvm-<uid>.\n\
         x86-64 guests run on KVM when /dev/kvm opens (the `kvm` group), else on\n\
         the 10-30x slower interpreter; NIXVM_TIMING=1 names the backend used."
    );
}

#[cfg(test)]
mod tests {
    #[test]
    fn kvm_warning_only_for_an_inaccessible_device() {
        use nixvm::vcpu::KvmStatus;
        let denied =
            KvmStatus::Inaccessible(std::io::Error::from(std::io::ErrorKind::PermissionDenied));
        let w = super::kvm_warning(&denied).expect("a warning");
        assert!(
            w.starts_with("nixvm: warning: /dev/kvm: permission denied"),
            "{w}"
        );
        assert!(
            w.contains("`kvm` group") && w.contains("NIXVM_INTERP=1"),
            "{w}"
        );
        for quiet in [
            KvmStatus::Usable,
            KvmStatus::Missing,
            KvmStatus::Unsupported,
        ] {
            assert_eq!(super::kvm_warning(&quiet), None, "{quiet:?}");
        }
        // A real unopenable device node stands in for /dev/kvm.
        let dev = std::env::temp_dir().join(format!("nixvm-bin-kvm-{}", std::process::id()));
        std::fs::write(&dev, b"").unwrap();
        let mut perm = std::fs::metadata(&dev).unwrap().permissions();
        std::os::unix::fs::PermissionsExt::set_mode(&mut perm, 0);
        std::fs::set_permissions(&dev, perm).unwrap();
        let status = nixvm::vcpu::kvm_status_at(&dev);
        std::fs::remove_file(&dev).unwrap();
        if !matches!(status, KvmStatus::Usable) {
            // (root opens it anyway)
            assert!(super::kvm_warning(&status).is_some(), "{status:?}");
        }
    }

    use super::*;

    #[test]
    fn arch_names_parse() {
        let arm = |v| GuestArch {
            arch: Arch::Aarch64,
            arm32: Some(v),
        };
        for s in ["armv7", "armhf", "arm", "ARM/v7", "linux/arm/v7"] {
            assert_eq!(parse_arch(s), Some(arm("linux/arm/v7")), "{s}");
        }
        assert_eq!(parse_arch("armv6"), Some(arm("linux/arm/v6")));
        assert_eq!(
            parse_arch("amd64"),
            Some(GuestArch {
                arch: Arch::X86_64,
                arm32: None
            })
        );
        assert_eq!(parse_arch("arm64").map(|a| a.arm32), Some(None));
        assert_eq!(parse_arch("mips"), None);
        // Every 32-bit ARM name is a platform the image code knows.
        #[cfg(feature = "oci")]
        for v in ["linux/arm/v7", "linux/arm/v6"] {
            let p = nixvm::oci::Platform::from_name(v).unwrap();
            assert_eq!(p.to_string(), v);
        }
    }
}
