//! The `nixvm` command-line tool.
//!
//! A deliberately small, std-only argument handler for the scaffold. A richer
//! parser (clap) and structured logging arrive with the `cli` feature deps in a
//! later phase. Usage:
//!
//! ```text
//! nixvm run [--mem <bytes>] [--workdir <dir>] [--root <dir>] [--arch <arch>] -- <cmd> [args...]
//! nixvm run --root <dir> --display 1024x768 [--display-png <path>] -- <gui app> [args...]
//! nixvm run --image <name|archive> [--entrypoint <prog>] [--user <user>] [-- <args>...]
//! nixvm run --azusa [--azusa-root <dir>] [--azusa-channel <name>] [-- <cmd> [args...]]
//! nixvm pull <name> [--arch <arch>]
//! nixvm shell
//! nixvm version
//! ```

use std::process::ExitCode;

use nixvm::{Arch, Sandbox};

fn main() -> ExitCode {
    // The library reads no environment itself: hand it our NIXVM_* settings
    // (NIXVM_NET, NIXVM_CPUS, NIXVM_LIMIT_*, traces, ...).
    nixvm::env::Env::from_process().install();
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("run") => cmd_run(&args[1..]),
        Some("pull") => cmd_pull(&args[1..]),
        Some("shell") => cmd_run(&["--".into(), "/bin/sh".into()]),
        Some("version" | "--version" | "-V") => {
            println!("nixvm {}", env!("CARGO_PKG_VERSION"));
            ExitCode::SUCCESS
        }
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
    let mut i = 0;
    // Parse options until the `--` separator, then the rest is the command.
    let command: Vec<String> = loop {
        match args.get(i).map(String::as_str) {
            Some("--") => break args[i + 1..].to_vec(),
            Some("--mem") => {
                let Some(v) = args.get(i + 1).and_then(|s| parse_size(s)) else {
                    eprintln!("nixvm: --mem needs a size (e.g. 512M, 2G)");
                    return ExitCode::FAILURE;
                };
                builder = builder.mem_bytes(v);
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
                let Some(arch) = args.get(i + 1).and_then(|s| Arch::from_name(s)) else {
                    eprintln!("nixvm: --arch needs aarch64 (arm64) or x86_64 (amd64)");
                    return ExitCode::FAILURE;
                };
                builder = builder.arch(arch);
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

    if azusa.enabled {
        if image {
            eprintln!("nixvm run: --azusa and --image are different roots; pick one");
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
    }

    if display_png.is_some() && builder.clone().build().display().is_none() {
        builder = builder.display(1024, 768);
    }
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

/// `--azusa`: an AzusaOS root of signed apkg packages.
#[derive(Default)]
struct Azusa {
    enabled: bool,
    /// `--azusa-root`: keep the root in this host directory.
    root: Option<std::path::PathBuf>,
    channel: Option<String>,
    /// `--arch`: the packages' architecture (the host's by default).
    arch: Option<Arch>,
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
        use nixvm::azusa;
        // apkg logs every download and package it opens; that's for
        // NIXVM_APKG_LOG=1.
        azusa::apkg::set_quiet(std::env::var_os("NIXVM_APKG_LOG").is_none());
        let mut opts = azusa::OpenOptions::default();
        if let Some(c) = self.channel {
            opts.channel = c;
        }
        // The host's own architecture unless --arch says otherwise: its
        // packages run on the hardware backend.
        opts.arch = self
            .arch
            .or_else(nixvm::Arch::host_native)
            .unwrap_or(nixvm::Arch::X86_64);
        let cache = azusa::default_cache_dir();
        let az = azusa::open_with(&cache, &opts)
            .map_err(|e| format!("the AzusaOS package database ({}): {e}", cache.display()))?;
        let root = self
            .root
            .map_or(azusa::Root::Tmpfs, azusa::Root::Persistent);
        az.sandbox(builder, &root, command)
            .map_err(|e| format!("the AzusaOS root: {e}"))
    }

    #[cfg(not(feature = "apkg"))]
    fn configure(
        self,
        _builder: nixvm::sandbox::SandboxBuilder,
        _command: Vec<String>,
    ) -> Result<nixvm::sandbox::SandboxBuilder, String> {
        let _ = (self.root, self.channel, self.arch);
        Err("--azusa: this nixvm was built without the `apkg` feature".into())
    }
}

/// `nixvm pull <name>`: fetch an image into the cache.
fn cmd_pull(args: &[String]) -> ExitCode {
    #[cfg(all(feature = "oci", feature = "fetch"))]
    {
        let mut name = None;
        let mut arch = nixvm::Arch::host_native().unwrap_or(nixvm::Arch::X86_64);
        let mut i = 0;
        while let Some(a) = args.get(i) {
            if a == "--arch" {
                let Some(x) = args.get(i + 1).and_then(|s| nixvm::Arch::from_name(s)) else {
                    eprintln!("nixvm: --arch needs aarch64 (arm64) or x86_64 (amd64)");
                    return ExitCode::FAILURE;
                };
                arch = x;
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
        match nixvm::oci::pull(&name, arch) {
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

fn print_usage() {
    eprintln!(
        "nixvm — a portable Linux syscall sandbox\n\n\
         USAGE:\n    \
         nixvm run [--mem <size>] [--workdir <dir>] [--root <dir>] [--arch <arch>]\n              \
                   [--env KEY=VAL]... [--display WxH [--display-png PATH]]\n              \
                   -- <cmd> [args...]\n    \
         nixvm run --image <name|archive> [--entrypoint <prog>] [--user <user>]\n              \
                   [--env KEY=VAL]... [-- <args>...]\n    \
         nixvm run --azusa [--azusa-root <dir>] [--azusa-channel <name>]\n              \
                   [-- <cmd> [args...]]\n    \
         nixvm pull <name> [--arch <arch>]\n    \
         nixvm shell\n    \
         nixvm version\n\n\
         The current directory is exposed inside the sandbox at /work.\n\
         --root uses an extracted host rootfs directory as the guest root.\n\
         --display WxH gives the guest a Wayland display nixvm composites itself\n\
         (WAYLAND_DISPLAY is set); --display-png PATH saves its frame there.\n\
         The guest architecture follows the command's ELF binary (an x86_64\n\
         root runs as x86_64 on any host); --arch aarch64|x86_64 pins it.\n\
         --image runs a Docker/OCI image (a registry name such as alpine:3.20, or a\n\
         `docker save` / OCI layout archive) as `docker run` would: arguments\n\
         replace its Cmd. Set NIXVM_NET=host for network access.\n\
         --azusa runs an AzusaOS userland: signed packages at /pkg/main (cached in\n\
         ~/.nixvm/apkg), a root set up by AzusaOS's makeroot.sh; --azusa-root DIR\n\
         keeps that root in DIR."
    );
}
