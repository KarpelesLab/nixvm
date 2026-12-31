//! The `nixvm` command-line tool.
//!
//! A deliberately small, std-only argument handler for the scaffold. A richer
//! parser (clap) and structured logging arrive with the `cli` feature deps in a
//! later phase. Usage:
//!
//! ```text
//! nixvm run [--mem <bytes>] [--cpus <n>] [--workdir <dir>] [--arch <arch>] -- <cmd> [args...]   (the default root: Alpine)
//! nixvm run (--root <dir> | --empty-root) [-v <host dir>:<guest dir>[:ro]]... [--workdir-ro] [--timeout <dur>] [--interp] -- <cmd> [args...]
//! nixvm run --root <dir> --display 1024x768 [--display-png <path>] [--x11] -- <gui app> [args...]
//! nixvm run --image <name|archive> [--pull missing|always|never] [--entrypoint <prog>] [--user <user>] [-- <args>...]
//! nixvm run --image <name> --arch armv7|armv6 [-- <args>...]   (32-bit ARM)
//! nixvm run --azusa [--azusa-root <dir>] [--azusa-channel <name>] [--no-host-pkg] [-- <cmd> [args...]]
//! nixvm run --azusa --nvidia -- <cmd> [args...]   (the host's NVIDIA GPU: CUDA, NVENC, NVDEC)
//! nixvm run --image <name> --nvidia [-- <args>...]  (the same, in an image)
//! nixvm run ... [--url-file <guest path>=<url>]... [--max-fetch <size>] -- <cmd> [args...]
//! nixvm run ... [-p [<host ip>:][<host port>:]<guest port>]... -- <cmd> [args...]   (a guest TCP port on the host's loopback)
//! nixvm pull <name> [--arch <arch>]
//! nixvm images [prune [--all]]
//! nixvm convert|magick [--timeout <dur>] [--mem <size>] [--cpus <n>] [--max-output <size>] [--max-fetch <size>] [--] <args...> <output>
//! nixvm ffprobe [--timeout <dur>] [--mem <size>] [--cpus <n>] [--max-fetch <size>] [--] <args...>
//! nixvm shell [run's options]
//! nixvm version
//! nixvm update [--check]
//! nixvm update (--control PATH | --control-fd N) [--check | --restart]
//! ```

use std::process::ExitCode;

use nixvm::kernel::egress::NameAllowlist;
use nixvm::{Arch, Sandbox};

#[cfg(any(unix, nixvm_linux))]
#[cfg(all(feature = "actions", unix))]
#[path = "nixvm/actions.rs"]
mod actions;
#[path = "nixvm/graphics.rs"]
mod graphics;
#[cfg(any(unix, nixvm_linux))]
#[path = "nixvm/handoff_io.rs"]
mod handoff_io;
#[cfg(any(unix, nixvm_linux))]
#[path = "nixvm/live.rs"]
mod live;
#[cfg(any(unix, nixvm_linux))]
#[path = "nixvm/management.rs"]
mod management;
#[path = "nixvm/publish.rs"]
mod publish;
#[cfg(any(unix, nixvm_linux))]
#[path = "nixvm/signals.rs"]
mod signals;
#[path = "nixvm/vnc_listener.rs"]
mod vnc_listener;
#[cfg(any(unix, nixvm_linux))]
use management::{Control, cmd_ctl};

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
    #[cfg(any(unix, nixvm_linux))]
    if args
        .iter()
        .any(|a| matches!(a.as_str(), "--control" | "--control-fd"))
    {
        return live::command(args);
    }
    let mut check = false;
    for a in args {
        match a.as_str() {
            "--check" => check = true,
            other => {
                eprintln!(
                    "nixvm update: {} (usage: nixvm update [--check])",
                    unknown_option_text(other, &["--check", "--control", "--control-fd"])
                );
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

/// Whether `word` is written as an option: `-x`, `--word` (a lone `-` is
/// standard input or output, a file like any other).
fn looks_like_option(word: &str) -> bool {
    word.len() > 1 && word.starts_with('-')
}

/// How many letters apart `a` and `b` are: the fewest insertions, deletions,
/// replacements and swaps of two neighbours that make one the other.
fn edit_distance(a: &str, b: &str) -> usize {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    let mut rows = vec![vec![0usize; b.len() + 1]; a.len() + 1];
    for (i, row) in rows.iter_mut().enumerate() {
        row[0] = i;
    }
    for (j, cell) in rows[0].iter_mut().enumerate() {
        *cell = j;
    }
    for i in 1..=a.len() {
        for j in 1..=b.len() {
            let same = a[i - 1] == b[j - 1];
            let mut d = (rows[i - 1][j] + 1)
                .min(rows[i][j - 1] + 1)
                .min(rows[i - 1][j - 1] + usize::from(!same));
            if i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1] {
                d = d.min(rows[i - 2][j - 2] + 1);
            }
            rows[i][j] = d;
        }
    }
    rows[a.len()][b.len()]
}

/// The options of `known` that `word` is most likely a slip for, nearest
/// first (three at most): a letter or two off, the start of one, one
/// without its `no-`. None when nothing is close.
fn nearest_options<'a>(word: &str, known: &[&'a str]) -> Vec<&'a str> {
    let name = word.split('=').next().unwrap_or(word);
    let name = name.trim_start_matches('-').to_ascii_lowercase();
    if name.is_empty() || name.len() > 64 {
        return Vec::new();
    }
    let mut near: Vec<(usize, &str)> = Vec::new();
    for &option in known {
        let o = option.trim_start_matches('-');
        let mut d = edit_distance(&name, &o.to_ascii_lowercase());
        // `--network` for `--no-network`: one further than the same
        // slip of an option that is there without its `no-`.
        if let Some(positive) = o.strip_prefix("no-") {
            d = d.min(edit_distance(&name, positive) + 1);
        }
        // `--time` for `--timeout`, `--memory` for `--mem`: after any
        // that is a letter or two off.
        let (short, long) = if name.len() < o.len() {
            (name.as_str(), o)
        } else {
            (o, name.as_str())
        };
        // A single letter is no slip for another one.
        if d <= (name.len().max(o.len()) / 4).clamp(1, 3) && d < name.len() {
            near.push((d, option));
        } else if short.len() >= 3 && long.starts_with(short) {
            near.push((usize::MAX, option));
        }
    }
    let best = near.iter().map(|n| n.0).min();
    near.retain(|n| Some(n.0) == best);
    near.truncate(3);
    near.into_iter().map(|n| n.1).collect()
}

/// What an option `command` doesn't have is refused with: its name, and the
/// known ones it may be a slip for.
fn unknown_option_text(word: &str, known: &[&str]) -> String {
    // `--timeout=5`: these parsers take a value as the next word.
    if let Some((name, value)) = word.split_once('=')
        && known.contains(&name)
    {
        return format!("`{word}`: write the value as the next word (`{name} {value}`)");
    }
    let near = nearest_options(word, known);
    let hint = match near[..] {
        [] => String::new(),
        [a] => format!(" (did you mean `{a}`?)"),
        [a, b] => format!(" (did you mean `{a}` or `{b}`?)"),
        [a, b, c, ..] => format!(" (did you mean `{a}`, `{b}` or `{c}`?)"),
    };
    format!("unknown option `{word}`{hint}")
}

/// Refuse `word`, an option `nixvm <command>` doesn't have.
fn unknown_option(command: &str, word: &str, known: &[&str]) -> ExitCode {
    eprintln!("nixvm {command}: {}", unknown_option_text(word, known));
    ExitCode::FAILURE
}

/// The options of `nixvm run` and `nixvm shell`.
const RUN_OPTIONS: &[&str] = &[
    "--help",
    "-h",
    "--mem",
    "--max-mem",
    "--cpus",
    "--max-cpus",
    "--timeout",
    "--interp",
    "--jit",
    "--workdir",
    "--workdir-ro",
    "--no-workdir",
    "-v",
    "--volume",
    "--root",
    "--empty-root",
    "--qcow2",
    "--root-qcow2",
    "--overlay-qcow2",
    "--arch",
    "--env",
    "-e",
    "--image",
    "--pull",
    "--entrypoint",
    "--user",
    "-u",
    "--azusa",
    "--azusa-root",
    "--azusa-channel",
    "--no-host-pkg",
    "--nvidia",
    "--display",
    "--display-png",
    "--x11",
    "--vnc",
    "--vnc-password",
    "--vnc-password-file",
    "--vnc-no-password",
    "--kms",
    "--kms-png",
    "--sound",
    "--url-file",
    "--max-fetch",
    "--no-network",
    "--allow-host",
    "-p",
    "--publish",
    "--control",
    "--control-fd",
    "--snapshot-on-exit",
    "--snapshot-on-failure",
    "--snapshot-on-process-failure",
    "--snapshot-process-failures",
    "--snapshot-process-limit",
];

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
        #[cfg(any(unix, nixvm_linux))]
        Some("__receive-update") => live::receive(&args[1..]),
        Some("run") => cmd_run("run", &args[1..]),
        Some("pull") => cmd_pull(&args[1..]),
        #[cfg(all(feature = "actions", unix))]
        Some("actions") => actions::cmd_actions(&args[1..]),
        #[cfg(not(all(feature = "actions", unix)))]
        Some("actions") => {
            eprintln!("nixvm actions: this nixvm was built without the `actions` feature");
            ExitCode::FAILURE
        }
        Some(tool @ ("convert" | "magick" | "ffprobe")) => cmd_oneshot(tool, &args[1..]),
        // `run`'s options, then the shell.
        Some("shell") => {
            let mut run = args[1..].to_vec();
            run.extend(["--".into(), "/bin/sh".into()]);
            cmd_run("shell", &run)
        }
        Some("images") => cmd_images(&args[1..]),
        Some("version" | "--version" | "-V") => {
            println!("{}", version_line());
            ExitCode::SUCCESS
        }
        Some("update" | "--update") => cmd_update(&args[1..]),
        Some("snapshot") => cmd_snapshot(&args[1..]),
        Some("restore") => cmd_restore(&args[1..]),
        Some("ctl") => cmd_ctl(&args[1..]),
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

#[derive(Debug, Default)]
struct RunOptions {
    on_exit: Option<String>,
    on_failure: Option<String>,
    /// `--snapshot-on-process-failure` and what narrows it.
    process: ProcessSnapshotArgs,
    interp: bool,
}

/// `--snapshot-on-process-failure PATTERN`, `--snapshot-process-failures
/// crashes|signals|exits` and `--snapshot-process-limit N`, as given.
#[derive(Debug, Default, Clone)]
struct ProcessSnapshotArgs {
    pattern: Option<String>,
    which: Option<nixvm::sandbox::ProcessFailures>,
    limit: Option<u32>,
}

impl ProcessSnapshotArgs {
    /// Take the option at `args[i]` if it's one of these (it has one
    /// value): whether it was.
    fn parse(&mut self, args: &[String], i: usize) -> Result<bool, String> {
        let Some(a) = args.get(i) else {
            return Ok(false);
        };
        let value = || {
            args.get(i + 1)
                .ok_or_else(|| format!("{a} needs a value"))
                .cloned()
        };
        match a.as_str() {
            "--snapshot-on-process-failure" => self.pattern = Some(value()?),
            "--snapshot-process-failures" => {
                let v = value()?;
                self.which =
                    Some(nixvm::sandbox::ProcessFailures::parse(&v).ok_or_else(|| {
                        format!("{a} takes crashes, signals or exits (not `{v}`)")
                    })?);
            }
            "--snapshot-process-limit" => {
                let v = value()?;
                self.limit = Some(
                    v.parse()
                        .map_err(|_| format!("{a} needs a number (not `{v}`)"))?,
                );
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// What was asked for, if anything.
    fn snapshots(&self) -> Result<Option<nixvm::sandbox::ProcessSnapshots>, String> {
        let Some(pattern) = &self.pattern else {
            if self.which.is_some() || self.limit.is_some() {
                return Err(
                    "--snapshot-process-failures and --snapshot-process-limit go with \
                     --snapshot-on-process-failure <file pattern>"
                        .into(),
                );
            }
            return Ok(None);
        };
        let mut ps = nixvm::sandbox::ProcessSnapshots::new(pattern);
        if let Some(w) = self.which {
            ps = ps.which(w);
        }
        if let Some(n) = self.limit {
            ps = ps.limit(n);
        }
        Ok(Some(ps))
    }

    /// As one word for a successor process ([`ProcessSnapshotArgs::decode`]):
    /// empty for none.
    #[cfg(any(unix, nixvm_linux))]
    fn encode(&self) -> String {
        match self.snapshots() {
            Ok(Some(ps)) => format!("{}:{}:{}", ps.which.name(), ps.limit, ps.pattern.display()),
            _ => String::new(),
        }
    }

    #[cfg(any(unix, nixvm_linux))]
    fn decode(word: &str) -> Self {
        let mut parts = word.splitn(3, ':');
        let (Some(which), Some(limit), Some(pattern)) = (parts.next(), parts.next(), parts.next())
        else {
            return Self::default();
        };
        Self {
            pattern: Some(pattern.to_owned()),
            which: nixvm::sandbox::ProcessFailures::parse(which),
            limit: limit.parse().ok(),
        }
    }
}

/// `nixvm run` and (as `name` says) `nixvm shell`, which is `run` of
/// `/bin/sh`.
fn cmd_run(name: &str, args: &[String]) -> ExitCode {
    let mut options = RunOptions::default();
    let mut builder = Sandbox::builder();
    let mut image = false;
    let mut azusa = Azusa::default();
    let mut display_png: Option<String> = None;
    let mut x11 = false;
    let mut vnc = VncArgs::default();
    let mut kms_png: Option<String> = None;
    let mut url_files: Vec<(String, String)> = Vec::new();
    let mut max_fetch: Option<u64> = None;
    let mut allow: Option<NameAllowlist> = None;
    let mut control = Control::default();
    let mut no_network = false;
    let mut no_workdir = false;
    let mut workdir_ro = false;
    let mut workdir = None;
    // A root of the user's: --root, --image, a qcow2 disk at `/`.
    let mut root_given: Option<&str> = None;
    let mut empty_root = false;
    let mut term_set = false;
    // `--pull`: whether the registry is asked what an image's tag names.
    let mut pull: Option<String> = None;
    let mut i = 0;
    // Parse options until the `--` separator, then the rest is the command.
    let command: Vec<String> = loop {
        match options.process.parse(args, i) {
            Ok(true) => {
                i += 2;
                continue;
            }
            Ok(false) => {}
            Err(e) => {
                eprintln!("nixvm: {e}");
                return ExitCode::FAILURE;
            }
        }
        match args.get(i).map(String::as_str) {
            Some("--") => break args[i + 1..].to_vec(),
            Some("--help" | "-h") => {
                print_usage();
                return ExitCode::SUCCESS;
            }
            Some("--snapshot-on-exit") => {
                let Some(path) = args.get(i + 1) else {
                    eprintln!("nixvm: --snapshot-on-exit needs a file to write");
                    return ExitCode::FAILURE;
                };
                options.on_exit = Some(path.clone());
                builder = builder.snapshot_on_exit(path);
                i += 2;
            }
            Some("--snapshot-on-failure") => {
                let Some(path) = args.get(i + 1) else {
                    eprintln!("nixvm: --snapshot-on-failure needs a file to write");
                    return ExitCode::FAILURE;
                };
                options.on_failure = Some(path.clone());
                builder = builder.snapshot_on_failure(path);
                i += 2;
            }
            Some("--control" | "--control-fd") => {
                if let Err(c) = control.parse(args, i) {
                    return c;
                }
                i += 2;
            }
            Some("--max-mem") => {
                let Some(v) = args.get(i + 1).and_then(|s| parse_size(s)) else {
                    eprintln!("nixvm: --max-mem needs a size (e.g. 512M, 2G)");
                    return ExitCode::FAILURE;
                };
                builder = builder.max_mem_bytes(v);
                i += 2;
            }
            Some("--max-cpus") => {
                let Some(n) = args.get(i + 1).and_then(|s| parse_cpus(s)) else {
                    eprintln!("nixvm: --max-cpus needs a count from 1 to {MAX_CPUS}");
                    return ExitCode::FAILURE;
                };
                builder = builder.max_cpus(n);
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
                workdir = Some(dir);
                i += 2;
            }
            Some("--no-workdir") => {
                no_workdir = true;
                i += 1;
            }
            Some("--workdir-ro") => {
                workdir_ro = true;
                i += 1;
            }
            Some(flag @ ("-v" | "--volume")) => {
                let bind = match args.get(i + 1).map(|s| parse_bind(s)) {
                    Some(Ok(b)) => b,
                    Some(Err(e)) => {
                        eprintln!("nixvm: {flag} {}: {e}", args[i + 1]);
                        return ExitCode::FAILURE;
                    }
                    None => {
                        eprintln!("nixvm: {flag} needs <host dir>:<guest dir>[:ro]");
                        return ExitCode::FAILURE;
                    }
                };
                builder = if bind.read_only {
                    builder.bind_ro(bind.host, bind.guest)
                } else {
                    builder.bind(bind.host, bind.guest)
                };
                i += 2;
            }
            Some("--timeout") => {
                let Some(t) = args.get(i + 1).and_then(|s| parse_duration(s)) else {
                    eprintln!("nixvm: --timeout needs a duration (e.g. 30, 30s, 2m, 1h)");
                    return ExitCode::FAILURE;
                };
                builder = builder.wall_time(t);
                i += 2;
            }
            Some("--interp") => {
                options.interp = true;
                builder = builder.prefer_interp(true);
                i += 1;
            }
            Some("--empty-root") => {
                empty_root = true;
                i += 1;
            }
            // The software CPU's engine (NIXVM_JIT's flag): rsemu's
            // translating one, with its host code generator or without.
            Some(flag @ ("--jit" | "--jit=host" | "--jit=ir")) => {
                use nixvm::vcpu::rsemu::Engine;
                let engine = if flag == "--jit=ir" {
                    Engine::Jit
                } else {
                    Engine::JitHost
                };
                if !engine.built() {
                    eprintln!("nixvm: --jit needs a nixvm built with the `rsemu-jit` feature");
                    return ExitCode::FAILURE;
                }
                builder = builder.engine(engine);
                i += 1;
            }
            Some(flag @ ("--qcow2" | "--root-qcow2" | "--overlay-qcow2")) => {
                let mut fields = args.get(i + 1).map_or("", String::as_str).split(':');
                let path = fields.next().unwrap_or_default();
                let guest = if flag == "--qcow2" {
                    fields.next().unwrap_or_default()
                } else {
                    "/"
                };
                let max = fields.next().map(|n| parse_size(n).filter(|b| *b > 0));
                if path.is_empty()
                    || !guest.starts_with('/')
                    || matches!(max, Some(None))
                    || fields.next().is_some()
                {
                    let spec = if flag == "--qcow2" {
                        "FILE:/GUEST[:MAX]"
                    } else {
                        "FILE[:MAX]"
                    };
                    eprintln!("nixvm: {flag} needs {spec} (e.g. MAX of 4G)");
                    return ExitCode::FAILURE;
                }
                builder = if flag == "--overlay-qcow2" {
                    builder.overlay_qcow2(path, max.flatten())
                } else {
                    if guest == "/" {
                        root_given = Some(flag);
                    }
                    builder.mount_qcow2(guest, path, max.flatten())
                };
                i += 2;
            }
            Some("--root") => {
                let Some(dir) = args.get(i + 1) else {
                    eprintln!("nixvm: --root needs a directory");
                    return ExitCode::FAILURE;
                };
                builder = builder.root_dir(dir);
                root_given = Some("--root");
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
                term_set |= kv.starts_with("TERM=");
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
                root_given = Some("--image");
                i += 2;
            }
            Some("--pull") => {
                let Some(policy) = args.get(i + 1) else {
                    eprintln!("nixvm: {PULL_NEEDED}");
                    return ExitCode::FAILURE;
                };
                builder = match with_pull_policy(builder, policy) {
                    Ok(b) => b,
                    Err(e) => {
                        eprintln!("nixvm: {e}");
                        return ExitCode::FAILURE;
                    }
                };
                pull = Some(policy.clone());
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
            Some("--x11") => {
                x11 = true;
                i += 1;
            }
            Some("--vnc" | "--vnc-password" | "--vnc-password-file" | "--vnc-no-password") => {
                match vnc.parse(args, i, false) {
                    Ok(n) => i += n,
                    Err(code) => return code,
                }
            }
            Some("--kms") => {
                let Some((w, h)) = args.get(i + 1).and_then(|s| parse_dims(s)) else {
                    eprintln!("nixvm: --kms needs a size (e.g. 1024x768)");
                    return ExitCode::FAILURE;
                };
                builder = builder.kms(w, h);
                i += 2;
            }
            Some("--sound") => {
                builder = builder.sound();
                i += 1;
            }
            Some("--kms-png") => {
                let Some(path) = args.get(i + 1) else {
                    eprintln!("nixvm: --kms-png needs a path");
                    return ExitCode::FAILURE;
                };
                kms_png = Some(path.clone());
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
            Some("--no-network") => {
                no_network = true;
                i += 1;
            }
            Some("-p" | "--publish") => {
                builder = match publish::option(builder, args.get(i + 1)) {
                    Ok(builder) => builder,
                    Err(code) => return code,
                };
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
            // What is written as an option and isn't one is a slip, not
            // the command to run.
            Some(word) if looks_like_option(word) => {
                let code = unknown_option(name, word, RUN_OPTIONS);
                if name == "run" {
                    eprintln!(
                        "nixvm run: options come first; a command that starts with `-` \
                         goes after `--`"
                    );
                }
                return code;
            }
            Some(word) if name == "shell" => {
                eprintln!(
                    "nixvm shell: unexpected `{word}`: shell takes run's options and runs \
                     /bin/sh (`nixvm run ... -- <cmd>` runs something else)"
                );
                return ExitCode::FAILURE;
            }
            Some(_) => break args[i..].to_vec(), // no `--`: rest is the command
            None => break Vec::new(),
        }
    };

    match options.process.snapshots() {
        Ok(Some(ps)) => builder = builder.snapshot_on_process_failure(ps),
        Ok(None) => {}
        Err(e) => {
            eprintln!("nixvm run: {e}");
            return ExitCode::FAILURE;
        }
    }
    if no_workdir && (workdir.is_some() || workdir_ro) {
        eprintln!("nixvm run: --no-workdir conflicts with --workdir and --workdir-ro");
        return ExitCode::FAILURE;
    }
    if no_workdir {
        builder = builder.no_work_dir();
    } else if workdir_ro {
        // The same directory at /work, as a read-only share.
        let dir = match workdir.map_or_else(std::env::current_dir, |d| Ok(d.into())) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("nixvm run: --workdir-ro: the current directory: {e}");
                return ExitCode::FAILURE;
            }
        };
        builder = builder.no_work_dir().bind_ro(dir, "/work");
    } else if let Some(dir) = workdir {
        builder = builder.work_dir(dir);
    }
    if no_network {
        if allow.is_some() {
            eprintln!("nixvm run: --no-network conflicts with --allow-host");
            return ExitCode::FAILURE;
        }
        builder = builder.network(nixvm::Network::None);
    } else if let Some(list) = allow {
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
    if empty_root && let Some(other) = root_given.or(azusa.enabled.then_some("--azusa")) {
        eprintln!("nixvm run: --empty-root and {other} are different roots; pick one");
        return ExitCode::FAILURE;
    }
    // No root asked for: the default one, an image like any other, started
    // in /work (where the current directory is).
    if root_given.is_none() && !empty_root && !azusa.enabled {
        if command.is_empty() {
            eprintln!("nixvm run: no command given");
            return ExitCode::FAILURE;
        }
        builder = match default_root(builder, guest_arch, pull.as_deref()) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("nixvm run: {e}");
                return ExitCode::FAILURE;
            }
        };
        if !no_workdir {
            builder = builder.cwd("/work");
        }
        if !term_set {
            builder = builder.env("TERM=xterm");
        }
    }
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

    if x11 {
        builder = builder.x11();
    }
    // --vnc with no screen of its own gets the built-in display (with
    // --kms, the KMS display is what it serves).
    let probe = builder.clone().build();
    if (display_png.is_some() || vnc.addr.is_some())
        && probe.display().is_none()
        && probe.kms().is_none()
    {
        builder = builder.display(1024, 768);
    }
    drop(probe);
    if !options.interp {
        warn_if_no_kvm(guest_arch);
    }
    #[cfg(any(unix, nixvm_linux))]
    let builder = builder.shared_ram(!matches!(control, Control::None));
    let sandbox = builder.build();
    if let Err(code) = publish::open(&sandbox) {
        return code;
    }
    let png = if sandbox.kms().is_some() {
        if let (Some(path), Some(display)) = (display_png, sandbox.display()) {
            // Two displays are supported for local runs only.
            snapshot_screen(std::sync::Arc::new(display), path);
        }
        kms_png
    } else {
        if kms_png.is_some() {
            eprintln!("nixvm: --kms-png needs --kms WxH");
            return ExitCode::FAILURE;
        }
        display_png
    };
    let _vnc = match vnc.frontends(sandbox.console(), &control, png) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("nixvm: {e}");
            return ExitCode::FAILURE;
        }
    };
    let ctl = sandbox.controller();
    managed_run("nixvm", control, ctl, options, move || sandbox.run())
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

/// The root of a run that names none: `NIXVM_DEFAULT_IMAGE`, else the
/// official Alpine image by digest ([`nixvm::image::ALPINE`]).
#[cfg(all(feature = "oci", feature = "fetch"))]
fn default_image() -> String {
    std::env::var("NIXVM_DEFAULT_IMAGE")
        .ok()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| nixvm::image::ALPINE.to_string())
}

/// The platform `--arch` names, else the host's: whose build of an image
/// to take.
#[cfg(all(feature = "oci", feature = "fetch"))]
fn image_platform(arch: Option<GuestArch>) -> nixvm::oci::Platform {
    match arch {
        Some(a) => a
            .arm32
            .and_then(nixvm::oci::Platform::from_name)
            .unwrap_or(a.arch.into()),
        // As a sandbox that isn't told (`SandboxBuilder::arch`).
        None => Arch::host_native().unwrap_or(Arch::Aarch64).into(),
    }
}

/// What `--pull` is told when it isn't given one of its three words.
const PULL_NEEDED: &str = "--pull needs missing (the default: ask the registry only for what \
     the image cache doesn't have), always (ask what a tag names at every start) or never \
     (start only what the cache has)";

/// `--pull <policy>`: whether the registry is asked what an image's tag
/// names.
#[cfg(feature = "oci")]
fn with_pull_policy(
    builder: nixvm::sandbox::SandboxBuilder,
    policy: &str,
) -> Result<nixvm::sandbox::SandboxBuilder, String> {
    nixvm::oci::PullPolicy::parse(policy)
        .map(|p| builder.pull_policy(p))
        .ok_or_else(|| format!("{PULL_NEEDED}, not `{policy}`"))
}

#[cfg(not(feature = "oci"))]
fn with_pull_policy(
    _builder: nixvm::sandbox::SandboxBuilder,
    _policy: &str,
) -> Result<nixvm::sandbox::SandboxBuilder, String> {
    Err("--pull: this nixvm was built without the `oci` feature".into())
}

/// How an image is pulled from here: `NIXVM_REGISTRY_USER` and
/// `NIXVM_REGISTRY_PASSWORD` log in (to the registry `NIXVM_REGISTRY_HOST`
/// names only, when it is set; never over plain http), and `policy` says
/// whether a tag the cache has an answer for is asked for again.
#[cfg(all(feature = "oci", feature = "fetch"))]
fn pull_options<'a>(policy: nixvm::oci::PullPolicy) -> nixvm::image::PullOptions<'a> {
    nixvm::image::PullOptions {
        credentials: std::env::var("NIXVM_REGISTRY_USER")
            .ok()
            .zip(std::env::var("NIXVM_REGISTRY_PASSWORD").ok()),
        policy,
        ..nixvm::image::PullOptions::default()
    }
}

/// Give `builder` the default root ([`default_image`]) for `arch` (the
/// host's when `None`): from the image cache, with no request to anyone,
/// once it has been pulled; pulled first, saying so in one line, when it
/// hasn't. The pull is this process's, over the host's network: the guest
/// gets none of it.
#[cfg(all(feature = "oci", feature = "fetch"))]
fn default_root(
    builder: nixvm::sandbox::SandboxBuilder,
    arch: Option<GuestArch>,
    pull: Option<&str>,
) -> Result<nixvm::sandbox::SandboxBuilder, String> {
    use nixvm::image::{ImageStore, cached_image_for, pull_image_platform};
    use nixvm::oci::{OciError, PullPolicy};
    let reference = default_image();
    let platform = image_platform(arch);
    let store = ImageStore::default_location();
    let other = "--image, --root or --azusa give another root, --empty-root an empty one";
    // `--pull` (checked where it was read), else `NIXVM_PULL`.
    let policy = match pull.and_then(PullPolicy::parse) {
        Some(p) => p,
        None => PullPolicy::from_env()?.unwrap_or_default(),
    };
    match cached_image_for(&reference, platform, store.root(), policy) {
        Ok(Some(_)) => {}
        Ok(None) => {
            // (`never` fetches nothing: the pull below says what is missing.)
            if policy != PullPolicy::Never {
                eprintln!(
                    "nixvm: pulling the default root, {reference} ({platform}), into {}",
                    store.root().display()
                );
            }
            match pull_image_platform(&reference, platform, store.root(), pull_options(policy)) {
                Ok(_) => {}
                // A cache that can't be written: the run pulls it into
                // memory, every time.
                Err(OciError::Io(e)) => eprintln!(
                    "nixvm: can't keep it in {} ({e}): it is pulled again at every start",
                    store.root().display()
                ),
                Err(e) => return Err(format!("the default root, {reference}: {e} ({other})")),
            }
        }
        Err(e) => return Err(format!("the default root, {reference}: {e} ({other})")),
    }
    Ok(builder.image(reference))
}

/// Without the features that pull, there is no default root to give.
#[cfg(not(all(feature = "oci", feature = "fetch")))]
fn default_root(
    _builder: nixvm::sandbox::SandboxBuilder,
    _arch: Option<GuestArch>,
    _pull: Option<&str>,
) -> Result<nixvm::sandbox::SandboxBuilder, String> {
    Err(
        "no root given, and this nixvm was built without the `oci` and `fetch` features, \
         so it can't pull the default one (the official Alpine image): give --root <dir> \
         or a qcow2 root, or --empty-root for an empty one"
            .into(),
    )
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
    /// nixvm's own options here.
    const ONESHOT_OPTIONS: &[&str] = &[
        "--timeout",
        "--mem",
        "--cpus",
        "--max-input",
        "--max-output",
        "--max-fetch",
        "--arch",
        "--azusa-channel",
        "--no-host-pkg",
        "--allow-host",
    ];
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
            // The tool's own options start with one `-` (and both tools
            // answer `--help` and `--version` themselves): another word
            // written as one of nixvm's is a slip for one.
            word if word.starts_with("--") && !matches!(word, "--help" | "--version") => {
                let code = unknown_option(tool, word, ONESHOT_OPTIONS);
                eprintln!("nixvm {tool}: what is {tool}'s own goes after `--`");
                return code;
            }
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
        .stdout(guest_stdout())
        .stderr(guest_stderr())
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

/// Parse a duration: seconds, or with an `s`/`m`/`h`/`d` suffix.
fn parse_duration(s: &str) -> Option<std::time::Duration> {
    let s = s.trim();
    let (num, mult) = match s.chars().last()? {
        's' => (&s[..s.len() - 1], 1),
        'm' => (&s[..s.len() - 1], 60),
        'h' => (&s[..s.len() - 1], 3600),
        'd' => (&s[..s.len() - 1], 86400),
        _ => (s, 1),
    };
    let n: u64 = num.trim().parse().ok()?;
    let secs = n.checked_mul(mult)?;
    (secs > 0).then(|| std::time::Duration::from_secs(secs))
}

/// `nixvm pull <name>`: fetch an image into the cache and flatten its root
/// there, so that a `run --image` of it starts from the file.
fn cmd_pull(args: &[String]) -> ExitCode {
    #[cfg(all(feature = "oci", feature = "fetch"))]
    {
        let mut name = None;
        let mut arch = None;
        let mut i = 0;
        while let Some(a) = args.get(i) {
            if a == "--arch" {
                let Some(x) = args.get(i + 1).and_then(|s| parse_arch(s)) else {
                    eprintln!("{ARCH_NEEDED}");
                    return ExitCode::FAILURE;
                };
                arch = Some(x);
                i += 2;
            } else if a == "--help" || a == "-h" {
                print_usage();
                return ExitCode::SUCCESS;
            } else if looks_like_option(a) {
                return unknown_option("pull", a, &["--arch", "--help"]);
            } else if let Some(first) = &name {
                eprintln!("nixvm pull: one image at a time (`{first}`, then `{a}`)");
                return ExitCode::FAILURE;
            } else {
                name = Some(a.clone());
                i += 1;
            }
        }
        let Some(name) = name else {
            eprintln!("nixvm pull: no image named");
            return ExitCode::FAILURE;
        };
        let store = nixvm::image::ImageStore::default_location();
        let platform = image_platform(arch);
        // Asked for by name: the registry says what the name stands for now.
        let opts = pull_options(nixvm::oci::PullPolicy::Always);
        match nixvm::image::pull_image_platform(&name, platform, store.root(), opts) {
            Ok(img) => {
                let size = std::fs::metadata(&img.path).map_or(0, |m| m.len());
                println!(
                    "{name}: {} ({platform}, root of {} in {})",
                    img.manifest_digest,
                    human_size(size),
                    img.path.display()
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

/// `nixvm images`: the roots in the image cache, and what each tag named
/// when the registry was last asked. `nixvm images prune`: remove what
/// nothing there needs; `--unused <dur>` the roots not used for that long
/// too, `--layers` the compressed layers of the roots that stay, `--all`
/// everything.
fn cmd_images(args: &[String]) -> ExitCode {
    #[cfg(all(feature = "oci", feature = "fetch"))]
    {
        use nixvm::image::{ImageStore, PruneOptions, cached_roots, cached_tags, prune};
        const USAGE: &str =
            "usage: nixvm images | nixvm images prune [--unused <dur>] [--layers] [--all]";
        const PRUNE_OPTIONS: &[&str] = &["--unused", "--layers", "--all"];
        let store = ImageStore::default_location();
        let cache = store.root();
        match args.first().map(String::as_str) {
            Some("--help" | "-h") => {
                print_usage();
                ExitCode::SUCCESS
            }
            None | Some("ls" | "list") if args.len() <= 1 => {
                let roots = match cached_roots(cache) {
                    Ok(r) => r,
                    Err(e) => {
                        eprintln!("nixvm images: {}: {e}", cache.display());
                        return ExitCode::FAILURE;
                    }
                };
                // What each tag named when the registry was last asked: a
                // start by the tag takes that, without asking again
                // (`--pull missing`, the default).
                let tags = cached_tags(cache).unwrap_or_default();
                let tag_line = |t: &nixvm::image::CachedTag| {
                    format!(
                        "{} ({}) was {} {}",
                        printable(&t.record.name),
                        t.record.platform,
                        t.record.digest,
                        asked(t.record.resolved)
                    )
                };
                for root in &roots {
                    let used = root.last_used.map_or_else(String::new, ago);
                    let state = if root.whole {
                        ""
                    } else {
                        "  (not whole: made again when next used)"
                    };
                    println!(
                        "{}  {:>10}  {used:<12}{state}",
                        root.manifest_digest,
                        human_size(root.size)
                    );
                    for name in &root.names {
                        println!("    {}", printable(name));
                    }
                    for tag in &tags {
                        if tag.manifest_digest.as_ref() == Some(&root.manifest_digest) {
                            println!("    tag {}", tag_line(tag));
                        }
                    }
                }
                for tag in tags.iter().filter(|t| t.manifest_digest.is_none()) {
                    println!(
                        "tag {}: not in the cache any more, asked for again when next used",
                        tag_line(tag)
                    );
                }
                let total: u64 = roots.iter().map(|r| r.size).sum();
                println!(
                    "{} root{} ({}) and {} of downloads in {}",
                    roots.len(),
                    if roots.len() == 1 { "" } else { "s" },
                    human_size(total),
                    human_size(dir_size(&cache.join("blobs").join("sha256"))),
                    cache.display()
                );
                ExitCode::SUCCESS
            }
            Some("prune") => {
                let mut opts = PruneOptions::default();
                let mut i = 1;
                while let Some(a) = args.get(i) {
                    match a.as_str() {
                        "--all" => opts = opts.all(true),
                        "--layers" => opts = opts.layers(true),
                        "--unused" => {
                            let Some(age) = args.get(i + 1).and_then(|s| parse_duration(s)) else {
                                eprintln!(
                                    "nixvm images prune: --unused needs a duration (e.g. 12h, 30d)"
                                );
                                return ExitCode::FAILURE;
                            };
                            opts = opts.unused_for(age);
                            i += 1;
                        }
                        other if looks_like_option(other) => {
                            return unknown_option("images prune", other, PRUNE_OPTIONS);
                        }
                        other => {
                            eprintln!("nixvm images prune: unexpected `{other}` ({USAGE})");
                            return ExitCode::FAILURE;
                        }
                    }
                    i += 1;
                }
                match prune(cache, opts) {
                    Ok(done) => {
                        println!(
                            "removed {} root{} and {} other file{} ({}) from {}",
                            done.roots,
                            if done.roots == 1 { "" } else { "s" },
                            done.blobs,
                            if done.blobs == 1 { "" } else { "s" },
                            human_size(done.bytes),
                            cache.display()
                        );
                        ExitCode::SUCCESS
                    }
                    Err(e) => {
                        eprintln!("nixvm images prune: {}: {e}", cache.display());
                        ExitCode::FAILURE
                    }
                }
            }
            Some(word) if PRUNE_OPTIONS.contains(&word) => {
                eprintln!("nixvm images: `{word}` is an option of `nixvm images prune`");
                ExitCode::FAILURE
            }
            Some(word) if looks_like_option(word) => {
                eprintln!(
                    "nixvm images: {} ({USAGE})",
                    unknown_option_text(word, &["--help"])
                );
                ExitCode::FAILURE
            }
            _ => {
                eprintln!("nixvm images: {USAGE}");
                ExitCode::FAILURE
            }
        }
    }
    #[cfg(not(all(feature = "oci", feature = "fetch")))]
    {
        let _ = args;
        eprintln!("nixvm images: this nixvm was built without the `oci` and `fetch` features");
        ExitCode::FAILURE
    }
}

/// How long ago `then` was, to the hour (what the cache records).
#[cfg(all(feature = "oci", feature = "fetch"))]
fn ago(then: std::time::SystemTime) -> String {
    let hours = then.elapsed().map_or(0, |d| d.as_secs() / 3600);
    match hours {
        0 => "used this hour".into(),
        1..24 => format!("used {hours}h ago"),
        _ => format!("used {}d ago", hours / 24),
    }
}

/// When the registry was asked what a tag names, `then` seconds after the
/// Unix epoch: `asked 3h ago`.
#[cfg(all(feature = "oci", feature = "fetch"))]
fn asked(then: u64) -> String {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    // (A record from the future is a clock that moved, or somebody's word.)
    match now.saturating_sub(then) / 3600 {
        0 => "asked this hour".into(),
        hours @ 1..24 => format!("asked {hours}h ago"),
        hours => format!("asked {}d ago", hours / 24),
    }
}

/// `s` without what a terminal would act on (a cache file is only a file).
#[cfg(all(feature = "oci", feature = "fetch"))]
fn printable(s: &str) -> String {
    s.chars()
        .map(|c| if c.is_control() { '?' } else { c })
        .take(512)
        .collect()
}

/// The bytes in `dir`'s files (not its subdirectories').
#[cfg(all(feature = "oci", feature = "fetch"))]
fn dir_size(dir: &std::path::Path) -> u64 {
    std::fs::read_dir(dir).map_or(0, |d| {
        d.flatten()
            .filter_map(|e| e.metadata().ok())
            .filter(std::fs::Metadata::is_file)
            .map(|m| m.len())
            .sum()
    })
}

/// A size for people: `3.5 MiB`.
#[cfg(all(feature = "oci", feature = "fetch"))]
fn human_size(bytes: u64) -> String {
    const UNITS: [&str; 4] = ["KiB", "MiB", "GiB", "TiB"];
    if bytes < 1024 {
        return format!("{bytes} B");
    }
    // The largest unit it is at least one of, to a tenth.
    let unit = ((bytes.ilog2() / 10) as usize).min(UNITS.len()) - 1;
    let tenths = (u128::from(bytes) * 10) >> (10 * (unit + 1));
    format!("{}.{} {}", tenths / 10, tenths % 10, UNITS[unit])
}

/// A `-v`/`--volume` value.
#[derive(Debug, PartialEq, Eq)]
struct BindArg {
    host: std::path::PathBuf,
    guest: String,
    read_only: bool,
}

/// Parse `-v`'s value, as `docker run -v` writes a bind mount:
/// `<host dir>:<guest dir>`, read-write unless `:ro` follows (`:rw` says
/// so). The host directory must be there (it is resolved now: a relative
/// one is the current directory's); the guest directory is absolute and is
/// made if the root lacks it.
fn parse_bind(s: &str) -> Result<BindArg, String> {
    let (rest, read_only) = match s.rsplit_once(':') {
        Some((rest, "ro")) => (rest, true),
        Some((rest, "rw")) => (rest, false),
        _ => (s, false),
    };
    let Some((host, guest)) = rest.rsplit_once(':') else {
        return Err("give <host dir>:<guest dir>[:ro]".into());
    };
    if host.is_empty() {
        return Err("no host directory".into());
    }
    let guest = guest.trim_end_matches('/');
    if !guest.starts_with('/') {
        return Err(if guest.is_empty() {
            "the guest directory can't be / (--root gives a root)".into()
        } else {
            format!("the guest directory {guest} isn't absolute")
        });
    }
    if guest[1..].split('/').any(|c| matches!(c, "" | "." | "..")) {
        return Err(format!("the guest directory {guest} isn't a plain path"));
    }
    let host = std::fs::canonicalize(host).map_err(|e| format!("{host}: {e}"))?;
    if !host.is_dir() {
        return Err(format!(
            "{} isn't a directory (only directories are shared)",
            host.display()
        ));
    }
    Ok(BindArg {
        host,
        guest: guest.to_string(),
        read_only,
    })
}

/// Parse `WIDTHxHEIGHT`.
fn parse_dims(s: &str) -> Option<(u32, u32)> {
    let (w, h) = s.split_once(['x', 'X'])?;
    let (w, h) = (w.trim().parse().ok()?, h.trim().parse().ok()?);
    (w > 0 && h > 0 && w <= 8192 && h <= 8192).then_some((w, h))
}

/// Where `--vnc` listens when given no address.
const DEFAULT_VNC: &str = "127.0.0.1:5900";

/// `--vnc [ADDR]`, `--vnc-password[-file]`, `--vnc-no-password`.
#[derive(Default)]
struct VncArgs {
    addr: Option<String>,
    password: Option<String>,
    no_password: bool,
}

/// What [`VncArgs::frontends`] keeps alive for the run: the listener, in
/// [`vnc_listener`], stops when it is dropped.
#[cfg(feature = "vnc")]
struct VncServer;
#[cfg(feature = "vnc")]
impl Drop for VncServer {
    fn drop(&mut self) {
        vnc_listener::shutdown();
    }
}
#[cfg(not(feature = "vnc"))]
type VncServer = Option<std::convert::Infallible>;

impl VncArgs {
    fn parse(&mut self, args: &[String], i: usize, reserve_last: bool) -> Result<usize, ExitCode> {
        let option = args[i].as_str();
        let value = args.get(i + 1);
        if option == "--vnc" {
            // A final positional argument may be the snapshot itself.
            let addr =
                value.filter(|v| !(v.starts_with('-') || reserve_last && i + 2 == args.len()));
            self.addr = Some(addr.map_or_else(|| DEFAULT_VNC.to_string(), Clone::clone));
            return Ok(if addr.is_some() { 2 } else { 1 });
        }
        if option == "--vnc-no-password" {
            self.no_password = true;
            return Ok(1);
        }
        let Some(value) = value else {
            eprintln!("nixvm: {option} needs a value");
            return Err(ExitCode::FAILURE);
        };
        self.password = Some(if option == "--vnc-password-file" {
            let pw = std::fs::read_to_string(value).map_err(|e| {
                eprintln!("nixvm: --vnc-password-file {value}: {e}");
                ExitCode::FAILURE
            })?;
            pw.lines().next().unwrap_or("").to_owned()
        } else {
            eprintln!(
                "nixvm: --vnc-password: other users can read a command line's \
                 arguments (ps); prefer --vnc-password-file"
            );
            value.clone()
        });
        Ok(2)
    }

    /// Keep both host frontends alive across a managed VM handoff. With a
    /// control socket, a VM with a screen keeps its console bridged even
    /// without `--vnc`, so that `vnc enable` can serve it later.
    fn frontends(
        self,
        console: Option<nixvm::console::Console>,
        control: &Control,
        png: Option<String>,
    ) -> Result<VncServer, String> {
        #[cfg(any(unix, nixvm_linux))]
        let console = {
            let screen = console.as_ref().is_some_and(|c| c.screen.is_some());
            let wanted = png.is_some() || self.addr.is_some() || (cfg!(feature = "vnc") && screen);
            if matches!(control, Control::None) || !wanted {
                console
            } else {
                console
                    .map(graphics::bridge)
                    .transpose()
                    .map_err(|e| format!("graphics channel: {e}"))?
            }
        };
        #[cfg(not(any(unix, nixvm_linux)))]
        let _ = control;
        if let Some(path) = png
            && let Some(screen) = console.as_ref().and_then(|c| c.screen.clone())
        {
            snapshot_screen(screen, path);
        }
        self.serve(console).map_err(|e| format!("--vnc: {e}"))
    }

    /// Serve the VM's console over VNC, if asked: refuse an address other
    /// machines can reach without a password, and say what VNC's security
    /// is worth. Either way keep the console for `vnc enable`.
    #[cfg(feature = "vnc")]
    fn serve(self, console: Option<nixvm::console::Console>) -> Result<VncServer, String> {
        use vnc_listener::Auth;
        if self.no_password && self.password.is_some() {
            return Err(
                "--vnc-no-password conflicts with --vnc-password and --vnc-password-file".into(),
            );
        }
        let Some(addr) = self.addr else {
            if self.password.is_some() || self.no_password {
                return Err("a VNC password option without --vnc".into());
            }
            vnc_listener::install(console, Auth::Unset);
            return Ok(VncServer);
        };
        if !nixvm::vnc::is_local(&addr) && self.password.is_none() {
            return Err(format!(
                "{addr} can be reached from other machines: give --vnc-password or \
                 --vnc-password-file (or listen on 127.0.0.1 or a Unix socket)"
            ));
        }
        if self.password.as_ref().is_some_and(|p| p.len() > 8) {
            eprintln!("nixvm: --vnc: VNC passwords are 8 bytes; the rest is ignored");
        }
        if console.as_ref().is_none_or(|c| c.screen.is_none()) {
            return Err("the VM has no screen".into());
        }
        let auth = match (self.password, self.no_password) {
            (Some(pw), _) => Auth::Password(pw),
            (None, true) => Auth::None,
            (None, false) => Auth::Unset,
        };
        vnc_listener::install(console, auth);
        let guard = VncServer;
        let started = vnc_listener::start(Some(&addr))?;
        eprintln!(
            "nixvm: VNC on {}: VNC authentication is weak and the connection is not \
             encrypted; reach it from elsewhere through an SSH tunnel",
            started.addr
        );
        if let Some(pw) = started.generated {
            eprintln!("nixvm: VNC password for this run: {pw}");
        }
        if started.open {
            eprintln!(
                "nixvm: warning: --vnc-no-password: {}",
                vnc_listener::open_warning()
            );
        }
        Ok(guard)
    }

    #[cfg(not(feature = "vnc"))]
    fn serve(self, _: Option<nixvm::console::Console>) -> Result<VncServer, String> {
        if self.addr.is_some() || self.password.is_some() || self.no_password {
            return Err("--vnc: this nixvm was built without the `vnc` feature".into());
        }
        Ok(None)
    }
}

/// Guest bytes on their way to a host terminal: every control character
/// but newline, tab and carriage return (C0, DEL, C1) and every byte that
/// isn't UTF-8 become `?`, so the guest can't send the terminal escape
/// sequences. A multi-byte character split across writes is kept whole.
struct TerminalSafe<W: std::io::Write> {
    inner: W,
    /// An incomplete UTF-8 sequence at the end of the last write.
    pending: Vec<u8>,
}

impl<W: std::io::Write> TerminalSafe<W> {
    fn new(inner: W) -> Self {
        Self {
            inner,
            pending: Vec::new(),
        }
    }
}

/// `text` with every control character but `\n`, `\t` and `\r` as `?`.
fn terminal_safe(text: &str) -> String {
    text.chars()
        .map(|c| {
            if c.is_control() && !matches!(c, '\n' | '\t' | '\r') {
                '?'
            } else {
                c
            }
        })
        .collect()
}

impl<W: std::io::Write> std::io::Write for TerminalSafe<W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.pending.extend_from_slice(buf);
        let mut out = String::with_capacity(self.pending.len());
        let mut rest = &self.pending[..];
        loop {
            match std::str::from_utf8(rest) {
                Ok(text) => {
                    out.push_str(&terminal_safe(text));
                    rest = &[];
                    break;
                }
                Err(e) => {
                    let (ok, bad) = rest.split_at(e.valid_up_to());
                    out.push_str(&terminal_safe(std::str::from_utf8(ok).unwrap_or("")));
                    // Cut short: the rest may come with the next write.
                    let Some(n) = e.error_len() else {
                        rest = bad;
                        break;
                    };
                    out.push('?');
                    rest = &bad[n..];
                }
            }
        }
        let keep = rest.len();
        let at = self.pending.len() - keep;
        self.pending.drain(..at);
        self.inner.write_all(out.as_bytes())?;
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

impl<W: std::io::Write> Drop for TerminalSafe<W> {
    fn drop(&mut self) {
        if !self.pending.is_empty() {
            let _ = self.inner.write_all(b"?");
            let _ = self.inner.flush();
        }
    }
}

/// Standard output for guest bytes: as they are, unless it is a terminal.
#[cfg(feature = "apkg")]
fn guest_stdout() -> Box<dyn std::io::Write + Send> {
    use std::io::IsTerminal;
    if std::io::stdout().is_terminal() {
        Box::new(TerminalSafe::new(std::io::stdout()))
    } else {
        Box::new(std::io::stdout())
    }
}

/// Standard error for guest bytes: as they are, unless it is a terminal.
#[cfg(feature = "apkg")]
fn guest_stderr() -> Box<dyn std::io::Write + Send> {
    use std::io::IsTerminal;
    if std::io::stderr().is_terminal() {
        Box::new(TerminalSafe::new(std::io::stderr()))
    } else {
        Box::new(std::io::stderr())
    }
}

/// Keep the latest client picture in the PNG file, even after the run.
fn snapshot_screen(screen: std::sync::Arc<dyn nixvm::console::Screen>, path: String) {
    std::thread::spawn(move || {
        let mut written = 0;
        loop {
            std::thread::sleep(std::time::Duration::from_secs(1));
            let generation = screen.generation();
            if generation == written {
                continue;
            }
            let Some(png) = screen.capture_png() else {
                continue;
            };
            let tmp = format!("{path}.tmp");
            if std::fs::write(&tmp, png).is_ok() && std::fs::rename(&tmp, &path).is_ok() {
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

/// `nixvm snapshot info|ls|extract|take`: look into a snapshot without
/// restoring it, or take one of a running `nixvm` through its control
/// socket.
fn cmd_snapshot(args: &[String]) -> ExitCode {
    let fail = |m: String| {
        eprintln!("nixvm snapshot: {m}");
        ExitCode::FAILURE
    };
    match args.first().map(String::as_str) {
        Some("take") => cmd_snapshot_take(&args[1..]),
        Some("info") => {
            let mut json = false;
            let mut path = None;
            for a in &args[1..] {
                match a.as_str() {
                    "--json" => json = true,
                    p if looks_like_option(p) => {
                        return unknown_option("snapshot info", p, &["--json"]);
                    }
                    p if path.is_none() => path = Some(p),
                    other => return fail(format!("info: unexpected `{other}`")),
                }
            }
            let Some(path) = path else {
                return fail("info: which snapshot? (a file, or - for stdin)".into());
            };
            let r = match open_snapshot(path) {
                Ok(r) => r,
                Err(e) => return fail(e),
            };
            match nixvm::snapshot::report::report(r) {
                Ok(rep) if json => {
                    print!("{}", rep.to_json());
                    ExitCode::SUCCESS
                }
                Ok(rep) => {
                    print_snapshot_report(&rep);
                    ExitCode::SUCCESS
                }
                Err(e) => fail(format!("{path}: {e}")),
            }
        }
        // Neither takes an option: what is written as one names no file.
        Some(sub @ ("ls" | "extract"))
            if args[1..].iter().any(|a| looks_like_option(a) && a != "--") =>
        {
            let word = args[1..].iter().find(|a| looks_like_option(a));
            unknown_option(
                &format!("snapshot {sub}"),
                word.map_or("", |w| w.as_str()),
                &[],
            )
        }
        Some("ls") => {
            let (Some(path), Some(dir)) = (args.get(1), args.get(2)) else {
                return fail("usage: nixvm snapshot ls <file> <guest dir>".into());
            };
            let r = match open_snapshot(path) {
                Ok(r) => r,
                Err(e) => return fail(e),
            };
            match nixvm::snapshot::report::ls(r, dir) {
                Ok(Some(entries)) => {
                    for e in entries {
                        print_ls_entry(&e);
                    }
                    ExitCode::SUCCESS
                }
                Ok(None) => fail(format!(
                    "ls: the snapshot holds no directory {dir} (only in-memory \
                     filesystems' files are in it)"
                )),
                Err(e) => fail(format!("{path}: {e}")),
            }
        }
        Some("extract") => {
            let (Some(path), Some(guest)) = (args.get(1), args.get(2)) else {
                return fail(
                    "usage: nixvm snapshot extract <file> <guest path> [<host file>]".into(),
                );
            };
            let r = match open_snapshot(path) {
                Ok(r) => r,
                Err(e) => return fail(e),
            };
            match nixvm::snapshot::extract_file(r, guest) {
                Ok(Some(bytes)) => {
                    let wrote = match args.get(3).map(String::as_str) {
                        Some("-") | None => {
                            std::io::Write::write_all(&mut std::io::stdout(), &bytes)
                        }
                        Some(out) => std::fs::write(out, &bytes),
                    };
                    match wrote {
                        Ok(()) => ExitCode::SUCCESS,
                        Err(e) => fail(format!("extract: {e}")),
                    }
                }
                Ok(None) => fail(format!(
                    "extract: the snapshot holds no file {guest} \
                     (only in-memory filesystems' files are in it)"
                )),
                Err(e) => fail(format!("{path}: {e}")),
            }
        }
        Some("core") => cmd_snapshot_core(&args[1..]),
        _ => {
            eprintln!(
                "usage: nixvm snapshot info [--json] <file>\n       \
                 nixvm snapshot ls <file> <guest dir>\n       \
                 nixvm snapshot extract <file> <guest path> [<host file>]\n       \
                 nixvm snapshot core <file> [--pid <n>] -o <core file> [--json]\n       \
                 nixvm snapshot take (--control <socket> | --control-fd <fd>) [--stop] [--zstd] [--digest] [--image-digests] <file>|-"
            );
            ExitCode::FAILURE
        }
    }
}

/// `nixvm snapshot core FILE [--pid N] -o CORE [--json]`: an ELF core dump
/// of a process of a snapshot, for a debugger.
fn cmd_snapshot_core(args: &[String]) -> ExitCode {
    use nixvm::snapshot::core::{CoreOptions, write_core};
    const USAGE: &str = "usage: nixvm snapshot core <file> [--pid <n>] -o <core file> [--json]";
    let fail = |m: String| {
        eprintln!("nixvm snapshot core: {m}");
        ExitCode::FAILURE
    };
    let (mut path, mut out, mut json) = (None, None, false);
    let mut opts = CoreOptions::new();
    let mut i = 0;
    while let Some(a) = args.get(i) {
        match a.as_str() {
            "--json" => json = true,
            "--pid" | "-o" | "--output" => {
                i += 1;
                let Some(v) = args.get(i) else {
                    return fail(format!("{a} needs a value\n{USAGE}"));
                };
                if a == "--pid" {
                    match v.parse::<i32>() {
                        Ok(n) if n > 0 => opts = opts.pid(n),
                        _ => return fail(format!("--pid: `{v}` is not a process id")),
                    }
                } else {
                    out = Some(v.as_str());
                }
            }
            p if path.is_none() && !p.starts_with('-') => path = Some(p),
            other if looks_like_option(other) => {
                let known = ["--pid", "-o", "--output", "--json"];
                return fail(format!("{}\n{USAGE}", unknown_option_text(other, &known)));
            }
            other => return fail(format!("unexpected `{other}`\n{USAGE}")),
        }
        i += 1;
    }
    let (Some(path), Some(out)) = (path, out) else {
        // A core is written with seeks, and the snapshot read twice: files.
        return fail(format!(
            "which snapshot file, and which file to write (-o)?\n{USAGE}"
        ));
    };
    let snapshot = match std::fs::File::open(path) {
        Ok(f) => std::io::BufReader::with_capacity(1 << 16, f),
        Err(e) => return fail(format!("{path}: {e}")),
    };
    let file = match std::fs::File::create(out) {
        Ok(f) => f,
        Err(e) => return fail(format!("{out}: {e}")),
    };
    let info = match write_core(snapshot, &opts, std::io::BufWriter::new(file)) {
        Ok(info) => info,
        Err(e) => {
            // No half-written core left to be taken for one.
            let _ = std::fs::remove_file(out);
            return fail(format!("{path}: {e}"));
        }
    };
    if json {
        print!("{}", info.to_json());
        return ExitCode::SUCCESS;
    }
    println!("core of {}: {out}", info.summary());
    println!(
        "  {}, {} segments, {} KiB of memory (the file is {} KiB long, less on disk)",
        info.machine,
        info.segments,
        info.memory_bytes / 1024,
        info.size / 1024
    );
    println!("  executable: {}", info.exe);
    if !info.files.is_empty() {
        println!(
            "  {} KiB of file mappings are left to their files (give the debugger \
             the guest's root: `set sysroot`):",
            info.file_bytes / 1024
        );
        for f in &info.files {
            println!("    {f}");
        }
    }
    ExitCode::SUCCESS
}

/// A snapshot to read: a file, or `-` for stdin.
fn open_snapshot(path: &str) -> Result<Box<dyn std::io::Read>, String> {
    if path == "-" {
        return Ok(Box::new(std::io::stdin().lock()));
    }
    std::fs::File::open(path)
        .map(|f| Box::new(std::io::BufReader::new(f)) as Box<dyn std::io::Read>)
        .map_err(|e| format!("{path}: {e}"))
}

/// `nixvm snapshot info`'s report.
fn print_snapshot_report(rep: &nixvm::snapshot::report::Report) {
    let m = &rep.manifest;
    println!(
        "snapshot by {} (container v{})",
        m.writer, rep.container_version
    );
    println!(
        "  taken:   {} s after the epoch, {}",
        m.created_ns / 1_000_000_000,
        m.reason.replace(char::is_control, "?")
    );
    match &rep.failure {
        // Which process it was taken for, and how that one ended.
        Some(f) => println!(
            "  failed:  {}",
            // Names the guest's comm and comes from the file: no escapes
            // for the terminal.
            nixvm::snapshot::report::describe_failure(f).replace(char::is_control, "?")
        ),
        None => {
            if let Some(code) = m.exit_code {
                println!("  exit:    PID 1 exiting with {code}");
            }
        }
    }
    if let Some(d) = rep.digest {
        println!("  sha256:  {} (checked)", nixvm::snapshot::report::hex(&d));
    }
    println!(
        "  machine: {} on {}, {} CPU(s) (of {}), {} MiB of RAM",
        m.arch,
        m.backend,
        m.ncpus,
        m.max_cpus.max(m.ncpus),
        (if m.memory != 0 { m.memory } else { m.mem_bytes }) >> 20
    );
    println!(
        "  holds:   {} KiB of memory pages, {} KiB of file data",
        rep.page_bytes >> 10,
        rep.file_bytes >> 10
    );
    println!("mounts:");
    for (point, kind) in &rep.mounts {
        println!("  {point:<20} {kind}");
    }
    if !m.needs.is_empty() {
        println!("needs (from outside the snapshot, to restore):");
        for n in &m.needs {
            println!("  {:<20} {}", n.point, n.what);
        }
    }
    println!("processes:");
    // As a tree: each under its parent.
    let pids: std::collections::BTreeSet<i32> = rep.processes.iter().map(|p| p.pid).collect();
    fn walk(
        rep: &nixvm::snapshot::report::Report,
        p: &nixvm::snapshot::report::Process,
        depth: usize,
    ) {
        print_process(p, depth);
        for c in rep
            .processes
            .iter()
            .filter(|c| c.ppid == p.pid && c.pid != p.pid)
        {
            walk(rep, c, depth + 1);
        }
    }
    for p in rep
        .processes
        .iter()
        .filter(|p| !pids.contains(&p.ppid) || p.ppid == p.pid)
    {
        walk(rep, p, 0);
    }
}

/// One process of `nixvm snapshot info`, indented `depth` levels.
fn print_process(p: &nixvm::snapshot::report::Process, depth: usize) {
    let ind = "  ".repeat(depth + 1);
    let gone = p.state == "exited";
    let state = match (&p.syscall, &p.exit) {
        (_, Some(e)) => match (e.code, e.signal) {
            (_, Some(s)) if gone => format!("exited (killed by signal {s})"),
            (_, Some(s)) => format!("dying of signal {s}"),
            (Some(c), None) if gone => format!("exited (status {c})"),
            (Some(c), None) => format!("exiting with status {c}"),
            (None, None) => p.state.clone(),
        },
        (Some(sc), None) => format!("{} in {sc}", p.state),
        (None, None) => p.state.clone(),
    };
    println!(
        "{ind}pid {}, parent {}: {} — {state}",
        p.pid, p.ppid, p.comm
    );
    println!("{ind}  cmdline: {}", p.cmdline.join(" "));
    if !p.exe.is_empty() {
        println!("{ind}  exe:     {}", p.exe);
    }
    println!("{ind}  cwd:     {}", p.cwd);
    if p.mapped_bytes != 0 {
        println!(
            "{ind}  memory:  {} KiB mapped, {} KiB resident",
            p.mapped_bytes >> 10,
            p.resident_bytes >> 10
        );
    }
    for (t, st) in &p.threads {
        println!("{ind}  thread {t}: {st}");
    }
    for (fd, what) in &p.fds {
        println!("{ind}  fd {fd:<3}  {what}");
    }
}

/// One line of `nixvm snapshot ls`.
fn print_ls_entry(e: &nixvm::snapshot::report::Entry) {
    let t = match e.kind.as_str() {
        "dir" => 'd',
        "symlink" => 'l',
        "fifo" => 'p',
        "socket" => 's',
        _ => '-',
    };
    let mut perm = String::with_capacity(10);
    perm.push(t);
    for shift in [6, 3, 0] {
        let bits = (e.mode >> shift) & 7;
        perm.push(if bits & 4 != 0 { 'r' } else { '-' });
        perm.push(if bits & 2 != 0 { 'w' } else { '-' });
        perm.push(if bits & 1 != 0 { 'x' } else { '-' });
    }
    let link = if e.kind == "symlink" {
        format!(" -> {}", e.target)
    } else {
        String::new()
    };
    println!(
        "{perm} {:>5} {:>5} {:>10} {:>11} {}{link}",
        e.uid, e.gid, e.size, e.mtime, e.name
    );
}

#[cfg(not(any(unix, nixvm_linux)))]
#[derive(Default)]
struct Control;

#[cfg(not(any(unix, nixvm_linux)))]
impl Control {
    fn parse(&mut self, _args: &[String], _i: usize) -> Result<(), ExitCode> {
        eprintln!("nixvm: control sockets need Unix-domain sockets");
        Err(ExitCode::FAILURE)
    }
}

/// `nixvm snapshot take --control PATH [--stop] FILE|-`: ask a running
/// `nixvm` for a snapshot through its control socket, into `FILE` (or
/// stdout); with `--stop` its run ends once it's written (migration).
#[cfg(any(unix, nixvm_linux))]
fn cmd_snapshot_take(args: &[String]) -> ExitCode {
    use std::io::{BufRead, Read, Write};
    let mut control = Control::default();
    let mut stop = false;
    let (mut zstd, mut digest, mut image_digests) = (false, false, false);
    let mut out = None;
    let mut i = 0;
    while let Some(a) = args.get(i) {
        match a.as_str() {
            "--control" | "--control-fd" => {
                if let Err(c) = control.parse(args, i) {
                    return c;
                }
                i += 1;
            }
            "--stop" => stop = true,
            "--zstd" => zstd = true,
            "--digest" => digest = true,
            "--image-digests" => image_digests = true,
            // (Not the file to write: `--stpo` is a slip for `--stop`.)
            p if looks_like_option(p) => {
                let known = [
                    "--control",
                    "--control-fd",
                    "--stop",
                    "--zstd",
                    "--digest",
                    "--image-digests",
                ];
                return unknown_option("snapshot take", p, &known);
            }
            p if out.is_none() => out = Some(p.to_string()),
            other => {
                eprintln!("nixvm snapshot take: unexpected `{other}`");
                return ExitCode::FAILURE;
            }
        }
        i += 1;
    }
    let Some(out) = out else {
        eprintln!(
            "usage: nixvm snapshot take (--control <socket> | --control-fd <fd>) [--stop] [--zstd] [--digest] [--image-digests] <file>|-"
        );
        return ExitCode::FAILURE;
    };
    let fail = |m: String| {
        eprintln!("nixvm snapshot take: {m}");
        ExitCode::FAILURE
    };
    let mut line = String::from("snapshot");
    for (on, word) in [
        (stop, " stop"),
        (zstd, " zstd"),
        (digest, " digest"),
        (image_digests, " image-digests"),
    ] {
        if on {
            line.push_str(word);
        }
    }
    let line = line.as_str();
    let conn = match control.request(line) {
        Ok(c) => c,
        Err(e) => return fail(e.to_string()),
    };
    let mut conn = std::io::BufReader::with_capacity(1 << 16, conn);
    let first = match conn.fill_buf() {
        Ok(b) => b.first().copied(),
        Err(e) => return fail(e.to_string()),
    };
    match first {
        None => return fail("no answer from the machine".into()),
        Some(0x89) => {}
        Some(_) => {
            let mut msg = String::new();
            let _ = conn.read_to_string(&mut msg);
            return fail(msg.trim().trim_start_matches("error: ").to_string());
        }
    }
    let sink: Box<dyn Write> = if out == "-" {
        Box::new(std::io::stdout().lock())
    } else {
        match std::fs::File::create(&out) {
            Ok(f) => Box::new(std::io::BufWriter::new(f)),
            Err(e) => return fail(format!("{out}: {e}")),
        }
    };
    // Copied as it comes, and checked on the way: a snapshot cut short (the
    // machine couldn't finish it) lacks its end.
    let mut tee = Tee { r: conn, w: sink };
    let checked = nixvm::snapshot::info(&mut tee);
    let flushed = tee.w.flush();
    match (checked, flushed) {
        (Ok(_), Ok(())) => ExitCode::SUCCESS,
        (Err(e), _) => {
            if out != "-" {
                let _ = std::fs::remove_file(&out);
            }
            fail(format!("the snapshot was cut short: {e}"))
        }
        (_, Err(e)) => fail(format!("{out}: {e}")),
    }
}

#[cfg(not(any(unix, nixvm_linux)))]
fn cmd_snapshot_take(_args: &[String]) -> ExitCode {
    eprintln!("nixvm snapshot take: control sockets are Unix-domain sockets");
    ExitCode::FAILURE
}

/// Reads from `r`, writing what it read to `w`.
struct Tee<R, W> {
    r: R,
    w: W,
}

impl<R: std::io::Read, W: std::io::Write> std::io::Read for Tee<R, W> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.r.read(buf)?;
        self.w.write_all(&buf[..n])?;
        Ok(n)
    }
}

#[cfg(not(any(unix, nixvm_linux)))]
fn cmd_ctl(_args: &[String]) -> ExitCode {
    eprintln!("nixvm ctl: control sockets are Unix-domain sockets");
    ExitCode::FAILURE
}

/// A run's end: the exit code, or a message for a run that failed or was
/// stopped (through the control socket).
fn run_result(what: &str, r: Result<i32, nixvm::Error>) -> ExitCode {
    match r {
        Ok(code) => ExitCode::from(u8::try_from(code & 0xff).unwrap_or(1)),
        Err(nixvm::Error::Vcpu(nixvm::vcpu::VcpuError::Stopped)) => {
            eprintln!("nixvm: the machine was stopped through its control socket");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("{what}: {e}");
            ExitCode::FAILURE
        }
    }
}

/// Bytes read from a reader, kept to be read again.
struct Recorder<'a, R> {
    r: &'a mut R,
    log: Vec<u8>,
}

impl<R: std::io::Read> std::io::Read for Recorder<'_, R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.r.read(buf)?;
        self.log.extend_from_slice(&buf[..n]);
        Ok(n)
    }
}

/// `nixvm restore`: carry on a machine from a snapshot (a file, or `-`:
/// stdin, which the guest then reads the rest of), with this process's
/// stdio.
fn cmd_restore(args: &[String]) -> ExitCode {
    use std::io::Read;
    const RESTORE_OPTIONS: &[&str] = &[
        "--vnc",
        "--vnc-password",
        "--vnc-password-file",
        "--vnc-no-password",
        "--interp",
        "--force",
        "--verify",
        "--no-network",
        "--cpus",
        "--mem",
        "--control",
        "--control-fd",
        "--allow-host",
        "--snapshot-on-exit",
        "--snapshot-on-failure",
        "--snapshot-on-process-failure",
        "--snapshot-process-failures",
        "--snapshot-process-limit",
    ];
    let mut opts = nixvm::kernel::RestoreOptions::default();
    let mut interp = false;
    let mut path = None;
    let mut vnc = VncArgs::default();
    let mut control = Control::default();
    let mut allow: Option<NameAllowlist> = None;
    let mut on_exit: Option<String> = None;
    let mut on_failure: Option<String> = None;
    let mut process = ProcessSnapshotArgs::default();
    let mut i = 0;
    while let Some(a) = args.get(i) {
        match process.parse(args, i) {
            Ok(true) => {
                i += 2;
                continue;
            }
            Ok(false) => {}
            Err(e) => {
                eprintln!("nixvm restore: {e}");
                return ExitCode::FAILURE;
            }
        }
        match a.as_str() {
            "--vnc" | "--vnc-password" | "--vnc-password-file" | "--vnc-no-password" => {
                match vnc.parse(args, i, path.is_none()) {
                    Ok(n) => i += n - 1,
                    Err(code) => return code,
                }
            }
            "--interp" => interp = true,
            "--force" => opts = opts.force(true),
            "--verify" => opts = opts.verify(true),
            "--no-network" => opts = opts.loopback_only(true),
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
            "--control" | "--control-fd" => {
                if let Err(c) = control.parse(args, i) {
                    return c;
                }
                i += 1;
            }
            "--allow-host" => {
                match allow_host(allow.take(), args.get(i + 1)) {
                    Ok(list) => allow = Some(list),
                    Err(code) => return code,
                }
                i += 1;
            }
            "--snapshot-on-exit" | "--snapshot-on-failure" => {
                let Some(p) = args.get(i + 1) else {
                    eprintln!("nixvm restore: {a} needs a file to write");
                    return ExitCode::FAILURE;
                };
                if a == "--snapshot-on-exit" {
                    on_exit = Some(p.clone());
                } else {
                    on_failure = Some(p.clone());
                }
                i += 1;
            }
            other if looks_like_option(other) => {
                return unknown_option("restore", other, RESTORE_OPTIONS);
            }
            p if path.is_none() => path = Some(p.to_string()),
            other => {
                eprintln!("nixvm restore: unexpected `{other}`");
                return ExitCode::FAILURE;
            }
        }
        i += 1;
    }
    let Some(path) = path else {
        eprintln!(
            "usage: nixvm restore [--vnc [ADDR] [--vnc-password PW | --vnc-password-file F | --vnc-no-password]] [--interp] [--cpus <n>] [--mem <size>] [--force] [--verify]\n                     \
             [--allow-host <name>]... [--no-network] [--control <socket> | --control-fd <fd>]\n                     \
             [--snapshot-on-exit <file>] [--snapshot-on-failure <file>]\n                     \
             [--snapshot-on-process-failure <file pattern> [--snapshot-process-failures crashes|signals|exits]\n                     \
             [--snapshot-process-limit <n>]] <file>|-"
        );
        return ExitCode::FAILURE;
    };
    if let Err(e) = process.snapshots() {
        eprintln!("nixvm restore: {e}");
        return ExitCode::FAILURE;
    }
    if let Some(list) = allow {
        if opts.loopback_only {
            eprintln!("nixvm restore: --no-network conflicts with --allow-host");
            return ExitCode::FAILURE;
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let nixvm::Network::Egress(make) = nixvm::Network::allowlist(list) {
            opts = opts.egress(make());
        }
    }
    let mut input: Box<dyn Read + Send> = if path == "-" {
        // On Unix, read exactly through END on a duplicate of fd 0.
        // A buffered reader could take the guest's first bytes into the
        // old process and leave them behind on a later live update.
        #[cfg(any(unix, nixvm_linux))]
        {
            use std::os::fd::AsFd;
            match std::io::stdin().as_fd().try_clone_to_owned() {
                Ok(fd) => Box::new(std::fs::File::from(fd)),
                Err(e) => {
                    eprintln!("nixvm restore: stdin: {e}");
                    return ExitCode::FAILURE;
                }
            }
        }
        #[cfg(not(any(unix, nixvm_linux)))]
        Box::new(std::io::stdin())
    } else {
        match std::fs::File::open(&path) {
            Ok(f) => Box::new(std::io::BufReader::with_capacity(1 << 16, f)),
            Err(e) => {
                eprintln!("nixvm restore: {path}: {e}");
                return ExitCode::FAILURE;
            }
        }
    };
    // The manifest first (the architecture, for --interp), read again by
    // the restore.
    let mut rec = Recorder {
        r: &mut input,
        log: Vec::new(),
    };
    let manifest = nixvm::snapshot::container::Reader::new(&mut rec)
        .and_then(|mut r| r.next_chunk())
        .map_err(nixvm::snapshot::SnapshotError::from)
        .and_then(|c| match c {
            Some(c) if c.kind == nixvm::snapshot::kind::MANIFEST => {
                nixvm::snapshot::rec::from_slice::<nixvm::snapshot::image::Manifest>(&c.data)
                    .map_err(nixvm::snapshot::SnapshotError::from)
            }
            _ => Err(nixvm::snapshot::SnapshotError::Corrupt(
                "no manifest".into(),
            )),
        });
    let manifest = match manifest {
        Ok(m) => m,
        Err(e) => {
            eprintln!("nixvm restore: {path}: {e}");
            return ExitCode::FAILURE;
        }
    };
    let log = rec.log;
    let mut stream = std::io::Cursor::new(log).chain(input);
    if interp {
        let arch = if manifest.arch == "aarch64" {
            Arch::Aarch64
        } else {
            Arch::X86_64
        };
        match nixvm::vcpu::interpreter(arch) {
            Ok(b) => opts = opts.backend(b),
            Err(e) => {
                eprintln!("nixvm restore: {e}");
                return ExitCode::FAILURE;
            }
        }
    }
    #[cfg(any(unix, nixvm_linux))]
    let opts = opts.shared_ram(!matches!(control, Control::None));
    let mut restored = match Sandbox::restore(&mut stream, opts) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("nixvm restore: {path}: {e}");
            return ExitCode::FAILURE;
        }
    };
    // On Unix, the regular host stdin helper sees what follows the
    // snapshot at the shared file offset, even across a process change.
    #[cfg(any(unix, nixvm_linux))]
    drop(stream);
    #[cfg(not(any(unix, nixvm_linux)))]
    if path == "-" {
        restored = restored.stdin(stream);
    }
    let options = RunOptions {
        on_exit,
        on_failure,
        process,
        interp,
    };
    let _vnc = match vnc.frontends(restored.console(), &control, None) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("nixvm restore: {e}");
            return ExitCode::FAILURE;
        }
    };
    restored = options.configure(restored);
    managed_run(
        "nixvm restore",
        control,
        restored.controller(),
        options,
        move || restored.run(),
    )
}

impl RunOptions {
    fn configure(
        &self,
        mut vm: nixvm::sandbox::RestoredSandbox,
    ) -> nixvm::sandbox::RestoredSandbox {
        if let Some(p) = &self.on_exit {
            vm = vm.snapshot_on_exit(p);
        }
        if let Some(p) = &self.on_failure {
            vm = vm.snapshot_on_failure(p);
        }
        if let Ok(Some(ps)) = self.process.snapshots() {
            vm = vm.snapshot_on_process_failure(ps);
        }
        vm
    }
}

fn managed_run(
    what: &str,
    control: Control,
    ctl: nixvm::sandbox::Controller,
    options: RunOptions,
    run: impl FnOnce() -> Result<i32, nixvm::Error>,
) -> ExitCode {
    #[cfg(any(unix, nixvm_linux))]
    if !matches!(control, Control::None) {
        return live::run(what, control, ctl, options, run);
    }
    #[cfg(any(unix, nixvm_linux))]
    return signals::ending(ctl, || run_result(what, run()));
    #[cfg(not(any(unix, nixvm_linux)))]
    {
        let _ = (control, ctl, options.interp);
        run_result(what, run())
    }
}

fn print_usage() {
    eprintln!(
        "nixvm — a portable Linux syscall sandbox\n\n\
         USAGE:\n    \
         nixvm run [--mem <size>] [--cpus <n>] [--timeout <dur>] [--interp]\n              \
                   [--workdir <dir>] [--workdir-ro] [--no-workdir]\n              \
                   [-v <host dir>:<guest dir>[:ro]]... [--root <dir> | --empty-root]\n              \
                   [--arch <arch>] [--env KEY=VAL]... [--display WxH [--display-png PATH] [--x11]]\n              \
                   [--vnc [ADDR] [--vnc-password PW | --vnc-password-file F | --vnc-no-password]]\n              \
                   [--kms WxH [--kms-png PATH]] [--sound] -- <cmd> [args...]\n    \
         nixvm run --image <name|archive> [--pull missing|always|never]\n              \
                   [--entrypoint <prog>] [--user <user>] [--env KEY=VAL]... [--nvidia]\n              \
                   [-- <args>...]\n    \
         nixvm run --azusa [--azusa-root <dir>] [--azusa-channel <name>]\n              \
                   [--no-host-pkg] [--nvidia] [-- <cmd> [args...]]\n    \
         nixvm run ... [--url-file <guest path>=<url>]... [--max-fetch <size>] -- <cmd>\n    \
         nixvm run ... [--no-network | --allow-host <name>...] -- <cmd>\n    \
         nixvm run ... [-p|--publish [<host ip>:][<host port>:]<guest port>]... -- <cmd>\n    \
         nixvm pull <name> [--arch <arch>]\n    \
         nixvm actions [-l] [-j <job>]... [-e <event>] [-P <label>=<image>]... [<workflow>]...\n    \
         nixvm images\n    \
         nixvm images prune [--unused <dur>] [--layers] [--all]\n    \
         nixvm convert|magick [--timeout <dur>] [--mem <size>] [--cpus <n>]\n              \
                   [--max-input <size>] [--max-output <size>]\n              \
                   [--max-fetch <size>] [--] <imagemagick args...> <output>\n    \
         nixvm ffprobe [--timeout <dur>] [--mem <size>] [--cpus <n>] [--max-input <size>]\n              \
                   [--max-fetch <size>] [--] <ffprobe args...>\n    \
         nixvm shell [run's options]\n    \
         nixvm run [--snapshot-on-exit <file>] [--snapshot-on-failure <file>]\n              \
                   [--snapshot-on-process-failure <file pattern> [--snapshot-process-failures crashes|signals|exits]\n              \
                   [--snapshot-process-limit <n>]]\n              \
                   [--control <socket> | --control-fd <fd>] [--max-cpus <n>] [--max-mem <size>] ... -- <cmd>\n    \
         nixvm snapshot info [--json] <file>|-\n    \
         nixvm snapshot ls <file>|- <guest dir>\n    \
         nixvm snapshot extract <file>|- <guest path> [<host file>]\n    \
         nixvm snapshot core <file> [--pid <n>] -o <core file> [--json]\n    \
         nixvm snapshot take (--control <socket> | --control-fd <fd>) [--stop] [--zstd] [--digest] [--image-digests] <file>|-\n    \
         nixvm ctl (--control <socket> | --control-fd <fd>) <command> [args...]\n              \
                   status | capabilities | pause | resume | stop | set-cpus N | set-memory SIZE\n              \
                   processes | signal PID SIGNUM | snapshot-status | update [check | restart]\n              \
                   network [args...] | events | console [args...] | vnc | disks | disk-snapshot MOUNT\n              \
                   vnc status | vnc enable [ADDR] | vnc disable | vnc disconnect\n              \
                   vnc password set [--file F] (stdin) | vnc password none | vnc password generate\n              \
                   sessions | attach PID | shell | exec [-d] [-t|-T] [--] <cmd> [args...]\n    \
         nixvm restore [--vnc [ADDR] [--vnc-password PW | --vnc-password-file F | --vnc-no-password]] [--interp] [--cpus <n>] [--mem <size>] [--force] [--verify] [--allow-host <name>]...\n              \
                   [--no-network] [--control <socket> | --control-fd <fd>] [--snapshot-on-exit <file>]\n              \
                   [--snapshot-on-failure <file>] [--snapshot-on-process-failure <file pattern> ...] <file>|-\n    \
         nixvm version\n    \
         nixvm update [--check]\n    \
         nixvm run ... [--jit | --jit=ir] -- <cmd>\n    \
         nixvm update (--control <socket> | --control-fd <fd>) [--check | --restart]\n\n\
         The current directory is exposed inside the sandbox at /work, and\n\
         nothing else of the host is.\n\
         Options come first, each value as the next word, then -- and the command\n\
         (the -- may be left out when the command doesn't start with -). An option\n\
         a command doesn't have is an error that names it, not a command to run.\n\
         With no root named (--root, --image, --azusa, a qcow2 root), run and\n\
         shell start in /work on the official Alpine Linux image, pinned by digest:\n\
         pulled by nixvm itself on first use (one line on stderr says so; the\n\
         guest gets no network from it), then started from the image cache with\n\
         no request to anyone. NIXVM_DEFAULT_IMAGE names another image (by digest,\n\
         to pin what it is); --empty-root gives an empty root instead (for a static\n\
         binary in /work), which is also what a build that can't pull must be told.\n\
         -v HOST:GUEST[:ro] (--volume) shares one more host directory at GUEST,\n\
         read-write unless :ro; repeatable. --workdir-ro makes /work read-only.\n\
         --timeout DUR ends the run after that much wall-clock time (30, 30s,\n\
         2m, 1h): a line on stderr says so, its processes are killed and the exit\n\
         status is 137 (as for any SIGKILL). A guest that only sleeps, with nothing\n\
         to wake it, ends then too (without a limit it is ended at once, as a\n\
         deadlock).\n\
         --interp runs it on the software CPU even where KVM or HVF would.\n\
         --cpus N runs the guest on N virtual CPUs (host threads; nproc shows N);\n\
         the default is NIXVM_CPUS, else 1. --max-cpus/--max-mem leave room to\n\
         grow it while it runs (nixvm ctl set-cpus/set-memory).\n\
         -p [HOST_IP:][HOST_PORT:]GUEST_PORT (--publish) publishes a TCP port of\n\
         the guest on the host, as docker run -p does but on the loopback\n\
         (127.0.0.1 and ::1) unless HOST_IP names another address, and on a port\n\
         the system chooses unless HOST_PORT names one (stderr says which);\n\
         repeatable. Nothing outside connects in otherwise. See docs/publish.md.\n\
         --control PATH serves a Unix socket (mode 0600). --control-fd N serves\n\
         a connected Unix stream passed by a trusted supervisor. See docs/control.md.\n\
         `nixvm snapshot take --control PATH --stop - |\n\
         ssh host nixvm restore -` moves it to another host. --snapshot-on-failure\n\
         FILE snapshots it if PID 1 fails (status != 0, a signal, a time limit), for\n\
         `nixvm snapshot info|ls|extract` or `nixvm restore`.\n\
         --snapshot-on-process-failure PATTERN snapshots it whenever any process\n\
         crashes (a fault, abort(), an out-of-memory kill), held on its way out, into\n\
         PATTERN with %p the pid, %e the command, %s the signal, %n the snapshot's\n\
         number; --snapshot-process-failures signals|exits takes other signal deaths\n\
         or any non-zero exit too, --snapshot-process-limit N (default 4) how many the\n\
         run writes. `nixvm snapshot core FILE [--pid N] -o CORE` makes an ELF core of\n\
         a process of a snapshot (the one it was taken for, else PID 1), for gdb.\n\
         --qcow2 FILE:/GUEST[:MAX] mounts writable ext4, creating an auto-growing\n\
         qcow2 if absent. --overlay-qcow2 FILE[:MAX] persists changes to --root or\n\
         --image. --root-qcow2 FILE[:MAX] boots an existing ext4 disk read-write.\n\
         These need fstool. Keep disks and their parents outside guest shares.\n\
         --root uses an extracted host rootfs directory as the guest root.\n\
         --no-workdir omits the default writable host directory at /work.\n\
         --display WxH gives the guest a Wayland display nixvm composites itself\n\
         (WAYLAND_DISPLAY is set); --display-png PATH saves its frame there.\n\
         --x11 runs X11 apps on it too: the root's Xwayland, with nixvm as its\n\
         window manager (DISPLAY=:0 is set).\n\
         --vnc [ADDR] serves the display to VNC viewers (screen, keyboard, pointer,\n\
         clipboard) on ADDR: host:port, :port or a Unix socket path; default\n\
         127.0.0.1:5900. Without --vnc-password-file a TCP address gets a\n\
         password for the run (printed on stderr); --vnc-no-password serves a\n\
         loopback address with none (any local user can connect). A Unix socket\n\
         is its owner's only and needs none. VNC's is weak and nothing is\n\
         encrypted: prefer an SSH tunnel. With --control, `nixvm ctl ... vnc\n\
         status|enable [ADDR]|disable|disconnect|password set|none|generate`\n\
         changes the listener while the VM runs (a VM with a screen needs no --vnc).\n\
         --kms WxH gives it a KMS display (/dev/dri/card0), a keyboard and a\n\
         pointer (/dev/input/event0, event1) for its own X server or Wayland\n\
         compositor (LIBSEAT_BACKEND=noop weston --renderer=pixman, Xorg);\n\
         --kms-png PATH saves its frame there.\n\
         --sound gives it a sound card (ALSA: /dev/snd/controlC0, pcmC0D0p,\n\
         pcmC0D0c, timer) whose playback --vnc viewers hear (QEMU audio).\n\
         The guest architecture follows the command's ELF binary (an x86_64\n\
         root runs as x86_64 on any host); --arch aarch64|x86_64 pins it.\n\
         --arch armv7 (armhf, arm) or armv6 runs 32-bit ARM: an --image's\n\
         linux/arm/v7 (or v6) build, whose programs run as 32-bit tasks of an\n\
         aarch64 guest on rsemu's ARMv7-A core, chosen automatically (an\n\
         interpreter included in every build). A 64-bit\n\
         guest that execs a 32-bit ARM program needs NIXVM_INTERP=rsemu. --azusa\n\
         has no 32-bit ARM packages.\n\
         --jit (or NIXVM_JIT=1) runs a software CPU on rsemu's translating engine\n\
         with its host code generator (x86-64 Linux and arm64 hosts): executable\n\
         host code made from guest code, in this process. --jit=ir (NIXVM_JIT=ir)\n\
         is the same engine without generated code. Only in a build with the\n\
         `rsemu-jit` feature, and experimental: see docs/rsemu-parity.md.\n\
         --image runs a Docker/OCI image (a registry name such as alpine:3.20, or a\n\
         `docker save` / OCI layout archive) as `docker run` would: arguments\n\
         replace its Cmd. Set NIXVM_NET=host for network access. A registry\n\
         image is flattened once into the image cache and started from that file\n\
         afterwards, each part checked against the image's digests as it is read,\n\
         without the network: named by digest (name@sha256:...) always; named by\n\
         tag, while the image the tag named is in the cache. What a tag named is\n\
         remembered and, as with docker run, not asked again by default (--pull\n\
         missing): --pull always asks the registry at every start, --pull never\n\
         starts only what the cache has (NIXVM_PULL sets either).\n\
         An archive or an image directory is flattened into the same cache the\n\
         first time, kept under what pins its layers (an OCI layout's manifest\n\
         digest; for docker save output, the layer digests its config lists), and\n\
         started from there afterwards without reading its layers.\n\
         pull does the first part ahead of time, and asks what a tag names now;\n\
         images lists what is cached and what each tag named, and images prune\n\
         removes what no cached root needs (--unused 30d: roots not used for that\n\
         long too; --layers: the downloaded layers of the roots that stay; --all:\n\
         everything).\n\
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
    fn guest_bytes_reach_a_terminal_without_escapes() {
        use std::io::Write;
        let mut out = Vec::new();
        {
            let mut w = super::TerminalSafe::new(&mut out);
            w.write_all(b"ok\tline\r\n\x1b[2J\x07\x7f").unwrap();
            // A C1 CSI, as UTF-8 and as a bare byte, and a split "\u{e9}".
            w.write_all(b"\xc2\x9b|\x9b|\xc3").unwrap();
            w.write_all(b"\xa9!").unwrap();
        }
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "ok\tline\r\n?[2J???|?|\u{e9}!"
        );
        assert_eq!(super::terminal_safe("a\x1b]0;x\x07b\n"), "a?]0;x?b\n");
    }

    #[cfg(feature = "vnc")]
    #[test]
    fn a_one_time_vnc_password_is_eight_random_characters() {
        let (a, b) = (
            super::vnc_listener::one_time_password(),
            super::vnc_listener::one_time_password(),
        );
        assert_eq!(a.len(), 8);
        assert!(a.bytes().all(|c| c.is_ascii_alphanumeric()));
        assert_ne!(a, b);
    }

    #[test]
    fn a_mistyped_option_is_matched_to_the_one_it_is_near() {
        use super::{RUN_OPTIONS, edit_distance, nearest_options, unknown_option_text};
        assert_eq!(edit_distance("", "abc"), 3);
        assert_eq!(edit_distance("abc", "abc"), 0);
        assert_eq!(edit_distance("netwrok", "network"), 1, "a swap is one");
        assert_eq!(edit_distance("timout", "timeout"), 1);
        assert_eq!(edit_distance("kitten", "sitting"), 3);
        let near = |w: &str| nearest_options(w, RUN_OPTIONS);
        assert_eq!(near("--netwrok"), ["--no-network"]);
        assert_eq!(near("--network"), ["--no-network"]);
        assert_eq!(near("--timout"), ["--timeout"]);
        assert_eq!(near("--time"), ["--timeout"]);
        assert_eq!(near("--memory"), ["--mem"]);
        assert_eq!(near("--cpu"), ["--cpus"]);
        assert_eq!(near("-volume"), ["--volume"]);
        assert_eq!(near("--VOLUME"), ["--volume"]);
        assert_eq!(near("--entry-point"), ["--entrypoint"]);
        assert_eq!(near("--work-dir"), ["--workdir"]);
        // Several as near: all of them, three at most.
        assert_eq!(near("--kms-pgn"), ["--kms-png"]);
        assert!(near("--snapshot").len() > 1, "{:?}", near("--snapshot"));
        assert!(near("--snapshot").len() <= 3);
        // Nothing near: no guess. A single letter is no slip for another
        // (but for its case).
        assert_eq!(near("-V"), ["-v"]);
        for far in [
            "--frobnicate",
            "-x",
            "-q",
            "--",
            "-",
            "",
            "--detach",
            "--rm",
        ] {
            assert!(near(far).is_empty(), "{far}: {:?}", near(far));
        }
        // What is written is said back as it was written.
        assert_eq!(
            unknown_option_text("--netwrok", RUN_OPTIONS),
            "unknown option `--netwrok` (did you mean `--no-network`?)"
        );
        assert_eq!(
            unknown_option_text("--frobnicate", RUN_OPTIONS),
            "unknown option `--frobnicate`"
        );
        assert_eq!(
            unknown_option_text("--timeout=5", RUN_OPTIONS),
            "`--timeout=5`: write the value as the next word (`--timeout 5`)"
        );
        assert_eq!(
            unknown_option_text("--timout=5", RUN_OPTIONS),
            "unknown option `--timout=5` (did you mean `--timeout`?)"
        );
        // Every option is one word, written as an option, once.
        for (i, o) in RUN_OPTIONS.iter().enumerate() {
            assert!(super::looks_like_option(o), "{o}");
            assert!(!RUN_OPTIONS[..i].contains(o), "{o} twice");
        }
    }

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

    #[test]
    fn durations_parse() {
        let secs = |s| parse_duration(s).map(|d| d.as_secs());
        assert_eq!(secs("30"), Some(30));
        assert_eq!(secs("30s"), Some(30));
        assert_eq!(secs("2m"), Some(120));
        assert_eq!(secs("1h"), Some(3600));
        assert_eq!(secs("30d"), Some(30 * 86400));
        for bad in [
            "",
            "0",
            "0h",
            "-1",
            "soon",
            "1w",
            "h",
            "99999999999999999999d",
        ] {
            assert_eq!(secs(bad), None, "{bad}");
        }
        assert_eq!(secs(&format!("{}d", u64::MAX / 2)), None, "overflow");
    }

    #[test]
    fn binds_parse_as_docker_writes_them() {
        let dir = std::env::temp_dir().join(format!("nixvm-bin-bind-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        let host = std::fs::canonicalize(&dir).unwrap();
        let h = host.display();
        let bind = |guest: &str, read_only| {
            Ok(BindArg {
                host: host.clone(),
                guest: guest.into(),
                read_only,
            })
        };
        assert_eq!(parse_bind(&format!("{h}:/data")), bind("/data", false));
        assert_eq!(parse_bind(&format!("{h}:/data:rw")), bind("/data", false));
        assert_eq!(parse_bind(&format!("{h}:/a/b/:ro")), bind("/a/b", true));
        // A guest directory may itself be named ro: only a third field is
        // the mode.
        assert_eq!(parse_bind(&format!("{h}:/ro")), bind("/ro", false));
        // A relative host directory is the current one's, resolved now.
        assert_eq!(
            parse_bind(&format!("{h}/sub/..:/data:ro")),
            bind("/data", true)
        );
        for bad in [
            format!("{h}"),
            format!("{h}:data"),
            format!("{h}:/"),
            format!("{h}:/a/./b"),
            format!("{h}:/a//b"),
            format!("{h}:/a/../b"),
            format!("{h}/missing:/data"),
            ":/data".to_string(),
            String::new(),
        ] {
            assert!(parse_bind(&bad).is_err(), "{bad}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[cfg(all(feature = "oci", feature = "fetch"))]
    #[test]
    fn sizes_and_names_print_plainly() {
        assert_eq!(human_size(0), "0 B");
        assert_eq!(human_size(1023), "1023 B");
        assert_eq!(human_size(1024), "1.0 KiB");
        assert_eq!(human_size(3_667_832), "3.4 MiB");
        assert_eq!(human_size(404_624_600), "385.8 MiB");
        assert_eq!(human_size(5 << 30), "5.0 GiB");
        assert_eq!(human_size(u64::MAX), "16777215.9 TiB");
        assert_eq!(
            printable("alpine:3.22 linux/amd64"),
            "alpine:3.22 linux/amd64"
        );
        assert_eq!(printable("a\x1b[2Jb\nc"), "a?[2Jb?c");
        // The platform of a 32-bit ARM --arch is its own, any other the
        // architecture's.
        assert_eq!(
            image_platform(parse_arch("armv7")).to_string(),
            "linux/arm/v7"
        );
        assert_eq!(
            image_platform(parse_arch("arm64")).to_string(),
            "linux/arm64"
        );
        assert_eq!(
            image_platform(parse_arch("x86_64")).to_string(),
            "linux/amd64"
        );
    }
}
