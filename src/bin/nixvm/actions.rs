//! `nixvm actions`: run the repository's GitHub Actions workflows locally,
//! each job in a disposable VM (docs/actions.md).

use std::path::PathBuf;
use std::process::ExitCode;

use nixvm::actions::{Options, Status, Value};
use nixvm::kernel::egress::NameAllowlist;

const USAGE: &str = "\
nixvm actions — run GitHub Actions workflows locally, each job in a disposable VM

USAGE:
    nixvm actions [options] [WORKFLOW]...

WORKFLOW is a file, or the name of one in .github/workflows (ci.yml, ci).
Without any, every workflow the event starts is run.

OPTIONS:
    -l, --list              list the workflows and their jobs, run nothing
    -j, --job ID            run this job and the ones it needs (repeatable)
    -e, --event NAME        the event (default: push)
        --event-file FILE   the event's payload, JSON (github.event)
    -C, --repo DIR          the repository (default: the current directory)
    -P LABEL=IMAGE          the image a runs-on label starts (repeatable)
        --image IMAGE       one image for every job
    -s, --secret NAME[=VALUE]   a secret; without a value, the environment's
        --var NAME=VALUE    a configuration variable (vars.NAME)
        --env NAME=VALUE    an environment variable for every job
        --input NAME=VALUE  a workflow_dispatch input
        --matrix KEY=VALUE  only the matrix combinations with this value
        --no-network        loopback only (jobs reach the host's network by default)
        --allow-host NAME   only these host names (repeatable; *.example.com)
        --cpus N, --mem SIZE    each job's VM (4 CPUs unless said)
        --pull missing|always|never   images, and always: the actions too
        --scratch DIR       where jobs' working directories are made and removed
";

const OPTIONS: &[&str] = &[
    "--list",
    "--job",
    "--event",
    "--event-file",
    "--repo",
    "--image",
    "--secret",
    "--var",
    "--env",
    "--input",
    "--matrix",
    "--no-network",
    "--allow-host",
    "--cpus",
    "--mem",
    "--pull",
    "--scratch",
    "--help",
];

fn key_value(option: &str, value: &str) -> Result<(String, String), String> {
    match value.split_once('=') {
        Some((k, v)) if !k.is_empty() => Ok((k.to_owned(), v.to_owned())),
        _ => Err(format!("{option} needs NAME=VALUE")),
    }
}

fn parse(args: &[String]) -> Result<(Options, bool), String> {
    let mut opts = Options::new(".");
    let mut list = false;
    let mut names: Vec<String> = Vec::new();
    let mut allow: Option<NameAllowlist> = None;
    let mut no_network = false;
    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        let mut value = || {
            i += 1;
            args.get(i)
                .cloned()
                .ok_or_else(|| format!("{arg} needs a value"))
        };
        match arg {
            "-l" | "--list" => list = true,
            "-j" | "--job" => opts.jobs.push(value()?),
            "-e" | "--event" => opts.event = value()?,
            "--event-file" => {
                let file = value()?;
                let text = std::fs::read_to_string(&file).map_err(|e| format!("{file}: {e}"))?;
                opts.payload = Value::from_json(&text).map_err(|e| format!("{file}: {e}"))?;
            }
            "-C" | "--repo" => opts.repo = PathBuf::from(value()?),
            "-P" | "--platform" => opts.platforms.push(key_value("-P", &value()?)?),
            "--image" => opts.image = Some(value()?),
            "-s" | "--secret" => {
                let v = value()?;
                opts.secrets.push(if let Some((k, v)) = v.split_once('=') {
                    (k.to_owned(), v.to_owned())
                } else {
                    let from_env = std::env::var(&v)
                        .map_err(|_| format!("--secret {v}: not in the environment"))?;
                    (v, from_env)
                });
            }
            "--var" => opts.vars.push(key_value(arg, &value()?)?),
            "--env" => opts.env.push(key_value(arg, &value()?)?),
            "--input" => opts.inputs.push(key_value(arg, &value()?)?),
            "--matrix" => opts.matrix.push(key_value(arg, &value()?)?),
            "--no-network" => no_network = true,
            "--allow-host" => {
                let name = value()?;
                allow = Some(
                    allow
                        .take()
                        .unwrap_or_default()
                        .allow(&name)
                        .map_err(|e| format!("--allow-host: {e}"))?,
                );
            }
            "--cpus" => {
                let v = value()?;
                opts.cpus = Some(
                    v.parse()
                        .ok()
                        .filter(|n| *n > 0)
                        .ok_or_else(|| format!("--cpus {v}: not a number of CPUs"))?,
                );
            }
            "--mem" => {
                let v = value()?;
                opts.mem = Some(
                    nixvm::sandbox::control::parse_size(&v)
                        .filter(|b| *b > 0)
                        .ok_or_else(|| format!("--mem {v}: not a size (512M, 4G)"))?,
                );
            }
            "--pull" => {
                let v = value()?;
                opts.pull = Some(
                    nixvm::oci::PullPolicy::parse(&v)
                        .ok_or_else(|| format!("--pull {v}: missing, always or never"))?,
                );
            }
            "--scratch" => opts.scratch = Some(PathBuf::from(value()?)),
            word if super::looks_like_option(word) => {
                return Err(super::unknown_option_text(word, OPTIONS));
            }
            name => names.push(name.to_owned()),
        }
        i += 1;
    }
    if no_network && allow.is_some() {
        return Err("--no-network conflicts with --allow-host".into());
    }
    if no_network {
        opts.network = Some(nixvm::Network::None);
    } else if let Some(list) = allow {
        opts.network = Some(nixvm::Network::allowlist(list));
    }
    for name in names {
        let dir = opts.repo.join(".github/workflows");
        let candidates = [
            PathBuf::from(&name),
            dir.join(&name),
            dir.join(format!("{name}.yml")),
            dir.join(format!("{name}.yaml")),
        ];
        let file = candidates
            .into_iter()
            .find(|p| p.is_file())
            .ok_or_else(|| format!("no workflow `{name}` (a file, or one of {})", dir.display()))?;
        opts.workflows.push(file);
    }
    Ok((opts, list))
}

pub(super) fn cmd_actions(args: &[String]) -> ExitCode {
    if args.iter().any(|a| a == "--help" || a == "-h") {
        print!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    let (opts, list) = match parse(args) {
        Ok(parsed) => parsed,
        Err(e) => {
            eprintln!("nixvm actions: {e}");
            return ExitCode::FAILURE;
        }
    };
    let mut out = std::io::stdout();
    if list {
        return match nixvm::actions::list(&opts, &mut out) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("nixvm actions: {e}");
                ExitCode::FAILURE
            }
        };
    }
    match nixvm::actions::run(&opts, &mut out) {
        Err(e) => {
            eprintln!("nixvm actions: {e}");
            ExitCode::FAILURE
        }
        Ok(reports) => {
            let count = |s: Status| reports.iter().filter(|r| r.status == s).count();
            let failed = count(Status::Failure) + count(Status::Cancelled);
            println!(
                "{} job(s): {} succeeded, {} failed, {} skipped",
                reports.len(),
                count(Status::Success),
                failed,
                count(Status::Skipped)
            );
            if failed == 0 {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            }
        }
    }
}
