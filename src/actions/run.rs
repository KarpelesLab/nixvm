//! Running workflows: each job in a VM of its own ([`Vm`]), its steps one
//! after another as processes of that VM, with the expressions between them
//! evaluated here.

use std::fmt::Write as _;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use super::commands::{self, Masks};
use super::expr::{self, Scope};
use super::guest::Vm;
use super::source::{self, RepoInfo};
use super::value::Value;
use super::workflow::{self, Workflow};
use super::yaml;
use crate::sandbox::{Network, Sandbox};

/// Where the guest has the runner's directories.
const WORK: &str = "/home/runner/work";
const TEMP: &str = "/home/runner/work/_temp";
const FILE_COMMANDS: &str = "/home/runner/work/_temp/_runner_file_commands";
const SCRIPTS: &str = "/home/runner/work/_temp/_nixvm";
const ACTIONS: &str = "/home/runner/work/_actions";
const TOOL_CACHE: &str = "/opt/hostedtoolcache";
/// The repository's files, read-only, for `actions/checkout`.
const SOURCE: &str = "/run/nixvm-actions/source";

/// The images `runs-on:` labels start, unless `-P` says otherwise: the ones
/// `act` uses for them.
const PLATFORMS: &[(&str, &str)] = &[
    ("ubuntu-latest", "ghcr.io/catthehacker/ubuntu:act-latest"),
    ("ubuntu-24.04", "ghcr.io/catthehacker/ubuntu:act-24.04"),
    ("ubuntu-22.04", "ghcr.io/catthehacker/ubuntu:act-22.04"),
    ("ubuntu-20.04", "ghcr.io/catthehacker/ubuntu:act-20.04"),
];

/// Actions that only talk to GitHub's own services (the cache, artifacts):
/// their steps are passed over.
const SERVICE_ACTIONS: &[&str] = &[
    "actions/cache",
    "actions/cache/save",
    "actions/cache/restore",
    "actions/upload-artifact",
    "actions/download-artifact",
    "actions/upload-pages-artifact",
    "actions/deploy-pages",
];

/// What `nixvm actions` was asked to do.
#[derive(Debug, Clone)]
pub struct Options {
    /// The repository: workflows are looked for in its `.github/workflows`.
    pub repo: PathBuf,
    /// The workflow files to run; empty: every one the event starts.
    pub workflows: Vec<PathBuf>,
    /// The jobs to run (with what they need); empty: all.
    pub jobs: Vec<String>,
    /// `github.event_name`.
    pub event: String,
    /// `github.event`.
    pub payload: Value,
    /// `-P label=image`.
    pub platforms: Vec<(String, String)>,
    /// An image for every job, whatever its `runs-on:`.
    pub image: Option<String>,
    pub secrets: Vec<(String, String)>,
    pub vars: Vec<(String, String)>,
    pub env: Vec<(String, String)>,
    pub inputs: Vec<(String, String)>,
    /// Only the matrix combinations with these values.
    pub matrix: Vec<(String, String)>,
    /// What jobs can reach; the host's network unless said.
    pub network: Option<Network>,
    pub cpus: Option<usize>,
    pub mem: Option<u64>,
    pub pull: Option<crate::oci::PullPolicy>,
    /// Where jobs' working directories are made (and removed); the
    /// temporary directory unless said.
    pub scratch: Option<PathBuf>,
}

impl Options {
    #[must_use]
    pub fn new(repo: impl Into<PathBuf>) -> Self {
        Self {
            repo: repo.into(),
            workflows: Vec::new(),
            jobs: Vec::new(),
            event: "push".into(),
            payload: Value::Map(Vec::new()),
            platforms: Vec::new(),
            image: None,
            secrets: Vec::new(),
            vars: Vec::new(),
            env: Vec::new(),
            inputs: Vec::new(),
            matrix: Vec::new(),
            network: None,
            cpus: None,
            mem: None,
            pull: None,
            scratch: None,
        }
    }

    /// The workflows to consider: the named ones, or those of the
    /// repository that `event` starts.
    ///
    /// # Errors
    /// A workflow file that can't be read; none to run.
    pub fn load(&self) -> Result<Vec<Workflow>, String> {
        if !self.workflows.is_empty() {
            return self.workflows.iter().map(|p| Workflow::load(p)).collect();
        }
        let files = workflow::discover(&self.repo);
        if files.is_empty() {
            return Err(format!(
                "no workflows in {}",
                self.repo.join(".github/workflows").display()
            ));
        }
        let all: Vec<Workflow> = files
            .iter()
            .map(|p| Workflow::load(p))
            .collect::<Result<_, _>>()?;
        Ok(all
            .into_iter()
            .filter(|w| w.triggered_by(&self.event))
            .collect())
    }
}

/// How a step, a job or a run ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    Success,
    Failure,
    Cancelled,
    Skipped,
}

impl Status {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Success => "success",
            Self::Failure => "failure",
            Self::Cancelled => "cancelled",
            Self::Skipped => "skipped",
        }
    }
}

/// A job (one combination of its matrix) that was run or passed over.
#[derive(Debug, Clone)]
pub struct JobReport {
    pub workflow: String,
    pub job: String,
    pub status: Status,
    pub time: Duration,
}

/// The run's log: lines to a writer, with secrets masked.
struct Log<'a> {
    out: &'a mut dyn Write,
    masks: Masks,
}

impl Log<'_> {
    fn line(&mut self, text: &str) {
        let _ = writeln!(self.out, "{}", self.masks.apply(text));
        let _ = self.out.flush();
    }
}

/// A directory removed with what is in it when dropped.
struct Scratch(PathBuf);

impl Scratch {
    fn new(parent: Option<&Path>) -> Result<Self, String> {
        use std::os::unix::fs::DirBuilderExt;
        let parent = parent.map_or_else(std::env::temp_dir, Path::to_owned);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.subsec_nanos());
        // Not `nixvm-…`: a share inside nixvm's own cache directory in the
        // temporary directory would be read-only.
        const PREFIX: &str = "actions-nixvm-";
        let dir = parent.join(format!("{PREFIX}{}-{nanos}", std::process::id()));
        std::fs::DirBuilder::new()
            .mode(0o700)
            .create(&dir)
            .map_err(|e| format!("{}: {e}", dir.display()))?;
        // What a run that was killed left behind: this user's directories
        // named for a process that is no more.
        if Path::new("/proc/self").exists() {
            use std::os::unix::fs::MetadataExt;
            let me = std::fs::metadata(&dir).map(|m| m.uid()).ok();
            for entry in std::fs::read_dir(&parent).into_iter().flatten().flatten() {
                let name = entry.file_name();
                let pid = name
                    .to_str()
                    .and_then(|n| n.strip_prefix(PREFIX))
                    .and_then(|n| n.split('-').next())
                    .and_then(|p| p.parse::<u32>().ok());
                let mine = std::fs::symlink_metadata(entry.path())
                    .is_ok_and(|m| m.is_dir() && Some(m.uid()) == me);
                if let Some(pid) = pid
                    && mine
                    && !Path::new(&format!("/proc/{pid}")).exists()
                {
                    let _ = std::fs::remove_dir_all(entry.path());
                }
            }
        }
        Ok(Self(dir))
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// `value` in single quotes for a shell.
fn quote(value: &str) -> String {
    format!("'{}'", value.replace('\'', "'\\''"))
}

fn set(env: &mut Vec<(String, String)>, key: &str, value: impl Into<String>) {
    let value = value.into();
    match env.iter_mut().find(|(k, _)| k == key) {
        Some(e) => e.1 = value,
        None => env.push((key.to_owned(), value)),
    }
}

/// `pairs` as a map of strings.
fn pairs_value(pairs: &[(String, String)]) -> Value {
    Value::Map(
        pairs
            .iter()
            .map(|(k, v)| (k.clone(), Value::Str(v.clone())))
            .collect(),
    )
}

/// What expressions see while a job runs.
struct Ctx<'a> {
    contexts: Value,
    status: Status,
    vm: Option<&'a Vm>,
    workspace: &'a str,
}

impl Scope for Ctx<'_> {
    fn context(&self, name: &str) -> Option<&Value> {
        self.contexts.get(name)
    }

    fn status(&self, function: &str) -> bool {
        match function {
            "always" => true,
            "success" => self.status == Status::Success,
            "failure" => self.status == Status::Failure,
            "cancelled" => self.status == Status::Cancelled,
            _ => false,
        }
    }

    fn hash_files(&self, patterns: &[String]) -> Result<String, String> {
        let vm = self.vm.ok_or("hashFiles: no job is running")?;
        let list = vm.sh("cd \"$1\" && find . -type f", &[self.workspace], None)?;
        let list = String::from_utf8_lossy(&list);
        let (exclude, include): (Vec<&str>, Vec<&str>) = patterns
            .iter()
            .flat_map(|p| p.lines())
            .map(str::trim)
            .filter(|p| !p.is_empty())
            .partition(|p| p.starts_with('!'));
        let mut files: Vec<&str> = list
            .lines()
            .map(|l| l.strip_prefix("./").unwrap_or(l))
            .filter(|f| include.iter().any(|p| commands::glob_match(p, f)))
            .filter(|f| !exclude.iter().any(|p| commands::glob_match(&p[1..], f)))
            .collect();
        files.sort_unstable();
        if files.is_empty() {
            return Ok(String::new());
        }
        let mut digests = Vec::new();
        for chunk in files.chunks(200) {
            let mut args = vec![self.workspace];
            args.extend_from_slice(chunk);
            let out = vm.sh("cd \"$1\" && shift && sha256sum -- \"$@\"", &args, None)?;
            for line in String::from_utf8_lossy(&out).lines() {
                let hex = line.split_whitespace().next().unwrap_or("");
                for i in (0..hex.len().saturating_sub(1)).step_by(2) {
                    digests.push(u8::from_str_radix(&hex[i..i + 2], 16).unwrap_or(0));
                }
            }
        }
        Ok(crate::image::hex(&crate::image::sha256_bytes(&digests)))
    }
}

/// Where steps run: the job itself, or a composite action inside it.
struct Frame {
    inputs: Value,
    /// `steps.<id>` of the steps run so far.
    steps: Value,
    /// `github.action_path`.
    action_path: String,
    /// What the step that called the action set in its `env:`.
    env: Vec<(String, String)>,
    status: Status,
    depth: usize,
}

/// A `post:` of an action, to run when the job's steps are done.
struct Post {
    name: String,
    command: String,
    condition: String,
    env: Vec<(String, String)>,
}

/// What a step produced.
#[derive(Default)]
struct Outcome {
    outputs: Vec<(String, String)>,
    state: Vec<(String, String)>,
    /// Why it failed, if it did.
    failure: Option<String>,
}

impl Outcome {
    fn failed(why: impl Into<String>) -> Self {
        Self {
            failure: Some(why.into()),
            ..Self::default()
        }
    }
}

/// One process to run for a step.
struct Invocation<'a> {
    /// A shell command line; `{0}` in it is the script's path.
    command: String,
    /// The script's file extension and text.
    script: Option<(&'a str, &'a str)>,
    env: &'a [(String, String)],
    cwd: &'a str,
    timeout: Option<Duration>,
    /// How deep in composite actions the step is (the log's indentation).
    depth: usize,
}

/// A `uses:` reference.
enum Uses {
    /// A directory of the workspace (`./path`).
    Local(String),
    Remote {
        owner: String,
        repo: String,
        path: String,
        git_ref: String,
    },
}

fn parse_uses(uses: &str) -> Result<Uses, String> {
    if uses.starts_with("docker://") {
        return Err("docker:// actions are not supported".into());
    }
    if let Some(path) = uses.strip_prefix("./") {
        return Ok(Uses::Local(path.trim_matches('/').to_owned()));
    }
    let bad = || format!("`{uses}` is not owner/repo[/path]@ref");
    let (name, git_ref) = uses.split_once('@').ok_or_else(bad)?;
    let mut parts = name.splitn(3, '/');
    let (owner, repo) = (parts.next().ok_or_else(bad)?, parts.next().ok_or_else(bad)?);
    let path = parts.next().unwrap_or("").trim_matches('/');
    let plain = |s: &str| {
        !s.is_empty()
            && s != "."
            && s != ".."
            && s.bytes()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'.' | b'_' | b'-'))
    };
    if !plain(owner) || !plain(repo) || git_ref.is_empty() || path.split('/').any(|c| c == "..") {
        return Err(bad());
    }
    Ok(Uses::Remote {
        owner: owner.to_owned(),
        repo: repo.to_owned(),
        path: path.to_owned(),
        git_ref: git_ref.to_owned(),
    })
}

/// `git_ref` as one path component.
fn ref_component(git_ref: &str) -> String {
    git_ref
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
                c
            } else {
                '_'
            }
        })
        .collect()
}

/// The tarball of `owner/repo` at `git_ref`, from the cache or github.com.
fn action_tarball(
    owner: &str,
    repo: &str,
    git_ref: &str,
    refresh: bool,
) -> Result<Vec<u8>, String> {
    let dir = crate::cachedir::root()
        .join("actions")
        .join(owner)
        .join(repo);
    let mut name = ref_component(git_ref);
    if name.trim_matches('.').is_empty() {
        name = "_".into();
    }
    let file = dir.join(format!("{name}.tar.gz"));
    if !refresh && let Ok(data) = std::fs::read(&file) {
        return Ok(data);
    }
    let url = format!("https://github.com/{owner}/{repo}/archive/{git_ref}.tar.gz");
    let reply = crate::http::Http::default().get(&url, &[], 1 << 30)?;
    if reply.status != 200 {
        return Err(format!("GET {url}: status {}", reply.status));
    }
    // Kept for the next run; a cache that can't be written is none.
    if std::fs::create_dir_all(&dir).is_ok() {
        let tmp = dir.join(format!(".{name}.{}.tmp", std::process::id()));
        if std::fs::write(&tmp, &reply.body).is_ok() && std::fs::rename(&tmp, &file).is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
    }
    Ok(reply.body)
}

/// A job being run.
struct Job<'a, 'l> {
    opts: &'a Options,
    wf: &'a Workflow,
    spec: &'a Value,
    vm: Vm,
    log: &'a mut Log<'l>,
    /// The contexts that stay as they are for the whole job.
    github: Value,
    fixed: Vec<(String, Value)>,
    workspace: String,
    /// The job's environment: the workflow's and job's `env:`, and what
    /// steps add through `GITHUB_ENV`.
    env: Vec<(String, String)>,
    /// What every step's environment starts from (`GITHUB_*`, `RUNNER_*`).
    base_env: Vec<(String, String)>,
    /// `GITHUB_PATH` additions, the latest first.
    path: Vec<String>,
    posts: Vec<Post>,
    counter: usize,
    bash: Option<bool>,
    node: Option<bool>,
    /// Actions unpacked in the guest already.
    unpacked: Vec<String>,
}

impl Job<'_, '_> {
    fn ctx<'c>(&'c self, frame: &Frame, env: &[(String, String)]) -> Ctx<'c> {
        let mut github = self.github.clone();
        github.set("action_path", Value::Str(frame.action_path.clone()));
        let mut contexts = vec![
            ("github".to_owned(), github),
            ("env".to_owned(), pairs_value(env)),
            ("steps".to_owned(), frame.steps.clone()),
            ("inputs".to_owned(), frame.inputs.clone()),
            (
                "job".to_owned(),
                Value::from_pairs([("status", frame.status.name())]),
            ),
        ];
        contexts.extend(self.fixed.iter().cloned());
        Ctx {
            contexts: Value::Map(contexts),
            status: frame.status,
            vm: Some(&self.vm),
            workspace: &self.workspace,
        }
    }

    fn has(&mut self, program: &str) -> bool {
        let slot = match program {
            "bash" => self.bash,
            _ => self.node,
        };
        if let Some(known) = slot {
            return known;
        }
        let found = self
            .vm
            .sh("command -v \"$1\" >/dev/null 2>&1", &[program], None)
            .is_ok();
        match program {
            "bash" => self.bash = Some(found),
            _ => self.node = Some(found),
        }
        found
    }

    /// Run one process for a step, its output to the log, and read what it
    /// left in the files `GITHUB_OUTPUT`, `GITHUB_ENV`, `GITHUB_PATH` and
    /// `GITHUB_STATE` name.
    fn invoke(&mut self, inv: &Invocation<'_>) -> Outcome {
        self.counter += 1;
        let n = self.counter;
        let file = |kind: &str| format!("{FILE_COMMANDS}/{kind}_{n}");
        let files = [file("output"), file("env"), file("path"), file("state")];
        let mut command = inv.command.clone();
        if let Some((ext, text)) = inv.script {
            let path = format!("{SCRIPTS}/step_{n}{ext}");
            if let Err(e) = self.vm.write_file(&path, text.as_bytes()) {
                return Outcome::failed(e);
            }
            command = command.replace("{0}", &quote(&path));
        }
        let mut wrapper = String::new();
        // What is no shell variable's name (an action's input `cache-key`
        // is `INPUT_CACHE-KEY`) can't be exported: `env` sets those.
        let mut by_env = String::new();
        for (k, v) in self.base_env.iter().chain(inv.env) {
            if k.is_empty() || k.contains(['=', '\0']) {
                continue;
            }
            if !k.as_bytes()[0].is_ascii_digit()
                && k.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_')
            {
                let _ = writeln!(wrapper, "export {k}={}", quote(v));
            } else {
                let _ = write!(by_env, " {}", quote(&format!("{k}={v}")));
            }
        }
        if !by_env.is_empty() {
            command = format!("env{by_env} {command}");
        }
        for (var, path) in ["GITHUB_OUTPUT", "GITHUB_ENV", "GITHUB_PATH", "GITHUB_STATE"]
            .iter()
            .zip(&files)
        {
            let _ = writeln!(wrapper, "export {var}={}\n: > \"${var}\"", quote(path));
        }
        let summary = file("summary");
        let _ = writeln!(
            wrapper,
            "export GITHUB_STEP_SUMMARY={}\n: > \"$GITHUB_STEP_SUMMARY\"",
            quote(&summary)
        );
        if !self.path.is_empty() {
            let _ = writeln!(
                wrapper,
                "export PATH={}:\"$PATH\"",
                quote(&self.path.join(":"))
            );
        }
        let _ = writeln!(wrapper, "cd {} || exit 1\nexec {command}", quote(inv.cwd));
        let wrapper_path = format!("{SCRIPTS}/run_{n}.sh");
        if let Err(e) = self.vm.write_file(&wrapper_path, wrapper.as_bytes()) {
            return Outcome::failed(e);
        }

        let mut out = Outcome::default();
        let mut pending: Vec<u8> = Vec::new();
        // Until `::<token>::`, commands are not read (`::stop-commands::`).
        let mut stopped: Option<String> = None;
        let log = &mut *self.log;
        let indent = "  ".repeat(inv.depth);
        let mut line = |raw: &[u8], out: &mut Outcome| {
            let text = String::from_utf8_lossy(raw);
            let text = text.trim_end_matches('\r');
            if let Some(token) = &stopped {
                if text.trim() == format!("::{token}::") {
                    stopped = None;
                } else {
                    log.line(&format!("{indent}    | {text}"));
                }
                return;
            }
            let Some(c) = commands::parse_command(text) else {
                // The old spelling of the problem matcher commands.
                if !text.starts_with("##[add-matcher]") && !text.starts_with("##[remove-matcher]") {
                    log.line(&format!("{indent}    | {text}"));
                }
                return;
            };
            match c.name.as_str() {
                "set-output" => {
                    if let Some(name) = c.property("name").map(str::to_owned) {
                        set(&mut out.outputs, &name, c.message);
                    }
                }
                "save-state" => {
                    if let Some(name) = c.property("name").map(str::to_owned) {
                        set(&mut out.state, &name, c.message);
                    }
                }
                "add-mask" => log.masks.add(&c.message),
                "stop-commands" => stopped = Some(c.message),
                "group" => log.line(&format!("{indent}    > {}", c.message)),
                "endgroup" | "echo" | "debug" | "add-matcher" | "remove-matcher" => {}
                "error" | "warning" | "notice" => {
                    let at = match (c.property("file"), c.property("line")) {
                        (Some(f), Some(l)) => format!(" {f}:{l}:"),
                        (Some(f), None) => format!(" {f}:"),
                        _ => String::new(),
                    };
                    log.line(&format!("{indent}    {}:{at} {}", c.name, c.message));
                }
                // An unknown command is a line like any other.
                _ => log.line(&format!("{indent}    | {text}")),
            }
        };
        let exit = self.vm.exec(
            &["/bin/sh", &wrapper_path],
            None,
            &mut |bytes| {
                pending.extend_from_slice(bytes);
                while let Some(nl) = pending.iter().position(|b| *b == b'\n') {
                    let rest = pending.split_off(nl + 1);
                    line(&pending[..nl], &mut out);
                    pending = rest;
                }
            },
            inv.timeout,
        );
        if !pending.is_empty() {
            line(&pending, &mut out);
        }
        match exit {
            Err(e) => out.failure = Some(e),
            Ok(exit) if exit.timed_out => {
                out.failure = Some(format!(
                    "timed out after {} minute(s)",
                    inv.timeout.map_or(0, |t| t.as_secs() / 60)
                ));
            }
            Ok(exit) if exit.code != 0 => out.failure = Some(format!("exit code {}", exit.code)),
            Ok(_) => {}
        }

        let paths: Vec<&str> = files.iter().map(String::as_str).collect();
        match self.vm.read_files(&paths) {
            Err(e) => {
                out.failure.get_or_insert(e);
            }
            Ok(read) => {
                let text = |i: usize| String::from_utf8_lossy(&read[i]).into_owned();
                let mut parsed = |i: usize, what: &str| {
                    commands::parse_key_values(&text(i)).unwrap_or_else(|e| {
                        out.failure.get_or_insert(format!("{what}: {e}"));
                        Vec::new()
                    })
                };
                let (outputs, env, state) = (
                    parsed(0, "GITHUB_OUTPUT"),
                    parsed(1, "GITHUB_ENV"),
                    parsed(3, "GITHUB_STATE"),
                );
                for (k, v) in outputs {
                    set(&mut out.outputs, &k, v);
                }
                for (k, v) in env {
                    set(&mut self.env, &k, v);
                }
                for (k, v) in state {
                    set(&mut out.state, &k, v);
                }
                for dir in text(2).lines().map(str::trim).filter(|l| !l.is_empty()) {
                    self.path.retain(|p| p != dir);
                    self.path.insert(0, dir.to_owned());
                }
            }
        }
        out
    }

    /// The command line of a `run:` step's shell, and its script's
    /// extension.
    fn shell(&mut self, name: Option<&str>) -> (String, &'static str) {
        match name {
            None if self.has("bash") => ("bash -e {0}".into(), ".sh"),
            None | Some("sh") => ("sh -e {0}".into(), ".sh"),
            Some("bash") => ("bash --noprofile --norc -eo pipefail {0}".into(), ".sh"),
            Some("python") => ("python {0}".into(), ".py"),
            Some("pwsh" | "powershell") => ("pwsh -command \". {0}\"".into(), ".ps1"),
            Some(custom) if custom.contains("{0}") => (custom.to_owned(), ""),
            Some(custom) => (format!("{custom} {{0}}"), ""),
        }
    }

    /// `defaults.run.<key>` of the job, else of the workflow.
    fn default_run(&self, key: &str) -> Option<&Value> {
        [self.spec, &self.wf.doc].into_iter().find_map(|v| {
            v.get("defaults")
                .and_then(|d| d.get("run"))
                .and_then(|r| r.get(key))
        })
    }

    /// The steps `steps`, one after another, in `frame`.
    fn steps(&mut self, steps: &[Value], frame: &mut Frame) {
        for step in steps {
            self.step(step, frame);
        }
    }

    fn step(&mut self, step: &Value, frame: &mut Frame) {
        let indent = "  ".repeat(frame.depth);
        let id = step.get("id").map(Value::text).unwrap_or_default();
        let started = Instant::now();
        // The step's environment: the job's, the calling action step's,
        // its own.
        let mut env = self.env.clone();
        for (k, v) in &frame.env {
            set(&mut env, k, v.clone());
        }
        let result: Result<Option<Outcome>, String> = (|| {
            for (k, v) in step.get("env").map_or(&[][..], Value::entries) {
                let value = expr::interpolate(&v.text(), &self.ctx(frame, &env))?;
                set(&mut env, k, value);
            }
            let name = match (step.get("name"), step.get("uses"), step.get("run")) {
                (Some(n), _, _) => expr::interpolate(&n.text(), &self.ctx(frame, &env))?,
                (None, Some(u), _) => u.text(),
                (None, None, Some(r)) => {
                    format!("Run {}", r.text().lines().next().unwrap_or("").trim())
                }
                _ => return Err("a step with neither `run:` nor `uses:`".into()),
            };
            let condition = step
                .get("if")
                .map_or_else(|| "success()".into(), Value::text);
            if !expr::condition(&condition, &self.ctx(frame, &env))? {
                self.log.line(&format!("{indent}  - {name}: skipped"));
                return Ok(None);
            }
            self.log.line(&format!("{indent}  * {name}"));
            let timeout = match step.get("timeout-minutes") {
                Some(t) => {
                    let minutes = expr::evaluate(&t.text(), &self.ctx(frame, &env))?;
                    match minutes {
                        Value::Num(m) if m > 0.0 => Some(Duration::from_secs_f64(m * 60.0)),
                        Value::Str(s) => s
                            .trim()
                            .parse::<f64>()
                            .ok()
                            .filter(|m| *m > 0.0)
                            .map(|m| Duration::from_secs_f64(m * 60.0)),
                        _ => None,
                    }
                }
                None => None,
            };
            if let Some(uses) = step.get("uses") {
                let uses = expr::interpolate(&uses.text(), &self.ctx(frame, &env))?;
                let mut with = Vec::new();
                for (k, v) in step.get("with").map_or(&[][..], Value::entries) {
                    with.push((
                        k.clone(),
                        expr::interpolate(&v.text(), &self.ctx(frame, &env))?,
                    ));
                }
                return Ok(Some(self.action(&uses, &with, &env, frame, timeout)));
            }
            let script = step.get("run").map(Value::text).unwrap_or_default();
            let script = expr::interpolate(&script, &self.ctx(frame, &env))?;
            let shell = match step.get("shell").or_else(|| self.default_run("shell")) {
                Some(s) => Some(expr::interpolate(&s.text(), &self.ctx(frame, &env))?),
                None => None,
            };
            let dir = match step
                .get("working-directory")
                .or_else(|| self.default_run("working-directory"))
            {
                Some(d) => expr::interpolate(&d.text(), &self.ctx(frame, &env))?,
                None => String::new(),
            };
            let cwd = if dir.starts_with('/') {
                dir
            } else if dir.is_empty() {
                self.workspace.clone()
            } else {
                format!("{}/{dir}", self.workspace)
            };
            let (command, ext) = self.shell(shell.as_deref());
            Ok(Some(self.invoke(&Invocation {
                command,
                script: Some((ext, &script)),
                env: &env,
                cwd: &cwd,
                timeout,
                depth: frame.depth,
            })))
        })();

        let outcome = match result {
            Ok(None) => {
                if !id.is_empty() {
                    frame.steps.set(&id, step_record(&[], "skipped", "skipped"));
                }
                return;
            }
            Ok(Some(o)) => o,
            Err(e) => Outcome::failed(e),
        };
        let seconds = started.elapsed().as_secs_f64();
        let tolerated = outcome.failure.is_some()
            && step
                .get("continue-on-error")
                .map(|c| expr::evaluate(&c.text(), &self.ctx(frame, &env)))
                .is_some_and(|v| v.is_ok_and(|v| v.truthy() && v != Value::Str("false".into())));
        let (result, conclusion) = match (&outcome.failure, tolerated) {
            (None, _) => ("success", "success"),
            (Some(_), true) => ("failure", "success"),
            (Some(_), false) => ("failure", "failure"),
        };
        match &outcome.failure {
            None => self.log.line(&format!("{indent}    ok ({seconds:.1}s)")),
            Some(why) => self.log.line(&format!(
                "{indent}    FAILED: {why} ({seconds:.1}s){}",
                if tolerated {
                    ", continuing (continue-on-error)"
                } else {
                    ""
                }
            )),
        }
        if !id.is_empty() {
            frame
                .steps
                .set(&id, step_record(&outcome.outputs, result, conclusion));
        }
        if conclusion == "failure" && frame.status == Status::Success {
            frame.status = Status::Failure;
        }
    }

    /// A `uses:` step.
    fn action(
        &mut self,
        uses: &str,
        with: &[(String, String)],
        env: &[(String, String)],
        frame: &mut Frame,
        timeout: Option<Duration>,
    ) -> Outcome {
        let reference = match parse_uses(uses) {
            Ok(r) => r,
            Err(e) => return Outcome::failed(e),
        };
        let dir = match &reference {
            Uses::Local(path) if path.is_empty() => self.workspace.clone(),
            Uses::Local(path) => format!("{}/{path}", self.workspace),
            Uses::Remote {
                owner,
                repo,
                path,
                git_ref,
            } => {
                let name = format!(
                    "{}/{}",
                    owner.to_ascii_lowercase(),
                    repo.to_ascii_lowercase()
                );
                let full = if path.is_empty() {
                    name.clone()
                } else {
                    format!("{name}/{path}")
                };
                if name == "actions/checkout" {
                    return self.checkout(with);
                }
                if SERVICE_ACTIONS.contains(&full.as_str()) {
                    self.log.line(&format!(
                        "    notice: {full} needs GitHub's own services: passed over"
                    ));
                    return Outcome::default();
                }
                let root = format!("{ACTIONS}/{owner}/{repo}/{}", ref_component(git_ref));
                if !self.unpacked.contains(&root) {
                    let refresh = self.opts.pull == Some(crate::oci::PullPolicy::Always);
                    let unpack = action_tarball(owner, repo, git_ref, refresh).and_then(|tar| {
                        self.vm.sh(
                            "mkdir -p \"$1\" && tar -xzof - -C \"$1\" --strip-components=1",
                            &[&root],
                            Some(&tar),
                        )
                    });
                    if let Err(e) = unpack {
                        return Outcome::failed(format!("{uses}: {e}"));
                    }
                    self.unpacked.push(root.clone());
                }
                if path.is_empty() {
                    root
                } else {
                    format!("{root}/{path}")
                }
            }
        };
        let yml = format!("{dir}/action.yml");
        let yaml = format!("{dir}/action.yaml");
        let meta = match self.vm.read_files(&[&yml, &yaml]) {
            Ok(files) => files.into_iter().find(|f| !f.is_empty()),
            Err(e) => return Outcome::failed(e),
        };
        let Some(meta) = meta else {
            return Outcome::failed(format!("{uses}: no action.yml in {dir}"));
        };
        let meta = match yaml::parse(&String::from_utf8_lossy(&meta)) {
            Ok(m) => m,
            Err(e) => return Outcome::failed(format!("{uses}: action.yml: {e}")),
        };

        // The action's inputs: what it declares, with its defaults, and
        // what `with:` gives.
        let mut inputs: Vec<(String, String)> = Vec::new();
        for (name, spec) in meta.get("inputs").map_or(&[][..], Value::entries) {
            if let Some(default) = spec.get("default") {
                let scope_frame = Frame {
                    inputs: frame.inputs.clone(),
                    steps: Value::Map(Vec::new()),
                    action_path: dir.clone(),
                    env: Vec::new(),
                    status: frame.status,
                    depth: frame.depth,
                };
                match expr::interpolate(&default.text(), &self.ctx(&scope_frame, env)) {
                    Ok(v) => set(&mut inputs, name, v),
                    Err(e) => return Outcome::failed(format!("{uses}: input {name}: {e}")),
                }
            }
        }
        for (k, v) in with {
            let name = inputs
                .iter()
                .map(|(n, _)| n.clone())
                .find(|n| n.eq_ignore_ascii_case(k))
                .unwrap_or_else(|| k.clone());
            set(&mut inputs, &name, v.clone());
        }
        let runs = meta.get("runs").cloned().unwrap_or_default();
        let using = runs.get("using").map(Value::text).unwrap_or_default();
        if using == "composite" {
            if frame.depth >= 9 {
                return Outcome::failed("composite actions nested too deep");
            }
            let mut inner = Frame {
                inputs: pairs_value(&inputs),
                steps: Value::Map(Vec::new()),
                action_path: dir,
                // What the calling step's `env:` gave beyond the job's own.
                env: env
                    .iter()
                    .filter(|(k, v)| {
                        self.env
                            .iter()
                            .find(|(j, _)| j == k)
                            .is_none_or(|(_, job)| job != v)
                    })
                    .cloned()
                    .collect(),
                status: Status::Success,
                depth: frame.depth + 1,
            };
            let steps = runs.get("steps").map_or(&[][..], Value::items).to_vec();
            self.steps(&steps, &mut inner);
            let mut out = Outcome::default();
            let merged: Vec<(String, String)> = {
                let mut e = self.env.clone();
                for (k, v) in &inner.env {
                    set(&mut e, k, v.clone());
                }
                e
            };
            for (name, spec) in meta.get("outputs").map_or(&[][..], Value::entries) {
                let value = spec.get("value").map(Value::text).unwrap_or_default();
                match expr::interpolate(&value, &self.ctx(&inner, &merged)) {
                    Ok(v) => out.outputs.push((name.clone(), v)),
                    Err(e) => {
                        out.failure.get_or_insert(format!("output {name}: {e}"));
                    }
                }
            }
            if inner.status == Status::Failure {
                out.failure
                    .get_or_insert("a step of the action failed".into());
            }
            return out;
        }
        if !using.starts_with("node") {
            return Outcome::failed(format!(
                "{uses}: actions that run with `{using}` are not supported"
            ));
        }
        if !self.has("node") {
            return Outcome::failed(format!(
                "{uses}: the action runs with node, and the job's image has none"
            ));
        }
        let mut env = env.to_vec();
        for (name, value) in &inputs {
            let key = format!("INPUT_{}", name.replace(' ', "_").to_ascii_uppercase());
            set(&mut env, &key, value.clone());
        }
        set(&mut env, "GITHUB_ACTION_PATH", dir.clone());
        let entry = |key: &str| {
            runs.get(key)
                .map(Value::text)
                .filter(|e| !e.is_empty())
                .map(|e| format!("node {}", quote(&format!("{dir}/{e}"))))
        };
        let cwd = self.workspace.clone();
        let mut state: Vec<(String, String)> = Vec::new();
        let mut out = Outcome::default();
        for phase in ["pre", "main"] {
            let Some(command) = entry(phase) else {
                continue;
            };
            let mut phase_env = env.clone();
            for (k, v) in &state {
                set(&mut phase_env, &format!("STATE_{k}"), v.clone());
            }
            let result = self.invoke(&Invocation {
                command,
                script: None,
                env: &phase_env,
                cwd: &cwd,
                timeout,
                depth: frame.depth,
            });
            for (k, v) in result.state {
                set(&mut state, &k, v);
            }
            out.outputs.extend(result.outputs);
            if result.failure.is_some() {
                out.failure = result.failure;
                break;
            }
        }
        if let Some(command) = entry("post") {
            for (k, v) in &state {
                set(&mut env, &format!("STATE_{k}"), v.clone());
            }
            self.posts.push(Post {
                name: format!("Post {uses}"),
                command,
                condition: runs
                    .get("post-if")
                    .map_or_else(|| "always()".into(), Value::text),
                env,
            });
        }
        out
    }

    /// `actions/checkout`: the repository's working tree, copied from its
    /// read-only share into the workspace (or `path:` in it).
    fn checkout(&mut self, with: &[(String, String)]) -> Outcome {
        let input = |name: &str| {
            with.iter()
                .find(|(k, _)| k.eq_ignore_ascii_case(name))
                .map(|(_, v)| v.as_str())
                .filter(|v| !v.is_empty())
        };
        let own = self
            .github
            .get("repository")
            .map(Value::text)
            .unwrap_or_default();
        if let Some(other) = input("repository").filter(|r| !r.eq_ignore_ascii_case(&own)) {
            return Outcome::failed(format!(
                "actions/checkout: only this repository can be checked out, not {other}"
            ));
        }
        if let Some(r) = input("ref") {
            self.log.line(&format!(
                "    notice: ref {r} is not checked out: the files are the working tree's"
            ));
        }
        let dest = match input("path") {
            Some(p) if p.split('/').any(|c| c == "..") => {
                return Outcome::failed("actions/checkout: path leaves the workspace");
            }
            Some(p) => format!("{}/{}", self.workspace, p.trim_matches('/')),
            None => self.workspace.clone(),
        };
        match self.vm.sh(
            "mkdir -p \"$2\" && cp -a \"$1\"/. \"$2\"/",
            &[SOURCE, &dest],
            None,
        ) {
            Ok(_) => Outcome::default(),
            Err(e) => Outcome::failed(format!("actions/checkout: {e}")),
        }
    }

    /// The `post:` steps of the actions that ran, the last first.
    fn run_posts(&mut self, frame: &mut Frame) {
        while let Some(post) = self.posts.pop() {
            let held = expr::condition(&post.condition, &self.ctx(frame, &post.env));
            if !held.unwrap_or(false) {
                continue;
            }
            self.log.line(&format!("  * {}", post.name));
            let cwd = self.workspace.clone();
            let out = self.invoke(&Invocation {
                command: post.command,
                script: None,
                env: &post.env,
                cwd: &cwd,
                timeout: None,
                depth: 0,
            });
            match out.failure {
                None => self.log.line("    ok"),
                Some(why) => {
                    self.log.line(&format!("    FAILED: {why}"));
                    if frame.status == Status::Success {
                        frame.status = Status::Failure;
                    }
                }
            }
        }
    }
}

fn step_record(outputs: &[(String, String)], outcome: &str, conclusion: &str) -> Value {
    Value::Map(vec![
        ("outputs".into(), pairs_value(outputs)),
        ("outcome".into(), Value::Str(outcome.into())),
        ("conclusion".into(), Value::Str(conclusion.into())),
    ])
}

/// What a finished job leaves for the ones that need it.
#[derive(Debug, Clone)]
struct JobResult {
    status: Status,
    outputs: Vec<(String, String)>,
}

/// A scope with no job running: a job's `if:`, its matrix, its `runs-on:`.
struct Plain {
    contexts: Value,
    status: Status,
}

impl Scope for Plain {
    fn context(&self, name: &str) -> Option<&Value> {
        self.contexts.get(name)
    }
    fn status(&self, function: &str) -> bool {
        match function {
            "always" => true,
            "success" => self.status == Status::Success,
            "failure" => self.status == Status::Failure,
            "cancelled" => self.status == Status::Cancelled,
            _ => false,
        }
    }
    fn hash_files(&self, _: &[String]) -> Result<String, String> {
        Err("hashFiles is for steps".into())
    }
}

/// The run of one invocation: its workflows' jobs, in order.
struct Run<'a, 'l> {
    opts: &'a Options,
    log: Log<'l>,
    repo: RepoInfo,
    scratch: Scratch,
    /// The staged copy of the repository, once a job needed it.
    source: Option<PathBuf>,
    reports: Vec<JobReport>,
    started: usize,
}

/// Run the workflows `opts` names, writing the log to `out`.
///
/// # Errors
/// What kept anything from running: no workflow, a bad workflow file.
pub fn run(opts: &Options, out: &mut dyn Write) -> Result<Vec<JobReport>, String> {
    let workflows = opts.load()?;
    if workflows.is_empty() {
        return Err(format!("no workflow runs on `{}`", opts.event));
    }
    let mut masks = Masks::default();
    for (_, secret) in &opts.secrets {
        masks.add(secret);
    }
    let mut run = Run {
        opts,
        log: Log { out, masks },
        repo: RepoInfo::read(&opts.repo),
        scratch: Scratch::new(opts.scratch.as_deref())?,
        source: None,
        reports: Vec::new(),
        started: 0,
    };
    let mut found = opts.jobs.is_empty();
    for wf in &workflows {
        // A job asked for by name is run in the workflows that have it.
        let selected: Vec<String> = opts
            .jobs
            .iter()
            .filter(|j| wf.job(j).is_some())
            .cloned()
            .collect();
        if !opts.jobs.is_empty() && selected.is_empty() {
            continue;
        }
        found = true;
        run.workflow(wf, &selected)?;
    }
    if !found {
        return Err(format!(
            "no workflow has a job named {}",
            opts.jobs.join(", ")
        ));
    }
    Ok(run.reports)
}

impl Run<'_, '_> {
    fn workflow(&mut self, wf: &Workflow, selected: &[String]) -> Result<(), String> {
        let order = wf.order(selected)?;
        self.log
            .line(&format!("workflow {} ({})", wf.name, wf.path.display()));
        let mut results: Vec<(String, JobResult)> = Vec::new();
        for id in &order {
            let result = self.job(wf, id, &results);
            results.push((id.clone(), result));
        }
        Ok(())
    }

    fn github(&self, wf: &Workflow, job: &str, workspace: &str) -> Value {
        let r = &self.repo;
        let (ref_name, ref_type) = match r.git_ref.strip_prefix("refs/tags/") {
            Some(tag) => (tag.to_owned(), "tag"),
            None => (
                r.git_ref
                    .strip_prefix("refs/heads/")
                    .unwrap_or(&r.git_ref)
                    .to_owned(),
                "branch",
            ),
        };
        let actor = std::env::var("USER").unwrap_or_else(|_| "nixvm".into());
        let token = self
            .opts
            .secrets
            .iter()
            .find(|(k, _)| k == "GITHUB_TOKEN")
            .map_or("", |(_, v)| v.as_str());
        let repository = format!("{}/{}", r.owner, r.name);
        let mut github = Value::from_pairs([
            ("workflow", wf.name.as_str()),
            ("job", job),
            ("event_name", self.opts.event.as_str()),
            ("repository", repository.as_str()),
            ("repository_owner", r.owner.as_str()),
            ("sha", r.sha.as_str()),
            ("ref", r.git_ref.as_str()),
            ("ref_name", ref_name.as_str()),
            ("ref_type", ref_type),
            ("head_ref", ""),
            ("base_ref", ""),
            ("actor", actor.as_str()),
            ("triggering_actor", actor.as_str()),
            ("run_id", "1"),
            ("run_number", "1"),
            ("run_attempt", "1"),
            ("retention_days", "0"),
            ("server_url", "https://github.com"),
            ("api_url", "https://api.github.com"),
            ("graphql_url", "https://api.github.com/graphql"),
            ("workspace", workspace),
            ("action", ""),
            ("action_path", ""),
            ("token", token),
            ("event_path", &format!("{TEMP}/_github_workflow/event.json")),
        ]);
        github.set("event", self.opts.payload.clone());
        github
    }

    /// The contexts a job has before it runs.
    fn job_contexts(
        &self,
        wf: &Workflow,
        id: &str,
        needs: &Value,
        matrix: &Value,
        strategy: &Value,
    ) -> Vec<(String, Value)> {
        // An input the event gives none for has its declared default.
        let mut inputs: Vec<(String, String)> = Vec::new();
        let declared = wf
            .doc
            .get("on")
            .and_then(|on| on.get(&self.opts.event))
            .and_then(|e| e.get("inputs"));
        for (name, spec) in declared.map_or(&[][..], Value::entries) {
            if let Some(d) = spec.get("default") {
                inputs.push((name.clone(), d.text()));
            }
        }
        for (k, v) in &self.opts.inputs {
            set(&mut inputs, k, v.clone());
        }
        vec![
            ("github".into(), self.github(wf, id, "")),
            ("needs".into(), needs.clone()),
            ("matrix".into(), matrix.clone()),
            ("strategy".into(), strategy.clone()),
            ("vars".into(), pairs_value(&self.opts.vars)),
            ("secrets".into(), pairs_value(&self.opts.secrets)),
            ("inputs".into(), pairs_value(&inputs)),
            ("env".into(), Value::Map(Vec::new())),
        ]
    }

    fn report(&mut self, wf: &Workflow, job: &str, status: Status, started: Instant) {
        self.reports.push(JobReport {
            workflow: wf.name.clone(),
            job: job.to_owned(),
            status,
            time: started.elapsed(),
        });
    }

    fn job(&mut self, wf: &Workflow, id: &str, results: &[(String, JobResult)]) -> JobResult {
        let started = Instant::now();
        let spec = wf.job(id).cloned().unwrap_or_default();
        let needed = workflow::needs(&spec);
        let needs = Value::Map(
            needed
                .iter()
                .filter_map(|n| results.iter().find(|(id, _)| id == n))
                .map(|(n, r)| {
                    (
                        n.clone(),
                        Value::Map(vec![
                            ("result".into(), Value::Str(r.status.name().into())),
                            ("outputs".into(), pairs_value(&r.outputs)),
                        ]),
                    )
                })
                .collect(),
        );
        let needs_status = needed
            .iter()
            .filter_map(|n| results.iter().find(|(id, _)| id == n))
            .map(|(_, r)| r.status)
            .fold(Status::Success, |all, s| match (all, s) {
                (Status::Failure, _) | (_, Status::Failure) => Status::Failure,
                (Status::Cancelled, _) | (_, Status::Cancelled) => Status::Cancelled,
                (Status::Skipped, _) | (_, Status::Skipped) => Status::Skipped,
                _ => Status::Success,
            });
        let fail = |run: &mut Self, why: &str| {
            run.log.line(&format!("job {id}: FAILED: {why}"));
            run.report(wf, id, Status::Failure, started);
            JobResult {
                status: Status::Failure,
                outputs: Vec::new(),
            }
        };
        let plain = |contexts: Vec<(String, Value)>| Plain {
            contexts: Value::Map(contexts),
            status: needs_status,
        };
        let base = self.job_contexts(wf, id, &needs, &Value::Null, &Value::Null);
        let condition = spec
            .get("if")
            .map_or_else(|| "success()".into(), Value::text);
        match expr::condition(&condition, &plain(base.clone())) {
            Ok(true) => {}
            Ok(false) => {
                self.log.line(&format!("job {id}: skipped"));
                self.report(wf, id, Status::Skipped, started);
                return JobResult {
                    status: Status::Skipped,
                    outputs: Vec::new(),
                };
            }
            Err(e) => return fail(self, &format!("if: {e}")),
        }
        if spec.get("uses").is_some() {
            return fail(
                self,
                "jobs that call a reusable workflow (`uses:`) are not supported",
            );
        }
        let strategy = spec.get("strategy").cloned().unwrap_or_default();
        let matrix = match strategy
            .get("matrix")
            .map(|m| expr::evaluate_all(m, &plain(base.clone())))
            .transpose()
        {
            Ok(m) => m.unwrap_or_default(),
            Err(e) => return fail(self, &format!("strategy.matrix: {e}")),
        };
        let mut combos = match workflow::combinations(&matrix) {
            Ok(c) => c,
            Err(e) => return fail(self, &e),
        };
        combos.retain(|c| {
            self.opts
                .matrix
                .iter()
                .all(|(k, v)| c.get(k).is_none_or(|have| have.text() == *v))
        });
        let fail_fast = strategy
            .get("fail-fast")
            .is_none_or(|f| f.truthy() && f.text() != "false");
        let total = combos.len();
        let mut status = if total == 0 {
            Status::Skipped
        } else {
            Status::Success
        };
        let mut outputs: Vec<(String, String)> = Vec::new();
        for (index, combo) in combos.iter().enumerate() {
            let label = if combo.is_null() {
                id.to_owned()
            } else {
                let values: Vec<String> = combo
                    .entries()
                    .iter()
                    .map(|(_, v)| match v {
                        Value::Seq(_) | Value::Map(_) => v.to_json().replace('\n', ""),
                        v => v.text(),
                    })
                    .collect();
                format!("{id} ({})", values.join(", "))
            };
            let began = Instant::now();
            if status == Status::Failure && fail_fast {
                self.log
                    .line(&format!("job {label}: cancelled (fail-fast)"));
                self.report(wf, &label, Status::Cancelled, began);
                continue;
            }
            let strategy_ctx = Value::Map(vec![
                ("fail-fast".into(), Value::Bool(fail_fast)),
                (
                    "job-index".into(),
                    Value::Num(f64::from(u32::try_from(index).unwrap_or(u32::MAX))),
                ),
                (
                    "job-total".into(),
                    Value::Num(f64::from(u32::try_from(total).unwrap_or(u32::MAX))),
                ),
                ("max-parallel".into(), Value::Num(1.0)),
            ]);
            let contexts = self.job_contexts(wf, id, &needs, combo, &strategy_ctx);
            let result = self.instance(wf, id, &spec, &label, contexts);
            let (one, outs) = match result {
                Ok(r) => r,
                Err(why) => {
                    self.log.line(&format!("job {label}: FAILED: {why}"));
                    (Status::Failure, Vec::new())
                }
            };
            if one != Status::Skipped {
                self.log.line(&format!(
                    "job {label}: {} ({:.1}s)",
                    one.name(),
                    began.elapsed().as_secs_f64()
                ));
            }
            self.report(wf, &label, one, began);
            for (k, v) in outs {
                if !v.is_empty() || !outputs.iter().any(|(o, _)| *o == k) {
                    set(&mut outputs, &k, v);
                }
            }
            let tolerated = spec
                .get("continue-on-error")
                .map(|c| {
                    expr::evaluate(
                        &c.text(),
                        &plain(self.job_contexts(wf, id, &needs, combo, &strategy_ctx)),
                    )
                })
                .is_some_and(|v| v.is_ok_and(|v| v.truthy() && v.text() != "false"));
            if one == Status::Failure && !tolerated {
                status = Status::Failure;
            }
        }
        if total == 0 {
            self.log
                .line(&format!("job {id}: skipped (no matrix combination)"));
            self.report(wf, id, Status::Skipped, started);
        }
        JobResult { status, outputs }
    }

    /// The image a job's `runs-on:` (or `container:`) starts.
    fn image(&self, spec: &Value, scope: &Plain) -> Result<Option<String>, String> {
        if let Some(container) = spec.get("container") {
            let image = match container {
                Value::Str(s) => s.clone(),
                c => c.get("image").map(Value::text).unwrap_or_default(),
            };
            let image = expr::interpolate(&image, scope)?;
            if !image.is_empty() {
                return Ok(Some(
                    image.strip_prefix("docker://").unwrap_or(&image).to_owned(),
                ));
            }
        }
        let runs_on = spec.get("runs-on").cloned().unwrap_or_default();
        let runs_on = expr::evaluate_all(&runs_on, scope)?;
        let labels: Vec<String> = match &runs_on {
            Value::Seq(items) => items.iter().map(Value::text).collect(),
            Value::Map(_) => match runs_on.get("labels") {
                Some(Value::Seq(items)) => items.iter().map(Value::text).collect(),
                Some(l) => vec![l.text()],
                None => Vec::new(),
            },
            v => vec![v.text()],
        };
        for label in &labels {
            if let Some((_, image)) = self
                .opts
                .platforms
                .iter()
                .find(|(l, _)| l.eq_ignore_ascii_case(label))
            {
                return Ok(Some(image.clone()));
            }
        }
        let all = labels.join(", ");
        let lower = all.to_ascii_lowercase();
        if lower.contains("macos") || lower.contains("windows") {
            return Ok(None);
        }
        if let Some(image) = &self.opts.image {
            return Ok(Some(image.clone()));
        }
        for label in &labels {
            if let Some((_, image)) = PLATFORMS
                .iter()
                .find(|(l, _)| l.eq_ignore_ascii_case(label))
            {
                return Ok(Some((*image).to_owned()));
            }
        }
        Err(format!(
            "no image for runs-on `{all}`: give one with -P {}=IMAGE",
            labels.first().map_or("LABEL", String::as_str)
        ))
    }

    /// Run one combination of a job in a VM of its own.
    fn instance(
        &mut self,
        wf: &Workflow,
        id: &str,
        spec: &Value,
        label: &str,
        mut contexts: Vec<(String, Value)>,
    ) -> Result<(Status, Vec<(String, String)>), String> {
        let scope = |contexts: &[(String, Value)]| Plain {
            contexts: Value::Map(contexts.to_vec()),
            status: Status::Success,
        };
        if spec
            .get("services")
            .is_some_and(|s| !s.entries().is_empty())
        {
            return Err("`services:` are not supported".into());
        }
        let Some(image) = self.image(spec, &scope(&contexts))? else {
            self.log.line(&format!(
                "job {label}: skipped (its runs-on is not Linux: no image to run it in)"
            ));
            return Ok((Status::Skipped, Vec::new()));
        };
        self.log.line(&format!("job {label} (image {image})"));

        let workspace = format!("{WORK}/{name}/{name}", name = self.repo.name);
        // The job's environment: `--env`, then the workflow's and the
        // job's `env:`, each seeing what came before it.
        let mut env = self.opts.env.clone();
        let container_env = spec.get("container").and_then(|c| c.get("env"));
        for layer in [wf.doc.get("env"), spec.get("env"), container_env]
            .into_iter()
            .flatten()
        {
            for (k, v) in layer.entries() {
                if let Some(slot) = contexts.iter_mut().find(|(n, _)| n == "env") {
                    slot.1 = pairs_value(&env);
                }
                let value = expr::interpolate(&v.text(), &scope(&contexts))?;
                set(&mut env, k, value);
            }
        }
        contexts.retain(|(n, _)| n != "env" && n != "github" && n != "inputs");
        let github = self.github(wf, id, &workspace);
        let inputs = self
            .job_contexts(wf, id, &Value::Null, &Value::Null, &Value::Null)
            .into_iter()
            .find(|(n, _)| n == "inputs")
            .map(|(_, v)| v)
            .unwrap_or_default();

        // The repository's files, staged once for every job of the run.
        if self.source.is_none() {
            let dir = self.scratch.0.join("source");
            if let Some(note) = source::stage(&self.opts.repo, &dir)? {
                self.log.line(&format!("  notice: {note}"));
            }
            self.source = Some(dir);
        }
        self.started += 1;
        let work = self.scratch.0.join(format!("work-{}", self.started));
        std::fs::create_dir_all(&work).map_err(|e| format!("{}: {e}", work.display()))?;

        let arch = if cfg!(target_arch = "aarch64") {
            "ARM64"
        } else {
            "X64"
        };
        let mut builder = Sandbox::builder()
            .image(image)
            .no_work_dir()
            .bind(&work, WORK)
            .bind_ro(self.source.as_ref().unwrap_or(&work), SOURCE)
            .cwd("/")
            .network(self.opts.network.clone().unwrap_or(Network::Host));
        // As many CPUs as a hosted runner has, where the host has them.
        let cpus = self
            .opts
            .cpus
            .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get().min(4)));
        builder = builder.ncpus(cpus);
        if let Some(m) = self.opts.mem {
            builder = builder.mem_bytes(m);
        }
        if let Some(p) = self.opts.pull {
            builder = builder.pull_policy(p);
        }
        if let Some(minutes) = spec
            .get("timeout-minutes")
            .and_then(|t| t.text().parse::<f64>().ok())
            && minutes > 0.0
        {
            builder = builder.wall_time(Duration::from_secs_f64(minutes * 60.0));
        }
        let vm = Vm::start(builder)?;
        let event = self.opts.payload.to_json();
        vm.sh(
            "mkdir -p \"$1\" \"$2\" \"$3\" \"$4/_github_workflow\" \"$5\" \"$6\" && cat > \"$4/_github_workflow/event.json\"",
            &[&workspace, FILE_COMMANDS, SCRIPTS, TEMP, ACTIONS, TOOL_CACHE],
            Some(event.as_bytes()),
        )
        .map_err(|e| format!("preparing the VM: {e}"))?;

        let text = |key: &str| github.get(key).map(Value::text).unwrap_or_default();
        let mut base_env: Vec<(String, String)> = [
            ("CI", "true".to_owned()),
            ("GITHUB_ACTIONS", "true".to_owned()),
            ("NIXVM_ACTIONS", "true".to_owned()),
            ("GITHUB_WORKFLOW", text("workflow")),
            ("GITHUB_JOB", text("job")),
            ("GITHUB_EVENT_NAME", text("event_name")),
            ("GITHUB_EVENT_PATH", text("event_path")),
            ("GITHUB_REPOSITORY", text("repository")),
            ("GITHUB_REPOSITORY_OWNER", text("repository_owner")),
            ("GITHUB_SHA", text("sha")),
            ("GITHUB_REF", text("ref")),
            ("GITHUB_REF_NAME", text("ref_name")),
            ("GITHUB_REF_TYPE", text("ref_type")),
            ("GITHUB_HEAD_REF", String::new()),
            ("GITHUB_BASE_REF", String::new()),
            ("GITHUB_ACTOR", text("actor")),
            ("GITHUB_TRIGGERING_ACTOR", text("actor")),
            ("GITHUB_RUN_ID", "1".to_owned()),
            ("GITHUB_RUN_NUMBER", "1".to_owned()),
            ("GITHUB_RUN_ATTEMPT", "1".to_owned()),
            ("GITHUB_RETENTION_DAYS", "0".to_owned()),
            ("GITHUB_SERVER_URL", text("server_url")),
            ("GITHUB_API_URL", text("api_url")),
            ("GITHUB_GRAPHQL_URL", text("graphql_url")),
            ("GITHUB_WORKSPACE", workspace.clone()),
            ("RUNNER_OS", "Linux".to_owned()),
            ("RUNNER_ARCH", arch.to_owned()),
            ("RUNNER_NAME", "nixvm".to_owned()),
            ("RUNNER_ENVIRONMENT", "self-hosted".to_owned()),
            ("RUNNER_TEMP", TEMP.to_owned()),
            ("RUNNER_TOOL_CACHE", TOOL_CACHE.to_owned()),
            ("RUNNER_WORKSPACE", format!("{WORK}/{}", self.repo.name)),
            // The checkout's files belong to whoever runs nixvm, git runs
            // as the image's user: `actions/checkout` says the same.
            ("GIT_CONFIG_COUNT", "1".to_owned()),
            ("GIT_CONFIG_KEY_0", "safe.directory".to_owned()),
            ("GIT_CONFIG_VALUE_0", "*".to_owned()),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_owned(), v))
        .collect();
        base_env.retain(|(k, _)| !env.iter().any(|(e, _)| e == k));

        let runner = Value::from_pairs([
            ("os", "Linux"),
            ("arch", arch),
            ("name", "nixvm"),
            ("environment", "self-hosted"),
            ("temp", TEMP),
            ("tool_cache", TOOL_CACHE),
            ("debug", ""),
        ]);
        contexts.push(("runner".into(), runner));
        let mut frame = Frame {
            inputs,
            steps: Value::Map(Vec::new()),
            action_path: String::new(),
            env: Vec::new(),
            status: Status::Success,
            depth: 0,
        };
        let steps = spec.get("steps").map_or(&[][..], Value::items);
        let mut job = Job {
            opts: self.opts,
            wf,
            spec,
            vm,
            log: &mut self.log,
            github,
            fixed: contexts,
            workspace,
            env,
            base_env,
            path: Vec::new(),
            posts: Vec::new(),
            counter: 0,
            bash: None,
            node: None,
            unpacked: Vec::new(),
        };
        job.steps(steps, &mut frame);
        job.run_posts(&mut frame);

        // The job's `outputs:`, from what its steps left.
        let mut outputs = Vec::new();
        for (name, value) in spec.get("outputs").map_or(&[][..], Value::entries) {
            match expr::interpolate(&value.text(), &job.ctx(&frame, &job.env)) {
                Ok(v) => outputs.push((name.clone(), v)),
                Err(e) => job.log.line(&format!("  output {name}: {e}")),
            }
        }
        let outcome = job.vm.stop();
        if let Some(outcome) = outcome {
            if let Some(limit) = outcome.limit {
                self.log
                    .line(&format!("  the VM was stopped by a limit: {limit:?}"));
                frame.status = Status::Failure;
            }
            if !outcome.unsupported.is_empty() {
                let list: Vec<String> = outcome
                    .unsupported
                    .iter()
                    .map(ToString::to_string)
                    .collect();
                self.log.line(&format!(
                    "  notice: nixvm lacks what the job asked for: {}",
                    list.join(", ")
                ));
            }
        }
        let _ = std::fs::remove_dir_all(&work);
        Ok((frame.status, outputs))
    }
}

/// Write what `opts` would run: the workflows, their jobs, the images.
///
/// # Errors
/// As [`run`].
pub fn list(opts: &Options, out: &mut dyn Write) -> Result<(), String> {
    let all = if opts.workflows.is_empty() {
        workflow::discover(&opts.repo)
            .iter()
            .map(|p| Workflow::load(p))
            .collect::<Result<Vec<_>, _>>()?
    } else {
        opts.load()?
    };
    if all.is_empty() {
        return Err(format!(
            "no workflows in {}",
            opts.repo.join(".github/workflows").display()
        ));
    }
    for wf in &all {
        let _ = writeln!(
            out,
            "{} ({}) on: {}",
            wf.name,
            wf.path.display(),
            wf.events().join(", ")
        );
        for id in wf.order(&[])? {
            let spec = wf.job(&id).cloned().unwrap_or_default();
            let runs_on = match spec.get("runs-on") {
                Some(Value::Seq(items)) => {
                    items.iter().map(Value::text).collect::<Vec<_>>().join(", ")
                }
                Some(v) => v.text(),
                None => String::new(),
            };
            let needs = workflow::needs(&spec);
            let matrix = spec.get("strategy").and_then(|s| s.get("matrix"));
            let _ = writeln!(
                out,
                "  {id}  runs-on: {runs_on}{}{}  steps: {}",
                if needs.is_empty() {
                    String::new()
                } else {
                    format!("  needs: {}", needs.join(", "))
                },
                if matrix.is_some() { "  matrix" } else { "" },
                spec.get("steps").map_or(0, |s| s.items().len()),
            );
        }
    }
    Ok(())
}
