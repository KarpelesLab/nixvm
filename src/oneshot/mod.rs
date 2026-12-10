//! One-shot tool runs on untrusted input: `convert` an image, `ffprobe` a
//! video, where the input may be hostile and the tool may be exploited by it.
//!
//! A [`Job`] runs one command in a throwaway AzusaOS root ([`crate::azusa`])
//! that holds nothing of the host's:
//!
//! * the input files' bytes, copied into memory and mounted read-only at
//!   [`IN_DIR`] — the guest never holds a handle on a host file;
//! * an empty in-memory [`OUT_DIR`] for the tool to write into;
//! * no `/work`, no host directory bound anywhere, no network
//!   ([`Network::None`]: loopback inside the VM) unless the job asks for it
//!   ([`Job::network`], for a URL input), a wall-time limit and a memory
//!   ceiling.
//!
//! When the command ends the VM is gone — every process in it, every file it
//! wrote — and what comes back is only what was asked for: the regular file
//! named by [`Job::output`] (and [`Job::also_output`]) in [`OUT_DIR`] (and,
//! with [`Job::frames`], ImageMagick's numbered `stem-N.ext` variants), only
//! if the command succeeded, only up to [`Job::max_output`] bytes. Anything else the guest
//! left there — other names, symlinks, directories, devices — is ignored or,
//! at an expected name, refused ([`Error::Refused`]).
//!
//! [`write_outputs`] (or [`write_outputs_to`], for several outputs) then puts
//! those files next to a host path without following links or silently
//! replacing anything but the named file, and [`args`] turns a `magick`/`ffprobe` command line naming host files into a
//! job — what `nixvm convert` and `nixvm ffprobe` are.
//!
//! ```no_run
//! use nixvm::{azusa, oneshot::Job};
//!
//! let az = azusa::open(&azusa::default_cache_dir())?;
//! let png = std::fs::read("in.png")?;
//! let out = Job::new(["magick", "/in/a.png", "-resize", "50%", "/out/a.jpg"])
//!     .input("a.png", png)
//!     .output("a.jpg")
//!     .run(&az)?;
//! if out.success() {
//!     std::fs::write("a.jpg", &out.files[0].data)?;
//! }
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use std::io::Write;
use std::time::Duration;

use crate::azusa::Azusa;
use crate::fs::{MountFs, NodeKind, ReadOnly, Shared, TmpFs};
use crate::sandbox::{Capture, LimitHit, Network, Sandbox};

pub mod args;
mod output;
mod root;

pub use output::{OutFile, write_outputs, write_outputs_to};

/// Where the inputs are, read-only, in the guest.
pub const IN_DIR: &str = "/in";
/// Where the guest writes its output.
pub const OUT_DIR: &str = "/out";
/// The default wall-time limit ([`Job::timeout`]).
pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(60);
/// The default guest memory ceiling ([`Job::mem_bytes`]): 2 GiB.
pub const DEFAULT_MEM: u64 = 2 << 30;
/// The default cap on the output brought back ([`Job::max_output`]): 1 GiB.
pub const DEFAULT_MAX_OUTPUT: u64 = 1 << 30;

type Sink = Box<dyn Write + Send>;

/// One command, run on given input bytes, its output collected.
pub struct Job {
    command: Vec<String>,
    inputs: Vec<(String, Vec<u8>)>,
    stdin: Option<Vec<u8>>,
    output: Option<String>,
    also: Vec<String>,
    frames: bool,
    network: bool,
    timeout: Duration,
    mem_bytes: u64,
    ncpus: Option<usize>,
    max_output: u64,
    stdout: Option<Sink>,
    stderr: Option<Sink>,
    env: Vec<String>,
}

impl std::fmt::Debug for Job {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Job")
            .field("command", &self.command)
            .field(
                "inputs",
                &self
                    .inputs
                    .iter()
                    .map(|(n, d)| (n, d.len()))
                    .collect::<Vec<_>>(),
            )
            .field("stdin", &self.stdin.as_ref().map(Vec::len))
            .field("output", &self.output)
            .field("also", &self.also)
            .field("frames", &self.frames)
            .field("network", &self.network)
            .field("timeout", &self.timeout)
            .field("mem_bytes", &self.mem_bytes)
            .field("ncpus", &self.ncpus)
            .field("max_output", &self.max_output)
            .finish_non_exhaustive()
    }
}

/// What a [`Job`] did.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Outcome {
    /// The command's exit code as a shell's `$?` reports it.
    pub exit_code: i32,
    /// The signal that killed it, if one did.
    pub signal: Option<i32>,
    /// The limit that ended the run, if one did.
    pub limit: Option<LimitHit>,
    /// Its standard output, unless sent elsewhere ([`Job::stdout`]).
    pub stdout: Vec<u8>,
    /// Its standard error, unless sent elsewhere ([`Job::stderr`]).
    pub stderr: Vec<u8>,
    /// The output files: for each output in turn ([`Job::output`], then
    /// each [`Job::also_output`]), the named file then its frames in order
    /// ([`OutFile::output`] says whose). Empty unless the command succeeded
    /// ([`Outcome::success`]).
    pub files: Vec<OutFile>,
    /// What else was in [`OUT_DIR`], left behind: `(name, why)`.
    pub ignored: Vec<(String, &'static str)>,
}

impl Outcome {
    /// Whether the command exited with status 0 within its limits.
    #[must_use]
    pub fn success(&self) -> bool {
        self.exit_code == 0 && self.signal.is_none() && self.limit.is_none()
    }
}

/// Why a [`Job`] couldn't run or its output can't be had.
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    /// An input or output name that isn't a plain file name, or an input
    /// (or output) given twice.
    BadName(String),
    /// The sandbox failed to run.
    Sandbox(crate::Error),
    /// The AzusaOS root couldn't be made.
    Root(std::io::Error),
    /// The command succeeded but didn't write the named output.
    MissingOutput(String),
    /// An expected output is there as something else than a regular file
    /// (a symlink, a directory, ...): nothing is brought back.
    Refused { name: String, why: &'static str },
    /// The output is larger than [`Job::max_output`].
    TooLarge { limit: u64 },
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BadName(n) => write!(f, "`{n}`: not a usable file name"),
            Self::Sandbox(e) => write!(f, "{e}"),
            Self::Root(e) => write!(f, "the AzusaOS root: {e}"),
            Self::MissingOutput(n) => write!(f, "the command wrote no `{n}`"),
            Self::Refused { name, why } => write!(f, "output `{name}` refused: {why}"),
            Self::TooLarge { limit } => write!(f, "the output is over {limit} bytes"),
        }
    }
}

impl std::error::Error for Error {}

/// Whether `name` is a plain file name: one path component, not `.`/`..`,
/// no NUL.
pub(crate) fn plain_name(name: &str) -> bool {
    !name.is_empty() && name != "." && name != ".." && !name.contains(['/', '\0'])
}

impl Job {
    /// A job running `command` (looked up in the root's `PATH`), with the
    /// default limits, no inputs and no output.
    pub fn new<I, S>(command: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self {
            command: command.into_iter().map(Into::into).collect(),
            inputs: Vec::new(),
            stdin: None,
            output: None,
            also: Vec::new(),
            frames: false,
            network: false,
            timeout: DEFAULT_TIMEOUT,
            mem_bytes: DEFAULT_MEM,
            ncpus: None,
            max_output: DEFAULT_MAX_OUTPUT,
            stdout: None,
            stderr: None,
            env: Vec::new(),
        }
    }

    /// Give the guest `data` as `/in/<name>` (read-only). `name` is a plain
    /// file name.
    #[must_use]
    pub fn input(mut self, name: impl Into<String>, data: Vec<u8>) -> Self {
        self.inputs.push((name.into(), data));
        self
    }

    /// Give the command `data` as its standard input (by default it has
    /// none: an empty one). A tool reads it as a pipe, so formats it must
    /// seek in want an [`input`](Self::input) file instead.
    #[must_use]
    pub fn stdin(mut self, data: Vec<u8>) -> Self {
        self.stdin = Some(data);
        self
    }

    /// Bring back `/out/<name>` (a plain file name) if the command succeeds.
    #[must_use]
    pub fn output(mut self, name: impl Into<String>) -> Self {
        self.output = Some(name.into());
        self
    }

    /// Bring back `/out/<name>` too, after the [`output`](Self::output) (an
    /// ImageMagick `-write` file, say), under the same rules: it must be
    /// there, a regular file, and counts towards [`max_output`](Self::max_output).
    #[must_use]
    pub fn also_output(mut self, name: impl Into<String>) -> Self {
        self.also.push(name.into());
        self
    }

    /// Also bring back the numbered variants of the output ImageMagick
    /// writes for several frames: `a-0.png`, `a-1.png`, … for `a.png`, or
    /// the names a `%d` in it makes (`a-%02d.png`).
    #[must_use]
    pub fn frames(mut self, yes: bool) -> Self {
        self.frames = yes;
        self
    }

    /// Let the guest reach the internet ([`Network::Host`]), for a URL
    /// input. Off by default: loopback only.
    #[must_use]
    pub fn network(mut self, yes: bool) -> Self {
        self.network = yes;
        self
    }

    /// Kill the run after `limit` of wall time.
    #[must_use]
    pub fn timeout(mut self, limit: Duration) -> Self {
        self.timeout = limit;
        self
    }

    /// The guest's memory ceiling, in bytes (the inputs and outputs, kept in
    /// memory, count too).
    #[must_use]
    pub fn mem_bytes(mut self, bytes: u64) -> Self {
        self.mem_bytes = bytes;
        self
    }

    /// Run the guest on `n` virtual CPUs (host worker threads; at least 1),
    /// as `nproc` shows it. Unset, `NIXVM_CPUS` decides (1 without it).
    #[must_use]
    pub fn ncpus(mut self, n: usize) -> Self {
        self.ncpus = Some(n.max(1));
        self
    }

    /// The most output, in bytes, brought back.
    #[must_use]
    pub fn max_output(mut self, bytes: u64) -> Self {
        self.max_output = bytes;
        self
    }

    /// Add `KEY=VALUE` to the command's environment.
    #[must_use]
    pub fn env(mut self, kv: impl Into<String>) -> Self {
        self.env.push(kv.into());
        self
    }

    /// Send the command's standard output to `w` rather than
    /// [`Outcome::stdout`].
    #[must_use]
    pub fn stdout(mut self, w: impl Write + Send + 'static) -> Self {
        self.stdout = Some(Box::new(w));
        self
    }

    /// Send the command's standard error to `w` rather than
    /// [`Outcome::stderr`].
    #[must_use]
    pub fn stderr(mut self, w: impl Write + Send + 'static) -> Self {
        self.stderr = Some(Box::new(w));
        self
    }

    /// The read-only input filesystem.
    fn inputs_fs(&self) -> Result<TmpFs, Error> {
        let mut fs = TmpFs::new();
        let _ = fs.set_mode("", 0o755);
        for (name, data) in &self.inputs {
            if !plain_name(name) || fs.stat(name).is_some() {
                return Err(Error::BadName(name.clone()));
            }
            let io = |e: std::io::Error| Error::Root(e);
            fs.create(name, 0o444).map_err(io)?;
            let mut off = 0;
            while off < data.len() {
                off += fs.write_at(name, off as u64, &data[off..]).map_err(io)?;
            }
        }
        Ok(fs)
    }

    /// Run the job in a fresh root of `az`'s packages.
    ///
    /// The outcome of a command that ran is `Ok` whatever its exit status;
    /// its [`files`](Outcome::files) are collected only if it succeeded.
    ///
    /// # Errors
    /// A bad input or output name, a sandbox that failed to run, or (for a
    /// command that succeeded) an output missing, refused or too large.
    pub fn run(self, az: &Azusa) -> Result<Outcome, Error> {
        let outputs: Vec<String> = self.output.iter().chain(&self.also).cloned().collect();
        for (i, name) in outputs.iter().enumerate() {
            if !plain_name(name) || outputs[..i].contains(name) {
                return Err(Error::BadName(name.clone()));
            }
        }
        let inputs = std::sync::Mutex::new(Some(self.inputs_fs()?));
        let out = Shared::new(TmpFs::new());
        let out_guest = out.clone();
        let (cap_out, cap_err) = (Capture::new(), Capture::new());
        let mut builder = Sandbox::builder()
            .no_work_dir()
            .network(if self.network {
                Network::Host
            } else {
                Network::None
            })
            .wall_time(self.timeout)
            .mem_bytes(self.mem_bytes)
            .stdin(std::io::Cursor::new(self.stdin.unwrap_or_default()))
            // Made once per run; a second run of this builder (there is
            // none) would get an empty /in.
            .mount(IN_DIR, move || {
                let fs = inputs.lock().unwrap().take().unwrap_or_default();
                Box::new(ReadOnly::new(fs)) as Box<dyn MountFs>
            })
            .mount(OUT_DIR, move || {
                Box::new(out_guest.clone()) as Box<dyn MountFs>
            });
        if let Some(n) = self.ncpus {
            builder = builder.ncpus(n);
        }
        for kv in self.env {
            builder = builder.env(kv);
        }
        builder = match self.stdout {
            Some(w) => builder.stdout(w),
            None => builder.stdout(cap_out.writer()),
        };
        builder = match self.stderr {
            Some(w) => builder.stderr(w),
            None => builder.stderr(cap_err.writer()),
        };
        let root = root::get(az)?;
        let run = root::in_root(az, builder, self.command, move || {
            Box::new(root.to_tmpfs()) as Box<dyn MountFs>
        })
        .execute()
        .map_err(Error::Sandbox)?;
        let mut outcome = Outcome {
            exit_code: run.exit_code,
            signal: run.signal,
            limit: run.limit,
            stdout: cap_out.contents(),
            stderr: cap_err.contents(),
            files: Vec::new(),
            ignored: Vec::new(),
        };
        if outcome.success() && !outputs.is_empty() {
            let mut fs = out.lock();
            let (files, ignored) =
                output::collect(&mut *fs, &outputs, self.frames, self.max_output)?;
            outcome.files = files;
            outcome.ignored = ignored;
        }
        Ok(outcome)
    }
}

/// Read all of regular file `rel` of `fs`, at most `max` bytes.
pub(crate) fn read_all(fs: &mut dyn MountFs, rel: &str, max: u64) -> Result<Vec<u8>, Error> {
    let attrs = fs
        .stat(rel)
        .ok_or_else(|| Error::MissingOutput(rel.into()))?;
    if attrs.kind != NodeKind::File {
        return Err(Error::Refused {
            name: rel.into(),
            why: "not a regular file",
        });
    }
    if attrs.size > max {
        return Err(Error::TooLarge { limit: max });
    }
    let mut buf = vec![0; usize::try_from(attrs.size).unwrap_or(usize::MAX)];
    let mut done = 0;
    while done < buf.len() {
        match fs.read_at(rel, done as u64, &mut buf[done..]) {
            Ok(0) => break,
            Ok(n) => done += n,
            Err(e) => return Err(Error::Root(e)),
        }
    }
    buf.truncate(done);
    Ok(buf)
}
