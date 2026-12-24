//! Looking into a snapshot without restoring it, for failure reports
//! (`nixvm snapshot info`, `nixvm snapshot ls`): the processes with their
//! command lines, working directories, states, the system call each waits
//! in, exit statuses, open files and memory; the mounts; the files of the
//! in-memory filesystems. Read in one pass over the stream, holding no page
//! contents.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;
use std::io::Read;

use super::{SnapshotError, container, decode_compat, image, kind, rec};

/// What a snapshot holds, for a report ([`report`]).
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct Report {
    /// The manifest (machine, reason, when).
    pub manifest: image::Manifest,
    /// The container's framing version.
    pub container_version: u32,
    /// Its processes (thread-group leaders, or a lone thread whose leader
    /// is gone), by pid.
    pub processes: Vec<Process>,
    /// Mount point and filesystem type, in mount order.
    pub mounts: Vec<(String, String)>,
    /// Bytes of memory pages it holds (each content once).
    pub page_bytes: u64,
    /// Bytes of file contents (in-memory filesystems).
    pub file_bytes: u64,
    /// The snapshot's SHA-256, checked as it was read: `None` if it has
    /// none.
    pub digest: Option<[u8; 32]>,
    /// The process whose failure it was taken for, held on its way out:
    /// which, and why ([`describe_failure`] says it in words). `None` for a
    /// snapshot taken for another reason (a request, a time limit, PID 1
    /// exiting with status 0).
    pub failure: Option<image::FailureImage>,
}

/// One process of a [`Report`].
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct Process {
    pub pid: i32,
    pub ppid: i32,
    pub comm: String,
    pub cmdline: Vec<String>,
    pub exe: String,
    pub cwd: String,
    /// `running`, `waiting` (in a system call: [`Process::syscall`]),
    /// `stopped`, `exited` ([`Process::exit`]).
    pub state: String,
    /// The system call it waits in, if it does (`read`, `wait4`, …).
    pub syscall: Option<String>,
    /// For a process that exited and wasn't reaped yet (a zombie), or PID 1
    /// on its way out: how.
    pub exit: Option<Exit>,
    /// Its other threads: pid and state (`running`, `waiting in futex`, …).
    pub threads: Vec<(i32, String)>,
    /// Open descriptors: number and what (`/tmp/build.log`, `pipe:[3]`, …).
    pub fds: Vec<(i32, String)>,
    /// Bytes of address space mapped.
    pub mapped_bytes: u64,
    /// Bytes of memory pages it holds (its own, or shared with another
    /// process, copy-on-write).
    pub resident_bytes: u64,
}

/// How a process ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct Exit {
    /// The exit status (0–255), if it exited.
    pub code: Option<i32>,
    /// The signal that killed it, if one did.
    pub signal: Option<i32>,
}

/// An entry of a directory of a snapshot's in-memory filesystem ([`ls`]).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Entry {
    pub name: String,
    /// `dir`, `file`, `symlink`, `fifo`, `socket`.
    pub kind: String,
    pub mode: u32,
    pub uid: u32,
    pub gid: u32,
    pub size: u64,
    /// Seconds since the epoch.
    pub mtime: i64,
    /// A symlink's target.
    pub target: String,
    /// The nanoseconds of `mtime` (zero in a snapshot from before they
    /// were kept).
    pub mtime_nsec: u32,
    /// When its status last changed, in seconds and nanoseconds: the
    /// modification time in a snapshot from before it was kept.
    pub ctime: (i64, u32),
    /// When it was made, in seconds and nanoseconds, if the snapshot says.
    pub btime: Option<(i64, u32)>,
    /// Its inode flags (`FS_*_FL`, as `lsattr` reads them: immutable is
    /// `0x10`, append-only `0x20`).
    pub flags: u32,
}

/// `b` in lowercase hex.
#[must_use]
pub fn hex(b: &[u8]) -> String {
    use std::fmt::Write as _;
    b.iter().fold(String::new(), |mut s, x| {
        let _ = write!(s, "{x:02x}");
        s
    })
}

/// The name of signal `sig` (`SIGSEGV`), by its Linux number on x86 and ARM.
#[must_use]
pub fn signal_name(sig: i32) -> Option<&'static str> {
    const NAMES: [&str; 31] = [
        "SIGHUP",
        "SIGINT",
        "SIGQUIT",
        "SIGILL",
        "SIGTRAP",
        "SIGABRT",
        "SIGBUS",
        "SIGFPE",
        "SIGKILL",
        "SIGUSR1",
        "SIGSEGV",
        "SIGUSR2",
        "SIGPIPE",
        "SIGALRM",
        "SIGTERM",
        "SIGSTKFLT",
        "SIGCHLD",
        "SIGCONT",
        "SIGSTOP",
        "SIGTSTP",
        "SIGTTIN",
        "SIGTTOU",
        "SIGURG",
        "SIGXCPU",
        "SIGXFSZ",
        "SIGVTALRM",
        "SIGPROF",
        "SIGWINCH",
        "SIGIO",
        "SIGPWR",
        "SIGSYS",
    ];
    usize::try_from(sig)
        .ok()
        .and_then(|s| s.checked_sub(1))
        .and_then(|i| NAMES.get(i).copied())
}

/// A failure in words: `PID 7 (cc1, thread 9) killed by signal 11 (SIGSEGV)
/// at 0x401136, address 0x10`, `PID 1 (make) exiting with status 2`.
#[must_use]
pub fn describe_failure(f: &image::FailureImage) -> String {
    let mut s = format!("PID {}", f.pid);
    let thread = (f.tid != f.pid && f.tid != 0).then(|| format!("thread {}", f.tid));
    match (f.comm.is_empty(), thread) {
        (false, Some(t)) => {
            let _ = write!(s, " ({}, {t})", f.comm);
        }
        (false, None) => {
            let _ = write!(s, " ({})", f.comm);
        }
        (true, Some(t)) => {
            let _ = write!(s, " ({t})");
        }
        (true, None) => {}
    }
    let sig = f.signal.unwrap_or(0);
    let named = match signal_name(sig) {
        Some(n) => format!("signal {sig} ({n})"),
        None => format!("signal {sig}"),
    };
    match f.kind.as_str() {
        "exit" => {
            let _ = write!(s, " exiting with status {}", f.code.unwrap_or(0));
        }
        "oom" => {
            let _ = write!(s, " killed for want of memory ({named})");
        }
        _ => {
            let _ = write!(s, " killed by {named}");
        }
    }
    if let Some(pc) = f.pc {
        let _ = write!(s, " at {pc:#x}");
        if let Some(addr) = f.addr {
            let _ = write!(s, ", address {addr:#x}");
        }
    }
    s
}

/// What a snapshot from before [`image::Manifest::failure`] says of PID 1's
/// failure: its `reason` (`exit 3`, `signal 11`), `exit_code` and fault.
pub(crate) fn legacy_failure(m: &image::Manifest) -> Option<image::FailureImage> {
    let comm = m
        .tasks
        .iter()
        .find(|t| t.pid == 1)
        .map(|t| (t.comm.clone(), t.exe.clone()))
        .unwrap_or_default();
    let mut f = image::FailureImage {
        pid: 1,
        tid: 1,
        comm: comm.0,
        exe: comm.1,
        ..image::FailureImage::default()
    };
    if let Some(sig) = m
        .reason
        .strip_prefix("signal ")
        .and_then(|s| s.parse().ok())
    {
        f.signal = Some(sig);
        f.addr = m.fault_addr;
        f.pc = m.fault_pc;
        f.kind = match (m.fault_pc, sig) {
            (Some(_), 9) => "oom",
            (Some(_), _) => "fault",
            (None, _) => "signal",
        }
        .into();
        return Some(f);
    }
    let code = m.exit_code.filter(|&c| c != 0)?;
    f.code = Some(code);
    f.kind = "exit".into();
    Some(f)
}

/// Read a snapshot (`r`) for a report: every chunk is checked on the way.
pub fn report(r: impl Read) -> Result<Report, SnapshotError> {
    let mut reader = container::Reader::new(r)?;
    let mut out = Report {
        container_version: reader.version(),
        ..Report::default()
    };
    let mut machine: Option<image::MachineImage> = None;
    let mut fs_kinds: BTreeMap<u32, String> = BTreeMap::new();
    // Pages held, by address space.
    let mut resident: BTreeMap<u32, u64> = BTreeMap::new();
    let mut seen_manifest = false;
    while let Some(c) = reader.next_chunk()? {
        match c.kind {
            kind::MANIFEST if !seen_manifest => {
                out.manifest = decode_compat(&c.data, "manifest", image::MANIFEST_COMPAT, |m| {
                    let m: &image::Manifest = m;
                    m.compat
                })?;
                seen_manifest = true;
            }
            kind::MACHINE => machine = Some(rec::from_slice(&c.data)?),
            kind::FS_TREE => {
                let t: image::FsTree = rec::from_slice(&c.data)?;
                fs_kinds.entry(t.index).or_insert(t.kind);
            }
            kind::PAGES => {
                let p: image::PageRun = rec::from_slice(&c.data)?;
                let n = p.data.0.len() as u64;
                out.page_bytes += n;
                let e = resident.entry(p.space).or_default();
                *e = e.saturating_add(n);
            }
            kind::PAGE_REFS => {
                let p: image::PageRefs = rec::from_slice(&c.data)?;
                // (Sums for a report: a snapshot that lies about them is
                // told so by a restore, not here.)
                for r in p.refs {
                    let e = resident.entry(r.space).or_default();
                    *e = e.saturating_add(r.pages.saturating_mul(crate::vcpu::mem::PAGE_SIZE));
                }
            }
            kind::FILE_DATA => {
                let d: image::FileData = rec::from_slice(&c.data)?;
                out.file_bytes += d.data.0.len() as u64;
            }
            _ => {}
        }
    }
    if !seen_manifest {
        return Err(SnapshotError::Corrupt("no manifest".into()));
    }
    out.failure = out
        .manifest
        .failure
        .clone()
        .or_else(|| legacy_failure(&out.manifest));
    let summaries: BTreeMap<i32, &image::TaskSummary> =
        out.manifest.tasks.iter().map(|t| (t.pid, t)).collect();
    out.mounts = match &machine {
        Some(m) => m
            .mounts
            .iter()
            .map(|mt| {
                let k = fs_kinds.get(&mt.fs).cloned().unwrap_or_default();
                (mt.point.clone(), k)
            })
            .collect(),
        None => out
            .manifest
            .mounts
            .iter()
            .map(|m| (m.point.clone(), m.fs_type.clone()))
            .collect(),
    };
    let tasks: Vec<image::TaskImage> = machine
        .as_ref()
        .map(|m| m.tasks.clone())
        .unwrap_or_default();
    let mapped = |mm: u32| -> u64 {
        machine
            .as_ref()
            .and_then(|m| m.spaces.get(mm as usize))
            .and_then(Option::as_ref)
            .map_or(0, |s| {
                s.regions
                    .iter()
                    .fold(0u64, |n, r| n.saturating_add(r.end.saturating_sub(r.start)))
            })
    };
    // The tasks by id and by thread group, in one pass: a snapshot holds
    // as many tasks as its writer says, and looking each process and its
    // threads up among all of them was their number squared.
    let mut by_pid: HashMap<i32, &image::TaskImage> = HashMap::new();
    let mut groups: HashMap<i32, Vec<&image::TaskImage>> = HashMap::new();
    let mut led: HashSet<i32> = HashSet::new();
    for t in &tasks {
        by_pid.entry(t.pid).or_insert(t);
        groups.entry(t.tgid).or_default().push(t);
        if t.pid == t.tgid {
            led.insert(t.pid);
        }
    }
    // From the machine record when there is one, else the manifest alone.
    // A process is reported once, and threads whose leader is gone as one
    // process (the first of them, the others its threads), so that what
    // is said is no more than the tasks there are.
    let mut said: HashSet<i32> = HashSet::new();
    let mut orphans: HashSet<i32> = HashSet::new();
    let leaders: Vec<i32> = if tasks.is_empty() {
        out.manifest
            .tasks
            .iter()
            .filter(|t| t.pid == t.tgid)
            .map(|t| t.pid)
            .filter(|pid| said.insert(*pid))
            .collect()
    } else {
        tasks
            .iter()
            .filter(|t| t.pid == t.tgid || (!led.contains(&t.tgid) && orphans.insert(t.tgid)))
            .map(|t| t.pid)
            .filter(|pid| said.insert(*pid))
            .collect()
    };
    let mut mapped_of: HashMap<u32, u64> = HashMap::new();
    for pid in leaders {
        let s = summaries.get(&pid);
        let t = by_pid.get(&pid).copied();
        let mut p = Process {
            pid,
            ppid: s.map_or_else(|| t.map_or(0, |t| t.ppid), |s| s.ppid),
            comm: s.map(|s| s.comm.clone()).unwrap_or_default(),
            cmdline: s.map(|s| s.cmdline.clone()).unwrap_or_default(),
            exe: s.map(|s| s.exe.clone()).unwrap_or_default(),
            cwd: s.map(|s| s.cwd.clone()).unwrap_or_default(),
            fds: s.map(|s| s.fds.clone()).unwrap_or_default(),
            ..Process::default()
        };
        let (state, syscall) = state_of(s.map_or("", |s| s.state.as_str()));
        p.state = state;
        p.syscall = syscall;
        if let Some(t) = t {
            if t.run.state == "zombie" {
                p.state = "exited".into();
                p.exit = Some(if t.run.signaled {
                    Exit {
                        code: None,
                        signal: Some(t.run.code),
                    }
                } else {
                    Exit {
                        code: Some(t.run.code),
                        signal: None,
                    }
                });
            }
            p.mapped_bytes = *mapped_of.entry(t.mm).or_insert_with(|| mapped(t.mm));
            p.resident_bytes = resident.get(&t.mm).copied().unwrap_or(0);
            let group = groups.get(&t.tgid).map_or(&[][..], Vec::as_slice);
            for th in group.iter().filter(|o| o.pid != pid) {
                let st = summaries
                    .get(&th.pid)
                    .map_or_else(|| th.run.state.clone(), |s| s.state.clone());
                let (st, sc) = state_of(&st);
                let st = match sc {
                    Some(sc) => format!("{st} in {sc}"),
                    None => st,
                };
                p.threads.push((th.pid, st));
            }
        }
        // PID 1 on its way out (the snapshot was taken as it exited).
        if pid == 1
            && p.exit.is_none()
            && let Some(code) = out.manifest.exit_code
        {
            p.exit = Some(Exit {
                code: Some(code),
                signal: None,
            });
        }
        // The process the snapshot was taken for, about to exit or to die
        // of a signal (taken as it was to).
        if p.exit.is_none()
            && let Some(f) = out.failure.as_ref().filter(|f| f.pid == pid)
        {
            p.exit = Some(Exit {
                code: f.code.filter(|_| f.signal.is_none()),
                signal: f.signal,
            });
        }
        out.processes.push(p);
    }
    out.processes.sort_by_key(|p| p.pid);
    out.digest = reader.verified_digest();
    Ok(out)
}

/// A manifest task state (`running`, `in Read`, `zombie`, `stopped`) as a
/// report's state and system call.
fn state_of(s: &str) -> (String, Option<String>) {
    if let Some(call) = s.strip_prefix("in ") {
        return ("waiting".into(), Some(syscall_name(call)));
    }
    match s {
        "zombie" => ("exited".into(), None),
        "" => ("running".into(), None),
        other => (other.to_string(), None),
    }
}

/// `Read` → `read`, `Exitgroup` → `exitgroup`, `Some(Wait4)` → `wait4`.
fn syscall_name(debug: &str) -> String {
    let s = debug
        .strip_prefix("Some(")
        .and_then(|s| s.strip_suffix(')'))
        .unwrap_or(debug);
    let mut out = String::new();
    for (i, ch) in s.chars().enumerate() {
        if ch.is_ascii_uppercase() && i > 0 && !out.ends_with('_') {
            out.push('_');
        }
        out.push(ch.to_ascii_lowercase());
    }
    out
}

/// The entries of directory `path` (a guest path, as mounted) of a
/// snapshot's in-memory filesystems (a tmpfs, an overlay's upper layer):
/// `None` if the snapshot holds no such directory.
pub fn ls(r: impl Read, path: &str) -> Result<Option<Vec<Entry>>, SnapshotError> {
    let mut reader = container::Reader::new(r)?;
    let mut want: Option<(u32, String)> = None;
    let mut found = false;
    let mut out = Vec::new();
    while let Some(c) = reader.next_chunk()? {
        match c.kind {
            kind::MACHINE => {
                let m: image::MachineImage = rec::from_slice(&c.data)?;
                want = m
                    .mounts
                    .iter()
                    .filter_map(|m| {
                        let rest = super::under_mount(&m.point, path.trim_end_matches('/'))?;
                        Some((m.point.len(), m.fs, rest))
                    })
                    .max_by_key(|(l, _, _)| *l)
                    .map(|(_, fs, rest)| (fs, rest));
            }
            kind::FS_TREE => {
                let t: image::FsTree = rec::from_slice(&c.data)?;
                let Some((fs, dir)) = &want else { continue };
                if t.index != *fs {
                    continue;
                }
                for n in &t.nodes {
                    if &n.path == dir {
                        if n.kind != "dir" {
                            return Ok(None);
                        }
                        found = true;
                        continue;
                    }
                    let parent = n.path.rsplit_once('/').map_or("", |(p, _)| p);
                    if parent == dir && !n.path.is_empty() {
                        out.push(Entry {
                            name: n.path.rsplit('/').next().unwrap_or("").to_string(),
                            kind: n.kind.clone(),
                            mode: n.mode,
                            uid: n.uid,
                            gid: n.gid,
                            size: n.size,
                            mtime: n.mtime,
                            target: n.target.clone(),
                            mtime_nsec: n.mtime_nsec,
                            ctime: n.ctime.unwrap_or((n.mtime, n.mtime_nsec)),
                            btime: n.btime,
                            flags: n.flags,
                        });
                    }
                }
            }
            _ => {}
        }
    }
    if !found {
        return Ok(None);
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(Some(out))
}

impl Report {
    /// The report as JSON (an object: `snapshot`, `failure` — `null`, or the
    /// process the snapshot was taken for and how it ended —, `machine`,
    /// `mounts`, `needs`, `processes`), for tools.
    #[must_use]
    pub fn to_json(&self) -> String {
        let m = &self.manifest;
        let mut j = String::from("{\n");
        let _ = writeln!(
            j,
            "  \"snapshot\": {{\"writer\": {}, \"container_version\": {}, \"created_ns\": {}, \
             \"reason\": {}, \"exit_code\": {}, \"fault_addr\": {}, \"fault_pc\": {}, \
             \"page_bytes\": {}, \"file_bytes\": {}, \"sha256\": {}}},",
            js(&m.writer),
            self.container_version,
            m.created_ns,
            js(&m.reason),
            m.exit_code.map_or("null".into(), |c| c.to_string()),
            m.fault_addr.map_or("null".into(), |c| c.to_string()),
            m.fault_pc.map_or("null".into(), |c| c.to_string()),
            self.page_bytes,
            self.file_bytes,
            self.digest.map_or("null".into(), |d| js(&hex(&d))),
        );
        match &self.failure {
            None => j += "  \"failure\": null,\n",
            Some(f) => {
                let num = |v: Option<i64>| v.map_or("null".into(), |c| c.to_string());
                let _ = writeln!(
                    j,
                    "  \"failure\": {{\"pid\": {}, \"tid\": {}, \"comm\": {}, \"exe\": {}, \
                     \"kind\": {}, \"exit_code\": {}, \"signal\": {}, \"signal_name\": {}, \
                     \"si_code\": {}, \"fault_addr\": {}, \"fault_pc\": {}, \"seq\": {}, \
                     \"summary\": {}}},",
                    f.pid,
                    f.tid,
                    js(&f.comm),
                    js(&f.exe),
                    js(&f.kind),
                    num(f.code.map(i64::from)),
                    num(f.signal.map(i64::from)),
                    f.signal.and_then(signal_name).map_or("null".into(), js),
                    f.si_code,
                    f.addr.map_or("null".into(), |c| c.to_string()),
                    f.pc.map_or("null".into(), |c| c.to_string()),
                    f.seq,
                    js(&describe_failure(f)),
                );
            }
        }
        let _ = writeln!(
            j,
            "  \"machine\": {{\"arch\": {}, \"backend\": {}, \"cpus\": {}, \"max_cpus\": {}, \
             \"memory\": {}, \"max_memory\": {}, \"resident_bytes\": {}}},",
            js(&m.arch),
            js(&m.backend),
            m.ncpus,
            m.max_cpus.max(m.ncpus),
            if m.memory != 0 { m.memory } else { m.mem_bytes },
            m.max_memory,
            m.resident_bytes,
        );
        let mounts: Vec<String> = self
            .mounts
            .iter()
            .map(|(p, t)| format!("{{\"point\": {}, \"type\": {}}}", js(p), js(t)))
            .collect();
        let _ = writeln!(j, "  \"mounts\": [{}],", mounts.join(", "));
        let needs: Vec<String> = m
            .needs
            .iter()
            .map(|n| {
                format!(
                    "{{\"point\": {}, \"kind\": {}, \"what\": {}}}",
                    js(&n.point),
                    js(&n.kind),
                    js(&n.what)
                )
            })
            .collect();
        let _ = writeln!(j, "  \"needs\": [{}],", needs.join(", "));
        j += "  \"processes\": [";
        for (i, p) in self.processes.iter().enumerate() {
            if i > 0 {
                j += ",";
            }
            let cmd: Vec<String> = p.cmdline.iter().map(|a| js(a)).collect();
            let fds: Vec<String> = p
                .fds
                .iter()
                .map(|(n, w)| format!("{{\"fd\": {n}, \"what\": {}}}", js(w)))
                .collect();
            let threads: Vec<String> = p
                .threads
                .iter()
                .map(|(t, s)| format!("{{\"pid\": {t}, \"state\": {}}}", js(s)))
                .collect();
            let exit = p.exit.map_or("null".into(), |e| {
                format!(
                    "{{\"code\": {}, \"signal\": {}}}",
                    e.code.map_or("null".into(), |c| c.to_string()),
                    e.signal.map_or("null".into(), |s| s.to_string())
                )
            });
            let _ = write!(
                j,
                "\n    {{\"pid\": {}, \"ppid\": {}, \"comm\": {}, \"cmdline\": [{}], \"exe\": {}, \
                 \"cwd\": {}, \"state\": {}, \"syscall\": {}, \"exit\": {}, \"threads\": [{}], \
                 \"fds\": [{}], \"mapped_bytes\": {}, \"resident_bytes\": {}}}",
                p.pid,
                p.ppid,
                js(&p.comm),
                cmd.join(", "),
                js(&p.exe),
                js(&p.cwd),
                js(&p.state),
                p.syscall.as_deref().map_or("null".into(), js),
                exit,
                threads.join(", "),
                fds.join(", "),
                p.mapped_bytes,
                p.resident_bytes,
            );
        }
        j += "\n  ]\n}\n";
        j
    }
}

/// `s` as a JSON string.
pub(crate) fn js(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 2);
    o.push('"');
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(o, "\\u{:04x}", c as u32);
            }
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn syscall_names_read_as_linux_names() {
        assert_eq!(syscall_name("Read"), "read");
        assert_eq!(syscall_name("Some(Wait4)"), "wait4");
        assert_eq!(syscall_name("ClockNanosleep"), "clock_nanosleep");
        assert_eq!(state_of("in Some(Read)").1.as_deref(), Some("read"));
        assert_eq!(state_of("zombie").0, "exited");
    }

    #[test]
    fn json_strings_are_escaped() {
        assert_eq!(js("a\"b\\c\n\u{1}"), "\"a\\\"b\\\\c\\n\\u0001\"");
    }
}
