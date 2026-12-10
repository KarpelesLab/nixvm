//! What comes back from a run: picking the expected files out of the guest's
//! `/out`, and writing them next to a host path.

use std::path::{Path, PathBuf};

use super::{Error, plain_name, read_all};
use crate::fs::MountFs;

/// One output file brought back.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct OutFile {
    /// Its name in [`OUT_DIR`](super::OUT_DIR): the named output, or one of
    /// its frames.
    pub name: String,
    /// The output it is (or is a frame of): its name as the job named it.
    pub output: String,
    /// Its contents.
    pub data: Vec<u8>,
}

/// The parts of an output name a frame's name is made from: `(prefix,
/// suffix, pattern)`. `a.png` makes `a-<N>.png` (`("a-", ".png", false)`);
/// a printf `%d`/`%0Nd` in the name is where the number goes
/// (`a-%02d.png`: `("a-", ".png", true)`).
fn frame_parts(name: &str) -> (String, String, bool) {
    if let Some(at) = name.find('%') {
        let rest = &name[at + 1..];
        let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
        if rest[digits..].starts_with('d') {
            return (name[..at].into(), rest[digits + 1..].into(), true);
        }
    }
    // The extension starts at the last dot that isn't the first character.
    match name.rfind('.').filter(|&i| i > 0) {
        Some(i) => (format!("{}-", &name[..i]), name[i..].into(), false),
        None => (format!("{name}-"), String::new(), false),
    }
}

/// The frame number of `name`, if it's a frame of output `output`.
fn frame_number(name: &str, output: &str) -> Option<u64> {
    let (prefix, suffix, _) = frame_parts(output);
    let n = name.strip_prefix(&prefix)?.strip_suffix(&suffix)?;
    if n.is_empty() || n.len() > 9 || !n.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    n.parse().ok()
}

/// An output's file, if there, and its frames by number.
type Found = (Option<String>, Vec<(u64, String)>);

/// The files brought back, and what was left behind (`(name, why)`).
type Collected = (Vec<super::OutFile>, Vec<(String, &'static str)>);

/// The files to bring back from `fs` (the guest's `/out`): for each of
/// `outputs` in turn, regular file `output` then with `frames` its numbered
/// variants in order; and what else is there, ignored, with why. A name that
/// is an output is that output's, not another's frame.
///
/// An expected name holding anything but a regular file refuses the lot, as
/// does more than `max` bytes in all; so does an output with no file at all
/// (missing, and no frame either when `frames` is on, or it holds a `%d`
/// pattern, whose literal name is never written).
pub(super) fn collect(
    fs: &mut dyn MountFs,
    outputs: &[String],
    frames: bool,
    max: u64,
) -> Result<Collected, Error> {
    let entries = fs.readdir("").map_err(Error::Root)?;
    // Per output: its file, and its frames by number.
    let mut found: Vec<Found> = outputs.iter().map(|_| (None, Vec::new())).collect();
    let mut ignored = Vec::new();
    for e in entries {
        if e.name == "." || e.name == ".." {
            continue;
        }
        let named = outputs
            .iter()
            .position(|o| !frame_parts(o).2 && e.name == *o);
        if let Some(i) = named {
            found[i].0 = Some(e.name);
            continue;
        }
        let frame = outputs.iter().enumerate().find_map(|(i, o)| {
            (frames || frame_parts(o).2)
                .then(|| frame_number(&e.name, o))
                .flatten()
                .map(|n| (i, n))
        });
        match frame {
            Some((i, n)) => found[i].1.push((n, e.name)),
            None => ignored.push((e.name, "not an expected output name")),
        }
    }
    let mut files = Vec::new();
    let mut left = max;
    for (output, (named, mut numbered)) in outputs.iter().zip(found) {
        if named.is_none() && numbered.is_empty() {
            return Err(Error::MissingOutput(output.clone()));
        }
        numbered.sort();
        for name in named
            .into_iter()
            .chain(numbered.into_iter().map(|(_, n)| n))
        {
            let data = read_all(fs, &name, left).map_err(|e| match e {
                Error::TooLarge { .. } => Error::TooLarge { limit: max },
                e => e,
            })?;
            left -= data.len() as u64;
            files.push(super::OutFile {
                name,
                output: output.clone(),
                data,
            });
        }
    }
    Ok((files, ignored))
}

/// Write `files` (from [`Outcome::files`](super::Outcome::files) of a job
/// whose output was named after `dest`'s file name) on the host: the named
/// one at `dest`, the others — its frames — beside it, in `dest`'s
/// directory. Returns the paths written. [`write_outputs_to`] does the same
/// for a job with several outputs.
///
/// The named output replaces whatever `dest` was (a symlink there is
/// replaced, not followed), atomically: it's written to a new file in the
/// same directory first. A frame never replaces anything: one whose name is
/// taken fails the lot before anything is written. A name that isn't a plain
/// file name is refused. On a failure partway, what was written is removed.
///
/// # Errors
/// A refused or taken name, or the host's I/O error.
pub fn write_outputs(dest: &Path, files: &[super::OutFile]) -> std::io::Result<Vec<PathBuf>> {
    let name = dest
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "the output has no file name",
            )
        })?
        .to_string();
    // Every file is `dest`'s or one of its frames.
    let files: Vec<_> = files
        .iter()
        .map(|f| super::OutFile {
            output: name.clone(),
            ..f.clone()
        })
        .collect();
    write_outputs_to(&[(dest.to_path_buf(), name)], &files)
}

/// [`write_outputs`] for a job with several outputs: `dests` gives each
/// output's host path by its name in [`OUT_DIR`](super::OUT_DIR) (what
/// [`OutFile::output`] says). Each output goes to its path, its frames
/// beside it, under the same rules; every target is checked before anything
/// is written, and on a failure partway what was written is removed. A file
/// of an output not in `dests` is refused.
///
/// # Errors
/// A refused or taken name, two files for one host path, or the host's I/O
/// error.
pub fn write_outputs_to(
    dests: &[(PathBuf, String)],
    files: &[super::OutFile],
) -> std::io::Result<Vec<PathBuf>> {
    use std::io::{Error as IoError, ErrorKind};
    // Every target, checked before anything is written.
    let mut plan: Vec<(bool, PathBuf, &Vec<u8>)> = Vec::new();
    for f in files {
        if !plain_name(&f.name) {
            return Err(IoError::new(
                ErrorKind::InvalidInput,
                format!("output name `{}` refused", f.name),
            ));
        }
        let Some((dest, _)) = dests.iter().find(|(_, o)| *o == f.output) else {
            return Err(IoError::new(
                ErrorKind::InvalidInput,
                format!("no host path for output `{}`", f.output),
            ));
        };
        let named = f.name == f.output;
        let target = if named {
            dest.clone()
        } else {
            parent_dir(dest).join(&f.name)
        };
        if plan.iter().any(|(_, t, _)| *t == target) {
            return Err(IoError::new(
                ErrorKind::AlreadyExists,
                format!("two outputs would be {}", target.display()),
            ));
        }
        match std::fs::symlink_metadata(&target) {
            Ok(m) if !named => {
                let _ = m;
                return Err(IoError::new(
                    ErrorKind::AlreadyExists,
                    format!("{} exists; not replacing it", target.display()),
                ));
            }
            Ok(m) if m.is_dir() => {
                return Err(IoError::new(
                    ErrorKind::IsADirectory,
                    format!("{} is a directory", target.display()),
                ));
            }
            Ok(_) => {}
            Err(e) if e.kind() == ErrorKind::NotFound => {}
            Err(e) => return Err(e),
        }
        plan.push((named, target, &f.data));
    }
    let mut written = Vec::new();
    let result = (|| {
        for (named, target, data) in &plan {
            if *named {
                write_replacing(&parent_dir(target), target, data)?;
            } else {
                write_new(target, data)?;
            }
            written.push(target.clone());
        }
        Ok(())
    })();
    match result {
        Ok(()) => Ok(written),
        Err(e) => {
            for p in &written {
                let _ = std::fs::remove_file(p);
            }
            Err(e)
        }
    }
}

/// The directory `path` is in (`.` for a bare name).
fn parent_dir(path: &Path) -> PathBuf {
    match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
        _ => PathBuf::from("."),
    }
}

/// Write `data` to a new file at `target`; an existing name of any kind
/// (a symlink included: it isn't followed) is an error.
fn write_new(target: &Path, data: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    let mut f = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(target)?;
    let r = f.write_all(data).and_then(|()| f.sync_data());
    if r.is_err() {
        let _ = std::fs::remove_file(target);
    }
    r
}

/// Write `data` to a new file in `dir`, then rename it over `target`.
fn write_replacing(dir: &Path, target: &Path, data: &[u8]) -> std::io::Result<()> {
    let mut n = 0u32;
    let tmp = loop {
        let tmp = dir.join(format!(".nixvm-out-{}-{n}.tmp", std::process::id()));
        match write_new(&tmp, data) {
            Ok(()) => break tmp,
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists && n < 100 => n += 1,
            Err(e) => return Err(e),
        }
    };
    std::fs::rename(&tmp, target).inspect_err(|_| {
        let _ = std::fs::remove_file(&tmp);
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fs::TmpFs;

    fn out_with(files: &[(&str, &[u8])]) -> TmpFs {
        let mut fs = TmpFs::new();
        for (name, data) in files {
            fs.create(name, 0o644).unwrap();
            fs.write_at(name, 0, data).unwrap();
        }
        fs
    }

    fn names(files: &[super::super::OutFile]) -> Vec<&str> {
        files.iter().map(|f| f.name.as_str()).collect()
    }

    #[test]
    fn frame_names() {
        assert_eq!(frame_number("a-0.png", "a.png"), Some(0));
        assert_eq!(frame_number("a-12.png", "a.png"), Some(12));
        assert_eq!(frame_number("a-.png", "a.png"), None);
        assert_eq!(frame_number("a-1x.png", "a.png"), None);
        assert_eq!(frame_number("b-1.png", "a.png"), None);
        assert_eq!(frame_number("a-1.jpg", "a.png"), None);
        assert_eq!(frame_number("a.b-3.gif", "a.b.gif"), Some(3));
        assert_eq!(frame_number("noext-3", "noext"), Some(3));
        assert_eq!(frame_number(".hidden-3", ".hidden"), Some(3));
        assert_eq!(frame_number("f007.png", "f%03d.png"), Some(7));
        assert_eq!(frame_number("f7.png", "f%d.png"), Some(7));
        assert_eq!(frame_number("f%03d.png", "f%03d.png"), None);
    }

    #[test]
    fn only_the_named_output_comes_back() {
        let mut fs = out_with(&[("a.jpg", b"jpeg"), ("evil.sh", b"x"), ("a-0.jpg", b"f")]);
        fs.symlink("/etc/passwd", "link").unwrap();
        fs.mkdir("dir", 0o755).unwrap();
        let (files, ignored) = collect(&mut fs, &["a.jpg".into()], false, 1 << 20).unwrap();
        assert_eq!(names(&files), ["a.jpg"]);
        assert_eq!(files[0].data, b"jpeg");
        let mut ig: Vec<_> = ignored.iter().map(|(n, _)| n.as_str()).collect();
        ig.sort_unstable();
        assert_eq!(ig, ["a-0.jpg", "dir", "evil.sh", "link"]);
    }

    #[test]
    fn frames_come_back_in_order() {
        let mut fs = out_with(&[
            ("a-10.png", b"10"),
            ("a-2.png", b"2"),
            ("a-0.png", b"0"),
            ("b-1.png", b"no"),
        ]);
        let (files, ignored) = collect(&mut fs, &["a.png".into()], true, 1 << 20).unwrap();
        assert_eq!(names(&files), ["a-0.png", "a-2.png", "a-10.png"]);
        assert_eq!(ignored.len(), 1);
        let mut fs = out_with(&[("f001.png", b"1"), ("f000.png", b"0")]);
        let (files, _) = collect(&mut fs, &["f%03d.png".into()], false, 1 << 20).unwrap();
        assert_eq!(names(&files), ["f000.png", "f001.png"]);
    }

    #[test]
    fn a_symlink_or_directory_at_the_name_is_refused() {
        let mut fs = TmpFs::new();
        fs.symlink("/etc/passwd", "a.jpg").unwrap();
        assert!(matches!(
            collect(&mut fs, &["a.jpg".into()], false, 1 << 20),
            Err(Error::Refused { .. })
        ));
        let mut fs = out_with(&[("a.png", b"ok")]);
        fs.symlink("/etc/shadow", "a-0.png").unwrap();
        assert!(matches!(
            collect(&mut fs, &["a.png".into()], true, 1 << 20),
            Err(Error::Refused { .. })
        ));
        let mut fs = TmpFs::new();
        fs.mkdir("a.jpg", 0o755).unwrap();
        assert!(matches!(
            collect(&mut fs, &["a.jpg".into()], false, 1 << 20),
            Err(Error::Refused { .. })
        ));
    }

    #[test]
    fn the_size_cap_counts_every_file() {
        let mut fs = out_with(&[("a.png", &[0; 600]), ("a-0.png", &[0; 600])]);
        assert!(collect(&mut fs, &["a.png".into()], false, 1000).is_ok());
        assert!(matches!(
            collect(&mut fs, &["a.png".into()], true, 1000),
            Err(Error::TooLarge { limit: 1000 })
        ));
    }

    #[test]
    fn a_missing_output_is_an_error() {
        let mut fs = out_with(&[("other.jpg", b"x")]);
        assert!(matches!(
            collect(&mut fs, &["a.jpg".into()], true, 1 << 20),
            Err(Error::MissingOutput(_))
        ));
    }

    struct Dir(PathBuf);
    impl Dir {
        fn new(tag: &str) -> Self {
            let p = std::env::temp_dir().join(format!(
                "nixvm-oneshot-{tag}-{}-{:?}",
                std::process::id(),
                std::thread::current().id()
            ));
            let _ = std::fs::remove_dir_all(&p);
            std::fs::create_dir_all(&p).unwrap();
            Self(p)
        }
        fn list(&self) -> Vec<String> {
            let mut v: Vec<_> = std::fs::read_dir(&self.0)
                .unwrap()
                .map(|e| e.unwrap().file_name().into_string().unwrap())
                .collect();
            v.sort();
            v
        }
    }
    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn file(name: &str, data: &[u8]) -> super::super::OutFile {
        super::super::OutFile {
            name: name.into(),
            output: String::new(),
            data: data.into(),
        }
    }

    fn of(output: &str, name: &str, data: &[u8]) -> super::super::OutFile {
        super::super::OutFile {
            output: output.into(),
            ..file(name, data)
        }
    }

    #[test]
    fn several_outputs_come_back_each_with_its_frames() {
        let mut fs = out_with(&[
            ("a.png", b"a"),
            ("a-0.png", b"a0"),
            ("thumb.jpg", b"t"),
            ("thumb-1.jpg", b"t1"),
            ("other", b"x"),
        ]);
        let outs = ["a.png".to_string(), "thumb.jpg".to_string()];
        let (files, ignored) = collect(&mut fs, &outs, true, 1 << 20).unwrap();
        let got: Vec<_> = files
            .iter()
            .map(|f| (f.output.as_str(), f.name.as_str()))
            .collect();
        assert_eq!(
            got,
            [
                ("a.png", "a.png"),
                ("a.png", "a-0.png"),
                ("thumb.jpg", "thumb.jpg"),
                ("thumb.jpg", "thumb-1.jpg"),
            ]
        );
        assert_eq!(ignored.len(), 1);
        // An output that is another's frame name is its own.
        let mut fs = out_with(&[("a.png", b"a"), ("a-0.png", b"mine")]);
        let outs = ["a.png".to_string(), "a-0.png".to_string()];
        let (files, _) = collect(&mut fs, &outs, true, 1 << 20).unwrap();
        assert_eq!(files[1].output, "a-0.png");
        // Each output must be there.
        let mut fs = out_with(&[("a.png", b"a")]);
        let outs = ["a.png".to_string(), "thumb.jpg".to_string()];
        assert!(matches!(
            collect(&mut fs, &outs, true, 1 << 20),
            Err(Error::MissingOutput(n)) if n == "thumb.jpg"
        ));
    }

    #[test]
    fn several_outputs_are_written_each_to_its_path() {
        let d = Dir::new("many");
        std::fs::create_dir_all(d.0.join("sub")).unwrap();
        let dests = [
            (d.0.join("a.png"), "a.png".to_string()),
            (d.0.join("sub/t.jpg"), "t.jpg".to_string()),
        ];
        let files = [
            of("a.png", "a.png", b"a"),
            of("t.jpg", "t.jpg", b"t"),
            of("t.jpg", "t-0.jpg", b"t0"),
        ];
        write_outputs_to(&dests, &files).unwrap();
        assert_eq!(std::fs::read(d.0.join("a.png")).unwrap(), b"a");
        assert_eq!(std::fs::read(d.0.join("sub/t-0.jpg")).unwrap(), b"t0");
        // A file of an output with no path is refused, nothing written.
        let e = write_outputs_to(
            &dests[..1],
            &[of("a.png", "a.png", b"new"), of("t.jpg", "t.jpg", b"x")],
        );
        assert!(e.is_err());
        assert_eq!(std::fs::read(d.0.join("a.png")).unwrap(), b"a");
        // A frame that is taken fails both outputs before anything is written.
        let e = write_outputs_to(
            &dests,
            &[of("a.png", "a.png", b"new"), of("t.jpg", "t-0.jpg", b"x")],
        );
        assert!(e.is_err());
        assert_eq!(std::fs::read(d.0.join("a.png")).unwrap(), b"a");
    }

    #[test]
    fn writing_replaces_the_named_output_only() {
        let d = Dir::new("write");
        let dest = d.0.join("a.png");
        std::fs::write(&dest, b"old").unwrap();
        let w = write_outputs(&dest, &[file("a.png", b"new"), file("a-0.png", b"f0")]).unwrap();
        assert_eq!(w.len(), 2);
        assert_eq!(std::fs::read(&dest).unwrap(), b"new");
        assert_eq!(d.list(), ["a-0.png", "a.png"]);
        // A frame name that's taken fails everything, before any write.
        let e = write_outputs(&dest, &[file("a.png", b"newer"), file("a-0.png", b"x")]);
        assert_eq!(e.unwrap_err().kind(), std::io::ErrorKind::AlreadyExists);
        assert_eq!(std::fs::read(&dest).unwrap(), b"new");
        assert_eq!(std::fs::read(d.0.join("a-0.png")).unwrap(), b"f0");
        // Names that would leave the directory are refused.
        for bad in ["../x", "..", "", "a/b"] {
            assert!(write_outputs(&dest, &[file(bad, b"x")]).is_err(), "{bad}");
        }
        assert_eq!(d.list(), ["a-0.png", "a.png"]);
    }

    #[cfg(unix)]
    #[test]
    fn writing_never_follows_a_symlink() {
        let d = Dir::new("symlink");
        let victim = d.0.join("victim");
        std::fs::write(&victim, b"keep").unwrap();
        // The named output, a symlink: replaced by the file, not followed.
        let dest = d.0.join("a.png");
        std::os::unix::fs::symlink(&victim, &dest).unwrap();
        write_outputs(&dest, &[file("a.png", b"img")]).unwrap();
        assert_eq!(std::fs::read(&victim).unwrap(), b"keep");
        assert!(!std::fs::symlink_metadata(&dest).unwrap().is_symlink());
        // A frame's name, a symlink: refused.
        std::os::unix::fs::symlink(&victim, d.0.join("a-0.png")).unwrap();
        assert!(write_outputs(&dest, &[file("a-0.png", b"x")]).is_err());
        assert_eq!(std::fs::read(&victim).unwrap(), b"keep");
    }
}
