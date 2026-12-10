//! Command lines naming host files, turned into [`Job`]s: what
//! `nixvm convert` / `nixvm magick` and `nixvm ffprobe` run.
//!
//! An argument that names an existing host regular file is an input: its
//! bytes go to `/in/<name>` and the argument is rewritten to that path. So is
//! one in ImageMagick's `FORMAT:file` or `file[frames]` form whose `file`
//! exists (the prefix and suffix are kept). Everything else — options, their
//! values, ImageMagick's built-in images (`xc:red`, `rose:`) — passes through
//! untouched. For `magick`/`convert` the last argument is the output (unless
//! it's `-` or `FORMAT:-`, standard output): it becomes `/out/<name>`, and
//! after a successful run `/out/<name>` (and its frames) is written to the
//! host path ([`super::write_outputs`]).
//!
//! For `ffprobe`, a URL (`http://`, `https://`, `rtsp://`, `rtsps://`,
//! `rtmp://`, `rtmps://`, `mmsh://`, `mmst://`) passes through as is, and the
//! run gets network access ([`Job::network`]) — only then. FFmpeg's local and
//! indirection protocols (`file:`, `pipe:`, `concat:`, `subfile:`, `data:`,
//! ...) are refused.
//!
//! A host file that merely happens to share its name with an option's value
//! is taken for an input too; give such values another way (`./` doesn't
//! help: it names the same file).

use std::path::{Path, PathBuf};

use super::{IN_DIR, Job, OUT_DIR};

/// URL schemes `ffprobe` may be given, which make the run networked.
pub const URL_SCHEMES: &[&str] = &[
    "http", "https", "rtsp", "rtsps", "rtmp", "rtmps", "mmsh", "mmst",
];

/// ImageMagick's configuration (`colors.xml`, `policy.xml`, ...): the
/// package keeps it there, not in `/etc/ImageMagick-7` where it looks.
pub const MAGICK_CONFIG: &str = "/pkg/main/media-gfx.imagemagick.core/etc/ImageMagick-7";

/// FFmpeg protocols refused in an `ffprobe` argument: they read local files
/// or other inputs indirectly.
pub const REFUSED_PROTOCOLS: &[&str] = &[
    "file",
    "pipe",
    "fd",
    "concat",
    "concatf",
    "subfile",
    "data",
    "cache",
    "async",
    "crypto",
    "tee",
    "unix",
    "tcp",
    "udp",
    "udplite",
    "ftp",
    "gopher",
    "gophers",
    "hls",
    "md5",
    "prompeg",
    "rtp",
    "sctp",
    "srtp",
    "srt",
    "tls",
    "zmq",
    "ipfs",
    "ipns",
    "icecast",
    "android_content",
];

/// A command line, planned: the guest's argv, which host files go in, where
/// the output goes.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Plan {
    /// The command, its arguments rewritten to guest paths.
    pub argv: Vec<String>,
    /// `(name in /in, host path)` of each input.
    pub inputs: Vec<(String, PathBuf)>,
    /// `(host path, name in /out)` of the output, if there's one to write.
    pub output: Option<(PathBuf, String)>,
    /// Whether an input is a URL (the run needs the network).
    pub network: bool,
    /// `KEY=VALUE` entries for the command's environment.
    pub env: Vec<String>,
}

/// `FORMAT:` at the start of `arg` (two or more alphanumerics then a colon,
/// as ImageMagick reads it): `(prefix with its colon, the rest)`.
fn split_format(arg: &str) -> Option<(&str, &str)> {
    let colon = arg.find(':')?;
    let fmt = &arg[..colon];
    (fmt.len() >= 2 && fmt.bytes().all(|b| b.is_ascii_alphanumeric()))
        .then(|| arg.split_at(colon + 1))
}

/// A `[...]` at the end of `arg` (ImageMagick's frame or size selector):
/// `(the rest, the suffix)`.
fn split_selector(arg: &str) -> Option<(&str, &str)> {
    if !arg.ends_with(']') {
        return None;
    }
    let open = arg.rfind('[')?;
    (open > 0).then(|| arg.split_at(open))
}

/// The URL scheme or FFmpeg protocol of `arg` (lowercased) and what follows
/// its colon, if `arg` starts like `scheme:`.
fn scheme(arg: &str) -> Option<(String, &str)> {
    let colon = arg.find(':')?;
    // An FFmpeg protocol may carry options: `subfile,,start,0,,:file`.
    let s = arg[..colon].split(',').next()?;
    let mut b = s.bytes();
    (b.next()?.is_ascii_alphabetic()
        && b.all(|c| c.is_ascii_alphanumeric() || matches!(c, b'+' | b'-' | b'.' | b'_')))
    .then(|| (s.to_ascii_lowercase(), &arg[colon + 1..]))
}

/// Builds a [`Plan`], naming inputs.
struct Planner<'a> {
    is_file: &'a dyn Fn(&Path) -> bool,
    inputs: Vec<(String, PathBuf)>,
}

impl Planner<'_> {
    /// The guest path of host file `host`, made an input if it isn't yet.
    fn input(&mut self, host: &str) -> String {
        let path = PathBuf::from(host);
        if let Some((name, _)) = self.inputs.iter().find(|(_, p)| *p == path) {
            return format!("{IN_DIR}/{name}");
        }
        let base = path
            .file_name()
            .and_then(|n| n.to_str())
            .filter(|n| super::plain_name(n))
            .unwrap_or("input");
        let mut name = base.to_string();
        let mut i = 1;
        while self.inputs.iter().any(|(n, _)| *n == name) {
            i += 1;
            name = format!("{i}-{base}");
        }
        self.inputs.push((name.clone(), path));
        format!("{IN_DIR}/{name}")
    }

    /// `arg` rewritten if it names a host file (bare, `FORMAT:file`,
    /// `file[sel]`, `FORMAT:file[sel]`), else `None`.
    fn file_arg(&mut self, arg: &str) -> Option<String> {
        if arg.is_empty() {
            return None;
        }
        if (self.is_file)(Path::new(arg)) {
            return Some(self.input(arg));
        }
        let (prefix, rest) = split_format(arg).unwrap_or(("", arg));
        for (path, suffix) in [Some((rest, "")), split_selector(rest)]
            .into_iter()
            .flatten()
        {
            if (prefix, suffix) != ("", "") && !path.is_empty() && (self.is_file)(Path::new(path)) {
                return Some(format!("{prefix}{}{suffix}", self.input(path)));
            }
        }
        None
    }
}

/// Plan an ImageMagick command line: `tool` (`magick` or `convert`) then its
/// `args`, the last of which is the output. `is_file` says whether a host
/// path is an existing regular file (`|p| p.is_file()`).
///
/// # Errors
/// No arguments, an output that's an option, or an output path with no file
/// name.
pub fn imagemagick(
    tool: &str,
    args: &[String],
    is_file: &dyn Fn(&Path) -> bool,
) -> Result<Plan, String> {
    let Some((last, rest)) = args.split_last() else {
        return Err(format!("{tool}: no arguments (input... output)"));
    };
    let mut p = Planner {
        is_file,
        inputs: Vec::new(),
    };
    let mut argv = vec![tool.to_string()];
    for a in rest {
        argv.push(p.file_arg(a).unwrap_or_else(|| a.clone()));
    }
    let (prefix, path) = split_format(last).unwrap_or(("", last));
    let output = if args.len() == 1 && last.starts_with('-') {
        // `magick -version`, `-list format`: no output.
        argv.push(last.clone());
        None
    } else if path == "-" || (path.is_empty() && !prefix.is_empty()) {
        // Standard output, or a pseudo-format output (`info:`, `null:`).
        argv.push(last.clone());
        None
    } else if last.starts_with('-') && args.len() > 1 {
        return Err(format!(
            "{tool}: the last argument, `{last}`, should be the output file"
        ));
    } else {
        let host = PathBuf::from(path);
        let Some(name) = host
            .file_name()
            .filter(|_| !path.ends_with('/'))
            .and_then(|n| n.to_str())
            .filter(|n| super::plain_name(n))
        else {
            return Err(format!("{tool}: output `{path}` has no file name"));
        };
        argv.push(format!("{prefix}{OUT_DIR}/{name}"));
        Some((host.clone(), name.to_string()))
    };
    Ok(Plan {
        argv,
        inputs: p.inputs,
        output,
        network: false,
        env: vec![format!("MAGICK_CONFIGURE_PATH={MAGICK_CONFIG}")],
    })
}

/// Plan an `ffprobe` command line (`args` follow `ffprobe`).
///
/// # Errors
/// A refused protocol, or a URL scheme `ffprobe` isn't given here.
pub fn ffprobe(args: &[String], is_file: &dyn Fn(&Path) -> bool) -> Result<Plan, String> {
    let mut p = Planner {
        is_file,
        inputs: Vec::new(),
    };
    let mut argv = vec!["ffprobe".to_string()];
    let mut network = false;
    for a in args {
        if (p.is_file)(Path::new(a)) {
            argv.push(p.input(a));
            continue;
        }
        if let Some((s, rest)) = scheme(a) {
            let s = s.as_str();
            if URL_SCHEMES.contains(&s) && rest.starts_with("//") {
                network = true;
            } else if REFUSED_PROTOCOLS.contains(&s) || s.contains('+') || rest.starts_with("//") {
                return Err(format!("ffprobe: `{a}`: the {s} protocol is not allowed"));
            }
        }
        argv.push(a.clone());
    }
    Ok(Plan {
        argv,
        inputs: p.inputs,
        output: None,
        network,
        env: Vec::new(),
    })
}

impl Plan {
    /// The job: each input's bytes read from the host now (at most
    /// `max_input` bytes each), the output named, frames on for an
    /// ImageMagick output.
    ///
    /// # Errors
    /// An input that can't be read, or is larger than `max_input`.
    pub fn job(&self, max_input: u64) -> std::io::Result<Job> {
        use std::io::Read;
        let mut job = Job::new(self.argv.clone()).network(self.network);
        for kv in &self.env {
            job = job.env(kv.clone());
        }
        for (name, host) in &self.inputs {
            let f = std::fs::File::open(host)?;
            let mut data = Vec::new();
            f.take(max_input.saturating_add(1)).read_to_end(&mut data)?;
            if data.len() as u64 > max_input {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::FileTooLarge,
                    format!("{}: larger than {max_input} bytes", host.display()),
                ));
            }
            job = job.input(name.clone(), data);
        }
        if let Some((_, name)) = &self.output {
            job = job.output(name.clone()).frames(true);
        }
        Ok(job)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn strs(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| (*s).to_string()).collect()
    }

    fn files(names: &'static [&'static str]) -> impl Fn(&Path) -> bool {
        move |p: &Path| names.iter().any(|n| Path::new(n) == p)
    }

    #[test]
    fn convert_rewrites_inputs_and_the_output() {
        let is = files(&["in.png", "/data/logo.gif", "fonts/a.ttf"]);
        let p = imagemagick(
            "magick",
            &strs(&[
                "in.png",
                "-resize",
                "50%",
                "/data/logo.gif[0]",
                "-composite",
                "-font",
                "fonts/a.ttf",
                "xc:red",
                "-size",
                "10x10",
                "gif:/data/logo.gif",
                "missing.png",
                "out/dir/res.jpg",
            ]),
            &is,
        )
        .unwrap();
        assert_eq!(
            p.argv,
            strs(&[
                "magick",
                "/in/in.png",
                "-resize",
                "50%",
                "/in/logo.gif[0]",
                "-composite",
                "-font",
                "/in/a.ttf",
                "xc:red",
                "-size",
                "10x10",
                "gif:/in/logo.gif",
                "missing.png",
                "/out/res.jpg",
            ])
        );
        assert_eq!(
            p.inputs,
            vec![
                ("in.png".into(), "in.png".into()),
                ("logo.gif".into(), "/data/logo.gif".into()),
                ("a.ttf".into(), "fonts/a.ttf".into()),
            ]
        );
        assert_eq!(p.output, Some(("out/dir/res.jpg".into(), "res.jpg".into())));
        assert!(!p.network);
    }

    #[test]
    fn same_named_inputs_get_distinct_names() {
        let is = files(&["a/x.png", "b/x.png"]);
        let p = imagemagick("convert", &strs(&["a/x.png", "b/x.png", "x.png"]), &is).unwrap();
        assert_eq!(
            p.argv,
            strs(&["convert", "/in/x.png", "/in/2-x.png", "/out/x.png"])
        );
    }

    #[test]
    fn an_output_that_exists_is_still_the_output() {
        let is = files(&["a.png"]);
        let p = imagemagick("magick", &strs(&["a.png", "-flip", "a.png"]), &is).unwrap();
        assert_eq!(
            p.argv,
            strs(&["magick", "/in/a.png", "-flip", "/out/a.png"])
        );
        assert_eq!(p.output, Some(("a.png".into(), "a.png".into())));
    }

    #[test]
    fn output_forms() {
        let none = |_: &Path| false;
        let p = imagemagick("magick", &strs(&["rose:", "jpg:out.bin"]), &none).unwrap();
        assert_eq!(p.argv[2], "jpg:/out/out.bin");
        assert_eq!(p.output.unwrap().1, "out.bin");
        for stdout in ["-", "png:-", "info:", "null:"] {
            let p = imagemagick("magick", &strs(&["rose:", stdout]), &none).unwrap();
            assert_eq!(p.argv[2], stdout);
            assert!(p.output.is_none(), "{stdout}");
        }
        let p = imagemagick("magick", &strs(&["-version"]), &none).unwrap();
        assert_eq!(p.argv, strs(&["magick", "-version"]));
        assert!(p.output.is_none());
        assert!(imagemagick("magick", &[], &none).is_err());
        assert!(imagemagick("magick", &strs(&["rose:", "-flip"]), &none).is_err());
        assert!(imagemagick("magick", &strs(&["rose:", "dir/"]), &none).is_err());
        assert!(imagemagick("magick", &strs(&["rose:", ".."]), &none).is_err());
    }

    #[test]
    fn ffprobe_inputs_and_urls() {
        let is = files(&["clip.mp4"]);
        let p = ffprobe(
            &strs(&[
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-select_streams",
                "v:0",
                "clip.mp4",
            ]),
            &is,
        )
        .unwrap();
        assert_eq!(p.argv.last().unwrap(), "/in/clip.mp4");
        assert_eq!(p.argv[6], "v:0");
        assert!(!p.network);
        assert_eq!(p.inputs, vec![("clip.mp4".into(), "clip.mp4".into())]);

        for url in [
            "https://example.com/a.mp4",
            "HTTP://x/y",
            "rtsp://cam/stream",
        ] {
            let p = ffprobe(&strs(&["-i", url]), &is).unwrap();
            assert_eq!(p.argv[2], url);
            assert!(p.network, "{url}");
            assert_eq!(p.inputs, []);
        }
        for bad in [
            "file:/etc/passwd",
            "file:///etc/passwd",
            "pipe:0",
            "concat:a.mp4|b.mp4",
            "subfile,,start,0,end,0,,:clip.mp4",
            "data:text/plain,hi",
            "subfile:x",
            "hls+https://x/y.m3u8",
            "gopher://x/",
            "weird://x/",
        ] {
            assert!(ffprobe(&strs(&[bad]), &is).is_err(), "{bad}");
        }
    }
}
