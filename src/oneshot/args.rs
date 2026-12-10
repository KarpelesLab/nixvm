//! Command lines naming host files, turned into [`Job`]s: what
//! `nixvm convert` / `nixvm magick` and `nixvm ffprobe` run.
//!
//! An argument that names an existing host regular file is an input: its
//! bytes go to `/in/<name>` and the argument is rewritten to that path. So is
//! one in ImageMagick's `FORMAT:file` or `file[frames]` form whose `file`
//! exists (the prefix and suffix are kept). Everything else — options, their
//! values, ImageMagick's built-in images (`xc:red`, `rose:`) — passes through
//! untouched. For `magick`/`convert` the last argument is the output (unless
//! it's `-` or `FORMAT:-`, standard output, or a [`PSEUDO_OUTPUTS`] format,
//! or the command is `magick identify`, which only reads):
//! it becomes `/out/<name>`, and after a successful run `/out/<name>` (and
//! its frames) is written to the host path ([`super::write_outputs_to`]). So
//! is the file of each `-write <file>`: a second output, under the same
//! rules. Both tools run as `magick`: IM7's `convert` is deprecated (it says
//! so on every run), and `magick` takes the same arguments.
//!
//! An input of `-` is the host's standard input: read whole (up to the
//! input size limit), it's given to the guest as the file `/in/stdin` and
//! the argument rewritten to it (`png:-` to `png:/in/stdin`, ffprobe's `-` to
//! `/in/stdin`), which a tool can seek in, as it can't in a pipe.
//!
//! An `http://` or `https://` URL — for ImageMagick also in the `FORMAT:url`
//! and `url[frames]` forms — is an input too, read from the URL by the host
//! as the tool reads it ([`Job::input_url`]): it becomes `/in/<name>` (its
//! path's last segment), and the guest stays offline. For `ffprobe`, a
//! streaming URL (`rtsp://`, `rtsps://`, `rtmp://`, `rtmps://`, `mmsh://`,
//! `mmst://`), which isn't a file, passes through as is, and the run gets
//! network access ([`Job::network`]) — only then. FFmpeg's local and
//! indirection protocols (`file:`, `pipe:`, `concat:`, `subfile:`, `data:`,
//! ...) are refused.
//!
//! A host file that merely happens to share its name with an option's value
//! is taken for an input too; give such values another way (`./` doesn't
//! help: it names the same file).

use std::path::{Path, PathBuf};

use super::{IN_DIR, Job, OUT_DIR};

/// URL schemes read as files ([`Job::input_url`]): the run stays offline.
pub const FILE_URL_SCHEMES: &[&str] = &["http", "https"];

/// URL schemes `ffprobe` may be given: [`FILE_URL_SCHEMES`] become URL
/// inputs, the others (streams) make the run networked.
pub const URL_SCHEMES: &[&str] = &[
    "http", "https", "rtsp", "rtsps", "rtmp", "rtmps", "mmsh", "mmst",
];

/// ImageMagick's configuration (`colors.xml`, `policy.xml`, ...): the
/// package keeps it there, not in `/etc/ImageMagick-7` where it looks.
pub const MAGICK_CONFIG: &str = "/pkg/main/media-gfx.imagemagick.core/etc/ImageMagick-7";

/// ImageMagick output formats that aren't files, passed through as they are
/// in an output or `-write` argument: `mpr:` (a named image in memory),
/// `null:`, `info:`, `fd:N` (an open file descriptor: stdout, stderr).
pub const PSEUDO_OUTPUTS: &[&str] = &["mpr", "null", "info", "fd"];

/// The name, in `/in`, of the host's standard input given as `-`.
pub const STDIN_NAME: &str = "stdin";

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
    /// `(name in /in, URL)` of each URL input ([`FILE_URL_SCHEMES`]).
    pub urls: Vec<(String, String)>,
    /// `(host path, name in /out)` of the output, if there's one to write.
    pub output: Option<(PathBuf, String)>,
    /// `(host path, name in /out)` of each other output (ImageMagick's
    /// `-write <file>`), in order.
    pub also_outputs: Vec<(PathBuf, String)>,
    /// The name in `/in` of the host's standard input, if an argument named
    /// it (`-`).
    pub stdin: Option<String>,
    /// Whether an input is a streaming URL (the run needs the network).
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
    urls: Vec<(String, String)>,
    stdin: Option<String>,
}

impl Planner<'_> {
    fn new(is_file: &dyn Fn(&Path) -> bool) -> Planner<'_> {
        Planner {
            is_file,
            inputs: Vec::new(),
            urls: Vec::new(),
            stdin: None,
        }
    }

    /// Whether `name` in `/in` is taken.
    fn taken(&self, name: &str) -> bool {
        self.inputs.iter().any(|(n, _)| n == name)
            || self.urls.iter().any(|(n, _)| n == name)
            || self.stdin.as_deref() == Some(name)
    }

    /// The guest path of the host's standard input.
    fn stdin(&mut self) -> String {
        if self.stdin.is_none() {
            let mut name = STDIN_NAME.to_string();
            let mut i = 1;
            while self.taken(&name) {
                i += 1;
                name = format!("{i}-{STDIN_NAME}");
            }
            self.stdin = Some(name);
        }
        format!("{IN_DIR}/{}", self.stdin.as_deref().unwrap_or(STDIN_NAME))
    }

    /// `arg` rewritten if it names standard input as ImageMagick reads it
    /// (`-`, `FORMAT:-`, either with a `[...]` selector), else `None`.
    fn magick_stdin(&mut self, arg: &str) -> Option<String> {
        let (prefix, rest) = split_format(arg).unwrap_or(("", arg));
        let (core, suffix) = split_selector(rest).unwrap_or((rest, ""));
        (core == "-").then(|| format!("{prefix}{}{suffix}", self.stdin()))
    }

    /// A free name in `/in` for `base`: it, or `2-base`, `3-base`, ...
    fn free_name(&self, base: &str) -> String {
        let mut name = base.to_string();
        let mut i = 1;
        while self.taken(&name) {
            i += 1;
            name = format!("{i}-{base}");
        }
        name
    }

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
        let name = self.free_name(base);
        self.inputs.push((name.clone(), path));
        format!("{IN_DIR}/{name}")
    }

    /// The guest path of URL input `url`, made one if it isn't yet. Its
    /// name is the last segment of its path (the extension tells a tool the
    /// format), `input` if that's empty or not a usable name.
    fn url(&mut self, url: &str) -> String {
        if let Some((name, _)) = self.urls.iter().find(|(_, u)| u == url) {
            return format!("{IN_DIR}/{name}");
        }
        let rest = url.split_once("://").map_or(url, |(_, r)| r);
        let path = rest.split(['?', '#']).next().unwrap_or("");
        let last = path
            .split_once('/')
            .map_or("", |(_, p)| p.rsplit('/').next().unwrap_or(""));
        let base = Some(last)
            .filter(|n| super::plain_name(n) && n.len() <= 200)
            .unwrap_or("input");
        let name = self.free_name(base);
        self.urls.push((name.clone(), url.to_string()));
        format!("{IN_DIR}/{name}")
    }

    /// `arg` rewritten if it names a host file or an http(s) URL (bare,
    /// `FORMAT:file`, `file[sel]`, `FORMAT:file[sel]`), else `None`.
    fn file_arg(&mut self, arg: &str) -> Option<String> {
        if arg.is_empty() {
            return None;
        }
        if let Some(guest) = self.magick_url(arg) {
            return Some(guest);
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

/// Whether `arg` is an `http://` or `https://` URL.
fn file_url(arg: &str) -> bool {
    scheme(arg).is_some_and(|(s, rest)| {
        FILE_URL_SCHEMES.contains(&s.as_str()) && rest.starts_with("//") && rest.len() > 2
    })
}

impl Planner<'_> {
    /// `arg` rewritten if it's an http(s) URL as ImageMagick reads one
    /// (`url`, `FORMAT:url`, `url[sel]`, `FORMAT:url[sel]`), else `None`.
    fn magick_url(&mut self, arg: &str) -> Option<String> {
        let (prefix, rest) = if file_url(arg) {
            ("", arg)
        } else {
            split_format(arg).filter(|(_, r)| file_url(r))?
        };
        let (url, suffix) = split_selector(rest)
            .filter(|(u, _)| file_url(u))
            .unwrap_or((rest, ""));
        Some(format!("{prefix}{}{suffix}", self.url(url)))
    }
}

/// An ImageMagick output argument (the last, or a `-write` file): the
/// guest's argument, and `(host path, name in /out)` if it's a file to bring
/// back — not standard output (`-`, `FORMAT:-`), nor a format with no file
/// (`info:`) or one of [`PSEUDO_OUTPUTS`].
fn magick_output(tool: &str, arg: &str) -> Result<(String, Option<(PathBuf, String)>), String> {
    if file_url(arg) || split_format(arg).is_some_and(|(_, r)| file_url(r)) {
        return Err(format!("{tool}: output `{arg}`: a URL can't be written"));
    }
    let (prefix, path) = split_format(arg).unwrap_or(("", arg));
    let format = prefix.trim_end_matches(':').to_ascii_lowercase();
    if path == "-" || (path.is_empty() && !prefix.is_empty()) || PSEUDO_OUTPUTS.contains(&&*format)
    {
        return Ok((arg.to_string(), None));
    }
    let host = PathBuf::from(path);
    let Some(name) = host
        .file_name()
        .filter(|_| !path.ends_with('/'))
        .and_then(|n| n.to_str())
        .filter(|n| super::plain_name(n))
    else {
        return Err(format!("{tool}: output `{path}` has no file name"));
    };
    let name = name.to_string();
    Ok((format!("{prefix}{OUT_DIR}/{name}"), Some((host, name))))
}

/// Plan an ImageMagick command line: `tool` (`magick` or `convert`, either
/// run as `magick`) then its `args`, the last of which is the output.
/// `is_file` says whether a host path is an existing regular file
/// (`|p| p.is_file()`).
///
/// # Errors
/// No arguments, an output that's an option, an output path with no file
/// name, a `-write` with no file, or two outputs of the same file name.
pub fn imagemagick(
    tool: &str,
    args: &[String],
    is_file: &dyn Fn(&Path) -> bool,
) -> Result<Plan, String> {
    let Some((last, rest)) = args.split_last() else {
        return Err(format!("{tool}: no arguments (input... output)"));
    };
    let mut p = Planner::new(is_file);
    let mut argv = vec!["magick".to_string()];
    let mut also_outputs = Vec::new();
    let mut it = rest.iter();
    while let Some(a) = it.next() {
        if a == "-write" {
            let Some(file) = it.next() else {
                return Err(format!("{tool}: -write needs a file (before the output)"));
            };
            let (guest, out) = magick_output(tool, file)?;
            argv.extend([a.clone(), guest]);
            also_outputs.extend(out);
            continue;
        }
        let guest = p.magick_stdin(a).or_else(|| p.file_arg(a));
        argv.push(guest.unwrap_or_else(|| a.clone()));
    }
    // `magick -version`, `magick -list format`: they print, no output.
    let prints_only =
        matches!(args, [a] if a.starts_with('-')) || matches!(args, [l, _] if l == "-list");
    // `magick identify <images>`: they're all inputs.
    let identify = args.len() > 1 && args[0].eq_ignore_ascii_case("identify");
    let output = if prints_only {
        argv.push(last.clone());
        None
    } else if identify {
        let guest = p.magick_stdin(last).or_else(|| p.file_arg(last));
        argv.push(guest.unwrap_or_else(|| last.clone()));
        None
    } else if last.starts_with('-') && last != "-" {
        return Err(format!(
            "{tool}: the last argument, `{last}`, should be the output file"
        ));
    } else {
        let (guest, out) = magick_output(tool, last)?;
        argv.push(guest);
        out
    };
    let mut names: Vec<&str> = Vec::new();
    for (_, name) in output.iter().chain(&also_outputs) {
        if names.contains(&name.as_str()) {
            return Err(format!(
                "{tool}: two outputs named `{name}`; give them different file names"
            ));
        }
        names.push(name);
    }
    Ok(Plan {
        argv,
        inputs: p.inputs,
        urls: p.urls,
        output,
        also_outputs,
        stdin: p.stdin,
        network: false,
        env: vec![format!("MAGICK_CONFIGURE_PATH={MAGICK_CONFIG}")],
    })
}

/// Plan an `ffprobe` command line (`args` follow `ffprobe`).
///
/// # Errors
/// A refused protocol, or a URL scheme `ffprobe` isn't given here.
pub fn ffprobe(args: &[String], is_file: &dyn Fn(&Path) -> bool) -> Result<Plan, String> {
    let mut p = Planner::new(is_file);
    let mut argv = vec!["ffprobe".to_string()];
    let mut network = false;
    for a in args {
        if a == "-" {
            argv.push(p.stdin());
            continue;
        }
        if (p.is_file)(Path::new(a)) {
            argv.push(p.input(a));
            continue;
        }
        if file_url(a) {
            argv.push(p.url(a));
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
        urls: p.urls,
        output: None,
        also_outputs: Vec::new(),
        stdin: p.stdin,
        network,
        env: Vec::new(),
    })
}

impl Plan {
    /// The job: each input's bytes read from the host now (at most
    /// `max_input` bytes each), the host's standard input too if an argument
    /// named it, the URL inputs given (opened when it runs), the outputs
    /// named, frames on for ImageMagick outputs.
    ///
    /// # Errors
    /// An input that can't be read, or is larger than `max_input`.
    pub fn job(&self, max_input: u64) -> std::io::Result<Job> {
        self.job_with_stdin(max_input, &mut std::io::stdin().lock())
    }

    /// [`Self::job`], with `stdin` read for the host's standard input (only
    /// if an argument named it).
    ///
    /// # Errors
    /// As [`Self::job`].
    pub fn job_with_stdin(
        &self,
        max_input: u64,
        stdin: &mut dyn std::io::Read,
    ) -> std::io::Result<Job> {
        let mut job = Job::new(self.argv.clone()).network(self.network);
        for kv in &self.env {
            job = job.env(kv.clone());
        }
        for (name, host) in &self.inputs {
            let mut f = std::fs::File::open(host)?;
            let data = read_capped(&mut f, max_input, &host.display().to_string())?;
            job = job.input(name.clone(), data);
        }
        for (name, url) in &self.urls {
            job = job.input_url(name.clone(), url.clone());
        }
        if let Some(name) = &self.stdin {
            let data = read_capped(stdin, max_input, "standard input")?;
            job = job.input(name.clone(), data);
        }
        if let Some((_, name)) = &self.output {
            job = job.output(name.clone()).frames(true);
        }
        for (_, name) in &self.also_outputs {
            job = job.also_output(name.clone()).frames(true);
        }
        Ok(job)
    }

    /// Where each output goes on the host: `(host path, name in /out)`, the
    /// main output first ([`super::write_outputs_to`]'s `dests`).
    #[must_use]
    pub fn dests(&self) -> Vec<(PathBuf, String)> {
        self.output
            .iter()
            .chain(&self.also_outputs)
            .cloned()
            .collect()
    }
}

/// All of `r`, if it's at most `max` bytes.
fn read_capped(r: &mut dyn std::io::Read, max: u64, what: &str) -> std::io::Result<Vec<u8>> {
    use std::io::Read;
    let mut data = Vec::new();
    r.take(max.saturating_add(1)).read_to_end(&mut data)?;
    if data.len() as u64 > max {
        return Err(std::io::Error::new(
            std::io::ErrorKind::FileTooLarge,
            format!("{what}: larger than {max} bytes"),
        ));
    }
    Ok(data)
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
    fn magick_url_inputs() {
        let is = files(&["a.png"]);
        let p = imagemagick(
            "magick",
            &strs(&[
                "https://e.com/x/photo.webp",
                "a.png",
                "https://e.com/anim.gif[0]",
                "png:https://e.com/raw?id=3",
                "GIF:http://e.com/b.gif[1-2]",
                "https://e.com/a.png",
                "-composite",
                "out.jpg",
            ]),
            &is,
        )
        .unwrap();
        assert_eq!(
            p.argv,
            strs(&[
                "magick",
                "/in/photo.webp",
                "/in/a.png",
                "/in/anim.gif[0]",
                "png:/in/raw",
                "GIF:/in/b.gif[1-2]",
                "/in/2-a.png",
                "-composite",
                "/out/out.jpg",
            ])
        );
        assert_eq!(p.inputs, vec![("a.png".into(), "a.png".into())]);
        assert_eq!(p.urls.len(), 5);
        assert_eq!(p.urls[3], ("b.gif".into(), "http://e.com/b.gif".into()));
        assert!(!p.network);
        // `magick identify URL`: the URL is an input, there's no output.
        let p = imagemagick(
            "magick",
            &strs(&["identify", "-verbose", "a.png", "https://e.com/x.webp"]),
            &is,
        )
        .unwrap();
        assert_eq!(
            p.argv,
            strs(&["magick", "identify", "-verbose", "/in/a.png", "/in/x.webp"])
        );
        assert!(p.output.is_none());
        assert_eq!(
            p.urls,
            vec![("x.webp".into(), "https://e.com/x.webp".into())]
        );
        for out in ["https://e.com/o.png", "png:http://e.com/o"] {
            assert!(imagemagick("magick", &strs(&["rose:", out]), &is).is_err());
        }
    }

    #[test]
    fn same_named_inputs_get_distinct_names() {
        let is = files(&["a/x.png", "b/x.png"]);
        let p = imagemagick("convert", &strs(&["a/x.png", "b/x.png", "x.png"]), &is).unwrap();
        assert_eq!(
            p.argv,
            strs(&["magick", "/in/x.png", "/in/2-x.png", "/out/x.png"])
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
        let p = imagemagick("magick", &strs(&["-list", "resource"]), &none).unwrap();
        assert_eq!(p.argv, strs(&["magick", "-list", "resource"]));
        assert_eq!(p.dests().len(), 0, "no output");
        assert!(p.output.is_none());
        assert!(imagemagick("magick", &[], &none).is_err());
        assert!(imagemagick("magick", &strs(&["rose:", "-flip"]), &none).is_err());
        assert!(imagemagick("magick", &strs(&["rose:", "dir/"]), &none).is_err());
        assert!(imagemagick("magick", &strs(&["rose:", ".."]), &none).is_err());
    }

    #[test]
    fn stdin_is_an_input_file() {
        let is = files(&["stdin", "a.png"]);
        let p = imagemagick(
            "convert",
            &strs(&["-", "png:-[0]", "stdin", "-flip", "-"]),
            &is,
        )
        .unwrap();
        assert_eq!(
            p.argv,
            strs(&[
                "magick",
                "/in/stdin",
                "png:/in/stdin[0]",
                "/in/2-stdin",
                "-flip",
                "-"
            ])
        );
        assert_eq!(p.stdin.as_deref(), Some("stdin"));
        assert_eq!(p.inputs, vec![("2-stdin".into(), "stdin".into())]);
        assert!(p.output.is_none());
        let p = imagemagick("magick", &strs(&["a.png", "b.png"]), &is).unwrap();
        assert!(p.stdin.is_none());

        let p = ffprobe(&strs(&["-show_format", "-"]), &is).unwrap();
        assert_eq!(p.argv, strs(&["ffprobe", "-show_format", "/in/stdin"]));
        assert_eq!(p.stdin.as_deref(), Some("stdin"));

        // Read whole, capped, only when named.
        let job = p.job_with_stdin(4, &mut &b"abcd"[..]).unwrap();
        assert!(format!("{job:?}").contains("(\"stdin\", 4)"));
        let e = p.job_with_stdin(3, &mut &b"abcd"[..]).unwrap_err();
        assert_eq!(e.kind(), std::io::ErrorKind::FileTooLarge);
        let none = ffprobe(&strs(&["-version"]), &is).unwrap();
        let mut unread = &b"abcd"[..];
        none.job_with_stdin(1, &mut unread).unwrap();
        assert_eq!(unread.len(), 4);
    }

    #[test]
    fn write_names_another_output() {
        let is = files(&["in.png"]);
        let p = imagemagick(
            "magick",
            &strs(&[
                "in.png",
                "-write",
                "big/copy.png",
                "-write",
                "mpr:orig",
                "-write",
                "jpg:thumbs/t.bin",
                "-resize",
                "10%",
                "-write",
                "info:",
                "small.png",
            ]),
            &is,
        )
        .unwrap();
        assert_eq!(
            p.argv,
            strs(&[
                "magick",
                "/in/in.png",
                "-write",
                "/out/copy.png",
                "-write",
                "mpr:orig",
                "-write",
                "jpg:/out/t.bin",
                "-resize",
                "10%",
                "-write",
                "info:",
                "/out/small.png",
            ])
        );
        assert_eq!(
            p.also_outputs,
            vec![
                ("big/copy.png".into(), "copy.png".into()),
                ("thumbs/t.bin".into(), "t.bin".into()),
            ]
        );
        assert_eq!(p.dests().len(), 3);
        assert_eq!(p.dests()[0].1, "small.png");
        // A -write of an existing file is an output, not an input.
        let p = imagemagick(
            "magick",
            &strs(&["rose:", "-write", "in.png", "x.png"]),
            &is,
        )
        .unwrap();
        assert_eq!(p.argv[3], "/out/in.png");
        assert_eq!(p.inputs, []);
        for bad in [
            &["rose:", "-write"][..],
            &["rose:", "-write", "a/x.png", "b/x.png"],
            &["rose:", "-write", "dir/", "x.png"],
        ] {
            assert!(imagemagick("magick", &strs(bad), &is).is_err(), "{bad:?}");
        }
        // Outputs that aren't files pass through.
        for pseudo in ["fd:1", "mpr:x", "NULL:", "-"] {
            let p = imagemagick("magick", &strs(&["rose:", pseudo]), &is).unwrap();
            assert_eq!(p.argv[2], pseudo);
            assert!(p.output.is_none(), "{pseudo}");
        }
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

        for url in ["rtsp://cam/stream", "rtmp://x/live", "mmsh://x/y"] {
            let p = ffprobe(&strs(&["-i", url]), &is).unwrap();
            assert_eq!(p.argv[2], url);
            assert!(p.network, "{url}");
            assert_eq!(p.inputs, []);
            assert_eq!(p.urls, []);
        }
        // http(s): a URL input, the run offline.
        let p = ffprobe(
            &strs(&[
                "-i",
                "https://example.com/v/a.mp4?sig=1#t",
                "HTTP://x/y",
                "https://example.com/v/a.mp4?sig=1#t",
                "http://h/",
                "https://other/a.mp4",
            ]),
            &is,
        )
        .unwrap();
        assert_eq!(
            p.argv,
            strs(&[
                "ffprobe",
                "-i",
                "/in/a.mp4",
                "/in/y",
                "/in/a.mp4",
                "/in/input",
                "/in/2-a.mp4"
            ])
        );
        assert!(!p.network);
        assert_eq!(
            p.urls,
            vec![
                ("a.mp4".into(), "https://example.com/v/a.mp4?sig=1#t".into()),
                ("y".into(), "HTTP://x/y".into()),
                ("input".into(), "http://h/".into()),
                ("2-a.mp4".into(), "https://other/a.mp4".into()),
            ]
        );
        let job = p.job(1).unwrap();
        assert!(format!("{job:?}").contains("https://other/a.mp4"));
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
