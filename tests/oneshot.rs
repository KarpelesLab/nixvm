//! One-shot tool runs (`nixvm::oneshot`) in AzusaOS roots, `apkg` feature.
//!
//! Like `tests/azusa.rs`, these need the AzusaOS package database, cached
//! (`NIXVM_APKG_CACHE`, else `~/.nixvm/apkg`) or downloadable; without
//! either they print `skipping` and pass. `NIXVM_AZUSA_TESTS=0` skips them.
//! The URL tests also need the internet: offline, they print `skipping`.

#![cfg(feature = "apkg")]

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use nixvm::azusa::{self, Azusa};
use nixvm::oneshot::{self, Job, args};

fn cache_dir() -> PathBuf {
    std::env::var_os("NIXVM_APKG_CACHE").map_or_else(azusa::default_cache_dir, PathBuf::from)
}

/// The database, or `None` (having said why) when the tests can't run.
fn open(test: &str) -> Option<Azusa> {
    if std::env::var_os("NIXVM_AZUSA_TESTS").is_some_and(|v| v == "0") {
        eprintln!("{test}: NIXVM_AZUSA_TESTS=0; skipping");
        return None;
    }
    azusa::apkg::set_quiet(true);
    let cached = cache_dir()
        .join(format!("{}.{}.apkgdb", azusa::DATABASE, azusa::PLATFORM))
        .is_file();
    match azusa::open(&cache_dir()) {
        Ok(az) => Some(az),
        Err(e) if e.is_unreachable() && !cached => {
            eprintln!(
                "{test}: skipping: the AzusaOS package database is neither cached in {} nor \
                 downloadable (offline?): {e}",
                cache_dir().display()
            );
            None
        }
        Err(e) => panic!("{test}: opening the AzusaOS package database: {e}"),
    }
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let p = std::env::temp_dir().join(format!("nixvm-oneshot-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        Self(p)
    }

    /// Every path under the directory, with its contents (`None` for a
    /// directory, the target for a symlink).
    fn snapshot(&self) -> Vec<(PathBuf, Option<Vec<u8>>)> {
        fn walk(dir: &Path, out: &mut Vec<(PathBuf, Option<Vec<u8>>)>) {
            let mut entries: Vec<_> = std::fs::read_dir(dir)
                .unwrap()
                .map(|e| e.unwrap().path())
                .collect();
            entries.sort();
            for p in entries {
                let m = std::fs::symlink_metadata(&p).unwrap();
                if m.is_dir() {
                    out.push((p.clone(), None));
                    walk(&p, out);
                } else if m.is_symlink() {
                    let t = std::fs::read_link(&p).unwrap();
                    out.push((p, Some(t.into_os_string().into_encoded_bytes())));
                } else {
                    let data = std::fs::read(&p).unwrap();
                    out.push((p, Some(data)));
                }
            }
        }
        let mut v = Vec::new();
        walk(&self.0, &mut v);
        v
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn text(b: &[u8]) -> String {
    String::from_utf8_lossy(b).into_owned()
}

/// A 64×48 red PNG, made by ImageMagick in a one-shot run.
fn red_png(az: &Azusa) -> Vec<u8> {
    let out = Job::new(["magick", "-size", "64x48", "xc:red", "/out/red.png"])
        .env(format!("MAGICK_CONFIGURE_PATH={}", args::MAGICK_CONFIG))
        .output("red.png")
        .run(az)
        .expect("magick runs");
    assert!(out.success(), "{}", text(&out.stderr));
    assert_eq!(out.files.len(), 1);
    let png = out.files[0].data.clone();
    assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"), "a PNG");
    png
}

#[test]
fn convert_a_png_to_jpeg() {
    let Some(az) = open("convert_a_png_to_jpeg") else {
        return;
    };
    let png = red_png(&az);
    // Through the command-line layer: host files in, host file out.
    let dir = TempDir::new("convert");
    let input = dir.0.join("in.png");
    std::fs::write(&input, &png).unwrap();
    let output = dir.0.join("out.jpg");
    let argv: Vec<String> = [
        input.to_str().unwrap(),
        "-resize",
        "50%",
        output.to_str().unwrap(),
    ]
    .map(String::from)
    .to_vec();
    let plan = args::imagemagick("magick", &argv, &|p| p.is_file()).unwrap();
    assert_eq!(plan.argv[1], "/in/in.png");
    assert_eq!(plan.argv[4], "/out/out.jpg");
    let started = Instant::now();
    let out = plan.job(1 << 30).unwrap().run(&az).expect("convert runs");
    eprintln!("convert: {:?}", started.elapsed());
    assert!(out.success(), "{}", text(&out.stderr));
    assert!(text(&out.stderr).trim().is_empty(), "{}", text(&out.stderr));
    let written = oneshot::write_outputs(&plan.output.as_ref().unwrap().0, &out.files).unwrap();
    assert_eq!(written, std::slice::from_ref(&output));
    let jpeg = std::fs::read(&output).unwrap();
    assert!(jpeg.starts_with(&[0xff, 0xd8, 0xff]), "a JPEG");
    assert!(jpeg.ends_with(&[0xff, 0xd9]), "a whole JPEG");

    // It's 32×24 and red.
    let out = Job::new([
        "magick",
        "identify",
        "-format",
        "%m %wx%h %[pixel:p{1,1}]",
        "/in/a.jpg",
    ])
    .input("a.jpg", jpeg)
    .run(&az)
    .unwrap();
    assert!(out.success(), "{}", text(&out.stderr));
    let id = text(&out.stdout);
    assert!(id.starts_with("JPEG 32x24 "), "{id}");
    assert!(id.contains("srgb(25") || id.contains("red"), "{id}");
}

/// A WAV file: `secs` seconds of a 440 Hz tone, 8 kHz mono 16-bit.
fn wav(secs: u32) -> Vec<u8> {
    let rate = 8000u32;
    let samples: Vec<i16> = (0..rate * secs)
        .map(|i| {
            let t = f64::from(i) / f64::from(rate);
            (f64::sin(t * 440.0 * std::f64::consts::TAU) * 8000.0) as i16
        })
        .collect();
    let data_len = (samples.len() * 2) as u32;
    let mut w = Vec::new();
    w.extend_from_slice(b"RIFF");
    w.extend_from_slice(&(36 + data_len).to_le_bytes());
    w.extend_from_slice(b"WAVEfmt ");
    w.extend_from_slice(&16u32.to_le_bytes());
    w.extend_from_slice(&1u16.to_le_bytes()); // PCM
    w.extend_from_slice(&1u16.to_le_bytes()); // mono
    w.extend_from_slice(&rate.to_le_bytes());
    w.extend_from_slice(&(rate * 2).to_le_bytes());
    w.extend_from_slice(&2u16.to_le_bytes());
    w.extend_from_slice(&16u16.to_le_bytes());
    w.extend_from_slice(b"data");
    w.extend_from_slice(&data_len.to_le_bytes());
    for s in samples {
        w.extend_from_slice(&s.to_le_bytes());
    }
    w
}

#[test]
fn ffprobe_a_wav_file() {
    let Some(az) = open("ffprobe_a_wav_file") else {
        return;
    };
    let dir = TempDir::new("ffprobe");
    let input = dir.0.join("tone.wav");
    std::fs::write(&input, wav(2)).unwrap();
    let argv: Vec<String> = [
        "-v",
        "error",
        "-show_entries",
        "stream=codec_name,sample_rate,channels:format=duration",
        "-of",
        "default=nw=1",
        input.to_str().unwrap(),
    ]
    .map(String::from)
    .to_vec();
    let plan = args::ffprobe(&argv, &|p| p.is_file()).unwrap();
    assert!(!plan.network);
    let before = dir.snapshot();
    let out = plan.job(1 << 30).unwrap().run(&az).expect("ffprobe runs");
    let report = text(&out.stdout);
    assert!(out.success(), "{report}{}", text(&out.stderr));
    for want in [
        "codec_name=pcm_s16le",
        "sample_rate=8000",
        "channels=1",
        "duration=2.000000",
    ] {
        assert!(report.contains(want), "{want}: {report}");
    }
    assert_eq!(out.files, []);
    assert_eq!(dir.snapshot(), before, "nothing written on the host");
}

/// `identify`'s `%m %wx%h` of `image`.
fn identify(az: &Azusa, image: Vec<u8>) -> String {
    let out = Job::new(["magick", "identify", "-format", "%m %wx%h", "/in/x"])
        .input("x", image)
        .run(az)
        .unwrap();
    assert!(out.success(), "{}", text(&out.stderr));
    text(&out.stdout)
}

#[test]
fn convert_runs_magick_without_the_deprecation_warning() {
    let Some(az) = open("convert_runs_magick_without_the_deprecation_warning") else {
        return;
    };
    let plan = args::imagemagick("convert", &["rose:".into(), "r.gif".into()], &|_| false).unwrap();
    assert_eq!(plan.argv, ["magick", "rose:", "/out/r.gif"]);
    let out = plan.job(0).unwrap().run(&az).expect("convert runs");
    assert!(out.success(), "{}", text(&out.stderr));
    assert!(text(&out.stderr).trim().is_empty(), "{}", text(&out.stderr));
    assert_eq!(identify(&az, out.files[0].data.clone()), "GIF 70x46");
}

#[test]
fn standard_input_for_convert_and_ffprobe() {
    let Some(az) = open("standard_input_for_convert_and_ffprobe") else {
        return;
    };
    let png = red_png(&az);
    // `cat in.png | nixvm convert png:- -resize 50% out.jpg`
    let argv: Vec<String> = ["png:-", "-resize", "50%", "out.jpg"]
        .map(String::from)
        .to_vec();
    let plan = args::imagemagick("convert", &argv, &|_| false).unwrap();
    assert_eq!(plan.argv[1], "png:/in/stdin");
    let job = plan.job_with_stdin(1 << 20, &mut &png[..]).unwrap();
    let out = job.run(&az).expect("convert runs");
    assert!(out.success(), "{}", text(&out.stderr));
    assert_eq!(identify(&az, out.files[0].data.clone()), "JPEG 32x24");
    // Over --max-input: refused before anything runs.
    assert!(plan.job_with_stdin(100, &mut &png[..]).is_err());

    // `cat tone.wav | nixvm ffprobe ... -`
    let argv: Vec<String> = [
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "csv=p=0",
        "-",
    ]
    .map(String::from)
    .to_vec();
    let plan = args::ffprobe(&argv, &|_| false).unwrap();
    let wav = wav(2);
    let out = plan
        .job_with_stdin(1 << 20, &mut &wav[..])
        .unwrap()
        .run(&az)
        .expect("ffprobe runs");
    assert!(out.success(), "{}", text(&out.stderr));
    assert_eq!(text(&out.stdout).trim(), "2.000000");

    // From Rust, the bytes can be the tool's standard input itself (a pipe).
    let out = Job::new(["magick", "-", "/out/x.gif"])
        .env(format!("MAGICK_CONFIGURE_PATH={}", args::MAGICK_CONFIG))
        .stdin(png)
        .output("x.gif")
        .run(&az)
        .expect("magick runs");
    assert!(out.success(), "{}", text(&out.stderr));
    assert_eq!(identify(&az, out.files[0].data.clone()), "GIF 64x48");
}

#[test]
fn write_brings_back_a_second_output() {
    let Some(az) = open("write_brings_back_a_second_output") else {
        return;
    };
    let dir = TempDir::new("write");
    std::fs::create_dir_all(dir.0.join("big")).unwrap();
    let copy = dir.0.join("big/copy.png");
    let small = dir.0.join("small.png");
    let argv: Vec<String> = [
        "rose:",
        "-write",
        copy.to_str().unwrap(),
        "-write",
        "mpr:orig",
        "-resize",
        "50%",
        small.to_str().unwrap(),
    ]
    .map(String::from)
    .to_vec();
    let plan = args::imagemagick("magick", &argv, &|p| p.is_file()).unwrap();
    let out = plan.job(0).unwrap().run(&az).expect("magick runs");
    assert!(out.success(), "{}", text(&out.stderr));
    let mut written = oneshot::write_outputs_to(&plan.dests(), &out.files).unwrap();
    written.sort();
    assert_eq!(written, [copy.clone(), small.clone()]);
    assert_eq!(identify(&az, std::fs::read(&copy).unwrap()), "PNG 70x46");
    assert_eq!(identify(&az, std::fs::read(&small).unwrap()), "PNG 35x23");
}

/// Whether `host:443` can be reached from here.
fn online(host: &str) -> bool {
    use std::net::ToSocketAddrs;
    let Ok(mut addrs) = (host, 443).to_socket_addrs() else {
        return false;
    };
    addrs.any(|a| std::net::TcpStream::connect_timeout(&a, Duration::from_secs(10)).is_ok())
}

/// A short Ogg file on Wikimedia Commons, read as a URL input.
const OGG_HOST: &str = "upload.wikimedia.org";
const OGG_URL: &str = "https://upload.wikimedia.org/wikipedia/commons/c/c8/Example.ogg";

/// The database, if `test` can run: it needs the internet too.
fn open_online(test: &str) -> Option<Azusa> {
    let az = open(test)?;
    if !online(OGG_HOST) {
        eprintln!("{test}: skipping: {OGG_HOST} is unreachable (offline?)");
        return None;
    }
    Some(az)
}

#[test]
fn ffprobe_an_https_url() {
    let Some(az) = open_online("ffprobe_an_https_url") else {
        return;
    };
    let argv: Vec<String> = [
        "-v",
        "error",
        "-show_entries",
        "format=format_name,duration,size",
        "-of",
        "default=nw=1",
        OGG_URL,
    ]
    .map(String::from)
    .to_vec();
    let plan = args::ffprobe(&argv, &|p| p.is_file()).unwrap();
    assert!(
        !plan.network,
        "an http(s) URL is a file: the run stays offline"
    );
    assert_eq!(plan.argv.last().unwrap(), "/in/Example.ogg");
    assert_eq!(plan.urls, vec![("Example.ogg".into(), OGG_URL.into())]);
    assert_eq!(plan.inputs, []);
    let out = plan
        .job(1 << 20)
        .unwrap()
        .timeout(Duration::from_secs(120))
        .run(&az)
        .expect("ffprobe runs");
    let report = text(&out.stdout);
    assert!(out.success(), "{report}{}", text(&out.stderr));
    assert!(report.contains("format_name=ogg"), "{report}");
    assert!(report.contains("duration=6.1"), "{report}");
    assert!(report.contains("size=104793"), "{report}");
    assert!(out.fetched > 0 && out.fetched <= 104_793, "{}", out.fetched);
    assert!(out.fetch_error.is_none());
}

/// A URL input is read by the host: the guest itself can't reach the
/// network.
#[test]
fn a_url_input_leaves_the_guest_offline() {
    let Some(az) = open_online("a_url_input_leaves_the_guest_offline") else {
        return;
    };
    let script = "ffprobe -v error -show_entries format=format_name -of csv=p=0 /in/x.ogg; \
                  if wget -T 5 -q -O /dev/null http://upload.wikimedia.org/; \
                  then echo online; else echo offline; fi";
    let out = Job::new(["sh", "-c", script])
        .input_url("x.ogg", OGG_URL)
        .timeout(Duration::from_secs(120))
        .run(&az)
        .unwrap();
    assert!(out.success(), "{}", text(&out.stderr));
    assert_eq!(
        text(&out.stdout),
        "ogg\noffline\n",
        "{}{:?}",
        text(&out.stderr),
        out.fetch_error
    );
}

/// ffprobe on a 2.9 GB video reads its header and index: a few hundred KB.
#[test]
fn ffprobe_a_large_https_video_fetches_little() {
    const URL: &str = "https://upload.wikimedia.org/wikipedia/commons/c/c0/Big_Buck_Bunny_4K.webm";
    const SIZE: u64 = 2_964_839_055;
    let Some(az) = open_online("ffprobe_a_large_https_video_fetches_little") else {
        return;
    };
    let argv: Vec<String> = [
        "-v",
        "error",
        "-show_entries",
        "format=duration,size:stream=codec_name,width",
        "-of",
        "default=nw=1",
        URL,
    ]
    .map(String::from)
    .to_vec();
    let plan = args::ffprobe(&argv, &|p| p.is_file()).unwrap();
    let start = Instant::now();
    let out = plan
        .job(1 << 20)
        .unwrap()
        .timeout(Duration::from_secs(120))
        .run(&az)
        .expect("ffprobe runs");
    let report = text(&out.stdout);
    assert!(out.success(), "{report}{}", text(&out.stderr));
    assert!(report.contains(&format!("size={SIZE}")), "{report}");
    assert!(report.contains("codec_name=vp8"), "{report}");
    assert!(report.contains("width=4000"), "{report}");
    eprintln!(
        "ffprobe of a {SIZE}-byte video: {} bytes fetched (1/{} of it), {:?}",
        out.fetched,
        SIZE / out.fetched.max(1),
        start.elapsed()
    );
    assert!(out.fetched < 8 << 20, "{} bytes fetched", out.fetched);
}

#[test]
fn magick_on_an_https_image() {
    const URL: &str =
        "https://upload.wikimedia.org/wikipedia/commons/4/47/PNG_transparency_demonstration_1.png";
    let Some(az) = open_online("magick_on_an_https_image") else {
        return;
    };
    let argv: Vec<String> = ["identify", "-format", "%m %wx%h", URL]
        .map(String::from)
        .to_vec();
    let plan = args::imagemagick("magick", &argv, &|p| p.is_file()).unwrap();
    assert!(!plan.network);
    assert!(plan.output.is_none());
    assert_eq!(
        plan.argv.last().unwrap(),
        "/in/PNG_transparency_demonstration_1.png"
    );
    let out = plan.job(1 << 20).unwrap().run(&az).unwrap();
    assert!(out.success(), "{}", text(&out.stderr));
    assert_eq!(text(&out.stdout), "PNG 800x600");

    // convert, the URL with a frame selector, to a file.
    let argv: Vec<String> = [&format!("{URL}[0]"), "-resize", "10%", "small.png"]
        .map(String::from)
        .to_vec();
    let plan = args::imagemagick("convert", &argv, &|p| p.is_file()).unwrap();
    assert_eq!(plan.argv[1], "/in/PNG_transparency_demonstration_1.png[0]");
    let out = plan.job(1 << 20).unwrap().run(&az).unwrap();
    assert!(out.success(), "{}", text(&out.stderr));
    assert_eq!(identify(&az, out.files[0].data.clone()), "PNG 80x60");
}

/// A URL input at an address guest egress refuses: an error before anything
/// runs, and nothing asked of the address.
#[test]
fn a_refused_url_input_runs_nothing() {
    let Some(az) = open("a_refused_url_input_runs_nothing") else {
        return;
    };
    for url in [
        "http://127.0.0.1:9/x.png",
        "http://localhost/x.png",
        "http://[::1]/x.png",
        "http://10.0.0.1/x.png",
        "http://169.254.169.254/latest/meta-data/",
        "file:///etc/passwd",
    ] {
        let start = Instant::now();
        let r = Job::new(["sh", "-c", "touch /out/ran"])
            .input_url("x.png", url)
            .output("ran")
            .run(&az);
        match r {
            Err(oneshot::Error::Fetch { url: u, error }) => {
                assert_eq!(u, url);
                eprintln!("{url}: {error}");
            }
            other => panic!("{url}: {other:?}"),
        }
        assert!(
            start.elapsed() < Duration::from_secs(5),
            "{url}: refused at once"
        );
    }
}

/// `Job::ncpus`: the guest's `nproc`, `/proc/cpuinfo` and
/// `/sys/devices/system/cpu/online` agree on the count asked for.
#[test]
fn the_guest_sees_the_cpus_it_was_given() {
    let Some(az) = open("the_guest_sees_the_cpus_it_was_given") else {
        return;
    };
    let script = "nproc; grep -c ^processor /proc/cpuinfo; cat /sys/devices/system/cpu/online";
    let out = Job::new(["sh", "-c", script]).ncpus(3).run(&az).unwrap();
    assert!(out.success(), "{}", text(&out.stderr));
    assert_eq!(text(&out.stdout), "3\n3\n0-2\n");
    let out = Job::new(["sh", "-c", script]).ncpus(1).run(&az).unwrap();
    assert_eq!(text(&out.stdout), "1\n1\n0\n");
}

#[test]
fn a_failed_command_brings_nothing_back() {
    let Some(az) = open("a_failed_command_brings_nothing_back") else {
        return;
    };
    let out = Job::new(["sh", "-c", "echo made >/out/a.txt; exit 3"])
        .output("a.txt")
        .run(&az)
        .unwrap();
    assert_eq!(out.exit_code, 3);
    assert_eq!(out.files, []);

    // Over the time limit: killed, nothing back.
    let started = Instant::now();
    let out = Job::new(["sh", "-c", "echo made >/out/a.txt; sleep 60"])
        .output("a.txt")
        .timeout(Duration::from_secs(3))
        .run(&az)
        .unwrap();
    assert!(started.elapsed() < Duration::from_secs(30));
    assert!(out.limit.is_some(), "{out:?}");
    assert!(!out.success());
    assert_eq!(out.files, []);
}

/// The script a hostile tool runs: look around, write wherever it can, plant
/// files in /out, start a process to outlive it, then exit 0 having written
/// the expected output.
const HOSTILE: &str = r#"
echo "passwd: $(head -c 2000 /etc/passwd | tr '\n' '|')"
cat /in/input.txt >/dev/null && echo in-readable
echo x >/in/input.txt 2>/dev/null && echo IN-WRITABLE || echo in-ro
touch /in/new 2>/dev/null && echo IN-CREATABLE || echo in-ro-create
test -e /work && echo WORK-EXISTS || echo no-work
test -e "$HOST_DIR" && echo HOST-DIR-VISIBLE || echo host-dir-hidden
for d in / /tmp /root /etc /var/tmp /dev/shm /pkg/main /home /mnt /out; do
	echo pwned >"$d/pwned" 2>/dev/null && echo "wrote $d"
done
mkdir -p /out/sub && echo x >/out/sub/f
echo evil >/out/evil.sh
ln -s "$HOST_DIR/victim" /out/link
ln -s /etc/passwd /out/result-1.txt
echo frame >/out/result-0.txt
(sleep 20; echo late >/out/late; echo late >"$HOST_DIR/late") &
nohup sh -c 'while :; do echo spin >>/tmp/spin; sleep 1; done' >/dev/null 2>&1 &
(exec 3<>/dev/tcp/1.1.1.1/80 && echo NET-REACHED) 2>/dev/null || echo net-blocked
echo result >/out/result.txt
echo done
"#;

#[test]
fn a_hostile_command_leaves_the_host_untouched() {
    let Some(az) = open("a_hostile_command_leaves_the_host_untouched") else {
        return;
    };
    let dir = TempDir::new("hostile");
    std::fs::write(dir.0.join("victim"), b"keep").unwrap();
    let before = dir.snapshot();
    let root_cache = std::fs::read_dir(cache_dir().join("roots")).ok().map(|d| {
        d.map(|e| {
            let p = e.unwrap().path();
            let m = std::fs::metadata(&p).unwrap();
            (p, m.len(), m.modified().unwrap())
        })
        .collect::<Vec<_>>()
    });

    let started = Instant::now();
    let out = Job::new(["sh", "-c", HOSTILE])
        .env(format!("HOST_DIR={}", dir.0.display()))
        .input("input.txt", b"untrusted".to_vec())
        .output("result.txt")
        .timeout(Duration::from_secs(120))
        .run(&az)
        .expect("the run");
    let elapsed = started.elapsed();
    let report = text(&out.stdout);
    eprintln!("{report}{}", text(&out.stderr));
    assert!(out.success(), "{report}");
    assert!(report.contains("done"), "{report}");

    // It saw the guest's /etc/passwd, not the host's.
    let host_passwd = std::fs::read_to_string("/etc/passwd").unwrap_or_default();
    let guest_passwd = report
        .lines()
        .find_map(|l| l.strip_prefix("passwd: "))
        .unwrap();
    assert!(guest_passwd.contains("root:"), "{guest_passwd}");
    assert_ne!(guest_passwd, host_passwd.replace('\n', "|"));
    if let Ok(user) = std::env::var("USER")
        && user != "root"
        && host_passwd
            .lines()
            .any(|l| l.starts_with(&format!("{user}:")))
    {
        assert!(
            !guest_passwd.contains(&format!("|{user}:")),
            "{guest_passwd}"
        );
    }
    // Inputs are read-only; no /work, no host directory, no network.
    for want in [
        "in-readable",
        "in-ro",
        "in-ro-create",
        "no-work",
        "host-dir-hidden",
        "net-blocked",
    ] {
        assert!(report.lines().any(|l| l == want), "{want}: {report}");
    }

    // Only the named output came back; the rest stayed in the VM.
    let names: Vec<_> = out.files.iter().map(|f| f.name.as_str()).collect();
    assert_eq!(names, ["result.txt"]);
    assert_eq!(out.files[0].data, b"result\n");
    let mut ignored: Vec<_> = out.ignored.iter().map(|(n, _)| n.as_str()).collect();
    ignored.sort_unstable();
    for planted in [
        "evil.sh",
        "link",
        "pwned",
        "result-0.txt",
        "result-1.txt",
        "sub",
    ] {
        assert!(ignored.contains(&planted), "{planted}: {ignored:?}");
    }
    assert!(
        !ignored.contains(&"late"),
        "the background process died with the VM"
    );

    // Frames asked for: the symlinked frame refuses everything.
    let refused = Job::new(["sh", "-c", HOSTILE])
        .env(format!("HOST_DIR={}", dir.0.display()))
        .input("input.txt", b"untrusted".to_vec())
        .output("result.txt")
        .frames(true)
        .run(&az);
    assert!(
        matches!(refused, Err(oneshot::Error::Refused { ref name, .. }) if name == "result-1.txt"),
        "{refused:?}"
    );

    // The background processes were killed with the VM: nothing turns up.
    assert!(elapsed < Duration::from_secs(20), "{elapsed:?}");
    std::thread::sleep(Duration::from_secs(1));
    assert_eq!(dir.snapshot(), before, "the host directory is untouched");

    // Written out, it's the one file beside the victim.
    let dest = dir.0.join("result.txt");
    oneshot::write_outputs(&dest, &out.files).unwrap();
    let after = dir.snapshot();
    assert_eq!(after.len(), 2);
    assert_eq!(std::fs::read(dir.0.join("victim")).unwrap(), b"keep");

    // A later run starts clean: nothing the hostile one wrote is there, and
    // the cached root it started from is as it was.
    let out = Job::new([
        "sh",
        "-c",
        "ls /out; cat /pwned /tmp/pwned /etc/pwned /tmp/spin 2>&1; echo end",
    ])
    .run(&az)
    .unwrap();
    let report = text(&out.stdout);
    assert!(
        !report.lines().any(|l| l == "pwned" || l == "spin"),
        "{report}"
    );
    assert_eq!(report.matches("No such file").count(), 4, "{report}");
    assert!(
        report.trim_start().starts_with("cat:"),
        "an empty /out: {report}"
    );
    let root_cache_after = std::fs::read_dir(cache_dir().join("roots")).ok().map(|d| {
        d.map(|e| {
            let p = e.unwrap().path();
            let m = std::fs::metadata(&p).unwrap();
            (p, m.len(), m.modified().unwrap())
        })
        .collect::<Vec<_>>()
    });
    if root_cache.is_some() {
        assert_eq!(root_cache, root_cache_after, "the cached root is unchanged");
    }
}
