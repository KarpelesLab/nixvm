//! `nixvm run`, `nixvm shell`, `nixvm pull` and `nixvm images` as a user
//! types them: the root a run gets when it names none, and the shares, time
//! limit and software CPU `run` takes.
//!
//! * The flag tests run a static program (`tests/guest/cli_run.c`, built
//!   with `gcc -static`) on an empty root; they skip themselves (saying so)
//!   without gcc.
//! * A build that can't pull (no `oci` and `fetch` features) must say so
//!   rather than start on an empty root: checked in such a build.
//! * `--pull` and `NIXVM_PULL` are checked against registries nobody answers
//!   for, in a build with the `oci` and `fetch` features: no network.
//! * A local image (`docker save` output, an OCI layout) is started from
//!   the image cache, and a snapshot of a machine on it restored from
//!   there: images made here around the same static program, in a build
//!   with the `oci` and `fetch` features. No network.
//! * `the_default_root_is_pulled_once_then_started_from_the_cache` and
//!   `a_tag_starts_from_the_cache_until_the_registry_is_asked_again` pull the
//!   official Alpine image by digest, through Google's Docker Hub mirror, so
//!   they need the `oci` and `fetch` features and `NIXVM_OCI_TESTS=1`:
//!
//!   ```text
//!   NIXVM_OCI_TESTS=1 cargo test --features oci,fetch --test cli_run -- --nocapture
//!   ```
#![cfg(all(target_os = "linux", feature = "cli"))]

use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

const NIXVM: &str = env!("CARGO_BIN_EXE_nixvm");

/// A fresh directory for `tag` under the build's scratch space.
fn scratch(tag: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("cli_run")
        .join(tag);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

/// `nixvm <args>` run in `dir`, with nothing on its stdin.
fn nixvm(dir: &Path, args: &[&str]) -> Output {
    Command::new(NIXVM)
        .current_dir(dir)
        .args(args)
        .stdin(Stdio::null())
        .output()
        .unwrap()
}

#[cfg(target_arch = "x86_64")]
mod flags {
    use super::*;
    use std::time::{Duration, Instant};

    /// A work directory for `tag` holding the guest program; `None` (after
    /// saying why) without a compiler that links statically.
    pub(super) fn work(tag: &str) -> Option<PathBuf> {
        let dir = scratch(tag);
        let out = Command::new("gcc")
            .args(["-static", "-O1", "-o"])
            .arg(dir.join("cli_run"))
            .arg("tests/guest/cli_run.c")
            .output();
        match out {
            Ok(o) if o.status.success() => Some(dir),
            Ok(o) => {
                eprintln!("skipping: can't build cli_run: {}", text(&o.stderr));
                None
            }
            Err(e) => {
                eprintln!("skipping: no gcc: {e}");
                None
            }
        }
    }

    #[test]
    fn an_empty_root_runs_a_static_program_from_work() {
        let Some(dir) = work("empty") else { return };
        std::fs::write(dir.join("in.txt"), "from the host\n").unwrap();
        let out = nixvm(
            &dir,
            &[
                "run",
                "--empty-root",
                "--",
                "/work/cli_run",
                "cat",
                "/work/in.txt",
                "write",
                "/work/out.txt",
                "from the guest",
                "cat",
                "/etc/alpine-release",
                "exit",
                "7",
            ],
        );
        assert_eq!(out.status.code(), Some(7), "{out:?}");
        let stdout = text(&out.stdout);
        assert!(stdout.starts_with("from the host\n"), "{stdout}");
        assert!(stdout.contains("write /work/out.txt: ok\n"), "{stdout}");
        // The root is empty: no image was put under it.
        assert!(
            stdout.contains("cat /etc/alpine-release: No such file"),
            "{stdout}"
        );
        assert!(!text(&out.stderr).contains("pulling"), "{out:?}");
        assert_eq!(
            std::fs::read_to_string(dir.join("out.txt")).unwrap(),
            "from the guest"
        );
    }

    #[test]
    fn binds_share_host_directories_read_write_or_read_only() {
        let Some(dir) = work("binds") else { return };
        let (rw, ro) = (scratch("binds-rw"), scratch("binds-ro"));
        std::fs::write(ro.join("r.txt"), "read me\n").unwrap();
        let out = nixvm(
            &dir,
            &[
                "run",
                "--empty-root",
                "-v",
                &format!("{}:/data", rw.display()),
                "--volume",
                &format!("{}:/mnt/deep/ro:ro", ro.display()),
                "--",
                "/work/cli_run",
                "write",
                "/data/w.txt",
                "written",
                "cat",
                "/mnt/deep/ro/r.txt",
                "write",
                "/mnt/deep/ro/x.txt",
                "no",
            ],
        );
        assert!(out.status.success(), "{out:?}");
        assert_eq!(
            text(&out.stdout),
            "write /data/w.txt: ok\nread me\nwrite /mnt/deep/ro/x.txt: Read-only file system\n"
        );
        assert_eq!(
            std::fs::read_to_string(rw.join("w.txt")).unwrap(),
            "written"
        );
        assert!(!ro.join("x.txt").exists());

        // What isn't a share is refused before anything runs.
        for (bad, why) in [
            ("/nonexistent-host-dir:/x".to_string(), "No such file"),
            (rw.display().to_string(), "<host dir>:<guest dir>"),
            (format!("{}:relative", rw.display()), "isn't absolute"),
            (format!("{}:/", rw.display()), "can't be /"),
            (format!("{}:/a/../b", rw.display()), "plain path"),
            (
                format!("{}:/f", dir.join("cli_run").display()),
                "isn't a directory",
            ),
        ] {
            let out = nixvm(
                &dir,
                &["run", "--empty-root", "-v", &bad, "--", "/work/cli_run"],
            );
            assert_eq!(out.status.code(), Some(1), "{bad}: {out:?}");
            assert!(text(&out.stderr).contains(why), "{bad}: {out:?}");
            assert!(out.stdout.is_empty(), "{bad}: {out:?}");
        }
    }

    #[test]
    fn a_read_only_workdir_can_be_read_but_not_written() {
        let Some(dir) = work("workdir-ro") else {
            return;
        };
        std::fs::write(dir.join("in.txt"), "from the host\n").unwrap();
        let args = [
            "--",
            "/work/cli_run",
            "cat",
            "/work/in.txt",
            "write",
            "/work/out.txt",
            "no",
        ];
        let expect = "from the host\nwrite /work/out.txt: Read-only file system\n";
        let out = nixvm(
            &dir,
            &[&["run", "--empty-root", "--workdir-ro"], &args[..]].concat(),
        );
        assert!(out.status.success(), "{out:?}");
        assert_eq!(text(&out.stdout), expect);
        assert!(!dir.join("out.txt").exists());
        // The same for a directory named with --workdir, from elsewhere.
        let elsewhere = scratch("workdir-ro-elsewhere");
        let named = dir.display().to_string();
        let out = nixvm(
            &elsewhere,
            &[
                &["run", "--empty-root", "--workdir", &named, "--workdir-ro"],
                &args[..],
            ]
            .concat(),
        );
        assert!(out.status.success(), "{out:?}");
        assert_eq!(text(&out.stdout), expect);
        assert!(!dir.join("out.txt").exists());
        // No /work at all can't also be a read-only one.
        let out = nixvm(
            &dir,
            &[
                &["run", "--empty-root", "--workdir-ro", "--no-workdir"],
                &args[..],
            ]
            .concat(),
        );
        assert_eq!(out.status.code(), Some(1), "{out:?}");
        assert!(text(&out.stderr).contains("conflicts"), "{out:?}");
    }

    /// nixvm's cache directory inside a share stays out of the guest's
    /// reach for writing: what a later run starts from isn't its to change.
    #[test]
    fn a_share_holding_the_cache_keeps_it_read_only() {
        let Some(dir) = work("cache-inside") else {
            return;
        };
        let cache = dir.join("cache");
        std::fs::create_dir_all(cache.join("images/roots")).unwrap();
        std::fs::write(cache.join("images/roots/kept"), "as it was").unwrap();
        std::fs::create_dir_all(dir.join("real-cache")).unwrap();
        std::os::unix::fs::symlink("real-cache", dir.join("linked-cache")).unwrap();
        let run = |cache: &Path, share: &[&str], words: &[&str]| {
            let out = Command::new(NIXVM)
                .current_dir(&dir)
                .args(["run", "--empty-root"])
                .args(share)
                .args(["--", "/work/cli_run"])
                .args(words)
                .env("NIXVM_CACHE", cache)
                .stdin(Stdio::null())
                .output()
                .unwrap();
            assert!(out.status.success(), "{out:?}");
            text(&out.stdout)
        };
        let erofs = "Read-only file system";
        // In /work: the cache can be read, not written or added to (its
        // parts that aren't there yet can't be made), and the rest of the
        // share is as writable as ever.
        let got = run(
            &cache,
            &[],
            &[
                "cat",
                "/work/cache/images/roots/kept",
                "write",
                "/work/cache/images/roots/kept",
                "changed",
                "write",
                "/work/cache/images/roots/planted",
                "x",
                "write",
                "/work/cache/apkg",
                "x",
                "write",
                "/work/beside.txt",
                "fine",
                "write",
                "/work/cache/unrelated.txt",
                "fine",
            ],
        );
        assert_eq!(
            got,
            format!(
                "as it was\
                 write /work/cache/images/roots/kept: {erofs}\n\
                 write /work/cache/images/roots/planted: {erofs}\n\
                 write /work/cache/apkg: {erofs}\n\
                 write /work/beside.txt: ok\n\
                 write /work/cache/unrelated.txt: ok\n"
            )
        );
        assert_eq!(
            std::fs::read_to_string(cache.join("images/roots/kept")).unwrap(),
            "as it was"
        );
        assert!(!cache.join("images/roots/planted").exists());
        assert!(!cache.join("apkg").exists());
        // The same through a bind, and for a cache reached through a link:
        // by the link's name and by where it leads.
        std::fs::create_dir_all(dir.join("real-cache/images")).unwrap();
        let bind = format!("{}:/data", dir.display());
        let got = run(
            &dir.join("linked-cache"),
            &["-v", &bind],
            &[
                "write",
                "/data/linked-cache/images/x",
                "x",
                "write",
                "/data/real-cache/images/x",
                "x",
                "write",
                "/work/real-cache/images/x",
                "x",
                "write",
                "/data/real-cache/beside",
                "fine",
            ],
        );
        assert_eq!(
            got,
            format!(
                "write /data/linked-cache/images/x: {erofs}\n\
                 write /data/real-cache/images/x: {erofs}\n\
                 write /work/real-cache/images/x: {erofs}\n\
                 write /data/real-cache/beside: ok\n"
            )
        );
        assert!(!dir.join("real-cache/images/x").exists());
        // A share inside the cache is the cache's: read-only, all of it.
        let out = Command::new(NIXVM)
            .current_dir(&dir)
            .args(["run", "--empty-root", "--workdir"])
            .arg(cache.join("images"))
            .args(["-v", &format!("{}:/prog:ro", dir.display())])
            .args(["--", "/prog/cli_run", "write", "/work/roots/planted", "x"])
            .args(["cat", "/work/roots/kept"])
            .env("NIXVM_CACHE", &cache)
            .stdin(Stdio::null())
            .output()
            .unwrap();
        assert!(out.status.success(), "{out:?}");
        assert_eq!(
            text(&out.stdout),
            format!("write /work/roots/planted: {erofs}\nas it was")
        );
        assert!(!cache.join("images/roots/planted").exists());
    }

    /// A guest that only sleeps, with nothing to wake it (`pause()`): with a
    /// time limit the run ends at the limit, as `timeout 1 cmd` would end
    /// it, and not at once as a machine nothing can move; without one it
    /// is still reported as that.
    #[test]
    fn a_timeout_ends_a_guest_that_only_sleeps() {
        let Some(dir) = work("timeout-pause") else {
            return;
        };
        for cpus in ["1", "2"] {
            let start = Instant::now();
            let out = nixvm(
                &dir,
                &["run", "--empty-root", "--cpus", cpus, "--timeout", "1s"]
                    .iter()
                    .chain(&["--", "/work/cli_run", "pause"])
                    .copied()
                    .collect::<Vec<_>>(),
            );
            let took = start.elapsed();
            assert_eq!(out.status.code(), Some(137), "{cpus} CPU: {out:?}");
            assert_eq!(text(&out.stdout), "pausing\n", "{cpus} CPU");
            let stderr = text(&out.stderr);
            assert!(stderr.contains("run time limit"), "{cpus} CPU: {stderr}");
            assert!(!stderr.contains("deadlock"), "{cpus} CPU: {stderr}");
            // Not before the limit (how long after is the host's business).
            assert!(took >= Duration::from_secs(1), "{cpus} CPU: {took:?}");

            let out = nixvm(
                &dir,
                &["run", "--empty-root", "--cpus", cpus]
                    .iter()
                    .chain(&["--", "/work/cli_run", "pause"])
                    .copied()
                    .collect::<Vec<_>>(),
            );
            assert_eq!(out.status.code(), Some(1), "{cpus} CPU: {out:?}");
            assert_eq!(text(&out.stdout), "pausing\n", "{cpus} CPU");
            let stderr = text(&out.stderr);
            assert!(stderr.contains("deadlock"), "{cpus} CPU: {stderr}");
            assert!(!stderr.contains("limit"), "{cpus} CPU: {stderr}");
        }
    }

    /// The hidden names of removed files in `dir` that a guest still has
    /// open.
    fn hidden(dir: &Path) -> usize {
        std::fs::read_dir(dir)
            .unwrap()
            .filter(|e| {
                let name = e.as_ref().unwrap().file_name();
                name.to_str().unwrap().starts_with(".nixvm")
            })
            .count()
    }

    /// However the run ends, a file the guest removed and still has open is
    /// gone from the host directory it was in: PID 1 exits with another
    /// process holding it, the run is stopped at its control socket, or its
    /// time is over, or nixvm is told to end by a signal (which it then dies
    /// of). `SIGKILL` alone leaves it.
    #[test]
    fn no_removed_file_is_left_on_the_host() {
        use std::io::{BufRead, BufReader, Write};
        use std::os::unix::process::ExitStatusExt;
        let Some(dir) = work("removed") else { return };
        // (Socket paths are short.)
        let sock = std::env::temp_dir().join(format!("nixvm-rm-{}", std::process::id()));
        let sock = sock.to_str().unwrap();
        // (A shell's `&` starts its commands with SIGINT ignored, `nohup` with
        // SIGHUP, and nixvm leaves it so.)
        let ignored = |how: &str| {
            use oscall::process::unix::signals::{Disposition, disposition};
            how.parse()
                .is_ok_and(|sig| disposition(sig).is_ok_and(|d| d == Disposition::Ignored))
        };
        let ways = ["exit", "ctl", "timeout", "1", "2", "15", "9"];
        for (cpus, how) in ["1", "2"].into_iter().flat_map(|c| ways.map(|h| (c, h))) {
            if ignored(how) {
                println!("skipping signal {how}, which is ignored here");
                continue;
            }
            let mut args = vec!["run", "--empty-root", "--cpus", cpus];
            match how {
                "ctl" => args.extend(["--control", sock]),
                "timeout" => args.extend(["--timeout", "2s"]),
                _ => {}
            }
            args.extend(["--", "/work/cli_run", "fork", "removed", "/work/f", "sleep"]);
            let mut vm = Command::new(NIXVM)
                .current_dir(&dir)
                .args(&args)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .spawn()
                .unwrap();
            let lines = BufReader::new(vm.stdout.take().unwrap()).lines();
            let seen: Vec<_> = lines
                .map(Result::unwrap)
                .take_while(|l| l != "sleeping")
                .collect();
            assert_eq!(seen, ["removed /work/f: ok"], "{how}, {cpus} CPUs");
            assert_eq!(hidden(&dir), 1, "{how}, {cpus} CPUs: while it's open");
            let mut stdin = vm.stdin.take().unwrap();
            match how {
                "exit" => stdin.write_all(b"\n").unwrap(),
                "ctl" => assert!(
                    nixvm(&dir, &["ctl", "--control", sock, "stop"])
                        .status
                        .success()
                ),
                "timeout" => {}
                sig => {
                    let sig = sig.parse().unwrap();
                    oscall::process::unix::send_signal(vm.id(), sig).unwrap();
                }
            }
            let status = vm.wait().unwrap();
            let what = format!("{how}, {cpus} CPUs: {status:?}");
            match how {
                "exit" | "ctl" => assert_eq!(status.code(), Some(0), "{what}"),
                "timeout" => assert_eq!(status.code(), Some(137), "{what}"),
                sig => assert_eq!(status.signal(), sig.parse().ok(), "{what}"),
            }
            assert_eq!(hidden(&dir), usize::from(how == "9"), "{what}");
            for e in std::fs::read_dir(&dir).unwrap() {
                let e = e.unwrap();
                if e.file_name().to_str().unwrap().starts_with(".nixvm") {
                    std::fs::remove_file(e.path()).unwrap();
                }
            }
        }
    }

    #[test]
    fn a_timeout_ends_the_run() {
        let Some(dir) = work("timeout") else { return };
        let start = Instant::now();
        let out = nixvm(
            &dir,
            &[
                "run",
                "--empty-root",
                "--timeout",
                "1s",
                "--",
                "/work/cli_run",
                "sleep",
            ],
        );
        let took = start.elapsed();
        // Killed as by SIGKILL, and told why.
        assert_eq!(out.status.code(), Some(137), "{out:?}");
        assert_eq!(text(&out.stdout), "sleeping\n");
        assert!(text(&out.stderr).contains("run time limit"), "{out:?}");
        assert!(
            took >= Duration::from_secs(1) && took < Duration::from_secs(30),
            "{took:?}"
        );
        // A run that ends in time keeps its own status.
        let out = nixvm(
            &dir,
            &[
                "run",
                "--empty-root",
                "--timeout",
                "2m",
                "--",
                "/work/cli_run",
                "exit",
                "5",
            ],
        );
        assert_eq!(out.status.code(), Some(5), "{out:?}");
        assert!(!text(&out.stderr).contains("limit"), "{out:?}");
        for bad in ["0", "soon", "-1"] {
            let out = nixvm(
                &dir,
                &[
                    "run",
                    "--empty-root",
                    "--timeout",
                    bad,
                    "--",
                    "/work/cli_run",
                ],
            );
            assert_eq!(out.status.code(), Some(1), "{bad}: {out:?}");
            assert!(text(&out.stderr).contains("--timeout needs"), "{out:?}");
        }
    }

    #[test]
    fn the_software_cpu_runs_it_when_asked() {
        let Some(dir) = work("interp") else { return };
        let out = Command::new(NIXVM)
            .current_dir(&dir)
            .args(["run", "--empty-root", "--interp", "--"])
            .args(["/work/cli_run", "cwd", "exit", "3"])
            .env("NIXVM_TIMING", "1")
            .env_remove("NIXVM_INTERP")
            .stdin(Stdio::null())
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(3), "{out:?}");
        assert_eq!(text(&out.stdout), "/root\n");
        let stderr = text(&out.stderr);
        let backend = stderr
            .lines()
            .find(|l| l.contains("timing: backend:"))
            .unwrap_or_else(|| panic!("no backend named: {stderr}"));
        assert!(
            !backend.contains("kvm") && !backend.contains("hvf"),
            "{backend}"
        );
    }

    /// `run --help` is the usage (with run's flags in it), not a command to
    /// look for in the root.
    #[test]
    fn run_help_documents_its_flags() {
        let dir = scratch("help");
        for args in [&["run", "--help"][..], &["shell", "-h"], &["--help"]] {
            let out = nixvm(&dir, args);
            assert!(out.status.success(), "{out:?}");
            let usage = text(&out.stderr);
            for flag in [
                "-v <host dir>:<guest dir>[:ro]",
                "--volume",
                "--workdir-ro",
                "--timeout <dur>",
                "--interp",
                "--empty-root",
                "NIXVM_DEFAULT_IMAGE",
                "--pull missing|always|never",
                "NIXVM_PULL",
                "nixvm images prune",
                "nixvm shell",
            ] {
                assert!(usage.contains(flag), "{args:?}: no {flag} in:\n{usage}");
            }
            assert!(out.stdout.is_empty(), "{out:?}");
        }
    }

    /// What is written as an option of `run` and isn't one is refused by
    /// name, with the one it looks like: it is not taken for the command.
    #[test]
    fn a_mistyped_option_is_named_not_run() {
        let Some(dir) = work("mistyped") else { return };
        let refused = |args: &[&str], word: &str, meant: Option<&str>| {
            let out = nixvm(&dir, args);
            assert_eq!(out.status.code(), Some(1), "{args:?}: {out:?}");
            assert!(out.stdout.is_empty(), "{args:?}: {out:?}");
            let stderr = text(&out.stderr);
            assert!(
                stderr.contains(&format!("unknown option `{word}`")),
                "{args:?}: {stderr}"
            );
            match meant {
                Some(m) => assert!(
                    stderr.contains(&format!("did you mean `{m}`")),
                    "{args:?}: {stderr}"
                ),
                None => assert!(!stderr.contains("did you mean"), "{args:?}: {stderr}"),
            }
            // Nothing was started to find that out.
            assert!(!stderr.contains("pulling"), "{args:?}: {stderr}");
        };
        fn run<'a>(options: &[&'a str]) -> Vec<&'a str> {
            [&["run", "--empty-root"], options, &["--", "/work/cli_run"]].concat()
        }
        refused(
            &run(&["--netwrok", "none"]),
            "--netwrok",
            Some("--no-network"),
        );
        refused(&run(&["--timout", "5"]), "--timout", Some("--timeout"));
        refused(&run(&["--time", "5"]), "--time", Some("--timeout"));
        refused(&run(&["--memory", "1G"]), "--memory", Some("--mem"));
        refused(&run(&["--Interp"]), "--Interp", Some("--interp"));
        refused(&run(&["-volume", ".:/x"]), "-volume", Some("--volume"));
        refused(&run(&["--frobnicate"]), "--frobnicate", None);
        refused(&run(&["-x"]), "-x", None);
        // After a known option's value, and with no `--` at all.
        refused(
            &[
                "run",
                "--empty-root",
                "--timeout",
                "5",
                "--intrep",
                "/work/cli_run",
            ],
            "--intrep",
            Some("--interp"),
        );
        // `shell` is `run`'s options and /bin/sh.
        let out = nixvm(&dir, &["shell", "--empty-root", "--netwrok"]);
        assert_eq!(out.status.code(), Some(1), "{out:?}");
        let stderr = text(&out.stderr);
        assert!(
            stderr.contains("nixvm shell: unknown option `--netwrok`"),
            "{stderr}"
        );
        let out = nixvm(&dir, &["shell", "--empty-root", "ls"]);
        assert_eq!(out.status.code(), Some(1), "{out:?}");
        assert!(text(&out.stderr).contains("unexpected `ls`"), "{out:?}");

        // A value written with `=` isn't taken for a command either.
        let out = nixvm(&dir, &run(&["--timeout=5"]));
        assert_eq!(out.status.code(), Some(1), "{out:?}");
        let stderr = text(&out.stderr);
        assert!(stderr.contains("`--timeout=5`"), "{stderr}");
        assert!(stderr.contains("`--timeout 5`"), "{stderr}");

        // What follows `--`, or the first word that isn't an option, is the
        // command's own, whatever it looks like.
        let out = nixvm(&dir, &run(&["--timeout", "2m"]));
        assert_eq!(out.status.code(), Some(0), "{out:?}");
        for args in [
            &[
                "run",
                "--empty-root",
                "--",
                "/work/cli_run",
                "cat",
                "--netwrok",
            ][..],
            &["run", "--empty-root", "/work/cli_run", "cat", "--netwrok"],
        ] {
            let out = nixvm(&dir, args);
            assert_eq!(out.status.code(), Some(0), "{args:?}: {out:?}");
            assert!(
                text(&out.stdout).starts_with("cat --netwrok: No such file"),
                "{args:?}: {out:?}"
            );
        }
        // A command that starts with `-` goes after `--`: it is looked for,
        // not refused as an option.
        let out = nixvm(&dir, &["run", "--empty-root", "--", "-x"]);
        assert_ne!(out.status.code(), Some(0), "{out:?}");
        assert!(!text(&out.stderr).contains("unknown option"), "{out:?}");
    }

    /// Every option the usage gives for `run` is one its parser knows.
    #[test]
    fn every_option_run_documents_is_one_it_takes() {
        let dir = scratch("documented");
        let usage = text(&nixvm(&dir, &["--help"]).stderr);
        // The synopsis: the lines of `nixvm run ...` and those continuing
        // them, down to the blank line that ends it.
        let mut options = std::collections::BTreeSet::new();
        let mut of_run = false;
        for line in usage
            .lines()
            .skip_while(|l| !l.starts_with("USAGE"))
            .skip(1)
        {
            let line = line.trim();
            if line.is_empty() {
                break;
            }
            if line.starts_with("nixvm ") {
                of_run = line.starts_with("nixvm run");
            }
            if !of_run {
                continue;
            }
            for word in line.split(|c: char| !(c.is_ascii_alphanumeric() || c == '-')) {
                if word.starts_with("--") && word.len() > 2 || word == "-v" {
                    options.insert(word.to_string());
                }
            }
        }
        assert!(options.len() > 30, "{options:?}");
        for must in ["--timeout", "--no-network", "--pull", "-v", "--control-fd"] {
            assert!(options.contains(must), "{must}: {options:?}");
        }
        for option in &options {
            // Whether it takes a value or not, the parse ends at the
            // second `--bogus` at the latest: nothing is ever started.
            let out = nixvm(&dir, &["run", option, "--bogus", "--bogus"]);
            let stderr = text(&out.stderr);
            assert_eq!(out.status.code(), Some(1), "{option}: {out:?}");
            assert!(
                !stderr.contains(&format!("unknown option `{option}`")),
                "{option}: {stderr}"
            );
        }
    }

    /// The other commands refuse what they don't know the same way, and do
    /// nothing with it: a mistyped option is no file name, image or command.
    #[test]
    fn the_other_commands_name_an_option_they_do_not_have() {
        let dir = scratch("other-commands");
        let refused = |args: &[&str], word: &str, meant: Option<&str>| {
            let out = nixvm(&dir, args);
            assert!(
                matches!(out.status.code(), Some(1 | 2)),
                "{args:?}: {out:?}"
            );
            assert!(out.stdout.is_empty(), "{args:?}: {out:?}");
            let stderr = text(&out.stderr);
            assert!(
                stderr.contains(&format!("unknown option `{word}`")),
                "{args:?}: {stderr}"
            );
            if let Some(m) = meant {
                assert!(
                    stderr.contains(&format!("did you mean `{m}`")),
                    "{args:?}: {stderr}"
                );
            }
        };
        refused(
            &["snapshot", "info", "--jsno", "x.nxs"],
            "--jsno",
            Some("--json"),
        );
        refused(&["snapshot", "ls", "--long", "x.nxs", "/"], "--long", None);
        refused(
            &["snapshot", "extract", "x.nxs", "/f", "--force"],
            "--force",
            None,
        );
        refused(
            &["snapshot", "core", "x.nxs", "--output-file", "core"],
            "--output-file",
            Some("--output"),
        );
        refused(
            &[
                "snapshot",
                "take",
                "--stpo",
                "--control",
                "no.sock",
                "out.nxs",
            ],
            "--stpo",
            Some("--stop"),
        );
        refused(&["restore", "--forse", "x.nxs"], "--forse", Some("--force"));
        refused(&["restore", "-x"], "-x", None);
        refused(
            &["restore", "x.nxs", "--verfy"],
            "--verfy",
            Some("--verify"),
        );
        refused(
            &["ctl", "--contrl", "no.sock", "status"],
            "--contrl",
            Some("--control"),
        );
        refused(
            &["ctl", "--control", "no.sock", "exec", "--tyy", "sh"],
            "--tyy",
            Some("--tty"),
        );
        refused(&["update", "--chek"], "--chek", Some("--check"));
        refused(
            &["update", "--control", "no.sock", "--restrat"],
            "--restrat",
            Some("--restart"),
        );
        // None of them was taken for a file to write.
        let left: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert!(left.is_empty(), "{left:?}");
        #[cfg(all(feature = "oci", feature = "fetch"))]
        {
            let cached = |args: &[&str]| {
                Command::new(NIXVM)
                    .current_dir(&dir)
                    .args(args)
                    .env("NIXVM_CACHE", dir.join("cache"))
                    .env("NIXVM_PULL", "never")
                    .stdin(Stdio::null())
                    .output()
                    .unwrap()
            };
            for (args, word, meant) in [
                (
                    &["pull", "--arhc", "x86_64", "alpine"][..],
                    "--arhc",
                    "--arch",
                ),
                (&["pull", "alpine", "--platform", "x"], "--platform", ""),
                (&["images", "prune", "--al"], "--al", "--all"),
                (
                    &["images", "prune", "--unsued", "3d"],
                    "--unsued",
                    "--unused",
                ),
                (&["images", "--json"], "--json", ""),
            ] {
                let out = cached(args);
                assert_eq!(out.status.code(), Some(1), "{args:?}: {out:?}");
                let stderr = text(&out.stderr);
                assert!(
                    stderr.contains(&format!("unknown option `{word}`")),
                    "{args:?}: {stderr}"
                );
                assert!(
                    meant.is_empty() || stderr.contains(&format!("did you mean `{meant}`")),
                    "{args:?}: {stderr}"
                );
            }
            let out = cached(&["images", "--all"]);
            assert_eq!(out.status.code(), Some(1), "{out:?}");
            assert!(text(&out.stderr).contains("nixvm images prune"), "{out:?}");
            let out = cached(&["pull", "alpine", "busybox"]);
            assert_eq!(out.status.code(), Some(1), "{out:?}");
            assert!(text(&out.stderr).contains("one image at a time"), "{out:?}");
        }
        #[cfg(feature = "apkg")]
        {
            for tool in ["convert", "magick", "ffprobe"] {
                refused(
                    &[tool, "--timout", "5", "a.png", "b.png"],
                    "--timout",
                    Some("--timeout"),
                );
            }
        }
    }

    #[test]
    fn roots_are_one_or_another() {
        let Some(dir) = work("roots") else { return };
        for other in [&["--root", "."][..], &["--image", "alpine"]] {
            let out = nixvm(
                &dir,
                &[&["run", "--empty-root"], other, &["--", "/work/cli_run"]].concat(),
            );
            assert_eq!(out.status.code(), Some(1), "{out:?}");
            let stderr = text(&out.stderr);
            assert!(stderr.contains("different roots"), "{stderr}");
            assert!(stderr.contains(other[0]), "{stderr}");
        }
    }
}

/// A build without the features that pull has no default root to give, and
/// says so: it doesn't start the command on an empty root.
#[cfg(not(all(feature = "oci", feature = "fetch")))]
#[test]
fn a_build_that_cannot_pull_says_so_when_no_root_is_given() {
    let dir = scratch("cannot-pull");
    for args in [&["run", "--", "/bin/true"][..], &["shell"]] {
        let out = nixvm(&dir, args);
        assert_eq!(out.status.code(), Some(1), "{out:?}");
        let stderr = text(&out.stderr);
        for word in [
            "no root given",
            "`oci`",
            "`fetch`",
            "--root",
            "--empty-root",
        ] {
            assert!(stderr.contains(word), "{word}: {stderr}");
        }
        // Not the empty root's "cannot read PID 1".
        assert!(!stderr.contains("PID 1"), "{stderr}");
    }
}

#[cfg(all(feature = "oci", feature = "fetch"))]
mod default_root {
    use super::*;

    /// The official Alpine image as `nixvm::image::ALPINE` pins it, from
    /// Google's mirror of Docker Hub (which rate-limits).
    fn mirror() -> String {
        let digest = nixvm::image::ALPINE.split('@').nth(1).unwrap();
        format!("mirror.gcr.io/library/alpine@{digest}")
    }

    /// The same image at a registry nobody answers for: found by its digest
    /// in the cache or not at all.
    fn nowhere() -> String {
        let digest = nixvm::image::ALPINE.split('@').nth(1).unwrap();
        format!("127.0.0.1:1/library/alpine@{digest}")
    }

    struct Env {
        work: PathBuf,
        cache: PathBuf,
    }

    impl Env {
        /// `nixvm <args>` in the work directory, its default image `image`,
        /// with `stdin` on its standard input.
        fn run_with(&self, image: &str, args: &[&str], stdin: &str) -> Output {
            use std::io::Write;
            let mut child = Command::new(NIXVM)
                .current_dir(&self.work)
                .args(args)
                .env("NIXVM_CACHE", &self.cache)
                .env("NIXVM_DEFAULT_IMAGE", image)
                .env_remove("NIXVM_NET")
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .unwrap();
            child
                .stdin
                .take()
                .unwrap()
                .write_all(stdin.as_bytes())
                .unwrap();
            child.wait_with_output().unwrap()
        }

        fn run(&self, image: &str, args: &[&str]) -> Output {
            self.run_with(image, args, "")
        }

        /// The one root in the cache.
        fn root(&self) -> PathBuf {
            let roots: Vec<_> = std::fs::read_dir(self.cache.join("images/roots"))
                .unwrap()
                .map(|e| e.unwrap().path())
                .filter(|p| p.extension().is_some_and(|e| e == "sqfs"))
                .collect();
            assert_eq!(roots.len(), 1, "{roots:?}");
            roots[0].clone()
        }
    }

    /// The lines of `out`'s stderr that announce a pull.
    fn pulls(out: &Output) -> Vec<String> {
        text(&out.stderr)
            .lines()
            .filter(|l| l.contains("pulling the default root"))
            .map(str::to_string)
            .collect()
    }

    /// `nixvm <args>` with an empty cache at `cache` and `vars` set.
    fn offline(cache: &Path, vars: &[(&str, &str)], args: &[&str]) -> Output {
        Command::new(NIXVM)
            .current_dir(cache)
            .args(args)
            .env("NIXVM_CACHE", cache)
            .env_remove("NIXVM_NET")
            .env_remove("NIXVM_PULL")
            .env_remove("NIXVM_DEFAULT_IMAGE")
            .envs(vars.iter().copied())
            .stdin(Stdio::null())
            .output()
            .unwrap()
    }

    #[test]
    fn pull_never_starts_only_what_the_cache_has() {
        let cache = scratch("never-cache");
        // An image nobody has, at a registry nobody answers for.
        let image = "127.0.0.1:1/test/img:1.0";
        let never = |out: &Output| {
            assert_eq!(out.status.code(), Some(1), "{out:?}");
            assert!(out.stdout.is_empty(), "{out:?}");
            let stderr = text(&out.stderr);
            assert!(stderr.contains("isn't in the image cache"), "{stderr}");
            assert!(stderr.contains("`never`"), "{stderr}");
            assert!(!stderr.contains("pulling"), "{stderr}");
        };
        let run = ["run", "--no-workdir", "--image", image, "--", "true"];
        never(&offline(
            &cache,
            &[],
            &[&["run", "--pull", "never"], &run[1..]].concat(),
        ));
        never(&offline(&cache, &[("NIXVM_PULL", "never")], &run));
        // The option says more than the variable.
        never(&offline(
            &cache,
            &[("NIXVM_PULL", "always")],
            &[&["run", "--pull", "never"], &run[1..]].concat(),
        ));
        // Without it the registry is asked, and nobody answers.
        for vars in [&[][..], &[("NIXVM_PULL", "missing")], &[("NIXVM_PULL", "")]] {
            let out = offline(&cache, vars, &run);
            assert_eq!(out.status.code(), Some(1), "{out:?}");
            let stderr = text(&out.stderr);
            assert!(!stderr.contains("isn't in the image cache"), "{stderr}");
        }
        // The default root too: named, not pulled.
        let out = offline(
            &cache,
            &[],
            &["run", "--pull", "never", "--no-workdir", "--", "true"],
        );
        never(&out);
        assert!(text(&out.stderr).contains("the default root"), "{out:?}");
        never(&offline(
            &cache,
            &[("NIXVM_PULL", "never")],
            &["shell", "--no-workdir"],
        ));
        assert!(
            !cache.join("images/blobs").exists(),
            "nothing was fetched: {:?}",
            std::fs::read_dir(cache.join("images")).map(Iterator::count)
        );
    }

    #[test]
    fn a_pull_policy_is_one_of_three() {
        let cache = scratch("policy-cache");
        let run = [
            "--no-workdir",
            "--image",
            "127.0.0.1:1/test/img",
            "--",
            "true",
        ];
        for bad in ["sometimes", "", "Never!"] {
            let out = offline(&cache, &[], &[&["run", "--pull", bad][..], &run].concat());
            assert_eq!(out.status.code(), Some(1), "{out:?}");
            let stderr = text(&out.stderr);
            assert!(
                stderr.contains("--pull needs missing") && stderr.contains("never"),
                "{stderr}"
            );
            assert!(stderr.contains(&format!("`{bad}`")), "{stderr}");
        }
        let out = offline(&cache, &[], &["run", "--pull"]);
        assert_eq!(out.status.code(), Some(1), "{out:?}");
        assert!(text(&out.stderr).contains("--pull needs"), "{out:?}");
        // A variable that says nothing known is said, not taken for the
        // default: `nevr` must not reach the network.
        for args in [&[&["run"][..], &run].concat()[..], &["run", "--", "true"]] {
            let out = offline(&cache, &[("NIXVM_PULL", "nevr")], args);
            assert_eq!(out.status.code(), Some(1), "{out:?}");
            let stderr = text(&out.stderr);
            assert!(stderr.contains("NIXVM_PULL is `nevr`"), "{stderr}");
            assert!(!stderr.contains("pulling"), "{stderr}");
        }
        assert!(!cache.join("images/blobs").exists());
    }

    #[test]
    fn a_tag_starts_from_the_cache_until_the_registry_is_asked_again() {
        if std::env::var_os("NIXVM_OCI_TESTS").is_none_or(|v| v != "1") {
            eprintln!("NIXVM_OCI_TESTS not set; skipping the tag test");
            return;
        }
        let env = Env {
            work: scratch("tag-work"),
            cache: scratch("tag-cache"),
        };
        // The image, in the cache by its digest.
        let out = env.run(&nowhere(), &["pull", &mirror()]);
        assert!(out.status.success(), "{out:?}");
        // A tag of it at a registry nobody answers for, which the cache
        // remembers as naming that digest: what a pull by the tag leaves.
        let tag = "127.0.0.1:1/library/alpine:3.22";
        let digest = nixvm::image::ALPINE.split('@').nth(1).unwrap();
        let reference = nixvm::oci::Reference::parse(tag).unwrap();
        // (For this host, as the pull above.)
        let platform: nixvm::oci::Platform = nixvm::Arch::host_native()
            .unwrap_or(nixvm::Arch::Aarch64)
            .into();
        let record = nixvm::oci::TagRecord::new(&reference, platform, digest, 1_766_000_000);
        let tags = env.cache.join("images/tags");
        std::fs::create_dir_all(&tags).unwrap();
        let record_path = tags.join(nixvm::oci::TagRecord::file_name(&reference, platform));
        std::fs::write(&record_path, record.encode()).unwrap();
        let cat = |more: &[&str]| {
            let args = [
                &["run"][..],
                more,
                &["--image", tag, "--", "cat", "/etc/alpine-release"],
            ]
            .concat();
            env.run(&nowhere(), &args)
        };

        // By default, and when told never to ask, it starts: nobody was
        // asked (nobody is there).
        for more in [&[][..], &["--pull", "missing"], &["--pull", "never"]] {
            let out = cat(more);
            assert!(out.status.success(), "{more:?}: {out:?}");
            assert!(text(&out.stdout).starts_with("3.22."), "{out:?}");
        }
        // The listing says what the tag was, under its root.
        let out = env.run(&nowhere(), &["images"]);
        let listing = text(&out.stdout);
        assert!(
            listing.contains(&format!("    tag {tag} ({platform}) was {digest} asked ")),
            "{listing}"
        );
        // Told to ask, it asks: nobody answers.
        let out = cat(&["--pull", "always"]);
        assert_eq!(out.status.code(), Some(1), "{out:?}");
        assert!(out.stdout.is_empty(), "{out:?}");
        // A record that is no record is no answer either.
        std::fs::write(&record_path, record.encode().replace("3.22", "3.23")).unwrap();
        let out = cat(&[]);
        assert_eq!(out.status.code(), Some(1), "{out:?}");
        let out = cat(&["--pull", "never"]);
        assert!(
            text(&out.stderr).contains("isn't in the image cache"),
            "{out:?}"
        );
        // A prune keeps the record of a root it keeps, and drops it with
        // the root.
        std::fs::write(&record_path, record.encode()).unwrap();
        let out = env.run(&nowhere(), &["images", "prune"]);
        assert!(out.status.success(), "{out:?}");
        assert!(record_path.exists());
        assert!(cat(&[]).status.success());
        let out = env.run(&nowhere(), &["images", "prune", "--all"]);
        assert!(out.status.success(), "{out:?}");
        assert!(!record_path.exists());
    }

    #[test]
    fn the_default_root_is_pulled_once_then_started_from_the_cache() {
        if std::env::var_os("NIXVM_OCI_TESTS").is_none_or(|v| v != "1") {
            eprintln!("NIXVM_OCI_TESTS not set; skipping the default root test");
            return;
        }
        let env = Env {
            work: scratch("default-work"),
            cache: scratch("default-cache"),
        };
        std::fs::write(env.work.join("in.txt"), "from the host\n").unwrap();
        let script = "cat /etc/alpine-release; pwd; cat in.txt; echo $TERM; \
                      echo from the guest > out.txt; exit 7";

        // First use: one line says what is pulled and where it is kept; the
        // command runs in /work on Alpine and its status is ours.
        let out = env.run(&mirror(), &["run", "--", "sh", "-c", script]);
        assert_eq!(out.status.code(), Some(7), "{out:?}");
        let said = pulls(&out);
        assert_eq!(said.len(), 1, "{out:?}");
        assert!(said[0].contains(&mirror()), "{said:?}");
        assert!(
            said[0].contains(&env.cache.join("images").display().to_string()),
            "{said:?}"
        );
        let stdout = text(&out.stdout);
        let mut lines = stdout.lines();
        assert!(
            lines.next().is_some_and(|l| l.starts_with("3.22.")),
            "{stdout}"
        );
        assert_eq!(
            lines.collect::<Vec<_>>(),
            ["/work", "from the host", "xterm"],
            "{stdout}"
        );
        assert_eq!(
            std::fs::read_to_string(env.work.join("out.txt")).unwrap(),
            "from the guest\n"
        );
        let root = env.root();
        let whole = std::fs::read(&root).unwrap();

        // Again: nothing is said, and nobody is asked (there is no registry
        // at that name: the image is found by its digest).
        let out = env.run(&nowhere(), &["run", "--", "cat", "/etc/alpine-release"]);
        assert!(out.status.success(), "{out:?}");
        assert!(text(&out.stdout).starts_with("3.22."), "{out:?}");
        assert!(pulls(&out).is_empty(), "{out:?}");

        // The guest has no network of the host's pull.
        let out = env.run(
            &nowhere(),
            &[
                "run",
                "--",
                "sh",
                "-c",
                "wget -q -T 5 -O- http://example.com; echo status $?",
            ],
        );
        assert!(text(&out.stdout).contains("status 1"), "{out:?}");

        // A shell is the same root, with run's options.
        let out = env.run_with(&nowhere(), &["shell"], "pwd; exit 3\n");
        assert_eq!(out.status.code(), Some(3), "{out:?}");
        assert_eq!(text(&out.stdout), "/work\n");
        let out = env.run_with(&nowhere(), &["shell", "--no-workdir"], "pwd; ls /work\n");
        assert!(text(&out.stdout).starts_with("/\n"), "{out:?}");
        assert!(text(&out.stderr).contains("/work"), "{out:?}");

        // No command is still an error, not Alpine's own.
        let out = env.run(&nowhere(), &["run"]);
        assert_eq!(out.status.code(), Some(1), "{out:?}");
        assert!(text(&out.stderr).contains("no command given"), "{out:?}");

        // The empty root is still there for the asking.
        let out = env.run(&nowhere(), &["run", "--empty-root", "--", "/bin/sh"]);
        assert_eq!(out.status.code(), Some(1), "{out:?}");
        assert!(text(&out.stderr).contains("PID 1"), "{out:?}");

        // The cache lists it, under the name it was pulled as.
        let out = env.run(&nowhere(), &["images"]);
        assert!(out.status.success(), "{out:?}");
        let listing = text(&out.stdout);
        assert!(listing.contains(&mirror()), "{listing}");
        assert!(listing.contains("1 root "), "{listing}");
        let hex = root.file_stem().unwrap().to_string_lossy().into_owned();
        assert!(listing.contains(&format!("sha256:{hex}")), "{listing}");

        // Damaged under its table of hashes (every part of it), it is made
        // again from the cached layers as it is read: the run is right, and
        // so is the file after it.
        let mut damaged = whole.clone();
        for at in (1000..damaged.len() - 4096).step_by(60_000) {
            damaged[at] ^= 0x40;
        }
        std::fs::write(&root, &damaged).unwrap();
        let out = env.run(&nowhere(), &["run", "--", "cat", "/etc/alpine-release"]);
        assert!(out.status.success(), "{out:?}");
        assert!(text(&out.stdout).starts_with("3.22."), "{out:?}");
        assert!(
            std::fs::read(&root).unwrap() == whole,
            "made again as it was"
        );

        // Cut short, it isn't opened at all: made again first.
        std::fs::write(&root, &whole[..whole.len() / 2]).unwrap();
        let out = env.run(&nowhere(), &["run", "--", "cat", "/etc/alpine-release"]);
        assert!(out.status.success(), "{out:?}");
        assert!(text(&out.stdout).starts_with("3.22."), "{out:?}");
        assert_eq!(pulls(&out).len(), 1, "{out:?}");
        assert!(
            std::fs::read(&root).unwrap() == whole,
            "made again as it was"
        );

        // Pruned of everything, and the next run with nobody to ask fails
        // with the reason (not on an empty root).
        let out = env.run(&nowhere(), &["images", "prune", "--all"]);
        assert!(out.status.success(), "{out:?}");
        assert!(text(&out.stdout).starts_with("removed 1 root "), "{out:?}");
        assert!(!root.exists());
        let out = env.run(&nowhere(), &["images"]);
        assert!(text(&out.stdout).starts_with("0 roots "), "{out:?}");
        let out = env.run(&nowhere(), &["run", "--", "cat", "/etc/alpine-release"]);
        assert_eq!(out.status.code(), Some(1), "{out:?}");
        assert!(out.stdout.is_empty(), "{out:?}");
        let stderr = text(&out.stderr);
        assert!(stderr.contains("the default root"), "{stderr}");
        assert!(stderr.contains("--empty-root"), "{stderr}");

        // `pull` fills the cache ahead of time: the run after it says
        // nothing and asks nobody.
        let out = env.run(&nowhere(), &["pull", &mirror()]);
        assert!(out.status.success(), "{out:?}");
        let line = text(&out.stdout);
        assert!(line.contains(&format!("sha256:{hex}")), "{line}");
        assert!(line.contains(&root.display().to_string()), "{line}");
        assert!(
            std::fs::read(&root).unwrap() == whole,
            "the same root again"
        );
        let out = env.run(&nowhere(), &["run", "--", "cat", "/etc/alpine-release"]);
        assert!(out.status.success(), "{out:?}");
        assert!(pulls(&out).is_empty(), "{out:?}");
        // And --image of the same digest starts from the same file.
        let out = env.run(
            &nowhere(),
            &[
                "run",
                "--image",
                &nowhere(),
                "--",
                "cat",
                "/etc/alpine-release",
            ],
        );
        assert!(out.status.success(), "{out:?}");
        assert!(text(&out.stdout).starts_with("3.22."), "{out:?}");
        assert!(pulls(&out).is_empty(), "{out:?}");
    }
}

/// Local images — `docker save` output and OCI layouts, made here around
/// the static guest program — start from the image cache.
#[cfg(all(target_arch = "x86_64", feature = "oci", feature = "fetch"))]
mod local_images {
    use super::*;
    use nixvm::oci::digest_of;
    use std::io::{BufRead, BufReader, Write};

    /// One tar entry: a ustar header and its data.
    fn entry(name: &str, typeflag: u8, mode: u32, data: &[u8]) -> Vec<u8> {
        let mut h = [0u8; 512];
        h[..name.len()].copy_from_slice(name.as_bytes());
        h[100..108].copy_from_slice(format!("{mode:07o}\0").as_bytes());
        h[108..116].copy_from_slice(b"0000000\0");
        h[116..124].copy_from_slice(b"0000000\0");
        h[124..136].copy_from_slice(format!("{:011o}\0", data.len()).as_bytes());
        h[136..148].copy_from_slice(b"00000000000\0");
        h[148..156].fill(b' ');
        h[156] = typeflag;
        h[257..265].copy_from_slice(b"ustar\x0000");
        let sum: u32 = h.iter().map(|&b| u32::from(b)).sum();
        h[148..156].copy_from_slice(format!("{sum:06o}\0 ").as_bytes());
        let mut out = h.to_vec();
        out.extend_from_slice(data);
        out.resize(out.len().div_ceil(512) * 512, 0);
        out
    }

    fn tar(entries: &[Vec<u8>]) -> Vec<u8> {
        let mut out = entries.concat();
        out.resize(out.len() + 1024, 0);
        out
    }

    /// A layer: the guest program as `/bin/cli_run`, and `/etc/release`
    /// saying `says`.
    fn layer(program: &[u8], says: &str) -> Vec<u8> {
        tar(&[
            entry("bin/", b'5', 0o755, b""),
            entry("bin/cli_run", b'0', 0o755, program),
            entry("etc/", b'5', 0o755, b""),
            entry("etc/release", b'0', 0o644, says.as_bytes()),
        ])
    }

    /// The config of an image of `layer` that runs the guest program.
    fn config(layer: &[u8]) -> Vec<u8> {
        format!(
            r#"{{"architecture":"amd64","os":"linux","config":{{"Entrypoint":["/bin/cli_run"]}},"rootfs":{{"type":"layers","diff_ids":["{}"]}}}}"#,
            digest_of(layer)
        )
        .into_bytes()
    }

    /// `docker save` output of an image of `layer`.
    fn saved(layer: &[u8]) -> Vec<u8> {
        tar(&[
            entry(
                "manifest.json",
                b'0',
                0o644,
                br#"[{"Config":"config.json","RepoTags":["test:1"],"Layers":["l/layer.tar"]}]"#,
            ),
            entry("config.json", b'0', 0o644, &config(layer)),
            entry("l/", b'5', 0o755, b""),
            entry("l/layer.tar", b'0', 0o644, layer),
        ])
    }

    /// An OCI layout of an image of `layer` in the directory `dir`: its
    /// manifest's digest.
    fn layout(dir: &Path, layer: &[u8]) -> String {
        let config = config(layer);
        let manifest = format!(
            r#"{{"schemaVersion":2,"mediaType":"application/vnd.oci.image.manifest.v1+json","config":{{"digest":"{}","size":{}}},"layers":[{{"digest":"{}","size":{}}}]}}"#,
            digest_of(&config),
            config.len(),
            digest_of(layer),
            layer.len()
        )
        .into_bytes();
        let index = format!(
            r#"{{"schemaVersion":2,"manifests":[{{"digest":"{}","size":{},"platform":{{"architecture":"amd64","os":"linux"}}}}]}}"#,
            digest_of(&manifest),
            manifest.len()
        );
        let blobs = dir.join("blobs/sha256");
        std::fs::create_dir_all(&blobs).unwrap();
        std::fs::write(dir.join("oci-layout"), r#"{"imageLayoutVersion":"1.0.0"}"#).unwrap();
        std::fs::write(dir.join("index.json"), index).unwrap();
        for blob in [&manifest[..], &config[..], layer] {
            std::fs::write(blobs.join(&digest_of(blob)[7..]), blob).unwrap();
        }
        digest_of(&manifest)
    }

    /// `nixvm <args>` with the image cache at `cache`.
    fn with_cache(cache: &Path, args: &[&str]) -> Output {
        Command::new(NIXVM)
            .current_dir(cache)
            .args(args)
            .env("NIXVM_CACHE", cache)
            .env_remove("NIXVM_NET")
            .env_remove("NIXVM_PULL")
            .stdin(Stdio::null())
            .output()
            .unwrap()
    }

    /// The roots in `cache`, by file name.
    fn roots(cache: &Path) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(cache.join("images/roots"))
            .map(|d| {
                d.map(|e| e.unwrap().file_name().into_string().unwrap())
                    .collect()
            })
            .unwrap_or_default();
        names.sort();
        names
    }

    #[test]
    fn a_saved_archive_is_flattened_once_and_then_started_from_the_cache() {
        let Some(dir) = flags::work("saved") else {
            return;
        };
        let cache = dir.join("cache");
        std::fs::create_dir_all(&cache).unwrap();
        let program = std::fs::read(dir.join("cli_run")).unwrap();
        let layer = layer(&program, "saved\n");
        let bytes = saved(&layer);
        let archive = dir.join("image.tar");
        std::fs::write(&archive, &bytes).unwrap();
        let image = archive.to_str().unwrap();
        let run = ["run", "--no-workdir", "--image", image, "--", "cat"];
        let out = with_cache(&cache, &[&run[..], &["/etc/release"]].concat());
        assert_eq!(text(&out.stdout), "saved\n", "{out:?}");
        assert!(out.status.success(), "{out:?}");
        let made = roots(&cache);
        assert_eq!(made.len(), 1, "{made:?}");
        let root = cache.join("images/roots").join(&made[0]);
        let whole = std::fs::read(&root).unwrap();

        // The next start reads none of the layer: with other bytes where it
        // was, the image is still what its config says it is.
        let at = (0..bytes.len())
            .step_by(512)
            .find(|&at| bytes[at..].starts_with(b"l/layer.tar\0"))
            .expect("the layer's header");
        let mut other = bytes.clone();
        other[at + 512..at + 512 + layer.len()].fill(0x55);
        std::fs::write(&archive, &other).unwrap();
        let out = with_cache(&cache, &[&run[..], &["/etc/release"]].concat());
        assert_eq!(text(&out.stdout), "saved\n", "{out:?}");
        assert!(out.status.success(), "{out:?}");
        assert!(std::fs::read(&root).unwrap() == whole, "not made again");
        // It is listed under the archive's name.
        let out = with_cache(&cache, &["images"]);
        let listing = text(&out.stdout);
        assert!(listing.contains("\n1 root ("), "{listing}");
        assert!(listing.contains("image.tar linux/amd64"), "{listing}");

        // Without the root the layer is read, and isn't what the config
        // pins: refused, and nothing kept of it.
        let out = with_cache(&cache, &["images", "prune", "--all"]);
        assert!(out.status.success(), "{out:?}");
        let out = with_cache(&cache, &[&run[..], &["/etc/release"]].concat());
        assert_eq!(out.status.code(), Some(1), "{out:?}");
        assert!(out.stdout.is_empty(), "{out:?}");
        assert!(text(&out.stderr).contains("digest"), "{out:?}");
        assert_eq!(roots(&cache), Vec::<String>::new());

        // An archive whose config pins no layer is started as before: in
        // memory, with nothing kept.
        let unpinned = tar(&[
            entry(
                "manifest.json",
                b'0',
                0o644,
                br#"[{"Config":"config.json","Layers":["l/layer.tar"]}]"#,
            ),
            entry(
                "config.json",
                b'0',
                0o644,
                br#"{"architecture":"amd64","os":"linux","config":{"Entrypoint":["/bin/cli_run"]}}"#,
            ),
            entry("l/layer.tar", b'0', 0o644, &layer),
        ]);
        std::fs::write(&archive, unpinned).unwrap();
        let out = with_cache(&cache, &[&run[..], &["/etc/release"]].concat());
        assert_eq!(text(&out.stdout), "saved\n", "{out:?}");
        assert_eq!(roots(&cache), Vec::<String>::new());
    }

    /// A machine on the image at `image`, snapshotted and stopped where it
    /// waits for a line after printing `/etc/release`: the snapshot's file.
    fn snapshot_waiting(dir: &Path, cache: &Path, image: &str) -> PathBuf {
        let (sock, snap) = (dir.join("ctl.sock"), dir.join("machine.nxs"));
        let _ = std::fs::remove_file(&snap);
        let mut run = Command::new(NIXVM)
            .current_dir(cache)
            .args(["run", "--no-workdir", "--timeout", "300s", "--control"])
            .arg(&sock)
            .args(["--image", image, "--", "cat", "/etc/release", "wait"])
            .args(["cat", "/etc/release", "exit", "7"])
            .env("NIXVM_CACHE", cache)
            .env_remove("NIXVM_NET")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let stdin = run.stdin.take().unwrap();
        let mut first = String::new();
        BufReader::new(run.stdout.take().unwrap())
            .read_line(&mut first)
            .unwrap();
        assert_eq!(first, "laid out\n", "{:?}", run.wait_with_output());
        let out = Command::new(NIXVM)
            .args(["snapshot", "take", "--stop", "--control"])
            .arg(&sock)
            .arg(&snap)
            .output()
            .unwrap();
        assert!(out.status.success(), "{out:?}");
        drop(stdin);
        let _ = run.wait();
        snap
    }

    /// `nixvm restore <snap>` with the image cache at `cache`, given the
    /// line the guest waits for.
    fn restore(cache: &Path, snap: &Path) -> Output {
        let mut child = Command::new(NIXVM)
            .current_dir(cache)
            .arg("restore")
            .arg(snap)
            .env("NIXVM_CACHE", cache)
            .env_remove("NIXVM_NET")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        child.stdin.take().unwrap().write_all(b"go\n").unwrap();
        child.wait_with_output().unwrap()
    }

    #[test]
    fn a_layout_starts_and_is_restored_from_the_root_in_the_cache() {
        let Some(dir) = flags::work("layout") else {
            return;
        };
        let cache = dir.join("cache");
        std::fs::create_dir_all(&cache).unwrap();
        let program = std::fs::read(dir.join("cli_run")).unwrap();
        let layer = layer(&program, "laid out\n");
        let image = dir.join("image");
        let manifest = layout(&image, &layer);
        let layer_file = image.join("blobs/sha256").join(&digest_of(&layer)[7..]);
        let name = image.to_str().unwrap();
        let run = ["run", "--no-workdir", "--image", name, "--", "cat"];
        let out = with_cache(&cache, &[&run[..], &["/etc/release"]].concat());
        assert_eq!(text(&out.stdout), "laid out\n", "{out:?}");
        // Kept under its manifest's digest, as a registry's copy would be.
        assert_eq!(roots(&cache), [format!("{}.sqfs", &manifest[7..])]);
        let root = cache.join("images/roots").join(&roots(&cache)[0]);
        let whole = std::fs::read(&root).unwrap();
        // The next start takes the manifest and the config, not the layer.
        std::fs::remove_file(&layer_file).unwrap();
        let out = with_cache(&cache, &[&run[..], &["/etc/release"]].concat());
        assert_eq!(text(&out.stdout), "laid out\n", "{out:?}");

        // A snapshot of a machine on it names the image by that digest…
        let snap = snapshot_waiting(&dir, &cache, name);
        let out = with_cache(&cache, &["snapshot", "info", snap.to_str().unwrap()]);
        let info = text(&out.stdout);
        assert!(info.contains(&manifest), "{info}");
        // … and is restored on the root the cache keeps for it, with the
        // layout itself gone.
        std::fs::rename(&image, dir.join("moved")).unwrap();
        let out = restore(&cache, &snap);
        assert_eq!(text(&out.stdout), "laid out\n", "{out:?}");
        assert_eq!(out.status.code(), Some(7), "{out:?}");
        assert!(std::fs::read(&root).unwrap() == whole, "not made again");

        // With neither, there is nothing to restore it on.
        let out = with_cache(&cache, &["images", "prune", "--all"]);
        assert!(out.status.success(), "{out:?}");
        let out = restore(&cache, &snap);
        assert_ne!(out.status.code(), Some(7), "{out:?}");
        assert!(out.stdout.is_empty(), "{out:?}");
        // With the layout back (whole), the root is made in the cache
        // again and the machine restored on it.
        std::fs::rename(dir.join("moved"), &image).unwrap();
        std::fs::write(&layer_file, &layer).unwrap();
        let out = restore(&cache, &snap);
        assert_eq!(text(&out.stdout), "laid out\n", "{out:?}");
        assert_eq!(out.status.code(), Some(7), "{out:?}");
        assert!(std::fs::read(&root).unwrap() == whole, "the same root");

        // Another image at that path is not the one the snapshot is of,
        // in the cache or out of it.
        let out = with_cache(&cache, &["images", "prune", "--all"]);
        assert!(out.status.success(), "{out:?}");
        std::fs::remove_dir_all(&image).unwrap();
        let other = layout(&image, &self::layer(&program, "another\n"));
        assert_ne!(other, manifest);
        let out = restore(&cache, &snap);
        assert_ne!(out.status.code(), Some(7), "{out:?}");
        assert!(out.stdout.is_empty(), "{out:?}");
        assert!(text(&out.stderr).contains("another image"), "{out:?}");
    }
}
