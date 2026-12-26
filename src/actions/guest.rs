//! A job's VM: started once, kept alive by a first process that only waits,
//! and given each step as a process of its own through the sandbox's
//! [`Controller`]. Everything the runner puts into or takes out of the guest
//! goes through such processes' input and output: the host reads and writes
//! no file in a directory the guest can write to, so nothing a step plants
//! there (a symlink out of the share, say) is followed on the host.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::Duration;

use crate::sandbox::control::Controller;
use crate::sandbox::{RunOutcome, SandboxBuilder};

/// A running job VM.
pub struct Vm {
    ctl: Controller,
    run: Option<std::thread::JoinHandle<Result<RunOutcome, String>>>,
}

/// How a process in the guest ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Exit {
    pub code: i32,
    /// It was killed for taking longer than it was given.
    pub timed_out: bool,
}

impl Vm {
    /// Start the VM `builder` describes, with a first process that waits
    /// forever. Returns once it runs (an image is pulled first if need be).
    ///
    /// # Errors
    /// Why it did not start: no such image, no `/bin/sh` in it.
    pub fn start(builder: SandboxBuilder) -> Result<Self, String> {
        let sandbox = builder
            .entrypoint(["/bin/sh"])
            .command(["-c", "while :; do sleep 3600; done"])
            .stdin(std::io::empty())
            .stdout(std::io::sink())
            .stderr(std::io::sink())
            .build();
        let ctl = sandbox.controller();
        let run = std::thread::Builder::new()
            .name("actions-vm".into())
            .spawn(move || sandbox.execute().map_err(|e| e.to_string()))
            .map_err(|e| e.to_string())?;
        while !ctl.is_running() {
            if run.is_finished() {
                return Err(match run.join() {
                    Ok(Ok(o)) => {
                        format!("the VM's first process ended (exit code {})", o.exit_code)
                    }
                    Ok(Err(e)) => e,
                    Err(_) => "the VM's thread panicked".into(),
                });
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        Ok(Self {
            ctl,
            run: Some(run),
        })
    }

    /// Run `argv` in the guest: `stdin` is its input, `output` hears what it
    /// writes (stdout and stderr together) as it comes, and it is killed
    /// after `timeout`.
    ///
    /// # Errors
    /// A program that can't be started, a VM that stopped.
    pub fn exec(
        &self,
        argv: &[&str],
        stdin: Option<&[u8]>,
        output: &mut dyn FnMut(&[u8]),
        timeout: Option<Duration>,
    ) -> Result<Exit, String> {
        let session = self
            .ctl
            .exec(argv.iter().map(|a| (*a).to_owned()).collect(), None)
            .map_err(|e| format!("{}: {e}", argv.first().copied().unwrap_or("")))?;
        let timed_out = AtomicBool::new(false);
        let (done, wait) = mpsc::channel::<()>();
        let code = std::thread::scope(|s| {
            s.spawn(|| {
                if let Some(data) = stdin {
                    let _ = session.write(data);
                }
                session.close_stdin();
            });
            if let Some(limit) = timeout {
                let (ctl, pid, timed_out) = (&self.ctl, session.pid(), &timed_out);
                s.spawn(move || {
                    if wait.recv_timeout(limit) == Err(mpsc::RecvTimeoutError::Timeout) {
                        timed_out.store(true, Ordering::Relaxed);
                        let _ = ctl.signal(pid, 9);
                    }
                });
            }
            let mut buf = vec![0u8; 64 << 10];
            loop {
                match session.read(&mut buf) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => output(&buf[..n]),
                }
            }
            let code = session.wait();
            drop(done);
            code
        })?;
        Ok(Exit {
            code,
            timed_out: timed_out.load(Ordering::Relaxed),
        })
    }

    /// Run `argv` and collect what it writes.
    ///
    /// # Errors
    /// As [`Vm::exec`].
    pub fn capture(&self, argv: &[&str], stdin: Option<&[u8]>) -> Result<(i32, Vec<u8>), String> {
        let mut out = Vec::new();
        let exit = self.exec(argv, stdin, &mut |b| out.extend_from_slice(b), None)?;
        Ok((exit.code, out))
    }

    /// Run the shell script `script` with arguments `args` (`$1`, …).
    ///
    /// # Errors
    /// As [`Vm::exec`], and a script that fails, with what it wrote.
    pub fn sh(&self, script: &str, args: &[&str], stdin: Option<&[u8]>) -> Result<Vec<u8>, String> {
        let mut argv = vec!["/bin/sh", "-c", script, "sh"];
        argv.extend_from_slice(args);
        let (code, out) = self.capture(&argv, stdin)?;
        if code != 0 {
            // The last lines of what it wrote say why.
            let text = String::from_utf8_lossy(&out);
            let lines: Vec<&str> = text.trim().lines().collect();
            let tail = lines[lines.len().saturating_sub(3)..].join("; ");
            return Err(format!("exit code {code}: {tail}"));
        }
        Ok(out)
    }

    /// Write `data` to the guest's file `path`.
    ///
    /// # Errors
    /// As [`Vm::sh`].
    pub fn write_file(&self, path: &str, data: &[u8]) -> Result<(), String> {
        self.sh("cat > \"$1\"", &[path], Some(data))
            .map(|_| ())
            .map_err(|e| format!("writing {path}: {e}"))
    }

    /// The guest's files `paths`, each as its bytes (empty for one that
    /// isn't there).
    ///
    /// # Errors
    /// As [`Vm::sh`].
    pub fn read_files(&self, paths: &[&str]) -> Result<Vec<Vec<u8>>, String> {
        // Each file as its size on a line, then its bytes.
        let out = self.sh(
            "for f in \"$@\"; do if [ -f \"$f\" ]; then wc -c < \"$f\"; cat \"$f\"; else echo 0; fi; done",
            paths,
            None,
        )?;
        let mut files = Vec::new();
        let mut rest = &out[..];
        for path in paths {
            let bad = || format!("reading {path}: an unexpected reply");
            let nl = rest.iter().position(|b| *b == b'\n').ok_or_else(bad)?;
            let size: usize = String::from_utf8_lossy(&rest[..nl])
                .trim()
                .parse()
                .map_err(|_| bad())?;
            rest = &rest[nl + 1..];
            if size > rest.len() {
                return Err(bad());
            }
            files.push(rest[..size].to_vec());
            rest = &rest[size..];
        }
        Ok(files)
    }

    /// Stop the VM; what its run reported, if it ended in an orderly way.
    pub fn stop(mut self) -> Option<RunOutcome> {
        let _ = self.ctl.stop();
        self.run.take()?.join().ok()?.ok()
    }
}

impl Drop for Vm {
    fn drop(&mut self) {
        if let Some(run) = self.run.take() {
            let _ = self.ctl.stop();
            let _ = run.join();
        }
    }
}
