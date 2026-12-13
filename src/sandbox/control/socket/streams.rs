//! Bidirectional attached streams. A blocked guest read or write must not
//! block a resume, stop, or another attachment on the same connection.

use std::collections::BTreeMap;
use std::io;
#[cfg(feature = "vnc")]
use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread;
use std::time::Duration;

use super::{Controller, Output, wire};
use crate::sandbox::control::ExecSession;

enum Endpoint {
    Process(ExecSession),
    #[cfg(feature = "vnc")]
    Vnc(super::UnixStream),
}

fn size(cols: &str, rows: &str) -> Result<(u16, u16), String> {
    let dim = |s: &str| {
        s.parse::<u16>()
            .ok()
            .filter(|&n| n != 0)
            .ok_or("invalid terminal size".to_owned())
    };
    Ok((dim(cols)?, dim(rows)?))
}

impl Endpoint {
    fn open(ctl: &Controller, words: &[&str], params: &[&str]) -> Result<Self, String> {
        match words {
            ["attach", pid] if params.is_empty() => ctl
                .attach(pid.parse().map_err(|_| "invalid PID")?)
                .map(Self::Process),
            ["exec", args @ ..] => {
                let tty = match args {
                    [] => None,
                    ["tty", cols, rows] => Some(size(cols, rows)?),
                    _ => return Err("expected exec [tty COLS ROWS]".to_owned()),
                };
                if params.first().is_none_or(|p| p.is_empty()) {
                    return Err("missing guest program".to_owned());
                }
                ctl.exec(params.iter().map(|s| (*s).to_owned()).collect(), tty)
                    .map(Self::Process)
            }
            #[cfg(feature = "vnc")]
            ["vnc"] if params.is_empty() => {
                let console = ctl
                    .console()
                    .filter(|c| c.screen.is_some())
                    .ok_or("no screen attached")?;
                let (local, peer) = super::UnixStream::pair().map_err(|e| e.to_string())?;
                thread::Builder::new()
                    .name("nixvm-control-rfb".into())
                    .spawn(move || {
                        let _ = crate::vnc::serve_stream(console, peer);
                    })
                    .map_err(|e| e.to_string())?;
                Ok(Self::Vnc(local))
            }
            #[cfg(not(feature = "vnc"))]
            ["vnc"] => Err("nixvm built without the vnc feature".into()),
            _ => Err("unexpected arguments".into()),
        }
    }

    fn cancel(&self) {
        match self {
            Self::Process(p) => p.cancel(),
            #[cfg(feature = "vnc")]
            Self::Vnc(s) => {
                let _ = s.shutdown(super::Shutdown::Both);
            }
        }
    }

    fn input(&self, frame: &wire::Frame) -> Result<(), String> {
        match (self, frame.kind.as_str()) {
            (Self::Process(p), "data") => p.write(&frame.payload),
            (Self::Process(p), "eof") => {
                p.close_stdin();
                Ok(())
            }
            (Self::Process(p), "resize") => {
                let text =
                    std::str::from_utf8(&frame.payload).map_err(|_| "invalid terminal size")?;
                let (cols, rows) = text.split_once(' ').ok_or("expected COLS ROWS")?;
                let (cols, rows) = size(cols, rows)?;
                p.resize(cols, rows)
            }
            #[cfg(feature = "vnc")]
            (Self::Vnc(s), "data") => (&*s).write_all(&frame.payload).map_err(|e| e.to_string()),
            #[cfg(feature = "vnc")]
            (Self::Vnc(s), "eof") => s
                .shutdown(super::Shutdown::Write)
                .map_err(|e| e.to_string()),
            _ => Err("unknown input frame".into()),
        }
    }

    fn read(&self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            Self::Process(p) => p.read(buf),
            #[cfg(feature = "vnc")]
            Self::Vnc(s) => io::Read::read(&mut &*s, buf),
        }
    }
}

struct Stream {
    id: u64,
    out: Output,
    endpoint: Endpoint,
    done: AtomicBool,
    detached: Mutex<Option<i32>>,
}

impl Stream {
    // Check completion under the writer lock. No trailing data or ack
    // after the one terminal reply, even if both halves finish together.
    fn send(&self, kind: &str, body: &[u8]) -> io::Result<()> {
        let mut out = self.out.0.lock().unwrap();
        if self.done.load(Ordering::Acquire) {
            return Err(io::ErrorKind::BrokenPipe.into());
        }
        let result = wire::send(&mut *out, self.id, kind, body);
        if result.is_err() {
            let _ = out.shutdown(super::Shutdown::Both);
        }
        result
    }

    fn finish(&self, result: Result<String, String>) {
        if !self.done.swap(true, Ordering::AcqRel) {
            let result = match *self.detached.lock().unwrap() {
                Some(pid) => Ok(format!("detached {pid}\n")),
                None => result,
            };
            if result.is_err() {
                self.endpoint.cancel();
            }
            let _ = self.out.reply(self.id, result);
        }
    }

    fn detach(&self) {
        match &self.endpoint {
            Endpoint::Process(p) => {
                // Waking read/wait hands completion to the output pump. It
                // sends any bytes already read before the detach reply.
                let mut detached = self.detached.lock().unwrap();
                if !self.done.load(Ordering::Acquire) && p.detach().is_ok() {
                    *detached = Some(p.pid());
                }
            }
            #[cfg(feature = "vnc")]
            Endpoint::Vnc(_) => self.finish(Err("detach requires a process".into())),
        }
    }

    fn output(&self) -> Result<String, String> {
        let ready = match &self.endpoint {
            Endpoint::Process(p) => format!(
                "pid {}\nmode {}\n",
                p.pid(),
                if p.is_tty() { "tty" } else { "pipe" }
            ),
            #[cfg(feature = "vnc")]
            Endpoint::Vnc(_) => String::new(),
        };
        self.send("ready", ready.as_bytes())
            .map_err(|e| e.to_string())?;
        let mut buf = [0; 16 * 1024];
        loop {
            let n = self.endpoint.read(&mut buf).map_err(|e| e.to_string())?;
            if n == 0 {
                break;
            }
            self.send("data", &buf[..n]).map_err(|e| e.to_string())?;
        }
        if self.done.load(Ordering::Acquire) {
            return Err("cancelled".into());
        }
        match &self.endpoint {
            Endpoint::Process(p) => p.wait().map(|code| format!("exit {code}\n")),
            #[cfg(feature = "vnc")]
            Endpoint::Vnc(_) => Ok(String::new()),
        }
    }

    fn input(&self, rx: &mpsc::Receiver<wire::Frame>) {
        while !self.done.load(Ordering::Acquire) {
            match rx.recv_timeout(Duration::from_millis(250)) {
                Ok(frame) if frame.kind == "detach" => {
                    self.detach();
                    break;
                }
                Ok(frame) => {
                    if let Err(e) = self.endpoint.input(&frame) {
                        // A final write can race a child's exit. Let output
                        // drain to its real exit status in that case.
                        if frame.kind == "resize" {
                            self.finish(Err(e));
                        }
                        break;
                    }
                    if frame.kind == "data" && self.send("ack", &[]).is_err() {
                        break;
                    }
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }
    }
}

struct Active {
    stream: Arc<Stream>,
    input: mpsc::SyncSender<wire::Frame>,
}

impl Drop for Active {
    fn drop(&mut self) {
        if !self.stream.done.swap(true, Ordering::AcqRel) {
            self.stream.endpoint.cancel();
        }
    }
}

#[derive(Default)]
pub(super) struct Streams(BTreeMap<u64, Active>);

impl Streams {
    pub(super) fn active(&self) -> bool {
        self.0
            .values()
            .any(|a| !a.stream.done.load(Ordering::Acquire))
    }

    pub(super) fn open(
        &mut self,
        id: u64,
        words: &[&str],
        params: &[&str],
        ctl: &Controller,
        out: Output,
    ) -> Result<Option<String>, String> {
        self.0.retain(|_, a| !a.stream.done.load(Ordering::Acquire));
        if self.0.len() >= 16 {
            return Err("too many active streams".into());
        }
        // Start detached without a reader thread, so that even the very
        // first output is available on a later attach.
        if let ["exec", "detached", args @ ..] = words {
            let mut command = vec!["exec"];
            command.extend_from_slice(args);
            let endpoint = Endpoint::open(ctl, &command, params)?;
            return match endpoint {
                Endpoint::Process(p) => {
                    p.detach()?;
                    Ok(Some(format!("pid {}\n", p.pid())))
                }
                #[cfg(feature = "vnc")]
                Endpoint::Vnc(_) => unreachable!(),
            };
        }
        let endpoint = Endpoint::open(ctl, words, params)?;
        let stream = Arc::new(Stream {
            id,
            out,
            endpoint,
            done: AtomicBool::new(false),
            detached: Mutex::new(None),
        });
        let (input, rx) = mpsc::sync_channel(8);
        let active = Active {
            stream: stream.clone(),
            input,
        };
        let reader = stream.clone();
        thread::Builder::new()
            .name("nixvm-control-input".into())
            .spawn(move || reader.input(&rx))
            .map_err(|e| e.to_string())?;
        thread::Builder::new()
            .name("nixvm-control-output".into())
            .spawn(move || stream.finish(stream.output()))
            .map_err(|e| e.to_string())?;
        self.0.insert(id, active);
        Ok(None)
    }

    pub(super) fn input(&self, frame: wire::Frame) -> io::Result<()> {
        if !matches!(
            frame.kind.as_str(),
            "data" | "resize" | "cancel" | "eof" | "detach"
        ) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unknown message kind",
            ));
        }
        // Input can cross the process's exit in flight. Ignore stale data.
        let Some(active) = self.0.get(&frame.id) else {
            return Ok(());
        };
        if frame.kind == "cancel" {
            active.stream.finish(Err("cancelled".into()));
        } else if let Err(mpsc::TrySendError::Full(_)) = active.input.try_send(frame) {
            active
                .stream
                .finish(Err("input queue full, wait for ack".into()));
        }
        Ok(())
    }
}
