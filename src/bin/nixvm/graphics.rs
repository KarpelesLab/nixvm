//! Keep RFB clients, authentication and compression state with the original
//! CLI. A single private socket connects that frontend to the active VM. At
//! each handoff the worker stops at a request boundary and its successor
//! takes the same endpoint, including any queued but unread requests.

use std::io::{self, Read, Write};
use std::os::fd::{AsFd, OwnedFd};
use std::os::unix::net::UnixStream;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use nixvm::console::{Clipboard, Console, Controls, Frame, Input, PixelFormat, Screen};
use nixvm::sandbox::RestoredSandbox;

const SIZE: u8 = 1;
const GENERATION: u8 = 2;
const FRAME: u8 = 3;
const RESIZE: u8 = 4;
const POINTER: u8 = 5;
const BUTTON: u8 = 6;
const SCROLL: u8 = 7;
const LEAVE: u8 = 8;
const KEY: u8 = 9;
const CLIP_GEN: u8 = 10;
const CLIP_GET: u8 = 11;
const CLIP_SET: u8 = 12;
const PNG: u8 = 13;

const MAX_TEXT: usize = 8 << 20;
const MAX_PIXELS: usize = 8192 * 8192 * 4;
const WAIT: Duration = Duration::from_millis(25);
const TIMEOUT: Duration = Duration::from_secs(10);

struct Worker {
    socket: UnixStream,
    gate: Arc<(Mutex<State>, Condvar)>,
}

#[derive(PartialEq, Eq)]
enum State {
    Running,
    Pausing,
    Paused,
    Retired,
    Failed,
}

static WORKER: Mutex<Option<Worker>> = Mutex::new(None);

/// The supervisor's VNC server only sees this proxy. A VM with sound
/// currently cannot migrate and continues to use its console directly.
pub(super) fn bridge(console: Console) -> io::Result<Console> {
    if console.audio_out.is_some() || console.audio_in.is_some() {
        return Ok(console);
    }
    let (host, guest) = UnixStream::pair()?;
    let controls = console.controls.is_some();
    let clipboard = console.clipboard.is_some();
    start(guest, console, State::Running)?;
    let proxy = Arc::new(Frontend(Mutex::new(host)));
    Ok(Console {
        screen: Some(proxy.clone()),
        controls: controls.then(|| proxy.clone() as Arc<dyn Controls>),
        clipboard: clipboard.then(|| proxy.clone() as Arc<dyn Clipboard>),
        ..Console::default()
    })
}

fn start(socket: UnixStream, console: Console, initial: State) -> io::Result<()> {
    let mut worker = WORKER.lock().unwrap();
    if worker.is_some() {
        return Err(io::Error::other("duplicate graphics channel"));
    }
    let gate = Arc::new((Mutex::new(initial), Condvar::new()));
    let control = Worker {
        socket: socket.try_clone()?,
        gate: gate.clone(),
    };
    std::thread::Builder::new()
        .name("nixvm-screen".into())
        .spawn(move || {
            if serve(&socket, &console, &gate).is_err() {
                *gate.0.lock().unwrap() = State::Failed;
                gate.1.notify_all();
                // The control copy of the descriptor would otherwise leave
                // a viewer blocked forever after a worker-side I/O failure.
                let _ = socket.shutdown(std::net::Shutdown::Both);
            }
        })?;
    *worker = Some(control);
    Ok(())
}

/// Park the source worker before snapshotting input and the display.
pub(super) fn begin() -> io::Result<Option<OwnedFd>> {
    let lock = WORKER.lock().unwrap();
    let Some(worker) = lock.as_ref() else {
        return Ok(None);
    };
    let fd = worker.socket.as_fd().try_clone_to_owned()?;
    let (mutex, cv) = &*worker.gate;
    let mut state = mutex.lock().unwrap();
    if *state != State::Running {
        return Err(io::Error::other("graphics channel unavailable"));
    }
    *state = State::Pausing;
    let (mut state, _) = cv
        .wait_timeout_while(state, TIMEOUT, |s| *s == State::Pausing)
        .unwrap();
    if *state != State::Paused {
        if *state == State::Pausing {
            *state = State::Running;
        }
        return Err(io::Error::other("graphics channel did not pause"));
    }
    Ok(Some(fd))
}

/// The child starts with the inherited endpoint parked. It must not read
/// a single byte before the donor commits the handoff.
pub(super) fn adopt(fd: OwnedFd, vm: &RestoredSandbox) -> io::Result<()> {
    let console = vm
        .console()
        .ok_or_else(|| io::Error::other("missing restored graphical console"))?;
    start(UnixStream::from(fd), console, State::Paused)
}

pub(super) fn activate() {
    finish(false);
}

pub(super) fn finish(committed: bool) {
    let mut lock = WORKER.lock().unwrap();
    if let Some(worker) = &*lock {
        let (mutex, cv) = &*worker.gate;
        let mut state = mutex.lock().unwrap();
        if *state == State::Paused {
            *state = if committed {
                State::Retired
            } else {
                State::Running
            };
        }
        drop(state);
        cv.notify_all();
        if committed {
            *lock = None;
        }
    }
}

// Fixed header followed by text or pixels. Width and height share one word.
fn pack(w: u32, h: u32) -> u64 {
    (u64::from(w) << 32) | u64::from(h)
}
fn unpack(n: u64) -> (u32, u32) {
    ((n >> 32) as u32, n as u32)
}

fn send(mut socket: &UnixStream, op: u8, a: u64, b: u64, data: &[u8]) -> io::Result<()> {
    let mut header = [0; 21];
    header[0] = op;
    header[1..9].copy_from_slice(&a.to_le_bytes());
    header[9..17].copy_from_slice(&b.to_le_bytes());
    header[17..].copy_from_slice(&(data.len() as u32).to_le_bytes());
    socket.write_all(&header)?;
    socket.write_all(data)
}
fn receive(mut socket: &UnixStream, limit: usize) -> io::Result<(u64, u64, Vec<u8>)> {
    let mut h = [0; 20];
    socket.read_exact(&mut h)?;
    let a = u64::from_le_bytes(h[0..8].try_into().unwrap());
    let b = u64::from_le_bytes(h[8..16].try_into().unwrap());
    let len = u32::from_le_bytes(h[16..].try_into().unwrap()) as usize;
    if len > limit {
        return Err(io::Error::other("oversized graphics message"));
    }
    let mut bytes = vec![0; len];
    socket.read_exact(&mut bytes)?;
    Ok((a, b, bytes))
}

fn serve(mut socket: &UnixStream, c: &Console, gate: &(Mutex<State>, Condvar)) -> io::Result<()> {
    let screen = c
        .screen
        .as_ref()
        .ok_or_else(|| io::Error::other("no screen"))?;
    loop {
        {
            let (mutex, cv) = gate;
            let mut state = mutex.lock().unwrap();
            if *state == State::Pausing {
                *state = State::Paused;
                cv.notify_all();
            }
            while *state == State::Paused {
                state = cv.wait(state).unwrap();
            }
            if *state == State::Retired {
                return Ok(());
            }
        }
        // Timeouts are only retriable before consuming the first byte.
        socket.set_read_timeout(Some(WAIT))?;
        let mut op = [0];
        match socket.read_exact(&mut op) {
            Ok(()) => {}
            Err(e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                ) =>
            {
                continue;
            }
            Err(e) => return Err(e),
        }
        socket.set_read_timeout(Some(TIMEOUT))?;
        socket.set_write_timeout(Some(TIMEOUT))?;
        let (a, b, data) = receive(socket, MAX_TEXT)?;
        let mut value = 0;
        let mut answer = Vec::new();
        match op[0] {
            SIZE => {
                let (w, h) = screen.size();
                value = pack(w, h);
            }
            GENERATION => value = screen.generation(),
            FRAME => {
                let mut format = 0;
                let mut size = 0;
                let generation = screen.frame(a, &mut |f| {
                    format = if f.format == PixelFormat::Bgrx8888 {
                        2
                    } else {
                        1
                    };
                    size = pack(f.width, f.height);
                    answer.extend_from_slice(f.data);
                });
                send(socket, format, generation.unwrap_or(0), size, &answer)?;
                continue;
            }
            PNG => answer = screen.capture_png().unwrap_or_default(),
            RESIZE => screen.request_size(a as u32, b as u32),
            CLIP_GEN => value = c.clipboard.as_ref().map_or(0, |clip| clip.generation()),
            CLIP_GET => {
                if let Some(text) = c.clipboard.as_ref().and_then(|clip| clip.get())
                    && text.len() <= MAX_TEXT
                {
                    value = 1;
                    answer = text.into_bytes();
                }
            }
            CLIP_SET => {
                if let Some(clip) = &c.clipboard
                    && let Ok(text) = std::str::from_utf8(&data)
                {
                    clip.set(text);
                }
            }
            kind => {
                let ev = match kind {
                    POINTER => Input::PointerMove {
                        x: f64::from_bits(a),
                        y: f64::from_bits(b),
                    },
                    BUTTON => Input::PointerButton {
                        button: a as u32,
                        pressed: b != 0,
                    },
                    SCROLL => Input::Scroll {
                        dx: f64::from_bits(a),
                        dy: f64::from_bits(b),
                    },
                    LEAVE => Input::PointerLeave,
                    KEY => Input::Key {
                        code: a as u32,
                        pressed: b != 0,
                    },
                    _ => return Err(io::Error::other("unknown graphics request")),
                };
                if let Some(input) = &c.controls {
                    input.input(ev);
                }
            }
        }
        send(socket, 0, value, 0, &answer)?;
    }
}

struct Frontend(Mutex<UnixStream>);
impl Frontend {
    fn call(&self, kind: u8, a: u64, b: u64, data: &[u8]) -> Option<(u8, u64, u64, Vec<u8>)> {
        let socket = self.0.lock().unwrap();
        send(&socket, kind, a, b, data).ok()?;
        let mut op = [0];
        (&*socket).read_exact(&mut op).ok()?;
        let limit = match kind {
            FRAME => MAX_PIXELS,
            // Filter bytes and stored deflate headers add < 64 KiB at 8192².
            PNG => MAX_PIXELS + (64 << 10),
            _ => MAX_TEXT,
        };
        let (value, size, bytes) = receive(&socket, limit).ok()?;
        Some((op[0], value, size, bytes))
    }
    fn value(&self, kind: u8) -> u64 {
        self.call(kind, 0, 0, &[]).map_or(0, |(_, v, _, _)| v)
    }
}

impl Screen for Frontend {
    fn size(&self) -> (u32, u32) {
        unpack(self.value(SIZE))
    }
    fn generation(&self) -> u64 {
        self.value(GENERATION)
    }
    fn frame(&self, since: u64, show: &mut dyn FnMut(Frame<'_>)) -> Option<u64> {
        let (kind, generation, size, bytes) = self.call(FRAME, since, 0, &[])?;
        let format = match kind {
            1 => PixelFormat::Rgba8888,
            2 => PixelFormat::Bgrx8888,
            _ => return None,
        };
        let (width, height) = unpack(size);
        if width > 8192 || height > 8192 || width as usize * height as usize * 4 != bytes.len() {
            return None;
        }
        show(Frame {
            data: &bytes,
            width,
            height,
            stride: width * 4,
            format,
            damage: &[],
        });
        Some(generation)
    }
    fn capture_png(&self) -> Option<Vec<u8>> {
        let (_, _, _, png) = self.call(PNG, 0, 0, &[])?;
        (!png.is_empty()).then_some(png)
    }
    fn request_size(&self, w: u32, h: u32) {
        let _ = self.call(RESIZE, w.into(), h.into(), &[]);
    }
}

impl Controls for Frontend {
    fn input(&self, ev: Input) {
        let (kind, a, b) = match ev {
            Input::PointerMove { x, y } => (POINTER, x.to_bits(), y.to_bits()),
            Input::PointerButton { button, pressed } => (BUTTON, button.into(), pressed.into()),
            Input::Scroll { dx, dy } => (SCROLL, dx.to_bits(), dy.to_bits()),
            Input::PointerLeave => (LEAVE, 0, 0),
            Input::Key { code, pressed } => (KEY, code.into(), pressed.into()),
            Input::Resize { width, height } => (RESIZE, width.into(), height.into()),
        };
        let _ = self.call(kind, a, b, &[]);
    }
}
impl Clipboard for Frontend {
    fn generation(&self) -> u64 {
        self.value(CLIP_GEN)
    }
    fn get(&self) -> Option<String> {
        let (_, ok, _, b) = self.call(CLIP_GET, 0, 0, &[])?;
        if ok == 0 {
            return None;
        }
        String::from_utf8(b).ok()
    }
    fn set(&self, text: &str) {
        if text.len() <= MAX_TEXT {
            let _ = self.call(CLIP_SET, 0, 0, text.as_bytes());
        }
    }
}
