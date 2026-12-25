//! One viewer's session: the handshake, then two threads — one reading the
//! viewer's messages (input goes straight to the console from there), one
//! writing updates, clipboard and sound to it.

use std::collections::{HashMap, VecDeque};
use std::io::{self, BufReader, Read, Write};
use std::sync::mpsc::{self, RecvTimeoutError, SyncSender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use super::encode::{self, Converter, PixelFormat, Region, Zrle};
use super::{Shared, Stream, des, keys};
use crate::console::{AudioFormat, Input};

// Encodings and pseudo-encodings.
const ENC_RAW: i32 = 0;
const ENC_ZRLE: i32 = 16;
const ENC_DESKTOP_SIZE: i32 = -223;
const ENC_EXT_DESKTOP_SIZE: i32 = -308;
const ENC_QEMU_KEY: i32 = -258;
const ENC_QEMU_AUDIO: i32 = -259;
#[allow(clippy::cast_possible_wrap)]
const ENC_EXT_CLIPBOARD: i32 = 0xc0a1_e5ce_u32 as i32;

// Extended clipboard flags.
const CLIP_TEXT: u32 = 1;
const CLIP_CAPS: u32 = 1 << 24;
const CLIP_REQUEST: u32 = 1 << 25;
const CLIP_PEEK: u32 = 1 << 26;
const CLIP_NOTIFY: u32 = 1 << 27;
const CLIP_PROVIDE: u32 = 1 << 28;

/// The most clipboard text that crosses, either way.
const MAX_CLIP: usize = 8 << 20;
/// The largest screen side nixvm serves or accepts.
const MAX_SIDE: u32 = 8192;
/// How much sound a viewer may fall behind by before the oldest is dropped.
const AUDIO_BUFFER: Duration = Duration::from_millis(500);
/// Tile side for finding what changed.
const TILE: usize = 64;

/// A viewer's sound, between the server's audio pump and its writer.
#[derive(Default)]
pub(crate) struct AudioQueue {
    inner: Mutex<AudioQ>,
}

#[derive(Default)]
struct AudioQ {
    enabled: bool,
    format: Option<AudioFormat>,
    buf: VecDeque<u8>,
}

impl AudioQueue {
    fn enable(&self, on: bool) {
        let mut q = self.inner.lock().unwrap();
        q.enabled = on;
        q.buf.clear();
    }

    /// Queue `data` (in `format`), dropping the oldest past the bound.
    fn push(&self, format: AudioFormat, data: &[u8]) {
        let mut q = self.inner.lock().unwrap();
        if !q.enabled {
            return;
        }
        if q.format != Some(format) {
            q.buf.clear();
            q.format = Some(format);
        }
        q.buf.extend(data);
        let frame = usize::from(format.channels.max(1)) * 2;
        let max =
            (format.rate as usize * frame * AUDIO_BUFFER.as_millis() as usize / 1000).max(frame);
        if q.buf.len() > max {
            let drop = (q.buf.len() - max).div_ceil(frame) * frame;
            let n = drop.min(q.buf.len());
            q.buf.drain(..n);
        }
    }

    /// Whatever whole frames are queued.
    fn take(&self) -> Option<(AudioFormat, Vec<u8>)> {
        let mut q = self.inner.lock().unwrap();
        let format = q.format?;
        let frame = usize::from(format.channels.max(1)) * 2;
        let n = q.buf.len() / frame * frame;
        (n > 0).then(|| (format, q.buf.drain(..n).collect()))
    }
}

/// The server's sound thread: moves what the guest played to every viewer
/// listening.
pub(crate) fn audio_pump(sh: &Shared) {
    let Some(out) = sh.console.audio_out.clone() else {
        return;
    };
    let mut buf = vec![0u8; 64 * 1024];
    while !sh.stop.load(std::sync::atomic::Ordering::Relaxed) {
        std::thread::sleep(Duration::from_millis(10));
        let Some(format) = out.format() else {
            continue;
        };
        loop {
            let n = out.read(&mut buf);
            if n == 0 {
                break;
            }
            for (_, _, q) in sh.clients.lock().unwrap().iter() {
                q.push(format, &buf[..n]);
            }
            if n < buf.len() {
                break;
            }
        }
    }
}

/// What the reader hands the writer.
enum Msg {
    PixelFormat(PixelFormat, bool),
    Encodings(Vec<i32>),
    Update { incremental: bool },
    DesktopSize(u32, u32),
    ExtClip(u32),
    Audio(bool),
    AudioFormat(u8, u8, u32),
}

/// How long a viewer has for the whole handshake, password included.
const HANDSHAKE_TIME: Duration = Duration::from_secs(60);

/// Serve one viewer until it goes.
pub(crate) fn run(sh: &Arc<Shared>, stream: Stream, slot: super::HandshakeSlot) {
    let _ = session(sh, stream, Some(slot));
}

/// Serve one viewer; `slot` is its place among those in the handshake,
/// given back once that's done.
pub(super) fn session(
    sh: &Arc<Shared>,
    mut s: Stream,
    slot: Option<super::HandshakeSlot>,
) -> io::Result<()> {
    s.set_write_timeout(Some(Duration::from_secs(30)));
    let epoch = sh.epoch.load(std::sync::atomic::Ordering::Acquire);
    let shared_flag = handshake(
        sh,
        &mut Deadline {
            s: &mut s,
            until: Instant::now() + HANDSHAKE_TIME,
        },
    )?;
    drop(slot);
    s.set_read_timeout(None);
    let id = sh
        .next_id
        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let audio = Arc::new(AudioQueue::default());
    {
        let mut clients = sh.clients.lock().unwrap();
        // The password changed, or every viewer was hung up on, while this
        // one was in the handshake.
        if sh.epoch.load(std::sync::atomic::Ordering::Acquire) != epoch
            || sh.stop.load(std::sync::atomic::Ordering::Relaxed)
        {
            s.shutdown();
            return Err(bad("viewers were disconnected"));
        }
        clients.push((id, s.try_clone()?, Arc::clone(&audio)));
    }
    if !shared_flag {
        sh.evict_others(id);
    }
    let r = serve_client(sh, s, &audio);
    sh.clients.lock().unwrap().retain(|c| c.0 != id);
    r
}

fn read_u8(r: &mut impl Read) -> io::Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}

fn read_u16(r: &mut impl Read) -> io::Result<u16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_be_bytes(b))
}

fn read_u32(r: &mut impl Read) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_be_bytes(b))
}

fn bad(what: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, what.to_string())
}

/// A stream whose reads fail once a deadline has passed, however slowly
/// the bytes before it came.
struct Deadline<'a> {
    s: &'a mut Stream,
    until: Instant,
}

impl Read for Deadline<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let left = self.until.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "handshake too slow",
            ));
        }
        self.s.set_read_timeout(Some(left));
        self.s.read(buf)
    }
}

impl Write for Deadline<'_> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.s.write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.s.flush()
    }
}

/// Version, security and ClientInit; returns the shared flag.
fn handshake(sh: &Shared, s: &mut Deadline<'_>) -> io::Result<bool> {
    s.write_all(b"RFB 003.008\n")?;
    let mut v = [0u8; 12];
    s.read_exact(&mut v)?;
    if &v[..4] != b"RFB " || v[11] != b'\n' {
        return Err(bad("not an RFB viewer"));
    }
    let minor: u32 = std::str::from_utf8(&v[8..11])
        .ok()
        .and_then(|m| m.parse().ok())
        .ok_or_else(|| bad("bad RFB version"))?;
    let minor = match minor {
        8.. => 8,
        7 => 7,
        _ => 3,
    };
    let password = sh.password();
    let password = password.as_deref();
    let ty: u8 = if password.is_some() { 2 } else { 1 };
    if minor >= 7 {
        s.write_all(&[1, ty])?;
        if read_u8(s)? != ty {
            if minor >= 8 {
                fail(s, "unsupported security type")?;
            }
            return Err(bad("unsupported security type"));
        }
    } else {
        s.write_all(&u32::from(ty).to_be_bytes())?;
    }
    if let Some(pw) = password {
        let mut challenge = [0u8; 16];
        crate::entropy::fill(&mut challenge);
        s.write_all(&challenge)?;
        let mut resp = [0u8; 16];
        s.read_exact(&mut resp)?;
        let want = des::vnc_response(pw.as_bytes(), &challenge);
        // Constant time, one guess at a time across every connection, and
        // slower with every failure: guessing is slow, in parallel too.
        let guard = sh
            .auth_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let ok = want.iter().zip(resp).fold(0u8, |a, (x, y)| a | (x ^ y)) == 0;
        if !ok {
            let n = sh
                .auth_failures
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            std::thread::sleep(Duration::from_secs((n + 1).min(10)));
            drop(guard);
            if minor >= 8 {
                fail(s, "authentication failed")?;
            } else {
                s.write_all(&1u32.to_be_bytes())?;
            }
            return Err(bad("authentication failed"));
        }
        s.write_all(&0u32.to_be_bytes())?;
    } else if minor >= 8 {
        s.write_all(&0u32.to_be_bytes())?;
    }
    Ok(read_u8(s)? != 0)
}

/// A failed SecurityResult with its reason (3.8).
fn fail(s: &mut impl Write, why: &str) -> io::Result<()> {
    let mut m = 1u32.to_be_bytes().to_vec();
    m.extend_from_slice(&u32::try_from(why.len()).unwrap_or(0).to_be_bytes());
    m.extend_from_slice(why.as_bytes());
    s.write_all(&m)
}

fn screen_size(sh: &Shared) -> (u32, u32) {
    let (w, h) = sh.console.screen.as_ref().map_or((1, 1), |s| s.size());
    (w.clamp(1, MAX_SIDE), h.clamp(1, MAX_SIDE))
}

fn serve_client(sh: &Arc<Shared>, mut s: Stream, audio: &Arc<AudioQueue>) -> io::Result<()> {
    let (w, h) = screen_size(sh);
    let mut init = Vec::new();
    #[allow(clippy::cast_possible_truncation)]
    {
        init.extend_from_slice(&(w as u16).to_be_bytes());
        init.extend_from_slice(&(h as u16).to_be_bytes());
    }
    init.extend_from_slice(&PixelFormat::SERVER.to_bytes());
    init.extend_from_slice(&u32::try_from(sh.opts.name.len()).unwrap_or(0).to_be_bytes());
    init.extend_from_slice(sh.opts.name.as_bytes());
    s.write_all(&init)?;

    let (tx, rx) = mpsc::sync_channel(256);
    let rd = s.try_clone()?;
    let sh2 = Arc::clone(sh);
    let last_clip = LastClip::default();
    let last = Arc::clone(&last_clip);
    let reader = std::thread::Builder::new()
        .name("vnc-read".into())
        .spawn(move || {
            let mut input = InputState::default();
            let _ = read_loop(&sh2, rd, &tx, &mut input, &last);
            input.release_all(&sh2);
        })?;
    let mut w = Writer::new(sh, s.try_clone()?, Arc::clone(audio), (w, h), last_clip);
    let r = w.run(&rx);
    s.shutdown();
    let _ = reader.join();
    r
}

/// The clipboard text last traded with a viewer, either way: what it gave
/// isn't sent back to it.
type LastClip = Arc<Mutex<Option<String>>>;

/// Text from the viewer becomes the guest's clipboard right away, from the
/// reader, so that it's there before any key that comes after it (a paste).
fn give_clipboard(sh: &Shared, last: &Mutex<Option<String>>, text: String) {
    if let Some(c) = &sh.console.clipboard {
        let mut l = last.lock().unwrap();
        c.set(&text);
        *l = Some(text);
    }
}

/// The text of an extended clipboard Provide's payload.
fn provided_text(data: &[u8]) -> Option<String> {
    let plain = encode::unzlib(data, MAX_CLIP + 4)?;
    let n = u32::from_be_bytes(plain.get(..4)?.try_into().ok()?) as usize;
    let text = &plain[4..4 + n.min(plain.len() - 4)];
    let text = String::from_utf8_lossy(text);
    Some(text.trim_end_matches('\0').replace("\r\n", "\n"))
}

/// Read the viewer's messages until it goes.
fn read_loop(
    sh: &Shared,
    s: Stream,
    tx: &SyncSender<Msg>,
    input: &mut InputState,
    last_clip: &Mutex<Option<String>>,
) -> io::Result<()> {
    let mut r = BufReader::new(s);
    let send = |m: Msg| tx.send(m).map_err(|_| bad("writer gone"));
    loop {
        match read_u8(&mut r)? {
            0 => {
                let mut b = [0u8; 19];
                r.read_exact(&mut b)?;
                let pf: &[u8; 16] = b[3..].try_into().unwrap();
                let (pf, map) = PixelFormat::parse(pf).ok_or_else(|| bad("pixel format"))?;
                send(Msg::PixelFormat(pf, map))?;
            }
            2 => {
                read_u8(&mut r)?;
                let n = read_u16(&mut r)?;
                let mut encs = Vec::with_capacity(usize::from(n));
                for _ in 0..n {
                    #[allow(clippy::cast_possible_wrap)]
                    encs.push(read_u32(&mut r)? as i32);
                }
                send(Msg::Encodings(encs))?;
            }
            3 => {
                let incremental = read_u8(&mut r)? != 0;
                let mut b = [0u8; 8];
                r.read_exact(&mut b)?;
                send(Msg::Update { incremental })?;
            }
            4 => {
                let down = read_u8(&mut r)? != 0;
                read_u16(&mut r)?;
                let sym = read_u32(&mut r)?;
                input.keysym(sh, sym, down);
            }
            5 => {
                let mask = read_u8(&mut r)?;
                let x = read_u16(&mut r)?;
                let y = read_u16(&mut r)?;
                input.pointer(sh, mask, x, y);
            }
            6 => {
                let mut b = [0u8; 3];
                r.read_exact(&mut b)?;
                #[allow(clippy::cast_possible_wrap)]
                let len = read_u32(&mut r)? as i32;
                let n = len.unsigned_abs() as usize;
                if n > MAX_CLIP + 1024 {
                    return Err(bad("cut text too long"));
                }
                let mut data = vec![0u8; n];
                r.read_exact(&mut data)?;
                if len >= 0 {
                    let text: String = data.iter().map(|&b| char::from(b)).collect();
                    give_clipboard(sh, last_clip, text.replace("\r\n", "\n"));
                } else if n >= 4 {
                    let flags = u32::from_be_bytes(data[..4].try_into().unwrap());
                    let actions = CLIP_CAPS | CLIP_REQUEST | CLIP_PEEK | CLIP_NOTIFY;
                    if flags & actions == 0 && flags & CLIP_PROVIDE != 0 {
                        if flags & CLIP_TEXT != 0
                            && let Some(text) = provided_text(&data[4..])
                        {
                            give_clipboard(sh, last_clip, text);
                        }
                    } else {
                        send(Msg::ExtClip(flags))?;
                    }
                }
            }
            150 => {
                // EnableContinuousUpdates: not offered; ignored.
                let mut b = [0u8; 9];
                r.read_exact(&mut b)?;
            }
            248 => {
                // Fence: not offered; skipped (three bytes of padding,
                // the flags, then the payload with its length).
                let mut b = [0u8; 7];
                r.read_exact(&mut b)?;
                let n = read_u8(&mut r)?;
                let mut d = vec![0u8; usize::from(n)];
                r.read_exact(&mut d)?;
            }
            251 => {
                read_u8(&mut r)?;
                let w = read_u16(&mut r)?;
                let h = read_u16(&mut r)?;
                let n = read_u8(&mut r)?;
                read_u8(&mut r)?;
                let mut d = vec![0u8; usize::from(n) * 16];
                r.read_exact(&mut d)?;
                send(Msg::DesktopSize(u32::from(w), u32::from(h)))?;
            }
            255 => match read_u8(&mut r)? {
                0 => {
                    let down = read_u16(&mut r)? != 0;
                    let sym = read_u32(&mut r)?;
                    let code = read_u32(&mut r)?;
                    input.scancode(sh, sym, code, down);
                }
                1 => match read_u16(&mut r)? {
                    0 => send(Msg::Audio(true))?,
                    1 => send(Msg::Audio(false))?,
                    2 => {
                        let fmt = read_u8(&mut r)?;
                        let ch = read_u8(&mut r)?;
                        let rate = read_u32(&mut r)?;
                        send(Msg::AudioFormat(fmt, ch, rate))?;
                    }
                    _ => return Err(bad("QEMU audio operation")),
                },
                _ => return Err(bad("QEMU message")),
            },
            _ => return Err(bad("unknown message")),
        }
    }
}

/// The viewer's keyboard and pointer, as the guest last heard them.
#[derive(Default)]
struct InputState {
    /// Keysyms held, and the key each pressed.
    held: HashMap<u32, u32>,
    /// Shift keys the viewer holds.
    shifts: Vec<u32>,
    /// Keys pressed by scancode.
    codes: Vec<u32>,
    buttons: u8,
    pos: Option<(u16, u16)>,
}

const BUTTONS: [(u8, u32); 4] = [(0, 0x110), (1, 0x112), (2, 0x111), (7, 0x113)];

impl InputState {
    fn send(sh: &Shared, ev: Input) {
        if let Some(c) = &sh.console.controls {
            c.input(ev);
        }
    }

    fn key(sh: &Shared, code: u32, pressed: bool) {
        Self::send(sh, Input::Key { code, pressed });
    }

    /// A plain RFB key event: a keysym, mapped on a US layout, with Shift
    /// pressed or let go around it when the character needs it so.
    fn keysym(&mut self, sh: &Shared, sym: u32, down: bool) {
        if !down {
            let code = self.held.remove(&sym).or_else(|| {
                let (code, _) = keys::keysym(sym)?;
                let k = *self.held.iter().find(|(_, c)| **c == code)?.0;
                self.held.remove(&k)
            });
            if let Some(code) = code {
                Self::key(sh, code, false);
                self.shifts.retain(|&c| c != code);
            }
            return;
        }
        if self.held.contains_key(&sym) {
            return; // the viewer's autorepeat: guest clients repeat themselves
        }
        let Some((code, need_shift)) = keys::keysym(sym) else {
            return;
        };
        if keys::is_shift(code) {
            self.shifts.push(code);
            Self::key(sh, code, true);
        } else {
            match need_shift {
                Some(true) if self.shifts.is_empty() => {
                    Self::key(sh, keys::KEY_LEFTSHIFT, true);
                    Self::key(sh, code, true);
                    Self::key(sh, keys::KEY_LEFTSHIFT, false);
                }
                Some(false) if !self.shifts.is_empty() => {
                    for &s in &self.shifts {
                        Self::key(sh, s, false);
                    }
                    Self::key(sh, code, true);
                    for &s in &self.shifts {
                        Self::key(sh, s, true);
                    }
                }
                _ => Self::key(sh, code, true),
            }
        }
        self.held.insert(sym, code);
    }

    /// A QEMU extended key event: the scancode says which key, whatever
    /// the viewer's layout (the keysym only if there's no scancode).
    fn scancode(&mut self, sh: &Shared, sym: u32, code: u32, down: bool) {
        let Some(key) = keys::scancode(code).or_else(|| keys::keysym(sym).map(|k| k.0)) else {
            return;
        };
        if down {
            if !self.codes.contains(&key) {
                self.codes.push(key);
                Self::key(sh, key, true);
            }
        } else if let Some(i) = self.codes.iter().position(|&c| c == key) {
            self.codes.swap_remove(i);
            Self::key(sh, key, false);
        }
    }

    fn pointer(&mut self, sh: &Shared, mask: u8, x: u16, y: u16) {
        let (w, h) = screen_size(sh);
        #[allow(clippy::cast_possible_truncation)]
        let (x, y) = (x.min((w - 1) as u16), y.min((h - 1) as u16));
        if self.pos != Some((x, y)) {
            self.pos = Some((x, y));
            Self::send(
                sh,
                Input::PointerMove {
                    x: f64::from(x),
                    y: f64::from(y),
                },
            );
        }
        let changed = mask ^ self.buttons;
        for (bit, button) in BUTTONS {
            if changed & (1 << bit) != 0 {
                Self::send(
                    sh,
                    Input::PointerButton {
                        button,
                        pressed: mask & (1 << bit) != 0,
                    },
                );
            }
        }
        // The wheel: a press of buttons 4-7 is one step.
        let pressed = changed & mask;
        for (bit, dx, dy) in [
            (3, 0.0, -50.0),
            (4, 0.0, 50.0),
            (5, -50.0, 0.0),
            (6, 50.0, 0.0),
        ] {
            if pressed & (1 << bit) != 0 {
                Self::send(sh, Input::Scroll { dx, dy });
            }
        }
        self.buttons = mask;
    }

    /// Let go of everything the viewer held (it went away).
    fn release_all(&mut self, sh: &Shared) {
        for (_, code) in self.held.drain() {
            Self::key(sh, code, false);
        }
        for code in self.codes.drain(..) {
            Self::key(sh, code, false);
        }
        for (bit, button) in BUTTONS {
            if self.buttons & (1 << bit) != 0 {
                Self::send(
                    sh,
                    Input::PointerButton {
                        button,
                        pressed: false,
                    },
                );
            }
        }
        self.buttons = 0;
    }
}

/// An ExtendedDesktopSize owed to the viewer: reason (0 the server, 1 this
/// viewer asked), status, and the size asked for with until when to wait
/// for it.
type SizeReply = (u16, u16, Option<(u32, u32, Instant)>);

/// The writer's side of a session.
#[allow(clippy::struct_excessive_bools)]
struct Writer<'a> {
    sh: &'a Shared,
    s: Stream,
    audio: Arc<AudioQueue>,
    conv: Converter,
    encoding: i32,
    desktop_size: bool,
    ext_desktop_size: bool,
    ext_clip: bool,
    /// The viewer's extended-clipboard actions (assumed until it says).
    client_clip: u32,
    zrle: Zrle,
    /// Size the viewer knows.
    size: (u32, u32),
    /// The frame last sent, `0x00RRGGBB`, and the one being made.
    shadow: Vec<u32>,
    cur: Vec<u32>,
    damage: Vec<(u32, u32, u32, u32)>,
    /// The screen generation last sent.
    shown_gen: u64,
    /// Everything must go in the next update.
    full: bool,
    want_update: bool,
    /// The ExtendedDesktopSize to tell: reason (0 server, 1 this viewer),
    /// status, and until when to wait for the size asked for.
    size_reply: Option<SizeReply>,
    clip_gen: u64,
    last_clip: LastClip,
    audio_on: bool,
    /// The viewer's sound format: sample format, channels, rate.
    audio_fmt: (u8, u8, u32),
    out: Vec<u8>,
}

impl<'a> Writer<'a> {
    fn new(
        sh: &'a Shared,
        s: Stream,
        audio: Arc<AudioQueue>,
        size: (u32, u32),
        last_clip: LastClip,
    ) -> Self {
        let clip_gen = sh.console.clipboard.as_ref().map_or(0, |c| c.generation());
        Self {
            sh,
            s,
            audio,
            conv: Converter::new(PixelFormat::SERVER),
            encoding: ENC_RAW,
            desktop_size: false,
            ext_desktop_size: false,
            ext_clip: false,
            client_clip: CLIP_REQUEST | CLIP_NOTIFY | CLIP_PROVIDE | CLIP_TEXT,
            zrle: Zrle::new(),
            size,
            shadow: Vec::new(),
            cur: Vec::new(),
            damage: Vec::new(),
            shown_gen: 0,
            full: true,
            want_update: false,
            size_reply: None,
            clip_gen,
            last_clip,
            audio_on: false,
            audio_fmt: (3, 2, 44100),
            out: Vec::new(),
        }
    }

    fn run(&mut self, rx: &mpsc::Receiver<Msg>) -> io::Result<()> {
        let mut last_update: Option<Instant> = None;
        loop {
            let tick = if self.want_update || self.audio_on {
                Duration::from_millis(10)
            } else {
                Duration::from_millis(50)
            };
            match rx.recv_timeout(tick) {
                Ok(m) => self.handle(m),
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => return Ok(()),
            }
            while let Ok(m) = rx.try_recv() {
                self.handle(m);
            }
            self.clipboard();
            self.sound();
            // At most ~60 updates a second.
            if self.want_update
                && last_update.is_none_or(|t: Instant| t.elapsed() >= Duration::from_millis(15))
                && self.update()
            {
                self.want_update = false;
                last_update = Some(Instant::now());
            }
            if !self.out.is_empty() {
                self.s.write_all(&self.out)?;
                self.out.clear();
            }
        }
    }

    fn handle(&mut self, m: Msg) {
        match m {
            Msg::PixelFormat(pf, map) => {
                self.conv = Converter::new(pf);
                self.full = true;
                if map {
                    // SetColourMapEntries: the 3-3-2 map.
                    self.out.extend_from_slice(&[1, 0, 0, 0, 1, 0]);
                    for c in PixelFormat::bgr233_map() {
                        for v in c {
                            self.out.extend_from_slice(&v.to_be_bytes());
                        }
                    }
                }
            }
            Msg::Encodings(encs) => self.encodings(&encs),
            Msg::Update { incremental } => {
                self.want_update = true;
                if !incremental {
                    self.full = true;
                }
            }
            Msg::DesktopSize(w, h) => {
                if !(1..=MAX_SIDE).contains(&w) || !(1..=MAX_SIDE).contains(&h) {
                    self.size_reply = Some((1, 3, None));
                } else {
                    if let Some(s) = &self.sh.console.screen {
                        s.request_size(w, h);
                    }
                    self.size_reply =
                        Some((1, 0, Some((w, h, Instant::now() + Duration::from_secs(1)))));
                }
            }
            Msg::ExtClip(flags) => self.ext_clip_msg(flags),
            Msg::Audio(on) => {
                if self.sh.console.audio_out.is_none() {
                    return;
                }
                self.audio_on = on;
                self.audio.enable(on);
                // QEMU audio: begin (1) or end (0) of the stream.
                self.out.extend_from_slice(&[255, 1, 0, u8::from(on)]);
            }
            Msg::AudioFormat(fmt, ch, rate) => {
                if fmt <= 5 && (1..=8).contains(&ch) && (1..=384_000).contains(&rate) {
                    self.audio_fmt = (fmt, ch, rate);
                }
            }
        }
    }

    fn encodings(&mut self, encs: &[i32]) {
        self.encoding = encs
            .iter()
            .copied()
            .find(|e| matches!(*e, ENC_RAW | ENC_ZRLE))
            .unwrap_or(ENC_RAW);
        self.desktop_size = encs.contains(&ENC_DESKTOP_SIZE);
        let ext = encs.contains(&ENC_EXT_DESKTOP_SIZE);
        if ext && !self.ext_desktop_size {
            // Tell it the layout: that also says it may ask for a size.
            self.size_reply.get_or_insert((0, 0, None));
        }
        self.ext_desktop_size = ext;
        let mut acks = Vec::new();
        if encs.contains(&ENC_QEMU_KEY) {
            acks.push(ENC_QEMU_KEY);
        }
        if encs.contains(&ENC_QEMU_AUDIO) && self.sh.console.audio_out.is_some() {
            acks.push(ENC_QEMU_AUDIO);
        }
        if !acks.is_empty() {
            // As QEMU does: an update of just the pseudo-rectangles says
            // the server speaks them.
            #[allow(clippy::cast_possible_truncation)]
            self.out.extend_from_slice(&[0, 0, 0, acks.len() as u8]);
            for e in acks {
                self.out.extend_from_slice(&[0; 8]);
                self.out.extend_from_slice(&e.to_be_bytes());
            }
        }
        let clip = encs.contains(&ENC_EXT_CLIPBOARD) && self.sh.console.clipboard.is_some();
        if clip && !self.ext_clip {
            let flags =
                CLIP_CAPS | CLIP_REQUEST | CLIP_PEEK | CLIP_NOTIFY | CLIP_PROVIDE | CLIP_TEXT;
            let mut body = flags.to_be_bytes().to_vec();
            body.extend_from_slice(&u32::try_from(MAX_CLIP).unwrap().to_be_bytes());
            self.server_cut(&body, true);
        }
        self.ext_clip = clip;
    }

    /// A ServerCutText: plain (Latin-1) or extended (negative length).
    fn server_cut(&mut self, body: &[u8], extended: bool) {
        self.out.extend_from_slice(&[3, 0, 0, 0]);
        let n = i32::try_from(body.len()).unwrap_or(i32::MAX);
        let n = if extended { -n } else { n };
        self.out.extend_from_slice(&n.to_be_bytes());
        self.out.extend_from_slice(body);
    }

    fn ext_clip_msg(&mut self, flags: u32) {
        if flags & CLIP_CAPS != 0 {
            self.client_clip = flags;
        } else if flags & CLIP_REQUEST != 0 {
            if flags & CLIP_TEXT != 0 {
                self.provide();
            }
        } else if flags & CLIP_PEEK != 0 {
            let has = self
                .sh
                .console
                .clipboard
                .as_ref()
                .is_some_and(|c| c.get().is_some());
            let f = CLIP_NOTIFY | if has { CLIP_TEXT } else { 0 };
            self.server_cut(&f.to_be_bytes(), true);
        } else if flags & CLIP_NOTIFY != 0 && flags & CLIP_TEXT != 0 {
            self.server_cut(&(CLIP_REQUEST | CLIP_TEXT).to_be_bytes(), true);
        }
    }

    /// Send the guest's clipboard text: extended Provide.
    fn provide(&mut self) {
        let text = self
            .sh
            .console
            .clipboard
            .as_ref()
            .and_then(|c| c.get())
            .unwrap_or_default();
        let mut t = text
            .replace("\r\n", "\n")
            .replace('\n', "\r\n")
            .into_bytes();
        t.truncate(MAX_CLIP);
        t.push(0);
        let mut plain = u32::try_from(t.len()).unwrap_or(0).to_be_bytes().to_vec();
        plain.extend_from_slice(&t);
        let mut body = (CLIP_PROVIDE | CLIP_TEXT).to_be_bytes().to_vec();
        body.extend_from_slice(&encode::zlib(&plain));
        self.server_cut(&body, true);
    }

    /// Tell the viewer when the guest's clipboard changed.
    fn clipboard(&mut self) {
        let Some(c) = self.sh.console.clipboard.clone() else {
            return;
        };
        let text = {
            let mut last = self.last_clip.lock().unwrap();
            let g = c.generation();
            if g == self.clip_gen {
                return;
            }
            self.clip_gen = g;
            let Some(text) = c.get() else {
                return;
            };
            if last.as_ref() == Some(&text) {
                return; // what this viewer gave, or was last told
            }
            *last = Some(text.clone());
            text
        };
        if self.ext_clip {
            if self.client_clip & CLIP_NOTIFY != 0 {
                self.server_cut(&(CLIP_NOTIFY | CLIP_TEXT).to_be_bytes(), true);
            } else if self.client_clip & CLIP_PROVIDE != 0 {
                self.provide();
            }
        } else {
            let latin1: Vec<u8> = text
                .chars()
                .take(MAX_CLIP)
                .map(|c| u8::try_from(u32::from(c)).unwrap_or(b'?'))
                .collect();
            self.server_cut(&latin1, false);
        }
    }

    /// Pass on what the guest played.
    fn sound(&mut self) {
        if !self.audio_on {
            return;
        }
        let Some((src, data)) = self.audio.take() else {
            return;
        };
        let pcm = convert_audio(src, &data, self.audio_fmt);
        if pcm.is_empty() {
            return;
        }
        self.out.extend_from_slice(&[255, 1, 0, 2]);
        self.out
            .extend_from_slice(&u32::try_from(pcm.len()).unwrap_or(0).to_be_bytes());
        self.out.extend_from_slice(&pcm);
    }

    /// Send a FramebufferUpdate if there's anything to send; returns
    /// whether one went.
    fn update(&mut self) -> bool {
        let Some(screen) = self.sh.console.screen.clone() else {
            return false;
        };
        // Pseudo-rectangles first (a new size before the pixels at it),
        // then the pixels.
        let mut head: Vec<u8> = Vec::new();
        let mut rects: Vec<u8> = Vec::new();
        let mut count: u16 = 0;
        let since = if self.full { u64::MAX } else { self.shown_gen };
        let mut got = None;
        let cur = &mut self.cur;
        let damage = &mut self.damage;
        let shown = screen.frame(since, &mut |f| {
            let (w, h) = (f.width.min(MAX_SIDE), f.height.min(MAX_SIDE));
            let (wu, hu) = (w as usize, h as usize);
            cur.resize(wu * hu, 0);
            let stride = f.stride as usize;
            for y in 0..hu {
                let Some(row) = f.data.get(y * stride..y * stride + wu * 4) else {
                    break;
                };
                let dst = &mut cur[y * wu..(y + 1) * wu];
                match f.format {
                    crate::console::PixelFormat::Rgba8888 => {
                        for (d, p) in dst.iter_mut().zip(row.as_chunks::<4>().0) {
                            *d = (u32::from(p[0]) << 16) | (u32::from(p[1]) << 8) | u32::from(p[2]);
                        }
                    }
                    _ => {
                        for (d, p) in dst.iter_mut().zip(row.as_chunks::<4>().0) {
                            *d = (u32::from(p[2]) << 16) | (u32::from(p[1]) << 8) | u32::from(p[0]);
                        }
                    }
                }
            }
            damage.clear();
            damage.extend_from_slice(f.damage);
            got = Some((w, h));
        });
        let mut dirty: Vec<(usize, usize, usize, usize)> = Vec::new();
        if let (Some(g), Some((w, h))) = (shown, got) {
            self.shown_gen = g;
            let resized = (w, h) != self.size;
            if resized && (self.ext_desktop_size || self.desktop_size) {
                self.size = (w, h);
                if self.ext_desktop_size {
                    let (reason, status) = match self.size_reply.take() {
                        Some((r, s, _)) => (r, s),
                        None => (0, 0),
                    };
                    self.ext_size_rect(&mut head, reason, status);
                } else {
                    rect_header(&mut head, 0, 0, w, h, ENC_DESKTOP_SIZE);
                }
                count += 1;
                self.full = true;
            }
            let (vw, vh) = (self.size.0 as usize, self.size.1 as usize);
            let (fw, fh) = (w as usize, h as usize);
            if self.full || resized || self.shadow.len() != fw * fh {
                // A viewer that can't resize sees the top-left of a
                // larger screen.
                dirty.push((0, 0, vw.min(fw), vh.min(fh)));
            } else {
                dirty = changed_tiles(&self.shadow, &self.cur, fw, fh, &self.damage);
                for d in &mut dirty {
                    d.2 = d.2.min(vw.saturating_sub(d.0));
                    d.3 = d.3.min(vh.saturating_sub(d.1));
                }
                dirty.retain(|d| d.2 > 0 && d.3 > 0);
            }
            std::mem::swap(&mut self.shadow, &mut self.cur);
            self.full = false;
            for (x, y, rw, rh) in dirty {
                #[allow(clippy::cast_possible_truncation)]
                rect_header(
                    &mut rects,
                    x as u32,
                    y as u32,
                    rw as u32,
                    rh as u32,
                    self.encoding,
                );
                let reg = Region {
                    fb: &self.shadow,
                    stride: fw,
                    x,
                    y,
                    w: rw,
                    h: rh,
                };
                if self.encoding == ENC_ZRLE {
                    if self.zrle.encode(&self.conv, reg, &mut rects).is_err() {
                        return false;
                    }
                } else {
                    encode::raw(&self.conv, reg, &mut rects);
                }
                count += 1;
            }
        }
        if let Some((reason, status, wait)) = self.size_reply
            && wait.is_none_or(|(w, h, until)| screen.size() == (w, h) || Instant::now() >= until)
        {
            self.size_reply = None;
            self.ext_size_rect(&mut head, reason, status);
            count += 1;
        }
        if count == 0 {
            return false;
        }
        self.out.extend_from_slice(&[0, 0]);
        self.out.extend_from_slice(&count.to_be_bytes());
        self.out.extend_from_slice(&head);
        self.out.extend_from_slice(&rects);
        true
    }

    /// An ExtendedDesktopSize pseudo-rectangle: one screen, the viewer's size.
    fn ext_size_rect(&self, out: &mut Vec<u8>, reason: u16, status: u16) {
        let (w, h) = self.size;
        rect_header(
            out,
            u32::from(reason),
            u32::from(status),
            w,
            h,
            ENC_EXT_DESKTOP_SIZE,
        );
        out.extend_from_slice(&[1, 0, 0, 0]);
        out.extend_from_slice(&0u32.to_be_bytes()); // id
        out.extend_from_slice(&[0, 0, 0, 0]); // x, y
        #[allow(clippy::cast_possible_truncation)]
        {
            out.extend_from_slice(&(w as u16).to_be_bytes());
            out.extend_from_slice(&(h as u16).to_be_bytes());
        }
        out.extend_from_slice(&0u32.to_be_bytes()); // flags
    }
}

#[allow(clippy::cast_possible_truncation)]
fn rect_header(out: &mut Vec<u8>, x: u32, y: u32, w: u32, h: u32, enc: i32) {
    for v in [x, y, w, h] {
        out.extend_from_slice(&(v as u16).to_be_bytes());
    }
    out.extend_from_slice(&enc.to_be_bytes());
}

/// The rectangles (x, y, w, h) of `cur` that differ from `old`, by 64×64
/// tiles merged along rows, looking only inside `damage` if it says where.
fn changed_tiles(
    old: &[u32],
    cur: &[u32],
    w: usize,
    h: usize,
    damage: &[(u32, u32, u32, u32)],
) -> Vec<(usize, usize, usize, usize)> {
    let (tw, th) = (w.div_ceil(TILE), h.div_ceil(TILE));
    let mut look = vec![damage.is_empty(); tw * th];
    for &(x, y, dw, dh) in damage {
        let (x, y) = (x as usize, y as usize);
        let (x2, y2) = ((x + dw as usize).min(w), (y + dh as usize).min(h));
        for ty in y / TILE..y2.div_ceil(TILE) {
            for tx in x / TILE..x2.div_ceil(TILE) {
                look[ty * tw + tx] = true;
            }
        }
    }
    let mut out = Vec::new();
    for ty in 0..th {
        let (y, rh) = (ty * TILE, TILE.min(h - ty * TILE));
        let mut run: Option<usize> = None;
        for tx in 0..=tw {
            let changed = tx < tw && look[ty * tw + tx] && {
                let (x, rw) = (tx * TILE, TILE.min(w - tx * TILE));
                (y..y + rh)
                    .any(|r| old[r * w + x..r * w + x + rw] != cur[r * w + x..r * w + x + rw])
            };
            match (changed, run) {
                (true, None) => run = Some(tx),
                (false, Some(start)) => {
                    let x = start * TILE;
                    out.push((x, y, (tx * TILE).min(w) - x, rh));
                    run = None;
                }
                _ => {}
            }
        }
    }
    out
}

/// Convert signed 16-bit little-endian `data` in `src` to the viewer's
/// format: QEMU sample format (0 u8, 1 s8, 2 u16, 3 s16, 4 u32, 5 s32,
/// little-endian), channels and rate (nearest-sample resampling).
fn convert_audio(src: AudioFormat, data: &[u8], (fmt, ch, rate): (u8, u8, u32)) -> Vec<u8> {
    let sch = usize::from(src.channels.max(1));
    let samples: Vec<i16> = data
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| i16::from_le_bytes(*b))
        .collect();
    let frames = samples.len() / sch;
    let dch = usize::from(ch.max(1));
    let out_frames = if src.rate == rate || src.rate == 0 {
        frames
    } else {
        (frames as u64 * u64::from(rate) / u64::from(src.rate)) as usize
    };
    let mut out = Vec::with_capacity(out_frames * dch * 4);
    for i in 0..out_frames {
        let f = if out_frames == frames {
            i
        } else {
            ((i as u64 * u64::from(src.rate) / u64::from(rate.max(1))) as usize).min(frames - 1)
        };
        let frame = &samples[f * sch..f * sch + sch];
        for c in 0..dch {
            let v = if dch == 1 && sch > 1 {
                #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
                let avg = (frame.iter().map(|&s| i32::from(s)).sum::<i32>() / sch as i32) as i16;
                avg
            } else {
                frame[c % sch]
            };
            #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
            match fmt {
                0 => out.push(((v >> 8) as u8) ^ 0x80),
                1 => out.push((v >> 8) as u8),
                2 => out.extend_from_slice(&((v as u16) ^ 0x8000).to_le_bytes()),
                3 => out.extend_from_slice(&v.to_le_bytes()),
                4 => out.extend_from_slice(
                    &(((i32::from(v) << 16) as u32) ^ 0x8000_0000).to_le_bytes(),
                ),
                _ => out.extend_from_slice(&(i32::from(v) << 16).to_le_bytes()),
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiles_merge_along_rows() {
        let (w, h) = (200, 100);
        let old = vec![0u32; w * h];
        let mut cur = old.clone();
        cur[10 * w + 70] = 1; // tile (1, 0)
        cur[10 * w + 130] = 1; // tile (2, 0)
        cur[80 * w + 5] = 1; // tile (0, 1)
        let d = changed_tiles(&old, &cur, w, h, &[]);
        assert_eq!(d, vec![(64, 0, 128, 64), (0, 64, 64, 36)]);
        // Damage elsewhere hides the change.
        assert_eq!(changed_tiles(&old, &cur, w, h, &[(0, 0, 10, 10)]), vec![]);
    }

    #[test]
    fn audio_converts() {
        let src = AudioFormat {
            rate: 48000,
            channels: 2,
        };
        let data: Vec<u8> = [1000i16, -1000, 2000, -2000]
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect();
        assert_eq!(convert_audio(src, &data, (3, 2, 48000)), data);
        let mono = convert_audio(src, &data, (3, 1, 48000));
        assert_eq!(mono, [0, 0, 0, 0]);
        assert_eq!(convert_audio(src, &data, (3, 2, 24000)).len(), 4);
    }
}
