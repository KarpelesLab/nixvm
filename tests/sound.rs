//! The sound card (`SandboxBuilder::sound`), end to end.
//!
//! * A raw-ioctl ALSA client (`tests/guest/alsa_tone.c`, no alsa-lib)
//!   checks the control device, plays tone A with `WRITEI` and tone B
//!   through the mapped buffer, underruns, and records; the test reads
//!   what played through the card's `AudioOut` and checks both tones came
//!   out bit-exact and in order, and feeds the capture through its
//!   `AudioIn`. Built three ways: x86-64, i386 and i386 with a 64-bit
//!   `time_t` (the compat layouts), each where the compiler can. With the
//!   `vnc` feature, a VNC viewer (the test's RFB client) hears the tones
//!   too, bit-exact, through the QEMU audio extension.
//! * A sandbox playing through a mapped buffer (`tests/guest/snap_sound.c`)
//!   is snapshotted and restored: the restored sandbox has the card, and
//!   what the two play is the tone, every frame once (tests/snapshot.rs
//!   does the same on every backend).
//! * With `NIXVM_OCI_TESTS=1`: Alpine (by digest) and its alsa-utils —
//!   `aplay -l`, `amixer`, `aplay -D hw:0,0` of a WAV (checked through
//!   `AudioOut`), `arecord -d 1` (silence through the default device).
//!
//! Needs `gcc` with static libraries on an x86-64 Linux host for the
//! first; the network for the second. Each says why it skips.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use nixvm::Sandbox;
use nixvm::console::AudioOut;

#[cfg(feature = "vnc")]
mod rfb;

/// A guest root holding the client, built as each of `flavors` can be
/// (name, extra gcc flags); `None` without a compiler.
fn root() -> Option<&'static (PathBuf, Vec<&'static str>)> {
    static DIR: OnceLock<Option<(PathBuf, Vec<&'static str>)>> = OnceLock::new();
    DIR.get_or_init(|| {
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("sound_root");
        std::fs::create_dir_all(dir.join("tmp")).expect("create guest root");
        let mut built = Vec::new();
        for (name, source, flags) in [
            ("alsa_tone", "alsa_tone", &[][..]),
            ("alsa_tone32", "alsa_tone", &["-m32"][..]),
            (
                "alsa_tone32t",
                "alsa_tone",
                &["-m32", "-D_TIME_BITS=64", "-D_FILE_OFFSET_BITS=64"][..],
            ),
            ("snap_sound", "snap_sound", &["-pthread"][..]),
        ] {
            let out = Command::new("gcc")
                .args(["-static", "-O1", "-w"])
                .args(flags)
                .arg("-o")
                .arg(dir.join(name))
                .arg(format!("tests/guest/{source}.c"))
                .output();
            match out {
                Ok(o) if o.status.success() => built.push(name),
                Ok(o) => eprintln!(
                    "can't build {name}, skipping it: {}",
                    String::from_utf8_lossy(&o.stderr)
                ),
                Err(e) => {
                    eprintln!("no gcc, skipping: {e}");
                    return None;
                }
            }
        }
        Some((dir, built))
    })
    .as_ref()
}

/// Collect what plays, from another thread, until `stop`.
fn listen(out: Arc<dyn AudioOut>, stop: Arc<AtomicBool>) -> std::thread::JoinHandle<Vec<i16>> {
    std::thread::spawn(move || {
        let mut got = Vec::new();
        let mut buf = vec![0u8; 1 << 16];
        while !stop.load(Ordering::Relaxed) {
            if let Some(f) = out.format() {
                assert_eq!((f.rate, f.channels), (48000, 2), "the tones' format");
                let n = out.read(&mut buf);
                got.extend(
                    buf[..n]
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|b| i16::from_le_bytes(*b)),
                );
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        got
    })
}

fn tone_a(i: i32) -> [i16; 2] {
    let v = (((i % 1000) - 500) * 50 + 1) as i16;
    [v, -v]
}

fn tone_b(i: i32) -> [i16; 2] {
    let v = (((i % 500) - 250) * 100 + 3) as i16;
    [v, (v / 2) | 1]
}

/// Hear what plays as a VNC viewer does (QEMU audio, S16 stereo 48 kHz),
/// until `frames` frames that aren't silence came.
#[cfg(feature = "vnc")]
fn listen_vnc(addr: &str, frames: usize) -> std::thread::JoinHandle<Vec<i16>> {
    use std::io::Write;
    let mut c = rfb::Client::open(addr, 8, None, true).expect("handshake");
    c.s.set_read_timeout(Some(Duration::from_secs(60))).unwrap();
    c.set_encodings(&[0, -259]);
    match c.next() {
        rfb::Got::Update(r) => assert_eq!(r, vec![(0, 0, 0, 0, -259)], "audio acknowledged"),
        g => panic!("{g:?}"),
    }
    let mut m = vec![255u8, 1, 0, 2, 3, 2];
    m.extend_from_slice(&48000u32.to_be_bytes());
    c.s.write_all(&m).unwrap();
    c.s.write_all(&[255, 1, 0, 0]).unwrap();
    assert!(matches!(c.next(), rfb::Got::AudioBegin));
    std::thread::spawn(move || {
        let mut got = Vec::new();
        let mut sounding = 0;
        while sounding < frames {
            if let rfb::Got::AudioData(d) = c.next() {
                for f in d.as_chunks::<4>().0 {
                    let f = [
                        i16::from_le_bytes([f[0], f[1]]),
                        i16::from_le_bytes([f[2], f[3]]),
                    ];
                    sounding += usize::from(f != [0, 0]);
                    got.extend(f);
                }
            }
        }
        got
    })
}

/// Run the client `bin` and check what was heard. The card plays in real time:
/// on a host too busy to run the client for the length of its buffer, a stream
/// underruns (`EPIPE`), as on Linux. Such a run says nothing, and is made again.
fn client(bin: &str, vnc: bool) {
    const TRIES: u32 = 5;
    for n in 1..=TRIES {
        if client_ran_in_time(bin, vnc, n == TRIES) {
            return;
        }
        eprintln!("{bin}: the host was too busy (try {n}), again");
    }
}

/// One run of [`client`]; `false` if a stream underran, unless it is the
/// `last` try, which fails for it.
fn client_ran_in_time(bin: &str, vnc: bool, last: bool) -> bool {
    nixvm::env::Env::from_process().install();
    let Some((root, built)) = root() else {
        return true;
    };
    if !built.contains(&bin) {
        eprintln!("{bin} wasn't built; skipping");
        return true;
    }
    let out = nixvm::sandbox::Capture::new();
    let mut b = Sandbox::builder()
        .root_dir(root)
        .sound()
        .ncpus(2)
        .stdout(out.writer())
        .command([format!("/{bin}")]);
    if vnc {
        b = b.kms(320, 200);
    }
    let sandbox = b.build();
    let sound = sandbox.sound().expect("a sound card");
    let stop = Arc::new(AtomicBool::new(false));
    #[cfg(feature = "vnc")]
    let _server;
    let heard = if vnc {
        #[cfg(feature = "vnc")]
        {
            let console = sandbox.console().expect("a console");
            assert!(console.audio_out.is_some() && console.audio_in.is_some());
            let server = nixvm::vnc::serve(
                console,
                nixvm::vnc::Listener::bind("127.0.0.1:0").expect("bind"),
                nixvm::vnc::Options::default(),
            )
            .expect("serve");
            let h = listen_vnc(server.addr(), 72000);
            _server = server;
            h
        }
        #[cfg(not(feature = "vnc"))]
        unreachable!()
    } else {
        listen(sound.audio_out(), Arc::clone(&stop))
    };
    let run = std::thread::spawn(move || sandbox.run());
    // Once the client says so, send it something to record: multiples of
    // 7, never 0, 20 ms at a time.
    let input = sound.audio_in();
    let deadline = Instant::now() + Duration::from_secs(120);
    let mut k = 0i32;
    while !run.is_finished() {
        assert!(Instant::now() < deadline, "the client never finished");
        if String::from_utf8_lossy(&out.contents()).contains("CAPTURE\n")
            && let Some(f) = input.format()
        {
            assert_eq!((f.rate, f.channels), (16000, 1));
            let chunk: Vec<u8> = (0..320)
                .flat_map(|_| {
                    k += 1;
                    let v = ((k % 300) + 1) * 7 * if k % 2 == 0 { 1 } else { -1 };
                    (v as i16).to_le_bytes()
                })
                .collect();
            input.write(&chunk);
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    let code = run.join().expect("the VM thread").expect("the VM ran");
    std::thread::sleep(Duration::from_millis(50));
    stop.store(true, Ordering::Relaxed);
    let text = String::from_utf8_lossy(&out.contents()).into_owned();
    if !last && code != 0 && text.contains("(errno 32)") {
        return false;
    }
    let samples = heard.join().expect("the listener");
    eprintln!("{bin}:\n{text}heard {} frames", samples.len() / 2);
    assert_eq!(code, 0, "{text}");
    assert!(text.ends_with("PASS\n"), "{text}");
    // Silence aside (the underrun's), tone A then tone B, every frame.
    let frames: Vec<[i16; 2]> = samples
        .as_chunks::<2>()
        .0
        .iter()
        .copied()
        .filter(|f| *f != [0, 0])
        .collect();
    let want: Vec<[i16; 2]> = (0..48000)
        .map(tone_a)
        .chain((0..24000).map(tone_b))
        .collect();
    assert_eq!(frames.len(), want.len(), "{text}");
    if let Some(i) = (0..want.len()).find(|&i| frames[i] != want[i]) {
        panic!("frame {i}: {:?}, want {:?}", frames[i], want[i]);
    }
    assert!(
        k > 0,
        "the capture never asked for anything (no AudioIn format)"
    );
    true
}

#[test]
fn a_raw_alsa_client_plays_and_records() {
    client("alsa_tone", false);
}

#[test]
fn a_raw_alsa_client_in_32_bits() {
    client("alsa_tone32", false);
}

#[test]
fn a_raw_alsa_client_in_32_bits_with_time64() {
    client("alsa_tone32t", false);
}

/// A sandbox with a sound card and a console, snapshotted while a stream
/// plays from a mapped buffer and restored: the restored sandbox has the
/// card (and its console the card's sound), the guest finds every stream,
/// timer, control and mixer value as it left them, and what the two
/// sandboxes play is its tone, every frame once and in order.
#[test]
fn a_playing_sandbox_is_snapshotted_and_restored() {
    use nixvm::kernel::RestoreOptions;
    use nixvm::sandbox::Capture;
    nixvm::env::Env::from_process().install();
    let Some((root, built)) = root() else { return };
    if !built.contains(&"snap_sound") {
        eprintln!("snap_sound wasn't built; skipping");
        return;
    }
    let out = Capture::new();
    let sandbox = Sandbox::builder()
        .root_dir(root)
        .sound()
        .kms(320, 200)
        .ncpus(2)
        .stdout(out.writer())
        .command(["/snap_sound"])
        .build();
    let sound = sandbox.sound().expect("a sound card");
    let stop = Arc::new(AtomicBool::new(false));
    let heard = listen(sound.audio_out(), Arc::clone(&stop));
    let ctl = sandbox.controller();
    let run = std::thread::spawn(move || sandbox.run());
    let deadline = Instant::now() + Duration::from_secs(60);
    while !out.text().contains("ready\n") {
        assert!(
            Instant::now() < deadline && !run.is_finished(),
            "the client never got ready: {}",
            out.text()
        );
        std::thread::sleep(Duration::from_millis(2));
    }
    // Stop listening first: what plays from here on stays in the card,
    // and so in the snapshot.
    stop.store(true, Ordering::Relaxed);
    let mut samples = heard.join().expect("the listener");
    let snap = Capture::new();
    ctl.snapshot_and_stop(snap.writer()).expect("snapshot");
    let _ = run.join().expect("the VM thread");

    let restored =
        Sandbox::restore(&snap.contents()[..], RestoreOptions::default()).expect("restore");
    assert!(restored.sound().is_some(), "the restored card");
    let console = restored.console().expect("the restored console");
    assert!(console.audio_in.is_some());
    let stop = Arc::new(AtomicBool::new(false));
    let heard = listen(
        console.audio_out.expect("the console's sound"),
        Arc::clone(&stop),
    );
    let out = Capture::new();
    let code = restored.stdout(out.writer()).run().expect("the VM ran");
    std::thread::sleep(Duration::from_millis(50));
    stop.store(true, Ordering::Relaxed);
    samples.extend(heard.join().expect("the listener"));
    let text = out.text();
    assert_eq!(code, 0, "{text}");
    assert_eq!(
        text,
        "tone: state 1 hw 96000 appl 96000, start moved 0, went back 0, in time 1\n\
         timer: 40 ticks, in order 1\n\
         mixer: events 1 4 3, playback 100/50, capture switch 0/1 volume 30/80\n\
         waiter: event 2\n\
         capture: state 2 avail_min 320, proc 1\n\
         capture: 3200 frames, quiet 1, in time 1\n\
         streams: busy 2, free again 1\n"
    );
    // The tone, its right channel at the mixer's half volume.
    let frames: Vec<[i16; 2]> = samples
        .as_chunks::<2>()
        .0
        .iter()
        .copied()
        .filter(|f| *f != [0, 0])
        .collect();
    let want = |i: i32| {
        [
            (((i % 1000) - 500) * 50 + 1) as i16,
            ((((i % 500) - 250) * 100 + 2) * 50 / 100) as i16,
        ]
    };
    if let Some(i) = (0..frames.len().min(96000)).find(|&i| frames[i] != want(i as i32)) {
        panic!("frame {i}: {:?}, want {:?}", frames[i], want(i as i32));
    }
    assert_eq!(frames.len(), 96000, "{text}");
}

/// The same, heard by a VNC viewer (on a KMS console nothing draws on).
#[cfg(feature = "vnc")]
#[test]
fn the_tones_reach_a_vnc_viewer() {
    client("alsa_tone", true);
}

#[cfg(all(feature = "oci", feature = "fetch"))]
const ALPINE: &str = "docker.io/library/alpine:3.22@sha256:49340b346798875b5592e5d420241f2f9cfba5f47e62ebb1446a1b34734e898f";

/// Alpine by digest, from Docker Hub or its mirror; `None` (having said
/// why) unless `NIXVM_OCI_TESTS=1`.
#[cfg(all(feature = "oci", feature = "fetch"))]
fn alpine() -> Option<String> {
    if std::env::var_os("NIXVM_OCI_TESTS").is_none_or(|v| v != "1") {
        eprintln!("NIXVM_OCI_TESTS not set; skipping the Alpine sound test");
        return None;
    }
    let name = [
        ALPINE.to_string(),
        ALPINE.replacen("docker.io", "mirror.gcr.io", 1),
    ]
    .into_iter()
    .find(|n| match nixvm::oci::pull(n, nixvm::Arch::X86_64) {
        Ok(_) => true,
        Err(e) => {
            eprintln!("{n}: {e}");
            false
        }
    })
    .expect("pull alpine");
    Some(name)
}

/// A WAV of `secs` seconds of 44.1 kHz S16 stereo: frame i is
/// `wav_frame(i)`.
#[cfg(all(feature = "oci", feature = "fetch"))]
fn wav(secs: u32) -> Vec<u8> {
    let frames = 44100 * secs;
    let data = frames * 4;
    let mut w = Vec::new();
    w.extend_from_slice(b"RIFF");
    w.extend_from_slice(&(36 + data).to_le_bytes());
    w.extend_from_slice(b"WAVEfmt ");
    w.extend_from_slice(&16u32.to_le_bytes());
    w.extend_from_slice(&1u16.to_le_bytes());
    w.extend_from_slice(&2u16.to_le_bytes());
    w.extend_from_slice(&44100u32.to_le_bytes());
    w.extend_from_slice(&(44100u32 * 4).to_le_bytes());
    w.extend_from_slice(&4u16.to_le_bytes());
    w.extend_from_slice(&16u16.to_le_bytes());
    w.extend_from_slice(b"data");
    w.extend_from_slice(&data.to_le_bytes());
    for i in 0..frames {
        for s in wav_frame(i) {
            w.extend_from_slice(&s.to_le_bytes());
        }
    }
    w
}

#[cfg(all(feature = "oci", feature = "fetch"))]
fn wav_frame(i: u32) -> [i16; 2] {
    let v = (((i % 441) as i32 - 220) * 100 + 1) as i16;
    [v, (v / 3) | 1]
}

/// Run `script` on Alpine with a sound card and `dir` at `/work`: its exit
/// code, what it printed, and the 44.1 kHz stereo frames that played
/// (silence aside).
#[cfg(all(feature = "oci", feature = "fetch"))]
fn alpine_run(image: String, dir: &Path, script: &str) -> (i32, String, Vec<[i16; 2]>) {
    let out = nixvm::sandbox::Capture::new();
    let sandbox = Sandbox::builder()
        .image(image)
        .bind(dir, "/work")
        .network(nixvm::Network::Host)
        .sound()
        .stdout(out.writer())
        .stderr(out.writer())
        .command(["/bin/sh", "-c", script])
        .build();
    let sound = sandbox.sound().unwrap();
    let got: Arc<std::sync::Mutex<Vec<i16>>> = Arc::default();
    let stop = Arc::new(AtomicBool::new(false));
    let listener = {
        let (out, got, stop) = (sound.audio_out(), Arc::clone(&got), Arc::clone(&stop));
        std::thread::spawn(move || {
            let mut buf = vec![0u8; 1 << 16];
            while !stop.load(Ordering::Relaxed) {
                if let Some(f) = out.format() {
                    let n = out.read(&mut buf);
                    if f.rate == 44100 && f.channels == 2 {
                        got.lock().unwrap().extend(
                            buf[..n]
                                .as_chunks::<2>()
                                .0
                                .iter()
                                .map(|b| i16::from_le_bytes(*b)),
                        );
                    }
                }
                std::thread::sleep(Duration::from_millis(5));
            }
        })
    };
    let code = sandbox.run().expect("the VM ran");
    stop.store(true, Ordering::Relaxed);
    listener.join().unwrap();
    let text = String::from_utf8_lossy(&out.contents()).into_owned();
    let frames = got
        .lock()
        .unwrap()
        .as_chunks::<2>()
        .0
        .iter()
        .copied()
        .filter(|f| *f != [0, 0])
        .collect();
    (code, text, frames)
}

/// Alpine's alsa-utils on the card: `aplay -l`, `amixer`, a WAV played
/// to `hw:0,0` (heard bit-exact through `AudioOut`), `arecord` of
/// silence through the default device.
#[cfg(all(feature = "oci", feature = "fetch"))]
#[test]
fn alsa_utils_play_and_record() {
    nixvm::env::Env::from_process().install();
    let Some(image) = alpine() else { return };
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("alsa_utils");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("tone.wav"), wav(2)).unwrap();
    let script = "apk add --no-progress -q alsa-utils >/tmp/apk.log 2>&1 \
                  || { cat /tmp/apk.log; exit 1; }
        set -e
        aplay -l
        amixer -c 0 scontrols
        amixer -c 0 sset Master 80%
        amixer -c 0 sget Master
        amixer -c 0 sset Master 100%
        aplay -D hw:0,0 /work/tone.wav
        arecord -d 1 -f S16_LE -c 2 -r 48000 -t raw /tmp/rec.raw
        echo REC $(wc -c </tmp/rec.raw) $(od -An -v -tx1 /tmp/rec.raw | tr -d ' \\n' | tr -d 0 | wc -c)
        cat /proc/asound/cards
        echo DONE";
    let (code, text, frames) = alpine_run(image, &dir, script);
    assert_eq!(code, 0, "{text}");
    assert!(
        text.contains("card 0: nixvm [nixvm], device 0: nixvm PCM"),
        "{text}"
    );
    assert!(text.contains("Simple mixer control 'Master',0"), "{text}");
    assert!(text.contains("Simple mixer control 'Capture',0"), "{text}");
    assert!(text.contains("[80%]"), "{text}");
    assert!(
        text.contains("REC 192000 0\n"),
        "a second of silence: {text}"
    );
    assert!(text.contains("nixvm virtual sound card"), "{text}");
    assert!(text.ends_with("DONE\n"), "{text}");
    let want: Vec<[i16; 2]> = (0..44100 * 2).map(wav_frame).collect();
    assert_eq!(frames.len(), want.len());
    assert!(frames == want, "the WAV came out changed");
}

/// PulseAudio on the card (found through udev, period-scheduled as in any
/// VM: the PCM's timer): `paplay` of the WAV, heard through `AudioOut`,
/// and a source to record from.
#[cfg(all(feature = "oci", feature = "fetch"))]
#[test]
fn pulseaudio_plays_through_the_card() {
    nixvm::env::Env::from_process().install();
    let Some(image) = alpine() else { return };
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("pulseaudio");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("tone.wav"), wav(2)).unwrap();
    let script = "apk add --no-progress -q pulseaudio pulseaudio-utils pulseaudio-alsa \
                  >/tmp/apk.log 2>&1 || { cat /tmp/apk.log; exit 1; }
        export XDG_RUNTIME_DIR=/tmp/xdg
        mkdir -p $XDG_RUNTIME_DIR
        pulseaudio -n -L module-udev-detect -L module-native-protocol-unix \
            --exit-idle-time=-1 --daemonize=no >/tmp/pa.log 2>&1 &
        i=0
        until pactl info >/dev/null 2>&1; do
            sleep 1; i=$((i+1)); [ $i -lt 60 ] || { cat /tmp/pa.log; exit 1; }
        done
        sleep 1
        pactl list short sinks
        pactl list short sources
        paplay /work/tone.wav || { cat /tmp/pa.log; exit 1; }
        parecord --raw --format=s16le --channels=2 --rate=44100 /tmp/rec.raw &
        sleep 1; kill %2; wait %2
        echo REC $(wc -c </tmp/rec.raw)
        kill %1
        echo DONE";
    let (code, text, frames) = alpine_run(image, &dir, script);
    assert_eq!(code, 0, "{text}");
    assert!(
        text.contains("alsa_output.platform-nixvm-sound.stereo-fallback"),
        "{text}"
    );
    assert!(
        text.contains("alsa_input.platform-nixvm-sound.stereo-fallback"),
        "{text}"
    );
    assert!(text.ends_with("DONE\n"), "{text}");
    assert!(!text.contains("REC 0\n"), "something recorded: {text}");
    // PulseAudio at 100% and 44.1 kHz passes the samples through as they
    // are.
    let want: Vec<[i16; 2]> = (0..44100 * 2).map(wav_frame).collect();
    eprintln!("{} frames heard of {}", frames.len(), want.len());
    let start = frames
        .iter()
        .position(|f| *f == want[0])
        .expect("the WAV's first frame");
    assert!(
        frames[start..].starts_with(&want),
        "the WAV came out changed"
    );
}
