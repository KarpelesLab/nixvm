//! Pause, snapshot, resume and start independent processes under either scheduler.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use nixvm::sandbox::{Capture, Sandbox, control::ExecSession};
use std::io::Write;
use std::sync::mpsc;
use std::time::{Duration, Instant};

const LIMIT: Duration = Duration::from_secs(30);

#[path = "guest/attached.rs"]
mod fixture;

fn drain(p: &ExecSession) -> Vec<u8> {
    let mut out = Vec::new();
    let mut buf = [0; 16384];
    loop {
        let n = p.read(&mut buf).unwrap();
        if n == 0 {
            return out;
        }
        out.extend_from_slice(&buf[..n]);
    }
}

fn wait_for(out: &Capture, want: &str) {
    let start = Instant::now();
    while !out.text().contains(want) {
        assert!(
            start.elapsed() < LIMIT,
            "waiting for {want:?}, got {:?}",
            out.text()
        );
        std::thread::sleep(Duration::from_millis(5));
    }
}

struct BlockOnce(Option<(mpsc::Sender<()>, mpsc::Receiver<()>)>);
impl Write for BlockOnce {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        if let Some((tx, rx)) = self.0.take() {
            tx.send(()).unwrap();
            rx.recv_timeout(LIMIT).unwrap();
        }
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn run(cpus: usize) {
    let Some(dir) = fixture::guest_dir("attached") else {
        return;
    };
    let (reader, mut writer) = std::io::pipe().unwrap();
    let out = Capture::new();
    let sandbox = Sandbox::builder()
        .ncpus(cpus)
        .work_dir(dir)
        .command(["/work/attached"])
        .env("LAUNCH_ENV=retained")
        .env("PATH=/work:/bin")
        .stdin(reader)
        .stdout(out.writer())
        .build();
    let ctl = sandbox.controller();
    assert!(ctl.pause().is_err());
    let run = std::thread::spawn(move || sandbox.execute().unwrap());
    wait_for(&out, "ready");
    let cmd = |arg: &str| vec!["attached".to_owned(), arg.to_owned()];
    ctl.pause().unwrap();
    ctl.pause().unwrap();
    assert!(ctl.is_paused());
    assert_eq!(ctl.snapshot_blocker().unwrap(), None);
    writer.write_all(b"queued\n").unwrap();
    let (entered_tx, entered_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let handle = ctl.clone();
    let snap =
        std::thread::spawn(move || handle.snapshot(BlockOnce(Some((entered_tx, release_rx)))));
    entered_rx.recv_timeout(LIMIT).unwrap();
    assert!(ctl.snapshot(std::io::sink()).is_err());
    release_tx.send(()).unwrap();
    snap.join().unwrap().unwrap();
    assert!(ctl.is_paused());
    assert!(ctl.exec(vec!["/missing".into()], None).is_err());
    let p = ctl.exec(cmd("pipe"), None).unwrap();
    assert!(p.pid() > 1);
    assert!(ctl.signal(p.pid(), 0).is_ok());
    assert!(ctl.signal(-1, 9).is_err());
    assert!(ctl.signal(p.pid(), 65).is_err());
    let table = ctl.processes().unwrap();
    assert!(
        table
            .lines()
            .any(|line| line.starts_with(&format!("{}\t0\t", p.pid())))
    );
    assert_eq!(ctl.snapshot_blocker().unwrap(), None);
    assert!(ctl.attach(p.pid()).is_err());
    p.detach().unwrap();
    assert!(p.wait().is_err());
    let reattached = ctl.attach(p.pid()).unwrap();
    p.close_stdin();
    assert!(p.write(b"stale").is_err());
    drop(p);
    let p = reattached;
    assert_eq!(out.text(), "ready\n");
    ctl.resume().unwrap();
    wait_for(&out, "init:queued");
    let bytes: Vec<_> = (0..700_000).map(|i| i as u8).collect();
    let data = std::thread::scope(|s| {
        s.spawn(|| {
            p.write(&bytes).unwrap();
            p.close_stdin();
        });
        drain(&p)
    });
    assert_eq!(p.wait().unwrap(), 37);
    assert!(ctl.signal(p.pid(), 0).is_err());
    assert!(data.starts_with(b"retained\n"));
    assert!(data.ends_with(b"stderr\n"));
    assert_eq!(data.len(), bytes.len() + 16);
    assert!(data[9..].starts_with(&bytes));
    let p = ctl.exec(cmd("tty"), Some((80, 24))).unwrap();
    let mut buf = [0; 128];
    let n = p.read(&mut buf).unwrap();
    assert_eq!(&buf[..n], b"window 80 24\r\n");
    p.resize(104, 42).unwrap();
    p.write(b"next\r").unwrap();
    p.close_stdin();
    assert_eq!(drain(&p), b"next\r\nwindow 104 42\r\n");
    assert_eq!(p.wait().unwrap(), 42);
    let p = ctl.exec(cmd("tty"), Some((80, 24))).unwrap();
    assert_ne!(p.read(&mut buf).unwrap(), 0);
    p.write(&[3]).unwrap();
    assert_eq!(p.wait().unwrap(), 130);
    let p = ctl.exec(cmd("spin"), None).unwrap();
    let other = ctl.exec(cmd("arg with spaces"), None).unwrap();
    assert_eq!(drain(&other), b"arg with spaces\n");
    assert_eq!(other.wait().unwrap(), 0);
    p.cancel();
    assert_eq!(p.wait().unwrap(), 137);
    let p = ctl.exec(cmd("spin"), None).unwrap();
    ctl.signal(p.pid(), 15).unwrap();
    assert_eq!(p.wait().unwrap(), 143);
    let shell = ctl.exec(cmd("tty"), Some((90, 36))).unwrap();
    let shell_pid = shell.pid();
    assert!(shell.is_tty());
    assert_eq!(shell.read(&mut buf[..7]).unwrap(), 7);
    let pipe = ctl.exec(cmd("pipe"), None).unwrap();
    let pipe_pid = pipe.pid();
    ctl.pause().unwrap();
    shell.write(b"queued\r").unwrap();
    pipe.write(b"abc").unwrap();
    let image = Capture::new();
    ctl.snapshot(image.writer()).unwrap();
    ctl.resume().unwrap();
    shell.cancel();
    pipe.cancel();
    drop(writer);
    assert!(run.join().unwrap().success());
    assert!(!ctl.is_running());

    let (reader, _writer) = std::io::pipe().unwrap();
    let (tx, rx) = mpsc::channel();
    let run = std::thread::spawn(move || {
        let restored = Sandbox::restore(
            &image.contents()[..],
            nixvm::kernel::RestoreOptions::default(),
        )
        .unwrap()
        .stdin(reader);
        tx.send(restored.controller()).unwrap();
        restored.execute()
    });
    let ctl = rx.recv_timeout(LIMIT).unwrap();
    assert!(ctl.wait_running(LIMIT));
    assert!(
        ctl.sessions()
            .unwrap()
            .contains(&format!("{shell_pid}\ttty\tno"))
    );
    let shell = ctl.attach(shell_pid).unwrap();
    assert!(shell.is_tty());
    shell.close_stdin();
    assert_eq!(drain(&shell), b"90 36\r\nqueued\r\nwindow 90 36\r\n");
    assert_eq!(shell.wait().unwrap(), 42);
    let p = ctl.attach(pipe_pid).unwrap();
    p.write(b"def").unwrap();
    p.close_stdin();
    assert_eq!(drain(&p), b"retained\nabcdefstderr\n");
    assert_eq!(p.wait().unwrap(), 37);
    let p = ctl.exec(cmd("pipe"), None).unwrap();
    p.close_stdin();
    assert_eq!(drain(&p), b"retained\nstderr\n");
    assert_eq!(p.wait().unwrap(), 37);
    ctl.pause().unwrap();
    ctl.stop().unwrap();
    assert!(run.join().unwrap().is_err());
}

#[test]
fn attached_serial() {
    run(1);
}

#[test]
fn attached_smp() {
    run(2);
}
