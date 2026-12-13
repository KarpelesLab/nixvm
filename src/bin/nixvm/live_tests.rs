//! Exercise both sides of the real process protocol against one host TCP
//! stream. The only mapping here is local to the test's source VM.

use super::*;
use nixvm::kernel::egress::{Egress, EgressState, HostConn, HostDgram, HostEgress};
use std::net::TcpListener;

#[derive(Debug)]
struct Loopback(u16);

impl Egress for Loopback {
    fn connect_tcp(&self, ip: [u8; 16], v6: bool, port: u16) -> io::Result<Box<dyn HostConn>> {
        assert!(!v6 && ip[..4] == [203, 0, 113, 7] && port == 443);
        let mut addr = [0; 16];
        addr[..4].copy_from_slice(&[127, 0, 0, 1]);
        HostEgress.connect_tcp(addr, false, self.0)
    }

    fn open_udp(&self) -> io::Result<Box<dyn HostDgram>> {
        Err(io::ErrorKind::Unsupported.into())
    }

    fn save_state(&self) -> EgressState {
        HostEgress.save_state()
    }
}

#[test]
fn tcp_across_rollback_and_replacement() {
    // Invoke this same test binary as the receiver. The source's test
    // backend has no counterpart there. Connecting again cannot work.
    // The test harness skips main(). Select the same CPU backend in
    // both processes, including when NIXVM_INTERP is set.
    nixvm::env::Env::from_process().install();
    let mut args = std::env::args();
    if args.any(|a| a == "__receive-update") {
        // Behave like the CLI even on a deliberately rejected transfer.
        let code = receive(&args.collect::<Vec<_>>());
        std::process::exit(i32::from(code != ExitCode::SUCCESS));
    }
    check_transfer(true, "shared");
    check_transfer(false, "streamed");
}

fn check_transfer(shared: bool, mode: &str) {
    let dir = std::env::temp_dir().join(format!("nixvm-takeover-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let gcc = Command::new("gcc")
        .args(["-static", "-O1", "tests/guest/live_update.c", "-o"])
        .arg(dir.join("test"))
        .status();
    if !gcc.is_ok_and(|s| s.success()) {
        eprintln!("skipping: needs gcc -static");
        std::fs::remove_dir_all(dir).unwrap();
        return;
    }
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let vm = Sandbox::builder()
        .work_dir(&dir)
        .display(320, 200)
        .shared_ram(shared)
        .command(["/work/test"])
        .network(nixvm::Network::egress(move || Box::new(Loopback(port))))
        .build();
    let ctl = vm.controller();
    let frontend = graphics::bridge(vm.console().unwrap()).unwrap();
    let screen = frontend.screen.unwrap();
    let (peer, conn) = UnixStream::pair().unwrap();
    let server = Server::new(Endpoint::Connected(conn), RunOptions::default(), true);
    let target = |install| {
        let mut command = Command::new(std::env::current_exe().unwrap());
        command.args([
            "--exact",
            "live::tests::tcp_across_rollback_and_replacement",
        ]);
        Target {
            command,
            version: VERSION.into(),
            install,
        }
    };
    std::thread::scope(|scope| {
        let worker = scope.spawn(move || vm.run());
        listener.set_nonblocking(true).unwrap();
        let deadline = std::time::Instant::now() + Duration::from_secs(15);
        let mut socket = loop {
            match listener.accept() {
                Ok((socket, _)) => break socket,
                Err(e)
                    if e.kind() == io::ErrorKind::WouldBlock
                        && !worker.is_finished()
                        && std::time::Instant::now() < deadline =>
                {
                    std::thread::sleep(Duration::from_millis(10));
                }
                Err(e) => panic!("guest did not connect: {e}"),
            }
        };
        drop(listener);
        socket
            .set_read_timeout(Some(Duration::from_secs(15)))
            .unwrap();
        let mut buf = [0];
        socket.read_exact(&mut buf).unwrap();
        assert_eq!(&buf, b"!");
        let mut round = |input: u8| {
            // The same frontend must talk to the active worker after both
            // kinds of rollback and again after the committed transfer.
            assert_eq!(screen.size(), (320, 200));
            assert!(
                screen
                    .frame(0, &mut |frame| assert_eq!(frame.data.len(), 320 * 200 * 4))
                    .is_some()
            );
            socket.write_all(&[input]).unwrap();
            socket.read_exact(&mut buf).unwrap();
            assert_eq!(buf, [input + 1]);
        };
        round(b'a');
        // Refusal while still streaming the image must give the controller
        // the receiver's diagnosis. The guest still owns the connection.
        let moved = dir.with_extension("moved");
        std::fs::rename(&dir, &moved).unwrap();
        let error = server.replace(&ctl, 1, target(None)).unwrap_err();
        std::fs::rename(moved, &dir).unwrap();
        assert!(error.contains("host directory"), "{error}");
        assert!(ctl.is_running() && server.active());
        round(b'b');
        let reject = target(Some(Box::new(|| Err("test install refusal".into()))));
        let error = server.replace(&ctl, 2, reject).unwrap_err();
        assert!(error.contains("test install refusal"), "{error}");
        assert!(ctl.is_running() && server.active());
        round(b'c');
        let reply = server.replace(&ctl, 3, target(None)).unwrap();
        assert!(reply.contains(&format!("ram-transfer {mode}\n")), "{reply}");
        assert!(matches!(
            worker.join().unwrap(),
            Err(nixvm::Error::Vcpu(nixvm::vcpu::VcpuError::Stopped))
        ));
        round(b'd');
        let Some(Successor::First(started, signals)) = server.successor.lock().unwrap().take()
        else {
            panic!()
        };
        assert!(started.supervise(&signals).unwrap().success());
    });
    drop(peer);
    std::fs::remove_dir_all(dir).unwrap();
}
