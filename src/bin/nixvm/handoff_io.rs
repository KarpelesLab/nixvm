//! Private Unix stream between the running VM and its replacement.
//! One little-endian u32 count, then a byte per batch carrying exactly
//! that batch's descriptor count and its SCM_RIGHTS message.

use std::io::{self, ErrorKind, Write};
use std::os::fd::{AsFd, AsRawFd, OwnedFd};
use std::os::unix::net::UnixStream;
use std::os::unix::process::CommandExt;
use std::process::{Child, Command};
use std::sync::Arc;

use oscall::io::{IoSlice, IoSliceMut};
use oscall::net::{BorrowedSocket, RecvFlags, SendFlags, Type, unix};
use oscall::{BorrowedHandle, OwnedHandle};

const BATCH: usize = 16;

fn retry<T>(mut op: impl FnMut() -> oscall::Result<T>) -> io::Result<T> {
    loop {
        match op() {
            Err(e) if e.kind() == oscall::ErrorKind::Interrupted => {}
            result => return result.map_err(Into::into),
        }
    }
}

/// Keep a local owner of each socket until the recipient acknowledges
/// receipt. In particular, avoid relying solely on in-flight rights for
/// the lifetime of Unix sockets on Darwin.
pub(super) fn send_fds(mut conn: &UnixStream, fds: &[OwnedFd]) -> io::Result<()> {
    let count = u32::try_from(fds.len()).map_err(|_| ErrorKind::InvalidInput)?;
    conn.write_all(&count.to_le_bytes())?;
    let socket = BorrowedSocket::from(conn.as_fd());
    for batch in fds.chunks(BATCH) {
        let handles: Vec<_> = batch
            .iter()
            .map(|fd| BorrowedHandle::from(fd.as_fd()))
            .collect();
        let tag = [batch.len() as u8];
        let data = [IoSlice::new(&tag)];
        // With just one byte there is no partial send to retry with the
        // same rights. A successful transfer always advances one batch.
        if retry(|| unix::send_with_handles(&socket, &data, &handles, SendFlags::empty()))? != 1 {
            return Err(ErrorKind::WriteZero.into());
        }
    }
    Ok(())
}

/// Receive the header (no rights) or a single batch byte. Even for the
/// header use recvmsg so unexpected rights are closed and reported.
fn receive(
    socket: BorrowedSocket<'_>,
    mut bytes: &mut [u8],
    slots: &mut [Option<OwnedHandle>],
) -> io::Result<()> {
    while !bytes.is_empty() {
        let got = retry(|| {
            unix::recv_with_handles(
                &socket,
                &mut [IoSliceMut::new(bytes)],
                slots,
                RecvFlags::empty(),
            )
        })?;
        if got.len == 0 {
            return Err(ErrorKind::UnexpectedEof.into());
        }
        if got.truncated || got.handles_truncated || got.handles != slots.len() {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                "invalid handoff descriptor batch",
            ));
        }
        bytes = &mut bytes[got.len..];
    }
    Ok(())
}

pub(super) fn recv_fds(conn: &UnixStream) -> io::Result<Vec<OwnedFd>> {
    let socket = BorrowedSocket::from(conn.as_fd());
    let mut header = [0; 4];
    receive(socket, &mut header, &mut [])?;
    let count = u32::from_le_bytes(header) as usize;
    // Allocate only as descriptors actually arrive. oscall owns and marks
    // each received fd CLOEXEC, closing any excess even on truncation.
    let mut fds = Vec::new();
    while fds.len() < count {
        let n = (count - fds.len()).min(BATCH);
        let mut slots = [const { None }; BATCH];
        let mut tag = [0];
        receive(socket, &mut tag, &mut slots[..n])?;
        if usize::from(tag[0]) != n {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                "wrong handoff batch size",
            ));
        }
        fds.extend(slots.into_iter().flatten().map(OwnedFd::from));
    }
    Ok(fds)
}

/// Keep both ends out of the stdio slots even when the caller has closed
/// a standard stream. try_clone uses F_DUPFD_CLOEXEC with a minimum of 3.
fn above_stdio(fd: OwnedFd) -> io::Result<OwnedFd> {
    if fd.as_raw_fd() < 3 {
        fd.try_clone()
    } else {
        Ok(fd)
    }
}

/// Append the child endpoint's fd number as the last argument. Enable
/// inheritance only after fork, leaving stdio and the parent's flags alone.
pub(super) fn spawn(command: &mut Command) -> io::Result<(Child, UnixStream)> {
    // macOS socketpair needs a separate fcntl to mark each end CLOEXEC.
    // Serialize creation with other handoff spawns on that platform.
    #[cfg(target_os = "macos")]
    static SPAWN: std::sync::Mutex<()> = std::sync::Mutex::new(());
    #[cfg(target_os = "macos")]
    let _guard = SPAWN
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);

    let (parent, child) = unix::pair(Type::Stream)?;
    let parent = UnixStream::from(above_stdio(parent.into())?);
    let child = Arc::new(above_stdio(child.into())?);
    command.arg(child.as_raw_fd().to_string());
    // Command retains pre_exec callbacks. A weak reference lets the parent
    // close its copy immediately and prevents a second spawn on this Command
    // from accidentally exporting an unrelated, recycled descriptor.
    let endpoint = Arc::downgrade(&child);
    // SAFETY: while spawning we hold a strong reference. The callback only
    // performs atomic reference counting and fcntl, without allocating,
    // acquiring locks or freeing the underlying fd in the forked child.
    unsafe {
        command.pre_exec(move || {
            let fd = endpoint
                .upgrade()
                .ok_or_else(|| io::Error::from_raw_os_error(9))?;
            oscall::io::set_inheritable(BorrowedHandle::from(fd.as_fd()), true).map_err(Into::into)
        });
    }
    Ok((command.spawn()?, parent))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;
    use std::os::fd::FromRawFd;
    use std::process::Stdio;
    use std::time::Duration;

    fn assert_closed(mut stream: UnixStream) {
        // Darwin rejects SO_RCVTIMEO once the peer has disconnected.
        use oscall::event::{Interest, poll, unix::poll_entry};
        let fd = BorrowedHandle::from(stream.as_fd());
        let mut entries = [poll_entry(&fd, Interest::READABLE)];
        assert_eq!(poll(&mut entries, Some(Duration::from_secs(5))).unwrap(), 1);
        assert_eq!(stream.read(&mut [0]).unwrap(), 0);
    }

    #[test]
    fn many_descriptors_preserve_order_and_surrounding_stream_data() {
        let (mut sender, mut receiver) = UnixStream::pair().unwrap();
        receiver
            .set_read_timeout(Some(Duration::from_secs(120)))
            .unwrap();
        sender
            .set_write_timeout(Some(Duration::from_secs(120)))
            .unwrap();
        // Check both queued data and traffic sent to the new owner.
        let (fds, peers): (Vec<OwnedFd>, Vec<_>) = (0..2 * BATCH + 3)
            .map(|i| {
                let (rx, mut tx) = UnixStream::pair().unwrap();
                rx.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
                tx.write_all(&[i as u8]).unwrap();
                (rx.into(), tx)
            })
            .unzip();
        send_fds(&sender, &[]).unwrap();
        send_fds(&sender, &fds).unwrap();
        sender.write_all(b"next").unwrap();
        assert!(recv_fds(&receiver).unwrap().is_empty());
        let received = recv_fds(&receiver).unwrap();
        // As in a VM handoff, release the donor only after adoption.
        drop(fds);
        assert_eq!(received.len(), 2 * BATCH + 3);
        for (i, (fd, mut peer)) in received.into_iter().zip(peers).enumerate() {
            assert!(!oscall::io::is_inheritable(BorrowedHandle::from(fd.as_fd())).unwrap());
            let index = i as u8;
            peer.write_all(&[!index]).unwrap();
            let mut data = [0; 2];
            let mut stream = UnixStream::from(fd);
            stream.read_exact(&mut data).unwrap();
            assert_eq!(data, [index, !index]);
            drop(peer);
            assert_closed(stream);
        }
        let mut next = [0; 4];
        receiver.read_exact(&mut next).unwrap();
        assert_eq!(&next, b"next");
    }

    #[test]
    fn malformed_or_incomplete_frames_release_all_received_descriptors() {
        for (tag, sent) in [(1, 0), (1, 2), (2, 1)] {
            let (mut sender, receiver) = UnixStream::pair().unwrap();
            let (peer, fd) = UnixStream::pair().unwrap();
            sender
                .write_all(&((BATCH + 1) as u32).to_le_bytes())
                .unwrap();
            let socket = BorrowedSocket::from(sender.as_fd());
            let handles = [BorrowedHandle::from(fd.as_fd()); BATCH];
            for (byte, n) in [(BATCH as u8, BATCH), (tag, sent)] {
                let data = [byte];
                unix::send_with_handles(
                    &socket,
                    &[IoSlice::new(&data)],
                    &handles[..n],
                    SendFlags::empty(),
                )
                .unwrap();
            }
            drop(sender);
            assert_eq!(
                recv_fds(&receiver).unwrap_err().kind(),
                ErrorKind::InvalidData
            );
            drop(fd);
            assert_closed(peer);
        }
        for bytes in [&[1, 0][..], &u32::MAX.to_le_bytes()] {
            let (mut sender, receiver) = UnixStream::pair().unwrap();
            sender.write_all(bytes).unwrap();
            drop(sender);
            assert_eq!(
                recv_fds(&receiver).unwrap_err().kind(),
                ErrorKind::UnexpectedEof
            );
        }
    }

    #[test]
    fn channel_survives_exec_without_replacing_stdio() {
        const CHILD: &str = "NIXVM_TEST_HANDOFF_CHILD";
        if std::env::var_os(CHILD).is_some() {
            let raw: i32 = std::env::args().next_back().unwrap().parse().unwrap();
            assert!(raw >= 3);
            // SAFETY: the parent passed us the sole inherited channel as
            // our last argument. No other code in this child adopts it.
            let channel = unsafe { UnixStream::from_raw_fd(raw) };
            let mut received = recv_fds(&channel).unwrap();
            assert_eq!(received.len(), 1);
            UnixStream::from(received.pop().unwrap())
                .write_all(b"hello")
                .unwrap();
            std::io::stdout().write_all(b"console").unwrap();
            return;
        }

        let mut cmd = Command::new(std::env::current_exe().unwrap());
        cmd.args([
            "--exact",
            "handoff_io::tests::channel_survives_exec_without_replacing_stdio",
        ])
        .env(CHILD, "1")
        .stdout(Stdio::piped());
        let (child, channel) = spawn(&mut cmd).unwrap();
        assert!(!oscall::io::is_inheritable(BorrowedHandle::from(channel.as_fd())).unwrap());
        let (mut peer, fd) = UnixStream::pair().unwrap();
        let channels = [fd.into()];
        send_fds(&channel, &channels).unwrap();
        let output = child.wait_with_output().unwrap();
        drop(channels);
        assert!(output.status.success(), "{output:?}");
        assert!(String::from_utf8_lossy(&output.stdout).contains("console"));
        let mut data = [0; 5];
        peer.read_exact(&mut data).unwrap();
        assert_eq!(&data, b"hello");
        // Even retaining the Command must not keep the child's end open.
        assert_closed(channel);
        drop(cmd);
    }
}
