//! The first successful replacement turns the original foreground process
//! into a supervisor. Only it spawns workers. Each worker has a private
//! request channel, independent of the public control socket. VM state goes
//! directly from worker to worker without passing through the supervisor.

use super::{configure, handoff_io};
use oscall::event::{Interest, poll, unix::poll_entry};
use oscall::process::{
    Signal, Signals,
    unix::{SignalExt, send_signal},
};
use std::ffi::OsStr;
use std::io::{self, Read, Write};
use std::os::fd::{AsFd, OwnedFd};
use std::os::unix::{ffi::OsStrExt, net::UnixStream, process::ExitStatusExt};
use std::process::{Child, Command, ExitStatus};

const MAX_COMMAND: usize = 1 << 20;

#[derive(Debug)]
pub(super) struct Parent {
    pub pid: u32,
    pub requests: UnixStream,
}

#[derive(Debug)]
pub(super) struct Worker {
    child: Child,
    requests: UnixStream,
}

#[derive(Debug)]
pub(super) enum Successor {
    First(Worker, Signals),
    Replaced,
}

// The helper sockets have no other references during the two hops
// from supervisor to donor to receiver. Keep them alive until the donor
// confirms that the receiver has adopted them or aborts the transfer.
struct Pending {
    worker: Worker,
    _channels: [OwnedFd; 2],
}

pub(super) struct Candidate {
    pub pid: u32,
    pub handoff: UnixStream,
    pub parent: OwnedFd,
    pub worker: Option<Worker>,
}

fn read_u32(mut socket: &UnixStream) -> io::Result<u32> {
    let mut word = [0; 4];
    socket.read_exact(&mut word)?;
    Ok(u32::from_le_bytes(word))
}

impl Parent {
    pub fn spawn(&self, command: &Command) -> io::Result<Candidate> {
        let mut requests = &self.requests;
        configure(requests)?;
        // Preserve non-UTF8 paths and empty arguments. Unix exec arguments
        // cannot contain NUL. The interpreter setting is the sole override.
        let mut data = vec![u8::from(
            command.get_envs().any(|(k, _)| k == "NIXVM_INTERP"),
        )];
        for word in std::iter::once(command.get_program()).chain(command.get_args()) {
            data.extend_from_slice(word.as_bytes());
            data.push(0);
        }
        if data.len() > MAX_COMMAND {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        requests.write_all(b"N")?;
        requests.write_all(&(data.len() as u32).to_le_bytes())?;
        requests.write_all(&data)?;
        let pid = read_u32(requests)?;
        if pid == 0 {
            return Err(io::Error::from_raw_os_error(read_u32(requests)? as i32));
        }
        let [handoff, parent] = handoff_io::recv_fds(requests)?
            .try_into()
            .map_err(|_| io::ErrorKind::InvalidData)?;
        Ok(Candidate {
            pid,
            handoff: handoff.into(),
            parent,
            worker: None,
        })
    }

    pub fn complete(&self, committed: bool) -> io::Result<()> {
        (&self.requests).write_all(if committed { b"C" } else { b"A" })
    }
}

impl Worker {
    pub fn spawn(command: &mut Command) -> io::Result<Candidate> {
        let (requests, parent) = UnixStream::pair()?;
        let (child, handoff) = handoff_io::spawn(command)?;
        Ok(Candidate {
            pid: child.id(),
            handoff,
            parent: parent.into(),
            worker: Some(Self { child, requests }),
        })
    }

    fn start(&self) -> io::Result<Option<Pending>> {
        let mut requests = &self.requests;
        let len = read_u32(requests)? as usize;
        if !(3..=MAX_COMMAND).contains(&len) {
            return Err(io::ErrorKind::InvalidData.into());
        }
        let mut data = vec![0; len];
        requests.read_exact(&mut data)?;
        let mut words = data[1..len - 1].split(|&c| c == 0).map(OsStr::from_bytes);
        let mut cmd = Command::new(words.next().unwrap());
        cmd.args(words);
        if data[0] == 1 {
            cmd.env("NIXVM_INTERP", "1");
        }
        let candidate = match Self::spawn(&mut cmd) {
            Ok(c) => c,
            Err(e) => {
                requests.write_all(&0u32.to_le_bytes())?;
                requests.write_all(&e.raw_os_error().unwrap_or(5).to_le_bytes())?;
                return Ok(None);
            }
        };
        let worker = candidate.worker.unwrap();
        let fds = [candidate.handoff.into(), candidate.parent];
        if let Err(e) = requests
            .write_all(&candidate.pid.to_le_bytes())
            .and_then(|()| handoff_io::send_fds(requests, &fds))
        {
            worker.abort();
            return Err(e);
        }
        Ok(Some(Pending {
            worker,
            _channels: fds,
        }))
    }

    pub fn abort(mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }

    fn requests(&self, signals: &Signals) -> io::Result<Option<Worker>> {
        let mut candidate: Option<Pending> = None;
        let fd = oscall::BorrowedHandle::from(self.requests.as_fd());
        let mut entries = [
            poll_entry(&fd, Interest::READABLE),
            poll_entry(signals, Interest::READABLE),
        ];
        loop {
            match poll(&mut entries, None) {
                Err(e) if e.kind() == oscall::ErrorKind::Interrupted => continue,
                result => {
                    result?;
                }
            }
            while let Some(sig) = signals.try_next() {
                let _ = send_signal(self.child.id(), sig.as_raw());
                if let Some(next) = &candidate {
                    let _ = send_signal(next.worker.child.id(), sig.as_raw());
                }
            }
            if entries[0].readiness().is_empty() {
                continue;
            }
            let mut tag = [0];
            if (&self.requests).read(&mut tag)? == 0 {
                // In case of a crash during takeover, the receiver can run
                // only if the old owner already sent GO. Otherwise the EOF
                // on the separate handoff channel makes it exit.
                return Ok(candidate.map(|p| p.worker));
            }
            match tag[0] {
                b'N' if candidate.is_none() => candidate = self.start()?,
                b'A' if candidate.is_some() => candidate.take().unwrap().worker.abort(),
                b'C' if candidate.is_some() => return Ok(candidate.map(|p| p.worker)),
                _ => return Err(io::ErrorKind::InvalidData.into()),
            }
        }
    }

    /// Subscribe before sending GO. The supervisor can still be tearing
    /// down a large VM when the controlling process sends its first signal.
    pub fn listen() -> io::Result<Signals> {
        Ok(Signals::new(&[
            Signal::INTERRUPT,
            Signal::TERMINATE,
            Signal::HANGUP,
        ])?)
    }

    pub fn supervise(mut self, signals: &Signals) -> io::Result<ExitStatus> {
        loop {
            let next = self.requests(signals)?;
            let status = self.child.wait()?;
            match next {
                Some(w) => self = w,
                None => return Ok(status),
            }
        }
    }
}

pub(super) fn exit_code(status: ExitStatus) -> u8 {
    status
        .code()
        .or_else(|| status.signal().map(|s| 128 + s))
        .and_then(|n| u8::try_from(n).ok())
        .unwrap_or(1)
}
