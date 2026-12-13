//! The v1 management protocol. Upgrade a control connection with [`hello`],
//! then exchange [`Frame`]s. See docs/control.md for commands and stream IDs.

use std::io::{self, BufRead, Write};

/// Maximum command or data packet size. Split streams at this boundary.
pub const MAX_PAYLOAD: usize = 65536;

/// One message. Id 0 is reserved for events.
#[derive(Debug, PartialEq, Eq)]
pub struct Frame {
    /// The command or stream this message belongs to.
    pub id: u64,
    /// Message kind (e.g. `request`, `data`, `ok`, `error`).
    pub kind: String,
    /// Opaque data. Commands and control replies use UTF-8.
    pub payload: Vec<u8>,
}

/// Negotiate a v1 connection with the server. Keep the same buffered reader
/// for all subsequent reads.
pub fn hello(mut reader: impl BufRead, mut writer: impl Write) -> io::Result<()> {
    writer.write_all(b"hello 1\n")?;
    writer.flush()?;
    if line(&mut reader, 128)? != "nixvm 1" {
        return Err(invalid("server does not speak nixvm control v1"));
    }
    Ok(())
}

fn invalid(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

pub(super) fn line(reader: impl BufRead, max: u64) -> io::Result<String> {
    let mut line = String::new();
    if reader.take(max).read_line(&mut line)? == 0 {
        return Err(io::ErrorKind::UnexpectedEof.into());
    }
    if line.pop() != Some('\n') {
        return Err(invalid("unterminated or oversized header"));
    }
    Ok(line)
}

/// Read one bounded message. A malformed header ends a session.
pub fn read(mut reader: impl BufRead) -> io::Result<Frame> {
    let header = line(&mut reader, 64)?;
    let mut fields = header.split_ascii_whitespace();
    let id = fields.next().and_then(|s| s.parse().ok());
    let kind = fields.next();
    let len = fields.next().and_then(|s| s.parse::<usize>().ok());
    let (Some(id), Some(kind), Some(len), None) = (id, kind, len, fields.next()) else {
        return Err(invalid("invalid frame header"));
    };
    if len > MAX_PAYLOAD {
        return Err(invalid("oversized frame"));
    }
    let mut payload = vec![0; len];
    reader.read_exact(&mut payload)?;
    Ok(Frame {
        id,
        kind: kind.to_owned(),
        payload,
    })
}

/// Send one message. Serialize writes from multiple threads on the same
/// connection. Flush a buffered writer before waiting for an answer.
pub fn send(mut writer: impl Write, id: u64, kind: &str, payload: &[u8]) -> io::Result<()> {
    if payload.len() > MAX_PAYLOAD
        || kind.is_empty()
        || kind.len() > 24
        || !kind.bytes().all(|c| c.is_ascii_lowercase() || c == b'-')
    {
        return Err(invalid("invalid frame kind or size"));
    }
    writer.write_all(format!("{id} {kind} {}\n", payload.len()).as_bytes())?;
    writer.write_all(payload)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binary_frames_keep_boundaries() {
        let mut wire = Vec::new();
        send(&mut wire, 3, "data", b"\0\n\xff").unwrap();
        send(&mut wire, 3, "ok", b"").unwrap();
        let mut r = wire.as_slice();
        assert_eq!(read(&mut r).unwrap().payload, b"\0\n\xff");
        assert_eq!(read(&mut r).unwrap().kind, "ok");
        assert_eq!(r, b"");
    }

    #[test]
    fn bounded_and_complete() {
        for header in [
            "1 data 65537\n",
            "1 data 4\nabc",
            "1 data 0 extra\n",
            "1 data 0",
        ] {
            assert!(read(header.as_bytes()).is_err());
        }
        assert!(line(&b"stop  \n"[..], 6).is_err());
    }
}
