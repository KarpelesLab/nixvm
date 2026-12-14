//! A range server just for the one-shot tests. Each test owns its listener
//! and its own media. The guest never needs network access.

use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream};
use std::thread;
use std::time::Duration;

use nixvm::fs::UrlClient;

pub struct Server {
    addr: SocketAddr,
    worker: Option<thread::JoinHandle<()>>,
}

impl Server {
    pub fn new(data: Vec<u8>) -> Self {
        Self::serve(data, 0, Vec::new())
    }

    /// A sparse MP4. The player has to seek past the media data to read
    /// the track description. Only the header and index occupy memory.
    pub fn video(size: u32) -> Self {
        fn atom(name: [u8; 4], data: &[u8]) -> Vec<u8> {
            let len = u32::try_from(8 + data.len()).unwrap();
            [&len.to_be_bytes()[..], &name, data].concat()
        }
        // A one-second VP8 video track with an empty sample table.
        let mut sample = [0; 78];
        sample[7] = 1;
        sample[24..26].copy_from_slice(&4000u16.to_be_bytes());
        sample[26..28].copy_from_slice(&2250u16.to_be_bytes());
        sample[74..].copy_from_slice(&[0, 24, 255, 255]);
        let mut desc = vec![0; 8];
        desc[7] = 1;
        desc.extend(atom(*b"vp08", &sample));
        let table = [
            atom(*b"stsd", &desc),
            atom(*b"stts", &[0; 8]),
            atom(*b"stsc", &[0; 8]),
            atom(*b"stsz", &[0; 12]),
            atom(*b"stco", &[0; 8]),
        ]
        .concat();
        let mut time = [0; 24];
        time[12..16].copy_from_slice(&1000u32.to_be_bytes());
        time[16..20].copy_from_slice(&1000u32.to_be_bytes());
        let mut handler = [0; 24];
        handler[8..12].copy_from_slice(b"vide");
        let media = [
            atom(*b"mdhd", &time),
            atom(*b"hdlr", &handler),
            atom(*b"minf", &atom(*b"stbl", &table)),
        ]
        .concat();
        let tail = atom(*b"moov", &atom(*b"trak", &atom(*b"mdia", &media)));
        let mut head = atom(*b"ftyp", b"isom\0\0\0\0isom");
        let mdat = size - u32::try_from(head.len() + tail.len()).unwrap();
        head.extend(mdat.to_be_bytes());
        head.extend(b"mdat");
        Self::serve(head, u64::from(mdat - 8), tail)
    }

    pub fn url(&self, name: &str) -> String {
        format!("http://{}/{name}", self.addr)
    }

    pub fn client(&self) -> UrlClient {
        let ip = self.addr.ip();
        UrlClient::new()
            .address_policy(move |addr| addr == ip)
            .max_fetch(8 << 20)
    }

    fn serve(head: Vec<u8>, zeros: u64, tail: Vec<u8>) -> Self {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let addr = listener.local_addr().unwrap();
        let file = (head, tail);
        let worker = thread::spawn(move || {
            // A seek may open a second request while the first is still
            // streaming. A dropped client simply ends that stream.
            thread::scope(|scope| {
                for conn in listener.incoming() {
                    let Ok(mut conn) = conn else { break };
                    conn.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
                    conn.set_write_timeout(Some(Duration::from_secs(5)))
                        .unwrap();
                    let mut lines = BufReader::new(&conn).lines();
                    let Some(Ok(request)) = lines.next() else {
                        break;
                    };
                    assert!(request.starts_with("GET "));
                    let mut start = 0;
                    for line in lines {
                        let line = line.unwrap();
                        if line.is_empty() {
                            break;
                        }
                        if let Some((key, value)) = line.split_once(':')
                            && key.eq_ignore_ascii_case("range")
                        {
                            start = value
                                .trim()
                                .strip_prefix("bytes=")
                                .unwrap()
                                .trim_end_matches('-')
                                .parse::<u64>()
                                .unwrap();
                        }
                    }
                    let data = &file;
                    scope.spawn(move || {
                        let _ = reply(&mut conn, &data.0, zeros, &data.1, start);
                    });
                }
            });
        });
        Self {
            addr,
            worker: Some(worker),
        }
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        // An empty connection wakes accept and ends the server.
        let _ = TcpStream::connect(self.addr);
        if let Some(worker) = self.worker.take() {
            let result = worker.join();
            if !thread::panicking() {
                result.unwrap();
            }
        }
    }
}

fn reply(conn: &mut TcpStream, head: &[u8], zeros: u64, tail: &[u8], start: u64) -> io::Result<()> {
    let end = head.len() as u64 + zeros;
    let size = end + tail.len() as u64;
    if start >= size {
        return conn.write_all(b"HTTP/1.1 416 Range Not Satisfiable\r\nContent-Length: 0\r\n\r\n");
    }
    write!(
        conn,
        "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {start}-{}/{size}\r\nContent-Length: {}\r\nETag: \"test\"\r\nConnection: close\r\n\r\n",
        size - 1,
        size - start
    )?;
    if let Some(bytes) = head.get(start as usize..) {
        conn.write_all(bytes)?;
    }
    let pad = end.saturating_sub(start.max(head.len() as u64));
    io::copy(&mut io::repeat(0).take(pad), conn)?;
    conn.write_all(&tail[start.saturating_sub(end) as usize..])
}
