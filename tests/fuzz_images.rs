//! Fuzzes what reads an image (feature `oci`): the registry pull
//! ([`nixvm::oci::Pull`], a state machine that does no I/O: the registry is
//! the responses made up here), `docker save` archives and OCI layouts
//! ([`nixvm::oci::Image::from_archive_for`]), their manifests, indexes and
//! configs, layer tars and their flattening ([`nixvm::oci::flatten`]), the
//! gzip and zstd streams around them ([`nixvm::oci::decompress`]), the
//! `.tar` root unpacker ([`nixvm::fs::tar`]), and the small text formats
//! on the way (JSON, image references, platform names, the image cache's
//! record of what a tag named, `--user` against the image's `/etc/passwd`
//! and `/etc/group`), with two that aren't an image's:
//! `NIXVM_DENY_SYSCALLS` and the control socket's frames.
//! An image is whatever a registry or a file says: one made to hurt must be
//! refused, or flattened into a root that hangs together, and never make
//! the host panic, hang, or hold more than the machine may give a guest
//! (a few bytes of zstd are gigabytes of zeros, a manifest names one layer
//! a thousand times, a hard link is written out as a copy of its target).
//!
//! Five fuzzers:
//!
//! - `image_text`: the text parsers, on documents made by a grammar and
//!   then changed;
//! - `image_layers`: layer tars with every kind of entry (`..` and
//!   absolute paths, links to anything, devices, whiteouts and opaque
//!   markers, PAX and GNU long names, sizes that lie) through `flatten`,
//!   whose result must be a well-formed tar that flattens to itself, then
//!   into a tmpfs and into the squashfs a guest mounts, which is walked;
//! - `image_archive`: `docker save` archives and OCI layouts made of such
//!   layers, with manifests that lie (a digest of something else, a layer
//!   named many times, an index of indexes), compressed or not, read whole
//!   in memory and again a member at a time from a file (the two must
//!   agree), and what the image then runs as;
//! - `image_pull`: a pull answered by a registry that says anything;
//! - `image_squashfs`: a squashfs image a user mounts, a well-formed one
//!   changed as bytes (the reader is `fstool`'s: what is checked is that
//!   nixvm mounts or refuses what it makes of one).
//!
//! ```text
//! cargo test --features oci --test fuzz_images -- --nocapture
//! NIXVM_FUZZ_SECS=300 cargo test --release --features oci --test fuzz_images -- --nocapture
//! ```
//!
//! The knobs are `tests/fuzz_syscalls.rs`'s. The squashfs writer and
//! reader (`fstool`) and the codecs (`compcol`) are other crates: a panic
//! in one is counted and named in the fuzzer's summary, not a failure here
//! (`NIXVM_FUZZ_UPSTREAM=fail` makes it one).
#![cfg(all(target_os = "linux", target_arch = "x86_64", feature = "oci"))]

mod fuzz_common;

use std::collections::BTreeMap;
use std::sync::Mutex;

use fuzz_common::{Rng, check_bytes, drive, mutate, panics_quietly};
use nixvm::abi::Arch;
use nixvm::fs::{FsToolMount, MountTable, TmpFs};
use nixvm::oci::{
    self, Image, ImageConfig, Platform, Pull, Reference, Response, RunOptions, TagRecord, json,
};
use nixvm::sandbox::control::wire;

#[global_allocator]
static ALLOC: fuzz_common::CapAlloc = fuzz_common::CapAlloc;

/// What an image may come to in these tests: 48 MiB, where a machine's own
/// limit is three quarters of its memory (`NIXVM_LIMIT_GUEST_MEMORY`).
const BUDGET: u64 = 48 << 20;

fn settings() {
    nixvm::env::Env::new()
        .with("NIXVM_LIMIT_GUEST_MEMORY", BUDGET.to_string())
        .install();
}

// ---- panics in other crates -------------------------------------------------------------

/// Where `fstool` or `compcol` panicked, and how often.
static UPSTREAM: Mutex<BTreeMap<String, u64>> = Mutex::new(BTreeMap::new());

/// Run `f`, which calls into another crate with what nixvm made of the
/// input: a panic over there is counted, one in nixvm is this case's.
fn upstream(f: impl FnOnce()) {
    let Some(msg) = panics_quietly(f) else {
        return;
    };
    let place = fuzz_common::place(&msg).to_string();
    let theirs = ["/fstool-", "/compcol-"].iter().any(|c| place.contains(c));
    let fail = std::env::var("NIXVM_FUZZ_UPSTREAM").is_ok_and(|v| v == "fail");
    assert!(theirs && !fail, "{msg}");
    // The crate's own path: not where this machine keeps it.
    let at = place.rfind("/fstool-").or_else(|| place.rfind("/compcol-"));
    let short = place[at.unwrap_or(0)..].trim_start_matches('/').to_string();
    *UPSTREAM.lock().unwrap().entry(short).or_insert(0) += 1;
}

fn upstream_line(name: &str) {
    let seen = UPSTREAM.lock().unwrap();
    if seen.is_empty() {
        eprintln!("fuzz {name}: no panic in fstool or compcol");
    }
    for (place, n) in seen.iter() {
        eprintln!("fuzz {name}: UPSTREAM panic at {place}, {n} times");
    }
}

// ---- tar ----------------------------------------------------------------------------------

const BLOCK: usize = 512;

/// A ustar header: `name` and `link` cut to their fields, a size that may
/// lie, and the checksum of what is there.
fn header(name: &[u8], typeflag: u8, link: &[u8], size: &[u8]) -> [u8; BLOCK] {
    let mut h = [0u8; BLOCK];
    let n = name.len().min(100);
    h[..n].copy_from_slice(&name[..n]);
    h[100..107].copy_from_slice(b"0000755");
    h[108..115].copy_from_slice(b"0000000");
    h[116..123].copy_from_slice(b"0000000");
    h[124..124 + size.len().min(12)].copy_from_slice(&size[..size.len().min(12)]);
    h[136..147].copy_from_slice(b"00000000000");
    h[156] = typeflag;
    let n = link.len().min(100);
    h[157..157 + n].copy_from_slice(&link[..n]);
    h[257..263].copy_from_slice(b"ustar\0");
    h[263..265].copy_from_slice(b"00");
    h[329..336].copy_from_slice(b"0000001");
    h[337..344].copy_from_slice(b"0000002");
    h[148..156].fill(b' ');
    let sum: u32 = h.iter().map(|&b| u32::from(b)).sum();
    h[148..155].copy_from_slice(format!("{sum:06o}\0").as_bytes());
    h
}

/// One entry: its header, its data, the padding.
fn entry(name: &[u8], typeflag: u8, link: &[u8], data: &[u8]) -> Vec<u8> {
    let size = format!("{:011o}", data.len());
    let mut v = header(name, typeflag, link, size.as_bytes()).to_vec();
    v.extend_from_slice(data);
    v.resize(v.len().div_ceil(BLOCK) * BLOCK, 0);
    v
}

const NAMES: [&str; 32] = [
    "a",
    "b",
    "d/",
    "d/x",
    "d/y",
    "d/e/",
    "d/e/z",
    "etc/",
    "etc/passwd",
    "etc/group",
    "bin/",
    "bin/sh",
    "usr/bin/env",
    ".",
    "./",
    "./a",
    "/abs",
    "/etc/passwd",
    "../up",
    "d/../../out",
    "d//x",
    "d/./x",
    "d/x/under-a-file",
    "",
    "..",
    "d/..",
    ".wh.a",
    "d/.wh.x",
    "d/.wh..wh..opq",
    ".wh..wh..opq",
    ".wh.",
    "d/.wh.e",
];

fn name(rng: &mut Rng) -> Vec<u8> {
    match rng.below(24) {
        0 => {
            let n = rng.range(90, 300) as usize;
            let mut v = b"long/".to_vec();
            v.extend(std::iter::repeat_n(b'n', n));
            v
        }
        1 => {
            let n = rng.below(12) as usize;
            rng.bytes(n)
        }
        2 => format!("f{}", rng.below(8)).into_bytes(),
        _ => rng.pick(&NAMES).as_bytes().to_vec(),
    }
}

/// A PAX record, its length right or not.
fn pax_record(rng: &mut Rng, key: &str, value: &[u8]) -> Vec<u8> {
    let body = [b" ", key.as_bytes(), b"=", value, b"\n"].concat();
    let mut len = body.len() + 1;
    while len.to_string().len() + body.len() != len {
        len = len.to_string().len() + body.len();
    }
    let len = match rng.below(12) {
        0 => 0,
        1 => len + 1,
        2 => len.saturating_sub(1),
        3 => usize::MAX,
        4 => 1 << 20,
        _ => len,
    };
    [len.to_string().as_bytes(), &body[..]].concat()
}

/// A layer: entries of every kind, then the end (or not).
fn layer(rng: &mut Rng) -> Vec<u8> {
    let mut t = Vec::new();
    for _ in 0..rng.range(1, 14) {
        let n = name(rng);
        let data_len = match rng.below(8) {
            0 => 0,
            1 => rng.range(500, 2100) as usize,
            _ => rng.below(64) as usize,
        };
        let data: Vec<u8> = match rng.below(4) {
            0 => b"root:x:0:0:root:/root:/bin/sh\nuser:x:1000:1000::/home/user:/bin/sh\n".to_vec(),
            1 => b"root:x:0:\nusers:x:100:user,root\nwheel:x:10:user\n".to_vec(),
            _ => vec![b'a' + rng.below(26) as u8; data_len],
        };
        match rng.below(20) {
            0..=6 => t.extend(entry(&n, b'0', b"", &data)),
            7 => t.extend(entry(&n, 0, b"", &data)),
            8 | 9 => t.extend(entry(&n, b'5', b"", b"")),
            10 => {
                let to = name(rng);
                t.extend(entry(&n, b'2', &to, b""));
            }
            11 | 12 => {
                // A hard link, which may say it has data.
                let to = name(rng);
                let own: &[u8] = if rng.chance(1, 6) { &data } else { b"" };
                t.extend(entry(&n, b'1', &to, own));
            }
            13 => t.extend(entry(&n, rng.pick(b"3467S"), b"", b"")),
            14 => {
                // A PAX header for the entry that follows.
                let mut records = Vec::new();
                for _ in 0..rng.range(1, 4) {
                    let key = rng.pick(&["path", "linkpath", "size", "mtime", "path"]);
                    let value = match (key, rng.below(4)) {
                        ("size", 0) => b"18446744073709551615".to_vec(),
                        ("size", 1) => b"-1".to_vec(),
                        ("size", _) => rng.below(1200).to_string().into_bytes(),
                        _ => name(rng),
                    };
                    records.extend(pax_record(rng, key, &value));
                }
                t.extend(entry(b"PaxHeaders/x", b'x', b"", &records));
                if rng.chance(7, 8) {
                    t.extend(entry(&n, b'0', b"", &data));
                }
            }
            15 => {
                // GNU long name and long link.
                let long = name(rng);
                let kind = if rng.flip() { b'L' } else { b'K' };
                t.extend(entry(b"././@LongLink", kind, b"", &long));
                if rng.chance(7, 8) {
                    t.extend(entry(&n, rng.pick(b"012"), b"x", b""));
                }
            }
            16 => t.extend(entry(
                b"pax_global_header",
                b'g',
                b"",
                b"30 comment=whatever is here\n",
            )),
            17 => {
                // A size that lies: not octal, base 256, past the end.
                let size: &[u8] = match rng.below(5) {
                    0 => b"zzzzzzzzzzz",
                    1 => &[
                        0x80, 0, 0, 0, 0x7f, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
                    ],
                    2 => &[0xff; 12],
                    3 => b"77777777777",
                    _ => b"00000001000",
                };
                t.extend(header(&n, rng.pick(b"0125"), b"a", size));
                t.extend(&data);
            }
            18 => {
                // Not ustar: no magic, a prefix that then doesn't count.
                let mut h = header(&n, b'0', b"", b"00000000000");
                h[257..265].fill(0);
                h[345..350].copy_from_slice(b"pre/x");
                t.extend(h);
            }
            _ => {
                // A prefix.
                let mut h = header(&n, b'0', b"", b"00000000000");
                h[345..350].copy_from_slice(b"pre/x");
                t.extend(h);
            }
        }
    }
    match rng.below(8) {
        0 => {}
        1 => t.truncate(t.len().saturating_sub(rng.below(600) as usize)),
        _ => t.resize(t.len() + 2 * BLOCK, 0),
    }
    if rng.chance(1, 6) {
        mutate(rng, &mut t);
    }
    t
}

/// Pieces of an input, each with its length (four bytes) first.
fn pieces(mut input: &[u8]) -> Vec<&[u8]> {
    let mut out = Vec::new();
    while let Some((n, rest)) = input.split_first_chunk::<4>() {
        let n = (u32::from_le_bytes(*n) as usize).min(rest.len());
        let (piece, rest) = rest.split_at(n);
        out.push(piece);
        input = rest;
        if out.len() == 64 {
            break;
        }
    }
    out
}

fn packed(pieces: &[Vec<u8>]) -> Vec<u8> {
    let mut out = Vec::new();
    for p in pieces {
        out.extend_from_slice(&(p.len() as u32).to_le_bytes());
        out.extend_from_slice(p);
    }
    out
}

/// The `size` an extended header gives the entry after it, if it does.
fn pax_size(mut records: &[u8]) -> Option<usize> {
    let mut size = None;
    while let Some(sp) = records.iter().position(|&b| b == b' ') {
        let len = std::str::from_utf8(&records[..sp])
            .ok()
            .and_then(|n| n.parse().ok());
        let Some(len) = len.filter(|&len: &usize| len > sp && len <= records.len()) else {
            break;
        };
        let rec = &records[sp + 1..len];
        let rec = rec.strip_suffix(b"\n").unwrap_or(rec);
        if let Some(v) = rec.strip_prefix(b"size=") {
            size = std::str::from_utf8(v).ok().and_then(|v| v.parse().ok());
        }
        records = &records[len..];
    }
    size
}

/// The entries of a tar that `flatten` wrote: `(header offset, typeflag,
/// size)`, or what is wrong with it.
fn walk_tar(tar: &[u8]) -> Result<Vec<(usize, u8, usize)>, String> {
    if !tar.len().is_multiple_of(BLOCK) {
        return Err(format!("{} bytes: not whole blocks", tar.len()));
    }
    let mut out = Vec::new();
    let mut at = 0;
    // What an extended header said of the size of the entry after it.
    let mut said = None;
    while at + BLOCK <= tar.len() {
        let h = &tar[at..at + BLOCK];
        if h.iter().all(|&b| b == 0) {
            return Ok(out);
        }
        let field = &h[124..136];
        let size = if let Some(size) = said.take() {
            size
        } else if field[0] & 0x80 != 0 {
            usize::try_from(u64::from_be_bytes(field[4..12].try_into().unwrap()))
                .map_err(|_| format!("a size too large at {at}"))?
        } else {
            let s = std::str::from_utf8(field).map_err(|_| format!("a size at {at}"))?;
            let s = s.trim_matches(|c| c == '\0' || c == ' ');
            if s.is_empty() {
                0
            } else {
                usize::from_str_radix(s, 8).map_err(|_| format!("a size at {at}"))?
            }
        };
        out.push((at, h[156], size));
        let next = at
            .checked_add(BLOCK)
            .and_then(|d| d.checked_add(size.checked_next_multiple_of(BLOCK)?))
            .filter(|&e| e <= tar.len())
            .ok_or_else(|| format!("the entry at {at} runs past the end"))?;
        if h[156] == b'x' {
            said = pax_size(&tar[at + BLOCK..at + BLOCK + size]);
        }
        at = next;
    }
    Err("no end".into())
}

/// A root made of `flat`, walked: every directory listed, every node
/// looked at, the start of every file read.
fn walk_root(mut root: MountTable) {
    let mut dirs = vec![String::from("/")];
    let mut seen = 0;
    while let Some(dir) = dirs.pop() {
        let Ok(entries) = root.readdir(&dir) else {
            continue;
        };
        for e in entries {
            seen += 1;
            if seen > 4096 {
                return;
            }
            assert!(
                !e.name.is_empty() && !e.name.contains('/') && e.name != "." && e.name != "..",
                "a name {:?} in {dir}",
                e.name
            );
            let path = format!("{}/{}", dir.trim_end_matches('/'), e.name);
            let Some(a) = root.stat(&path) else {
                continue;
            };
            let _ = root.follow(&path);
            match a.kind {
                nixvm::fs::NodeKind::Dir if path.len() < 2048 => dirs.push(path),
                nixvm::fs::NodeKind::File => {
                    let mut buf = [0u8; 256];
                    let n = root.read_at(&path, 0, &mut buf).unwrap_or(0);
                    assert!(n as u64 <= a.size.max(256), "{n} bytes of {path}");
                }
                _ => {}
            }
        }
    }
}

/// The entries of `tar` as far as it can be read, for a failure's message:
/// `name:type:size`.
fn listing(tar: &[u8]) -> Vec<String> {
    let mut out = Vec::new();
    let mut at = 0;
    let mut said = None;
    while at + BLOCK <= tar.len() && tar[at..at + BLOCK].iter().any(|&b| b != 0) {
        let h = &tar[at..at + BLOCK];
        let name = &h[..h[..100].iter().position(|&b| b == 0).unwrap_or(100)];
        let field = String::from_utf8_lossy(&h[124..136]);
        let field = field.trim_matches(|c| c == '\0' || c == ' ');
        let Some(size) = said
            .take()
            .or_else(|| usize::from_str_radix(field, 8).ok())
            .or(field.is_empty().then_some(0))
        else {
            out.push(format!(
                "{}:{}:?",
                String::from_utf8_lossy(name),
                h[156] as char
            ));
            break;
        };
        out.push(format!(
            "{}:{}:{size}",
            String::from_utf8_lossy(name),
            h[156] as char
        ));
        let end = (at + BLOCK).saturating_add(size).min(tar.len());
        if h[156] == b'x' {
            said = pax_size(&tar[at + BLOCK..end]);
            out.push(format!(
                "  {:?}",
                String::from_utf8_lossy(&tar[at + BLOCK..end])
            ));
        }
        at = (at + BLOCK).saturating_add(size.div_ceil(BLOCK).saturating_mul(BLOCK));
    }
    out
}

/// What holds of layers flattened, and what is done with the result.
fn flattened(layers: &[Vec<u8>]) {
    let Ok(flat) = oci::flatten(layers) else {
        return;
    };
    let told = || {
        let layers: Vec<_> = layers.iter().map(|l| listing(l)).collect();
        format!("\n  layers {layers:?}\n  root {:?}", listing(&flat))
    };
    let entries =
        walk_tar(&flat).unwrap_or_else(|e| panic!("flatten wrote a bad tar: {e}{}", told()));
    assert!(flat.len() as u64 <= BUDGET, "{} bytes", flat.len());
    // Whiteouts are applied, not written. (An entry after a PAX or long
    // name record is named by that record, not by its own header.)
    let mut renamed = false;
    for &(at, typeflag, _) in &entries {
        match typeflag {
            b'x' | b'L' | b'K' => renamed = true,
            b'g' => {}
            _ => {
                let name = &flat[at..at + 100];
                let name = &name[..name.iter().position(|&b| b == 0).unwrap_or(100)];
                let base = name.rsplit(|&b| b == b'/').next().unwrap_or(name);
                assert!(
                    !base.starts_with(b".wh.") || renamed,
                    "a whiteout was written: {}{}",
                    String::from_utf8_lossy(name),
                    told()
                );
                renamed = false;
            }
        }
    }
    // One layer that is already the root is the root.
    let again = oci::flatten(std::slice::from_ref(&flat)).expect("its own tar");
    if again != flat {
        let names = |t: &[u8]| -> Vec<String> {
            walk_tar(t)
                .unwrap_or_default()
                .iter()
                .map(|&(at, f, n)| {
                    let name = &t[at..at + 100];
                    let name = &name[..name.iter().position(|&b| b == 0).unwrap_or(100)];
                    format!("{}:{}:{n}", String::from_utf8_lossy(name), f as char)
                })
                .collect()
        };
        let at = flat.iter().zip(&again).position(|(a, b)| a != b);
        panic!(
            "the flattened root flattens to another ({} and {} bytes, apart at {at:?}):\n  {:?}\n  {:?}{}",
            flat.len(),
            again.len(),
            names(&flat),
            names(&again),
            told()
        );
    }
    // Into a tmpfs, as a `.tar` root image is.
    let mut root = MountTable::new();
    root.mount("/", Box::new(TmpFs::new()));
    for l in layers {
        nixvm::fs::tar::extract_into(&mut root, l);
    }
    nixvm::fs::tar::extract_into(&mut root, &flat);
    let _ = nixvm::fs::tar::find_file(&flat, "etc/passwd");
    walk_root(root);
    // Into the squashfs a guest mounts.
    upstream(|| {
        if let Ok(fs) = FsToolMount::from_tar(&flat) {
            let mut root = MountTable::new();
            root.mount("/", Box::new(fs));
            walk_root(root);
        }
    });
}

/// What `image_layers` gives its input to: layers, bottom first.
pub fn image_layers_target(input: &[u8]) {
    settings();
    let layers: Vec<Vec<u8>> = pieces(input).into_iter().map(<[u8]>::to_vec).collect();
    flattened(&layers);
}

#[test]
fn image_layers() {
    let name = "image_layers";
    fuzz_common::on_small_stack(1024, || {
        drive(name, 400, |seed| {
            let mut rng = Rng::new(seed);
            let layers: Vec<Vec<u8>> = (0..rng.range(1, 5)).map(|_| layer(&mut rng)).collect();
            check_bytes(name, seed, &packed(&layers), &image_layers_target).map(|()| 1)
        });
        upstream_line(name);
    });
}

// ---- text ---------------------------------------------------------------------------------

/// A JSON document: a tree of everything, written with whatever spacing
/// and escapes, `depth` deep at most.
fn json_text(rng: &mut Rng, depth: u32, out: &mut String) {
    const KEYS: [&str; 16] = [
        "config",
        "layers",
        "manifests",
        "digest",
        "mediaType",
        "size",
        "platform",
        "architecture",
        "os",
        "variant",
        "Env",
        "Cmd",
        "Entrypoint",
        "User",
        "WorkingDir",
        "ExposedPorts",
    ];
    let ws = |rng: &mut Rng, out: &mut String| {
        if rng.chance(1, 4) {
            out.push_str(rng.pick(&[" ", "\n", "\t", "\r\n", "  "]));
        }
    };
    ws(rng, out);
    match rng.below(if depth == 0 { 6 } else { 9 }) {
        0 => out.push_str(rng.pick(&["null", "true", "false"])),
        1 => out.push_str(&rng.interesting().to_string()),
        2 => out.push_str(rng.pick(&[
            "-0",
            "1e400",
            "-1.5E-3",
            "0.0000000000000000000000001",
            "18446744073709551616",
            "1E+2",
        ])),
        3..=5 => {
            out.push('"');
            for _ in 0..rng.below(12) {
                match rng.below(12) {
                    0 => out.push_str(rng.pick(&[
                        "\\n",
                        "\\\"",
                        "\\\\",
                        "\\/",
                        "\\u0000",
                        "\\ud83d\\ude00",
                        "\\udc00",
                        "\\uD800",
                        "\\u00e9",
                    ])),
                    1 => out.push(rng.pick(&['é', '\u{7f}', '\u{2028}', '😀', '/'])),
                    _ => out.push((b'a' + rng.below(26) as u8) as char),
                }
            }
            out.push('"');
        }
        6 | 7 => {
            out.push('{');
            for i in 0..rng.below(5) {
                if i > 0 {
                    out.push(',');
                }
                ws(rng, out);
                out.push('"');
                out.push_str(rng.pick(&KEYS));
                out.push('"');
                ws(rng, out);
                out.push(':');
                json_text(rng, depth - 1, out);
            }
            out.push('}');
        }
        _ => {
            out.push('[');
            for i in 0..rng.below(5) {
                if i > 0 {
                    out.push(',');
                }
                json_text(rng, depth - 1, out);
            }
            ws(rng, out);
            out.push(']');
        }
    }
    ws(rng, out);
}

/// Every value of `v`, through every accessor.
fn json_walk(v: &json::Value, depth: u32) -> u64 {
    assert!(depth <= 80, "a document deeper than the parser takes");
    let mut n = 1;
    let _ = (v.as_str(), v.as_u64());
    for k in ["config", "digest", "size", "Env", "nothing"] {
        let _ = (v.str_at(k), v.strings_at(k));
        if let Some(c) = v.get(k) {
            n += json_walk(c, depth + 1);
        }
    }
    for c in v.as_array() {
        n += json_walk(c, depth + 1);
    }
    n
}

/// What `image_text` gives its input to: a byte of which parser, then the
/// text.
pub fn image_text_target(input: &[u8]) {
    let Some((&which, text)) = input.split_first() else {
        return;
    };
    let lossy = String::from_utf8_lossy(text);
    match which % 7 {
        0 => {
            if let Ok(v) = json::parse(text) {
                json_walk(&v, 0);
            }
            let quoted = json::quote(&lossy);
            let back = json::parse(quoted.as_bytes()).expect("a quoted string is JSON");
            assert_eq!(back.as_str(), Some(&*lossy));
        }
        1 => {
            if let Ok(c) = ImageConfig::parse(text) {
                let _ = c.arch();
            }
        }
        2 => {
            if let Ok(r) = Reference::parse(&lossy) {
                let base = r.api_base();
                assert!(base.starts_with("http"), "{base}");
                let _ = r.is_digest();
                // And a pull of it asks for something.
                let p = Pull::new(&lossy, Arch::X86_64).expect("it parsed");
                let req = p.next_request().expect("a first request");
                assert!(req.url.starts_with("http"), "{}", req.url);
            }
        }
        3 => {
            let _ = Platform::from_name(&lossy);
            let _ = oci::verify(&lossy, text);
        }
        4 => {
            // The control socket's frames (docs/control.md): whatever is
            // connected to it sends them.
            let mut reader = text;
            let mut frames = 0;
            while let Ok(f) = wire::read(&mut reader) {
                assert!(
                    f.payload.len() <= wire::MAX_PAYLOAD,
                    "{} bytes",
                    f.payload.len()
                );
                frames += 1;
                // What was read can be sent, where its kind is one.
                let mut out = Vec::new();
                if wire::send(&mut out, f.id, &f.kind, &f.payload).is_ok() {
                    assert_eq!(wire::read(&out[..]).ok(), Some(f));
                }
            }
            assert!(
                frames <= text.len(),
                "{frames} frames of {} bytes",
                text.len()
            );
            let _ = wire::hello(text, std::io::sink());
        }
        5 => {
            if let Ok(p) = nixvm::policy::SyscallPolicy::parse(&lossy) {
                for arch in [Arch::X86_64, Arch::Aarch64] {
                    let c = p.compile(arch);
                    for nr in [0, 1, 59, 221, 1000, u64::MAX] {
                        let _ = c.verdict(nr);
                    }
                }
            }
        }
        _ => {
            // The image cache's record of what a tag named: a file anyone
            // who can write the cache writes. What reads as one is exactly
            // what is written for it, and names a tag, a platform and a
            // digest that are each one: the image it stands for, by digest,
            // is a reference a pull takes, and its file's name no path.
            let Some(r) = TagRecord::parse(text) else {
                return;
            };
            assert!(text.len() <= oci::MAX_TAG_RECORD);
            assert_eq!(r.encode().as_bytes(), text);
            let named = Reference::parse(&r.name).expect("a name that parses");
            assert!(!named.is_digest(), "{}", r.name);
            assert_eq!(named.to_string(), r.name);
            assert!(r.is_for(&named, r.platform));
            let pinned = r.pinned().expect("a name and a digest");
            let by_digest = Reference::parse(&pinned).expect("a reference by digest");
            assert!(by_digest.is_digest(), "{pinned}");
            assert_eq!(by_digest.reference, r.digest);
            assert_eq!(
                (&by_digest.registry, &by_digest.repository),
                (&named.registry, &named.repository)
            );
            let file = TagRecord::file_name(&named, r.platform);
            assert!(
                file.len() == 64 && file.bytes().all(|b| b.is_ascii_hexdigit()),
                "{file}"
            );
        }
    }
}

/// A record of what a tag named, as the image cache keeps it, or nearly.
fn tag_record(rng: &mut Rng) -> String {
    // Half of them real ones, as the cache writes them.
    if rng.chance(1, 2) {
        let name = rng.pick(&[
            "alpine:3.22",
            "python",
            "ghcr.io/o/i:v1",
            "localhost:5000/a/b:latest",
            "registry.example.com:443/x_y-z.w:a.b-c_d",
        ]);
        let name = Reference::parse(name).expect("a name");
        let platform = rng.pick(&[
            Platform::Amd64,
            Platform::Arm64,
            Platform::ArmV7,
            Platform::ArmV6,
        ]);
        let digest = oci::digest_of(&rng.bytes(32));
        let when = rng.interesting();
        return TagRecord::new(&name, platform, &digest, when).encode();
    }
    let name = if rng.chance(1, 2) {
        // As written: what a name parses to, where it does.
        let name = reference(rng);
        Reference::parse(&name).map_or(name, |r| r.to_string())
    } else {
        reference(rng)
    };
    let platform = rng.pick(&[
        "linux/amd64",
        "linux/arm64",
        "linux/arm/v7",
        "linux/arm/v6",
        "amd64",
        "linux/arm",
        "",
    ]);
    let digest = rng.pick(&[
        "sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
        "sha256:0123456789ABCDEF0123456789abcdef0123456789abcdef0123456789abcdef",
        "sha256:../../../../../../../../../../../../../../../../../../etc/passwd",
        "sha512:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
        "sha256:00",
        "",
    ]);
    let when = rng.pick(&[
        "0",
        "1766000000",
        "18446744073709551615",
        "18446744073709551616",
        "-1",
        "+1",
        "007",
        "1e9",
        "",
    ]);
    let magic = rng.pick(&["nixvm-tag 1", "nixvm-tag 1", "nixvm-tag 2", "nixvm-tag", ""]);
    let end = rng.pick(&["\n", "\n", "", "\n\n", "\r\n", "\nmore\n"]);
    let sep = rng.pick(&["\n", "\n", "\n", "\r\n", " ", "\0"]);
    format!("{magic}{sep}{name}{sep}{platform}{sep}{digest}{sep}{when}{end}")
}

fn reference(rng: &mut Rng) -> String {
    let host = rng.pick(&[
        "",
        "docker.io/",
        "ghcr.io/",
        "localhost:5000/",
        "[::1]:5000/",
        "registry.example.com:443/",
        "localhost/",
        "a.b/",
        ":80/",
        "http://x/",
    ]);
    let repo = rng.pick(&[
        "alpine",
        "library/alpine",
        "a/b/c/d",
        "UPPER",
        "a..b",
        "",
        "a//b",
        "x_y-z.w",
        "../..",
        "a@b",
    ]);
    let tag = rng.pick(&[
        "",
        ":latest",
        ":3.20",
        ":",
        ":a:b",
        "@sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
        "@sha256:zz",
        "@sha512:00",
        "@",
        ":tag@sha256:00",
    ]);
    format!("{host}{repo}{tag}")
}

fn policy(rng: &mut Rng) -> String {
    let mut s = String::new();
    for i in 0..rng.below(6) {
        if i > 0 {
            s.push_str(rng.pick(&[",", ", ", ",,", " ,"]));
        }
        s.push_str(rng.pick(&[
            "ptrace", "mount", "@network", "@all", "open", "nosuch", "", "@", "execve", "59",
        ]));
        s.push_str(rng.pick(&[
            "", ":kill", ":EACCES", ":1", ":0", ":99999", ":", ":errno", ":KILL", ":-1", ":EPERM:x",
        ]));
    }
    s
}

/// Frames of the control socket, and what isn't quite one.
fn frames(rng: &mut Rng) -> Vec<u8> {
    let mut out = Vec::new();
    for _ in 0..rng.below(5) {
        let n = match rng.below(8) {
            0 => 0,
            1 => 65536,
            _ => rng.below(64) as usize,
        };
        let payload = rng.bytes(n);
        let said = match rng.below(10) {
            0 => rng.interesting().to_string(),
            1 => "65537".to_string(),
            2 => "-1".to_string(),
            3 => String::new(),
            _ => n.to_string(),
        };
        let id = rng.pick(&[
            "0",
            "1",
            "18446744073709551615",
            "18446744073709551616",
            "x",
            "",
        ]);
        let kind = rng.pick(&["request", "data", "ok", "error", "close", "", "a b", "K"]);
        let end = rng.pick(&["\n", "\n", "\n", "\r\n", "", " x\n"]);
        out.extend_from_slice(format!("{id} {kind} {said}{end}").as_bytes());
        out.extend_from_slice(&payload);
    }
    out
}

#[test]
fn image_text() {
    let name = "image_text";
    fuzz_common::on_small_stack(1024, || {
        drive(name, 4000, |seed| {
            let mut rng = Rng::new(seed);
            let which = rng.below(7) as u8;
            let mut text = match which {
                0 | 1 => {
                    let mut s = String::new();
                    let depth = if rng.chance(1, 32) { 70 } else { 5 };
                    json_text(&mut rng, depth, &mut s);
                    // Deeper than anything is: only brackets.
                    if rng.chance(1, 64) {
                        s = "[".repeat(rng.range(60, 5000) as usize);
                    }
                    s.into_bytes()
                }
                2 => reference(&mut rng).into_bytes(),
                3 => rng
                    .pick(&[
                        "linux/amd64",
                        "linux/arm64",
                        "linux/arm/v7",
                        "linux/arm/v6",
                        "arm",
                        "amd64",
                        "linux/arm/",
                        "//",
                        "windows/amd64",
                    ])
                    .as_bytes()
                    .to_vec(),
                4 => frames(&mut rng),
                5 => policy(&mut rng).into_bytes(),
                _ => tag_record(&mut rng).into_bytes(),
            };
            if rng.chance(1, 3) {
                mutate(&mut rng, &mut text);
            }
            let mut input = vec![which];
            input.extend(text);
            check_bytes(name, seed, &input, &image_text_target).map(|()| 1)
        });
    });
}

// ---- archives -----------------------------------------------------------------------------

/// A blob as an image holds it: as it is, gzip or zstd.
fn compressed(rng: &mut Rng, data: &[u8]) -> Vec<u8> {
    match rng.below(4) {
        0 => compcol::vec::compress_to_vec::<compcol::gzip::Gzip>(data).expect("gzip"),
        1 => compcol::vec::compress_to_vec::<compcol::zstd::Zstd>(data).expect("zstd"),
        _ => data.to_vec(),
    }
}

/// A zstd frame of `blocks` runs of 128 KiB of one byte each: four bytes
/// a run.
fn zstd_runs(blocks: usize) -> Vec<u8> {
    let mut z = vec![0x28, 0xb5, 0x2f, 0xfd, 0x00, 0x58];
    for i in 0..blocks {
        z.extend_from_slice(&[if i + 1 == blocks { 0x03 } else { 0x02 }, 0x00, 0x10, 0x00]);
    }
    z
}

fn config(rng: &mut Rng) -> String {
    let arch = rng.pick(&[
        "amd64", "arm64", "arm", "x86_64", "aarch64", "", "riscv64", "386",
    ]);
    let user = rng.pick(&[
        "",
        "root",
        "user",
        "1000",
        "1000:1000",
        "user:users",
        "nobody",
        "0:wheel",
        "4294967296",
        "user:4294967295",
        ":",
        "-1",
        "a:b:c",
    ]);
    let cmd = rng.pick(&[
        r#"["/bin/sh"]"#,
        r#"["sh","-c","true"]"#,
        "[]",
        "null",
        r#"[""]"#,
        r#"["../x"]"#,
        r#""sh""#,
    ]);
    let entry = rng.pick(&["null", "[]", r#"["env"]"#, r#"["/nowhere"]"#, "[1,2]"]);
    let env = rng.pick(&[
        r#"["PATH=/usr/bin:/bin"]"#,
        r#"["PATH="]"#,
        r#"["NOEQUALS","=x","PATH=::/bin:."]"#,
        "[]",
        "{}",
    ]);
    let dir = rng.pick(&["", "/", "/d", "relative", "/d/../..", "/nowhere"]);
    format!(
        r#"{{"architecture":"{arch}","os":"linux","config":{{"User":"{user}","Cmd":{cmd},"Entrypoint":{entry},"Env":{env},"WorkingDir":"{dir}","ExposedPorts":{{"80/tcp":{{}}}}}}}}"#
    )
}

/// A `docker save` archive or an OCI layout of `layers`, with what `lies`
/// has bits for.
fn archive(rng: &mut Rng, layers: &[Vec<u8>]) -> Vec<u8> {
    let lies = if rng.chance(1, 3) { rng.next() } else { 0 };
    let cfg = config(rng).into_bytes();
    let mut tar = Vec::new();
    let mut blobs: Vec<Vec<u8>> = layers.iter().map(|l| compressed(rng, l)).collect();
    if lies & 1 != 0 {
        // A layer that is mostly one byte: 8 MiB of it, or more than fits.
        blobs.push(zstd_runs(if lies & 2 != 0 { 64 } else { 600 }));
    }
    // One layer many times.
    let times = if lies & 4 != 0 {
        rng.range(2, 40) as usize
    } else {
        1
    };
    if rng.flip() {
        let mut names = Vec::new();
        for (i, b) in blobs.iter().enumerate() {
            let name = rng.pick(&["l{}/layer.tar", "./l{}/layer.tar", "blobs/sha256/{}"]);
            let name = name.replace("{}", &i.to_string());
            tar.extend(entry(name.as_bytes(), b'0', b"", b));
            for _ in 0..times {
                names.push(json::quote(name.trim_start_matches("./")));
            }
        }
        if lies & 8 != 0 {
            names.push(json::quote(rng.pick(&[
                "nowhere",
                "../x",
                "/etc/passwd",
                "config.json",
                "",
            ])));
        }
        let config_name = rng.pick(&["config.json", "./config.json", "blobs/sha256/c"]);
        if lies & 16 == 0 {
            tar.extend(entry(config_name.as_bytes(), b'0', b"", &cfg));
        }
        let manifest = match lies >> 8 & 7 {
            1 => "[]".to_string(),
            2 => "{}".to_string(),
            3 => r#"[{"Config":null,"Layers":"x"}]"#.to_string(),
            _ => format!(
                r#"[{{"Config":{},"RepoTags":["x:latest"],"Layers":[{}]}}]"#,
                json::quote(config_name.trim_start_matches("./")),
                names.join(",")
            ),
        };
        tar.extend(entry(b"manifest.json", b'0', b"", manifest.as_bytes()));
    } else {
        let put = |tar: &mut Vec<u8>, data: &[u8], lie: bool| {
            let digest = if lie {
                oci::digest_of(b"something else")
            } else {
                oci::digest_of(data)
            };
            let path = format!("blobs/{}", digest.replace(':', "/"));
            tar.extend(entry(path.as_bytes(), b'0', b"", data));
            digest
        };
        let mut descs = Vec::new();
        for b in &blobs {
            let d = put(&mut tar, b, lies & 32 != 0);
            for _ in 0..times {
                descs.push(format!(
                    r#"{{"mediaType":"application/vnd.oci.image.layer.v1.tar","digest":"{d}","size":{}}}"#,
                    if lies & 64 != 0 { u64::MAX } else { b.len() as u64 }
                ));
            }
        }
        let cd = put(&mut tar, &cfg, lies & 128 != 0);
        let manifest = format!(
            r#"{{"schemaVersion":2,"config":{{"digest":"{cd}"}},"layers":[{}]}}"#,
            descs.join(",")
        );
        let mut d = put(&mut tar, manifest.as_bytes(), false);
        // An index of the manifest, for a platform or another, in an index
        // of that one, and so on.
        for _ in 0..=(lies >> 12 & 15).min(10) {
            let arch = rng.pick(&["amd64", "arm64", "arm", "amd64", "s390x"]);
            let variant = rng.pick(&[
                "",
                r#","variant":"v7""#,
                r#","variant":"v6""#,
                r#","variant":"v8""#,
            ]);
            let index = format!(
                r#"{{"schemaVersion":2,"manifests":[{{"digest":"{d}","platform":{{"architecture":"{arch}","os":"linux"{variant}}}}},{{"digest":"sha256:00","platform":{{"architecture":"unknown","os":"unknown"}}}}]}}"#
            );
            if lies >> 12 & 15 == 0 || rng.chance(1, 4) {
                tar.extend(entry(b"index.json", b'0', b"", index.as_bytes()));
                break;
            }
            d = put(&mut tar, index.as_bytes(), false);
        }
        tar.extend(entry(
            b"oci-layout",
            b'0',
            b"",
            br#"{"imageLayoutVersion":"1.0.0"}"#,
        ));
    }
    tar.resize(tar.len() + 2 * BLOCK, 0);
    let mut out = compressed(rng, &tar);
    if rng.chance(1, 8) {
        mutate(rng, &mut out);
    }
    out
}

/// What is done with an image that loaded.
fn image(img: &Image, how: u8) {
    let total: usize = img.layers.iter().map(Vec::len).sum();
    assert!(total as u64 <= BUDGET, "layers of {total} bytes");
    flattened(&img.layers);
    let _ = img.config.arch();
    // What it runs as, by its own /etc/passwd and /etc/group.
    let mut root = MountTable::new();
    root.mount("/", Box::new(TmpFs::new()));
    if let Ok(tar) = img.rootfs_tar() {
        nixvm::fs::tar::extract_into(&mut root, &tar);
    }
    let user = [
        "",
        "root",
        "user:users",
        "1000:10",
        "nobody",
        "99999999999:1",
        "user:",
        ":users",
    ];
    let opts = RunOptions {
        user: Some(user[usize::from(how) % user.len()].to_string()).filter(|u| !u.is_empty()),
        ..RunOptions::default()
    };
    if let Ok(l) = img.launch(&opts, &mut root) {
        assert!(!l.argv.is_empty(), "nothing to run");
    }
}

/// What `image_archive` gives its input to: a byte of how, then the
/// archive.
pub fn image_archive_target(input: &[u8]) {
    settings();
    let Some((&how, bytes)) = input.split_first() else {
        return;
    };
    let platform = [
        Platform::Amd64,
        Platform::Arm64,
        Platform::ArmV7,
        Platform::ArmV6,
    ][usize::from(how & 3)];
    let _ = oci::decompress(bytes);
    let in_memory = Image::from_archive_for(bytes, platform);
    // Read from its file, a member at a time (how a start finds an
    // archive's manifest without reading its layers), it is the same image
    // or as much of an error.
    let from_file = Image::from_reader_for(std::io::Cursor::new(bytes.to_vec()), platform);
    match (&in_memory, &from_file) {
        (Ok(a), Ok(b)) => assert!(
            a.layers == b.layers && a.config == b.config && a.digest == b.digest,
            "an archive is one image in memory and another read from its file"
        ),
        (Err(_), Err(_)) => {}
        (a, b) => panic!(
            "an archive in memory: {:?}; read from its file: {:?}",
            a.as_ref().map(|_| "an image"),
            b.as_ref().map(|_| "an image")
        ),
    }
    if let Ok(img) = in_memory {
        image(&img, how >> 2);
    }
}

#[test]
fn image_archive() {
    let name = "image_archive";
    fuzz_common::on_small_stack(1024, || {
        drive(name, 300, |seed| {
            let mut rng = Rng::new(seed);
            let layers: Vec<Vec<u8>> = (0..rng.range(1, 4)).map(|_| layer(&mut rng)).collect();
            let mut input = vec![rng.next() as u8];
            input.extend(archive(&mut rng, &layers));
            check_bytes(name, seed, &input, &image_archive_target).map(|()| 1)
        });
        upstream_line(name);
    });
}

// ---- a pull -------------------------------------------------------------------------------

/// Responses as an input holds them: status, headers, body.
fn responses(input: &[u8]) -> Vec<Response> {
    let parts = pieces(input);
    parts
        .chunks(2)
        .filter_map(|c| {
            let (head, body) = (c[0], c.get(1).copied().unwrap_or_default());
            let (status, head) = head.split_first_chunk::<2>()?;
            let headers = String::from_utf8_lossy(head)
                .lines()
                .filter_map(|l| l.split_once(':'))
                .map(|(k, v)| (k.to_string(), v.trim().to_string()))
                .collect();
            Some(Response {
                status: u16::from_le_bytes(*status),
                headers,
                body: body.to_vec(),
            })
        })
        .collect()
}

fn response(status: u16, headers: &str, body: &[u8]) -> [Vec<u8>; 2] {
    let mut head = status.to_le_bytes().to_vec();
    head.extend_from_slice(headers.as_bytes());
    [head, body.to_vec()]
}

/// What `image_pull` gives its input to: a byte of how, then the
/// registry's answers, in the order they are asked for.
pub fn image_pull_target(input: &[u8]) {
    settings();
    let Some((&how, rest)) = input.split_first() else {
        return;
    };
    let names = [
        "alpine",
        "ghcr.io/a/b:tag",
        "localhost:5000/x@sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
        "registry.example.com/a/b/c:1",
    ];
    let platform = [
        Platform::Amd64,
        Platform::Arm64,
        Platform::ArmV7,
        Platform::ArmV6,
    ][usize::from(how & 3)];
    let Ok(mut p) = Pull::for_platform(names[usize::from(how >> 2 & 3)], platform) else {
        return;
    };
    if how & 16 != 0 {
        p.set_credentials("user", "secret");
    }
    for resp in responses(rest) {
        let Some(req) = p.next_request() else {
            break;
        };
        // Whatever the registry said, what is asked next is an http(s)
        // URL, and a blob is asked for (and cached) by a digest that is one.
        assert!(req.url.starts_with("http"), "{}", req.url);
        if let Some(d) = &req.digest {
            let hex = d.strip_prefix("sha256:").unwrap_or("");
            assert!(
                hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit()),
                "a blob named {d:?}"
            );
        }
        if p.feed(resp).is_err() {
            return;
        }
        let (done, of, got, total) = p.progress();
        assert!(done <= of, "{done} of {of} layers");
        let _ = (
            got,
            total,
            p.manifest_digest(),
            p.config(),
            p.wanted_layer(),
        );
        assert!(
            p.layer_digests().len() <= 1 << 16,
            "{} layers",
            p.layer_digests().len()
        );
    }
    if p.is_done()
        && let Ok(img) = p.finish()
    {
        image(&img, how >> 5);
    }
}

/// A registry's answers to a pull of an image of `layers`: the ones it
/// asks for, as a pull made here asks for them, and then some that lie.
fn registry(rng: &mut Rng, how: u8, layers: &[Vec<u8>]) -> Vec<u8> {
    let lies = if rng.chance(1, 2) { rng.next() } else { 0 };
    let mut blobs: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    let mut put = |data: Vec<u8>| {
        let d = oci::digest_of(&data);
        blobs.insert(d.clone(), data);
        d
    };
    let mut descs = Vec::new();
    for l in layers {
        let blob = compressed(rng, l);
        let size = blob.len();
        let d = put(blob);
        // A digest that is a path, now and then.
        let d = match lies >> 8 & 15 {
            1 => "sha256:../../../../etc/passwd".to_string(),
            2 => "sha256:/etc/passwd".to_string(),
            3 => d.to_uppercase(),
            4 => d.replace("sha256:", "sha512:"),
            _ => d,
        };
        for _ in 0..if lies & 1 != 0 { rng.range(2, 12) } else { 1 } {
            descs.push(format!(
                r#"{{"mediaType":"application/vnd.oci.image.layer.v1.tar+gzip","digest":"{d}","size":{}}}"#,
                if lies & 2 != 0 { rng.interesting() } else { size as u64 }
            ));
        }
    }
    if lies & 4 != 0 {
        let blob = zstd_runs(if lies & 8 != 0 { 64 } else { 600 });
        let size = blob.len();
        let d = put(blob);
        descs.push(format!(r#"{{"digest":"{d}","size":{size}}}"#));
    }
    let cfg = config(rng).into_bytes();
    let cfg_size = cfg.len();
    let cd = put(cfg);
    let manifest = format!(
        r#"{{"schemaVersion":2,"mediaType":"application/vnd.oci.image.manifest.v1+json","config":{{"digest":"{cd}","size":{cfg_size}}},"layers":[{}]}}"#,
        descs.join(",")
    );
    let md = put(manifest.clone().into_bytes());
    let arch = rng.pick(&["amd64", "arm64", "arm", "amd64"]);
    let variant = rng.pick(&["", r#","variant":"v7""#, r#","variant":"v6""#]);
    let index = format!(
        r#"{{"schemaVersion":2,"manifests":[{{"digest":"sha256:00","platform":{{"architecture":"unknown","os":"unknown"}}}},{{"digest":"{md}","platform":{{"architecture":"{arch}","os":"linux"{variant}}}}}]}}"#
    );
    // Answer what a pull asks, one request after the other.
    let names = [
        "alpine",
        "ghcr.io/a/b:tag",
        "localhost:5000/x",
        "registry.example.com/a/b/c:1",
    ];
    let platform = [
        Platform::Amd64,
        Platform::Arm64,
        Platform::ArmV7,
        Platform::ArmV6,
    ][usize::from(how & 3)];
    let mut out: Vec<Vec<u8>> = Vec::new();
    let Ok(mut p) = Pull::for_platform(names[usize::from(how >> 2 & 3)], platform) else {
        return Vec::new();
    };
    let mut asked_auth = lies & 16 == 0;
    let mut first = true;
    for _ in 0..64 {
        let Some(req) = p.next_request() else {
            break;
        };
        let (status, headers, body): (u16, String, Vec<u8>) = if !asked_auth {
            asked_auth = true;
            let challenge = rng.pick(&[
                r#"Bearer realm="https://auth.example.com/token",service="registry",scope="repository:a:pull""#,
                r#"Bearer realm="https://auth.example.com/token""#,
                r#"Basic realm="x""#,
                "Bearer realm=",
                r#"Bearer realm="ftp://x",service=,scope"#,
                "",
            ]);
            (401, format!("WWW-Authenticate: {challenge}\n"), Vec::new())
        } else if req.url.contains("/token") || req.url.contains("auth.example.com") {
            let body = rng.pick(&[
                r#"{"token":"abc"}"#,
                r#"{"access_token":"abc"}"#,
                r#"{"token":""}"#,
                "{}",
                "not json",
            ]);
            (200, String::new(), body.as_bytes().to_vec())
        } else if let Some(d) = req.digest.as_ref().filter(|d| blobs.contains_key(*d)) {
            (200, String::new(), blobs[d].clone())
        } else if first {
            first = false;
            let kind = rng.pick(&[
                "application/vnd.oci.image.index.v1+json",
                "application/vnd.docker.distribution.manifest.list.v2+json",
                "application/json",
                "",
            ]);
            if lies & 32 != 0 {
                (
                    200,
                    format!("Content-Type: {kind}\n"),
                    manifest.clone().into_bytes(),
                )
            } else {
                (
                    200,
                    format!("Content-Type: {kind}\n"),
                    index.clone().into_bytes(),
                )
            }
        } else {
            (
                rng.pick(&[404, 500, 429, 200, 302, 0, 999]),
                String::new(),
                b"{}".to_vec(),
            )
        };
        let mut resp = Response {
            status,
            headers: headers
                .lines()
                .filter_map(|l| l.split_once(':'))
                .map(|(k, v)| (k.to_string(), v.trim().to_string()))
                .collect(),
            body,
        };
        // An answer that lies: another status, a body changed or cut.
        if lies & 64 != 0 && rng.chance(1, 4) {
            match rng.below(4) {
                0 => resp.status = rng.pick(&[401, 403, 404, 206, 301, 500]),
                1 => mutate(rng, &mut resp.body),
                2 => resp.body.truncate(rng.below(64) as usize),
                _ => resp.body.clear(),
            }
        }
        let mut h = String::new();
        for (k, v) in &resp.headers {
            h.push_str(k);
            h.push_str(": ");
            h.push_str(v);
            h.push('\n');
        }
        out.extend(response(resp.status, &h, &resp.body));
        if p.feed(resp).is_err() {
            break;
        }
    }
    // And answers nobody asked for.
    for _ in 0..rng.below(3) {
        out.extend(response(200, "", index.as_bytes()));
    }
    packed(&out)
}

#[test]
fn image_pull() {
    let name = "image_pull";
    fuzz_common::on_small_stack(1024, || {
        settings();
        drive(name, 300, |seed| {
            let mut rng = Rng::new(seed);
            let layers: Vec<Vec<u8>> = (0..rng.range(1, 4)).map(|_| layer(&mut rng)).collect();
            let how = rng.next() as u8;
            let mut input = vec![how];
            input.extend(registry(&mut rng, how, &layers));
            check_bytes(name, seed, &input, &image_pull_target).map(|()| 1)
        });
        upstream_line(name);
    });
}

/// What the fuzzers make is an image when nothing in it lies: or they
/// would only ever try the first checks.
#[test]
fn the_images_made_load() {
    settings();
    let a = [
        entry(b"etc/", b'5', b"", b""),
        entry(b"etc/passwd", b'0', b"", b"root:x:0:0:root:/root:/bin/sh\n"),
        entry(b"bin/", b'5', b"", b""),
        entry(b"bin/sh", b'0', b"", b"#!"),
        entry(b"bin/env", b'1', b"bin/sh", b""),
        vec![0; 2 * BLOCK],
    ]
    .concat();
    let b = [
        entry(b"etc/.wh.passwd", b'0', b"", b""),
        entry(b"d/", b'5', b"", b""),
        entry(b"d/x", b'0', b"", b"x"),
        vec![0; 2 * BLOCK],
    ]
    .concat();
    let layers = [a, b];
    let flat = oci::flatten(&layers).expect("layers");
    let names: Vec<String> = walk_tar(&flat)
        .expect("a tar")
        .iter()
        .map(|&(at, _, _)| {
            String::from_utf8_lossy(&flat[at..at + 12])
                .trim_end_matches('\0')
                .to_string()
        })
        .collect();
    assert_eq!(names, ["etc/", "bin/", "bin/sh", "bin/env", "d/", "d/x"]);
    flattened(&layers);
    // An archive of them, each way, and a pull.
    let mut loaded = 0;
    let mut pulled = 0;
    for seed in 0..120 {
        let mut rng = Rng::new(seed);
        let bytes = archive(&mut rng, &layers);
        for platform in [Platform::Amd64, Platform::Arm64, Platform::ArmV7] {
            if let Ok(img) = Image::from_archive_for(&bytes, platform) {
                loaded += 1;
                image(&img, seed as u8);
            }
        }
        let how = seed as u8;
        let mut input = vec![how];
        input.extend(registry(&mut rng, how, &layers));
        let mut p = Pull::for_platform(
            ["alpine", "ghcr.io/a/b:tag"][usize::from(how >> 2 & 1)],
            [
                Platform::Amd64,
                Platform::Arm64,
                Platform::ArmV7,
                Platform::ArmV6,
            ][usize::from(how & 3)],
        )
        .expect("a pull");
        for resp in responses(&input[1..]) {
            if p.next_request().is_none() || p.feed(resp).is_err() {
                break;
            }
        }
        if p.is_done() && p.finish().is_ok() {
            pulled += 1;
        }
        image_pull_target(&input);
    }
    eprintln!("fuzz images: of 120 made, {loaded} archives loaded and {pulled} pulls finished");
    assert!(
        loaded > 30 && pulled > 5,
        "{loaded} loaded, {pulled} pulled"
    );
}

/// A `docker save` archive of `layers`, each named `times` times.
fn saved(layers: &[Vec<u8>], times: usize) -> Vec<u8> {
    let mut tar = Vec::new();
    let mut names = Vec::new();
    for (i, l) in layers.iter().enumerate() {
        tar.extend(entry(format!("{i}/layer.tar").as_bytes(), b'0', b"", l));
        names.extend(std::iter::repeat_n(format!("\"{i}/layer.tar\""), times));
    }
    let config = br#"{"architecture":"amd64","os":"linux","config":{"Cmd":["/bin/sh"]}}"#;
    tar.extend(entry(b"config.json", b'0', b"", config));
    let manifest = format!(
        r#"[{{"Config":"config.json","Layers":[{}]}}]"#,
        names.join(",")
    );
    tar.extend(entry(b"manifest.json", b'0', b"", manifest.as_bytes()));
    tar.resize(tar.len() + 2 * BLOCK, 0);
    tar
}

/// Found by `image_archive`: each layer was held to the guard (64 GiB) by
/// itself, so one megabyte named in the manifest a thousand times, or a few
/// hundred bytes of zstd, was as much memory as the manifest liked.
#[test]
fn an_image_of_more_than_the_machine_can_hold_is_refused() {
    settings();
    let megabyte = [
        entry(b"big", b'0', b"", &vec![b'x'; 1 << 20]),
        vec![0; 2 * BLOCK],
    ]
    .concat();
    let layers = [megabyte];
    let img = Image::from_archive_for(&saved(&layers, 8), Platform::Amd64).expect("8 MiB");
    assert_eq!(img.layers.len(), 8);
    let e = Image::from_archive_for(&saved(&layers, 64), Platform::Amd64)
        .expect_err("64 MiB of a 48 MiB budget");
    assert!(
        e.to_string().contains("larger than this machine can hold"),
        "{e}"
    );
    // 8 MiB of zeros in 262 bytes, and 75 MiB in 2406.
    let img = Image::from_archive_for(&saved(&[zstd_runs(64)], 1), Platform::Amd64).expect("8 MiB");
    assert_eq!(img.layers[0].len(), 8 << 20);
    let e =
        Image::from_archive_for(&saved(&[zstd_runs(600)], 1), Platform::Amd64).expect_err("75 MiB");
    assert!(
        e.to_string().contains("larger than this machine can hold"),
        "{e}"
    );
    // And the archive itself.
    assert!(oci::decompress(&zstd_runs(600)).is_err());
}

// ---- a squashfs image a user mounts ------------------------------------------------------

/// A squashfs image of a small root, as nixvm writes one: what a
/// well-formed image is, to change from.
fn squashfs_seed() -> &'static [u8] {
    static SEED: std::sync::LazyLock<Vec<u8>> = std::sync::LazyLock::new(|| {
        let mut tar = Vec::new();
        tar.extend(entry(b"bin/", b'5', b"", b""));
        tar.extend(entry(b"bin/sh", b'0', b"", &[0x7f; 3000]));
        tar.extend(entry(b"bin/ls", b'2', b"sh", b""));
        tar.extend(entry(b"etc/", b'5', b"", b""));
        tar.extend(entry(b"etc/passwd", b'0', b"", b"root:x:0:0::/:/bin/sh\n"));
        tar.extend(entry(b"etc/conf.d/", b'5', b"", b""));
        for i in 0..40 {
            let name = format!("etc/conf.d/file{i}");
            tar.extend(entry(name.as_bytes(), b'0', b"", name.as_bytes()));
        }
        tar.extend(entry(b"big", b'0', b"", &vec![0x41; 300_000]));
        tar.extend([0u8; 2 * BLOCK]);
        let path = std::env::temp_dir().join(format!("nixvm-fuzz-squashfs-{}", std::process::id()));
        FsToolMount::write_squashfs(&tar, &path).expect("a squashfs of a small root");
        let bytes = std::fs::read(&path).expect("the squashfs written");
        let _ = std::fs::remove_file(&path);
        bytes
    });
    &SEED
}

/// What `image_squashfs` gives its input to: the image, mounted as the
/// image of a root a user names is, and walked. The reader is `fstool`'s.
pub fn image_squashfs_target(input: &[u8]) {
    settings();
    upstream(|| {
        if let Ok(fs) = FsToolMount::open_squashfs_bytes(input) {
            let mut root = MountTable::new();
            root.mount("/", Box::new(fs));
            walk_root(root);
        }
    });
}

/// Squashfs images a user mounts (`--root x.squashfs`, the image cache's
/// entries): a well-formed one changed as bytes, mostly where its
/// superblock and its tables are.
#[test]
fn image_squashfs() {
    let name = "image_squashfs";
    fuzz_common::on_small_stack(1024, || {
        drive(name, 300, |seed| {
            let mut rng = Rng::new(seed);
            let mut image = squashfs_seed().to_vec();
            for _ in 0..rng.range(1, 3) {
                // The superblock, the tables at the end, or anywhere.
                let len = image.len();
                let (from, to) = match rng.below(3) {
                    0 => (0, 96.min(len)),
                    1 => (len.saturating_sub(2048), len),
                    _ => (0, len),
                };
                let mut part = image[from..to].to_vec();
                mutate(&mut rng, &mut part);
                image.splice(from..to, part);
            }
            check_bytes(name, seed, &image, &image_squashfs_target).map(|()| 1)
        });
        upstream_line(name);
    });
}

/// The image the squashfs fuzzer changes is one that mounts and holds
/// what was put in it.
#[test]
fn the_squashfs_made_mounts() {
    let fs = FsToolMount::open_squashfs_bytes(squashfs_seed()).unwrap();
    let mut root = MountTable::new();
    root.mount("/", Box::new(fs));
    let names = root.readdir("/etc/conf.d").unwrap();
    assert_eq!(names.len(), 40, "{names:?}");
}

/// NOT FIXED (a decision to make, see the fuzzing notes in ROADMAP.md): a
/// qcow2 names the file it continues (its backing file), by any path, and
/// the reader (`fstool`) follows it: a disk image from somewhere else,
/// given as `--root` or a volume, can name a file of the host's, whose
/// bytes are then the guest's disk wherever the image holds none of its
/// own. nixvm's own branches (`branch_qcow2`) name their base the same
/// way, so refusing every backing file outside the image's directory, as
/// this asks, would refuse those too.
#[test]
#[ignore = "a qcow2's backing file is followed wherever it names"]
fn a_qcow2_that_continues_a_file_outside_its_directory_is_refused() {
    let dir = std::env::temp_dir().join(format!("nixvm-fuzz-qcow2-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("elsewhere")).unwrap();
    std::fs::create_dir_all(dir.join("disks")).unwrap();
    // A disk of the host's own, elsewhere.
    let base = dir.join("elsewhere/host.qcow2");
    FsToolMount::open_qcow2(&base, Some(64 << 20))
        .unwrap()
        .close()
        .unwrap();
    // And one that says it continues it, which is all it takes to read it.
    let disk = dir.join("disks/disk.qcow2");
    FsToolMount::branch_qcow2(&base, &disk, None)
        .unwrap()
        .close()
        .unwrap();
    let opened = FsToolMount::open_existing_qcow2(&disk, None).map(|_| ());
    let _ = std::fs::remove_dir_all(&dir);
    assert!(opened.is_err(), "a disk elsewhere was read as this one's");
}
