//! CBOR as a tree, so that a fuzzer can change a snapshot's records field by
//! field and write them back (`tests/fuzz_snapshot.rs`): a count made huge,
//! an index pointed at nothing, an entry twice, a string where a number
//! goes. What `nixvm::snapshot::rec` writes is parsed whole; anything else
//! (an indefinite string, a reserved encoding) is left to the byte mutators.

use super::Rng;

/// One CBOR item.
#[derive(Clone, Debug, PartialEq)]
pub enum Cbor {
    Uint(u64),
    /// `-1 - n`.
    Nint(u64),
    Bytes(Vec<u8>),
    /// (Not checked to be UTF-8: a mutation may make it something else.)
    Text(Vec<u8>),
    /// The items, and whether the array is written with no length.
    Array(Vec<Cbor>, bool),
    Map(Vec<(Cbor, Cbor)>, bool),
    Tag(u64, Box<Cbor>),
    /// `false` 20, `true` 21, `null` 22, `undefined` 23.
    Simple(u8),
    /// A float of 2, 4 or 8 bytes, as its bits.
    Float(u8, u64),
    /// Bytes written as they are: what no encoder would write.
    Raw(Vec<u8>),
}

const MAX_DEPTH: usize = 48;

fn head(b: &[u8], at: &mut usize) -> Option<(u8, u8, u64)> {
    let first = *b.get(*at)?;
    *at += 1;
    let (major, info) = (first >> 5, first & 31);
    let n = match info {
        0..=23 => u64::from(info),
        24..=27 => {
            let width = 1usize << (info - 24);
            let bytes = b.get(*at..*at + width)?;
            *at += width;
            bytes.iter().fold(0u64, |v, &x| v << 8 | u64::from(x))
        }
        31 => 0,
        _ => return None,
    };
    Some((major, info, n))
}

fn item(b: &[u8], at: &mut usize, depth: usize) -> Option<Cbor> {
    if depth > MAX_DEPTH {
        return None;
    }
    let (major, info, n) = head(b, at)?;
    let indefinite = info == 31;
    Some(match major {
        0 if !indefinite => Cbor::Uint(n),
        1 if !indefinite => Cbor::Nint(n),
        2 | 3 if !indefinite => {
            let len = usize::try_from(n).ok()?;
            let s = b.get(*at..at.checked_add(len)?)?.to_vec();
            *at += len;
            if major == 2 {
                Cbor::Bytes(s)
            } else {
                Cbor::Text(s)
            }
        }
        4 => {
            let mut v = Vec::new();
            if indefinite {
                while *b.get(*at)? != 0xff {
                    v.push(item(b, at, depth + 1)?);
                }
                *at += 1;
            } else {
                for _ in 0..n {
                    v.push(item(b, at, depth + 1)?);
                }
            }
            Cbor::Array(v, indefinite)
        }
        5 => {
            let mut v = Vec::new();
            if indefinite {
                while *b.get(*at)? != 0xff {
                    let k = item(b, at, depth + 1)?;
                    v.push((k, item(b, at, depth + 1)?));
                }
                *at += 1;
            } else {
                for _ in 0..n {
                    let k = item(b, at, depth + 1)?;
                    v.push((k, item(b, at, depth + 1)?));
                }
            }
            Cbor::Map(v, indefinite)
        }
        6 if !indefinite => Cbor::Tag(n, Box::new(item(b, at, depth + 1)?)),
        7 => match info {
            0..=24 => Cbor::Simple(n as u8),
            25 => Cbor::Float(2, n),
            26 => Cbor::Float(4, n),
            27 => Cbor::Float(8, n),
            _ => return None,
        },
        _ => return None,
    })
}

fn put_head(out: &mut Vec<u8>, major: u8, n: u64) {
    let m = major << 5;
    match n {
        0..=23 => out.push(m | n as u8),
        24..=0xff => out.extend_from_slice(&[m | 0x18, n as u8]),
        0x100..=0xffff => {
            out.push(m | 0x19);
            out.extend_from_slice(&(n as u16).to_be_bytes());
        }
        0x1_0000..=0xffff_ffff => {
            out.push(m | 0x1a);
            out.extend_from_slice(&(n as u32).to_be_bytes());
        }
        _ => {
            out.push(m | 0x1b);
            out.extend_from_slice(&n.to_be_bytes());
        }
    }
}

impl Cbor {
    /// The item `bytes` is, if it is one whole item of the kinds above.
    pub fn parse(bytes: &[u8]) -> Option<Self> {
        let mut at = 0;
        let v = item(bytes, &mut at, 0)?;
        (at == bytes.len()).then_some(v)
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        self.put(&mut out);
        out
    }

    fn put(&self, out: &mut Vec<u8>) {
        match self {
            Self::Uint(n) => put_head(out, 0, *n),
            Self::Nint(n) => put_head(out, 1, *n),
            Self::Bytes(b) => {
                put_head(out, 2, b.len() as u64);
                out.extend_from_slice(b);
            }
            Self::Text(b) => {
                put_head(out, 3, b.len() as u64);
                out.extend_from_slice(b);
            }
            Self::Array(v, indefinite) => {
                if *indefinite {
                    out.push(0x9f);
                } else {
                    put_head(out, 4, v.len() as u64);
                }
                for x in v {
                    x.put(out);
                }
                if *indefinite {
                    out.push(0xff);
                }
            }
            Self::Map(v, indefinite) => {
                if *indefinite {
                    out.push(0xbf);
                } else {
                    put_head(out, 5, v.len() as u64);
                }
                for (k, x) in v {
                    k.put(out);
                    x.put(out);
                }
                if *indefinite {
                    out.push(0xff);
                }
            }
            Self::Tag(t, x) => {
                put_head(out, 6, *t);
                x.put(out);
            }
            Self::Simple(n) => put_head(out, 7, u64::from(*n)),
            Self::Float(width, bits) => match width {
                2 => {
                    out.push(0xf9);
                    out.extend_from_slice(&(*bits as u16).to_be_bytes());
                }
                4 => {
                    out.push(0xfa);
                    out.extend_from_slice(&(*bits as u32).to_be_bytes());
                }
                _ => {
                    out.push(0xfb);
                    out.extend_from_slice(&bits.to_be_bytes());
                }
            },
            Self::Raw(b) => out.extend_from_slice(b),
        }
    }

    /// How many items the tree holds (a map's keys are not counted: they
    /// say which field a value is, and are changed on purpose only).
    pub fn count(&self) -> usize {
        1 + match self {
            Self::Array(v, _) => v.iter().map(Self::count).sum(),
            Self::Map(v, _) => v.iter().map(|(_, x)| x.count()).sum(),
            Self::Tag(_, x) => x.count(),
            _ => 0,
        }
    }

    /// Item `n` of the tree in the order [`Cbor::count`] counts, with the
    /// way to it (`/key` through a map, `[i]` through an array).
    pub fn nth(&mut self, n: usize) -> (&mut Self, String) {
        let mut path = String::new();
        let node = self.descend(n, &mut path);
        (node, path)
    }

    fn descend(&mut self, mut n: usize, path: &mut String) -> &mut Self {
        if n == 0 {
            return self;
        }
        n -= 1;
        match self {
            Self::Array(v, _) => {
                for (i, x) in v.iter_mut().enumerate() {
                    let c = x.count();
                    if n < c {
                        path.push_str(&format!("[{i}]"));
                        return x.descend(n, path);
                    }
                    n -= c;
                }
                unreachable!("an item past the array's");
            }
            Self::Map(v, _) => {
                for (k, x) in v.iter_mut() {
                    let c = x.count();
                    if n < c {
                        match k {
                            Self::Uint(k) => path.push_str(&format!("/{k}")),
                            _ => path.push_str("/?"),
                        }
                        return x.descend(n, path);
                    }
                    n -= c;
                }
                unreachable!("an item past the map's");
            }
            Self::Tag(_, x) => {
                path.push_str("/tag");
                x.descend(n, path)
            }
            _ => unreachable!("an item inside a leaf"),
        }
    }

    /// Every number and every short string of the tree, into `pool`: what
    /// other fields of a snapshot can be made to say (an id that is some
    /// other record's, a path that is some other node's).
    pub fn collect(&self, pool: &mut Pool) {
        match self {
            Self::Uint(n) if pool.ints.len() < 4096 => pool.ints.push(*n),
            Self::Text(s) if s.len() <= 64 && pool.texts.len() < 1024 => pool.texts.push(s.clone()),
            Self::Array(v, _) => v.iter().for_each(|x| x.collect(pool)),
            Self::Map(v, _) => v.iter().for_each(|(_, x)| x.collect(pool)),
            Self::Tag(_, x) => x.collect(pool),
            _ => {}
        }
    }

    fn short(&self) -> String {
        match self {
            Self::Uint(n) => format!("{n:#x}"),
            Self::Nint(n) => format!("-{:#x}", u128::from(*n) + 1),
            Self::Bytes(b) => format!("{} bytes", b.len()),
            Self::Text(s) => {
                let s = String::from_utf8_lossy(&s[..s.len().min(40)]).into_owned();
                format!("{s:?}")
            }
            Self::Array(v, _) => format!("an array of {}", v.len()),
            Self::Map(v, _) => format!("a map of {}", v.len()),
            Self::Tag(t, _) => format!("tag {t}"),
            Self::Simple(20) => "false".into(),
            Self::Simple(21) => "true".into(),
            Self::Simple(22) => "null".into(),
            Self::Simple(n) => format!("simple {n}"),
            Self::Float(..) => "a float".into(),
            Self::Raw(b) => format!("{} raw bytes", b.len()),
        }
    }
}

/// Values to put where others were.
#[derive(Clone, Debug, Default)]
pub struct Pool {
    pub ints: Vec<u64>,
    pub texts: Vec<Vec<u8>>,
}

/// Bytes that are no well-formed record, or one no encoder writes: a length
/// that claims more than there is, items nested deeper than any record, an
/// item that never ends.
fn hostile(rng: &mut Rng) -> Vec<u8> {
    match rng.below(8) {
        // An array, a map, a byte string or a text of a length nothing backs.
        0 => {
            let major = rng.pick(&[2u8, 3, 4, 5]);
            let mut v = Vec::new();
            put_head(&mut v, major, rng.interesting().max(1 << 20));
            v
        }
        // Arrays in arrays (or maps in maps, tags in tags), deep.
        1 => {
            let n = rng.pick(&[64usize, 1024, 20_000, 300_000]);
            let open = rng.pick(&[0x81u8, 0x9f, 0xa1, 0xc1, 0xbf]);
            let mut v = vec![open; n];
            if open == 0xa1 {
                // {0: {0: ...}}
                v = [0xa1, 0x00].repeat(n);
            }
            v.push(0x00);
            v
        }
        // An indefinite string of chunks, an indefinite array never closed.
        2 => vec![0x5f, 0x41, 0x00, 0x41, 0x01, 0xff],
        3 => vec![0x9f, 0x00, 0x01],
        // A break where an item goes, a reserved encoding.
        4 => vec![0xff],
        5 => vec![rng.pick(&[0x1cu8, 0x1f, 0x3f, 0xdc, 0xfc, 0xf8])],
        // A big number tag, a float.
        6 => vec![0xc2, 0x49, 1, 0, 0, 0, 0, 0, 0, 0, 0],
        _ => {
            let mut v = vec![0xfb];
            v.extend_from_slice(&rng.next().to_be_bytes());
            v
        }
    }
}

const WORDS: &[&str] = &[
    "",
    "/",
    "..",
    "../..",
    "a/../../b",
    "/proc/self/exe",
    "tmpfs",
    "proc",
    "sysfs",
    "devtmpfs",
    "devtmpfs-nodes",
    "cgroup2",
    "nsfs",
    "console-nodes",
    "guest-overlay",
    "dir",
    "file",
    "symlink",
    "fifo",
    "socket",
    "x86_64",
    "aarch64",
    "sha256",
    "request",
    "exit",
    "fault",
    "signal",
    "oom",
    "mnt",
    "pid",
    "net",
    "user",
    "uts",
    "ipc",
    "cgroup",
    "time",
    "\0",
    "a\0b",
];

/// Change one item of `tree`, mostly keeping its type (so that the record
/// still decodes and the change reaches the code that believes it). Says
/// what it did.
pub fn mutate_tree(rng: &mut Rng, tree: &mut Cbor, pool: &Pool) -> String {
    let total = tree.count() as u64;
    let n = rng.below(total) as usize;
    let wild = rng.chance(1, 12).then(|| rng.below(6));
    // Some other part of the record, to put where this item is.
    let other = (wild == Some(4)).then(|| {
        let picked = tree.nth(rng.below(total) as usize).0;
        // (Not the whole record inside itself over and over.)
        if picked.count() > 4096 {
            Cbor::Simple(22)
        } else {
            picked.clone()
        }
    });
    let (node, path) = tree.nth(n);
    let was = node.short();
    if let Some(wild) = wild {
        // Whatever the field was: nothing, a number, some other part of the
        // record, or no item at all.
        *node = match (wild, other) {
            (0, _) => Cbor::Simple(22),
            (1, _) => Cbor::Uint(rng.interesting()),
            (2, _) => Cbor::Array(Vec::new(), false),
            (3, _) => Cbor::Text(rng.pick(WORDS).as_bytes().to_vec()),
            (_, Some(other)) => other,
            _ => Cbor::Raw(hostile(rng)),
        };
        return format!("{path}: {was} -> {}", node.short());
    }
    match node {
        Cbor::Uint(v) => {
            *v = match rng.below(10) {
                0..=2 => rng.interesting(),
                3 | 4 if !pool.ints.is_empty() => rng.pick(&pool.ints),
                5 => v.wrapping_add(1),
                6 => v.wrapping_sub(1),
                7 => *v ^ (1 << rng.below(64)),
                8 => v.wrapping_mul(4096),
                _ => rng.below(64),
            };
            // Now and then the same number below zero.
            if rng.chance(1, 16) {
                *node = Cbor::Nint(rng.interesting());
            }
        }
        Cbor::Nint(v) => {
            if rng.flip() {
                *v = rng.interesting();
            } else {
                *node = Cbor::Uint(rng.interesting());
            }
        }
        Cbor::Bytes(b) => match rng.below(8) {
            0 => b.clear(),
            1 => b.truncate(rng.below(b.len() as u64 + 1) as usize),
            2 => b.push(0),
            3 => {
                let more = rng.pick(&[1usize, 4095, 4096, 4097, 65536]);
                b.resize(b.len() + more, 0x41);
            }
            4 => b.truncate(b.len() & !4095),
            5 => {
                let fill = rng.next() as u8;
                b.fill(fill);
            }
            _ => super::mutate(rng, b),
        },
        Cbor::Text(s) => match rng.below(8) {
            0 | 1 if !pool.texts.is_empty() => {
                s.clone_from(&pool.texts[rng.below(pool.texts.len() as u64) as usize]);
            }
            2 | 3 => *s = rng.pick(WORDS).as_bytes().to_vec(),
            4 => s.extend_from_slice(b"/.."),
            5 => {
                let n = rng.pick(&[255usize, 4096, 70_000]);
                *s = vec![b'A'; n];
            }
            6 => s.insert(0, b'/'),
            _ => super::mutate(rng, s),
        },
        Cbor::Array(v, indefinite) => {
            let len = v.len() as u64;
            match rng.below(9) {
                0 if len > 0 => {
                    v.remove(rng.below(len) as usize);
                }
                1 | 2 if len > 0 => {
                    let x = v[rng.below(len) as usize].clone();
                    v.insert(rng.below(len + 1) as usize, x);
                }
                3 if len > 1 => {
                    let (a, b) = (rng.below(len) as usize, rng.below(len) as usize);
                    v.swap(a, b);
                }
                4 => v.clear(),
                5 if len > 0 => {
                    // A flood of one entry: as many as stay small.
                    let x = v[rng.below(len) as usize].clone();
                    let size = x.encode().len().max(1);
                    let n = (rng.pick(&[16usize, 300, 5000, 70_000]) * 16 / size.max(16)).max(2);
                    v.extend(std::iter::repeat_n(x, n.min((1 << 20) / size)));
                }
                6 => v.truncate(rng.below(len + 1) as usize),
                7 => *indefinite = !*indefinite,
                _ => v.reverse(),
            }
        }
        Cbor::Map(v, indefinite) => {
            let len = v.len() as u64;
            match rng.below(8) {
                0 | 1 if len > 0 => {
                    v.remove(rng.below(len) as usize);
                }
                // A field twice (the later one wins), a field under another's
                // key, a field no reader knows.
                2 if len > 0 => {
                    let e = v[rng.below(len) as usize].clone();
                    v.push(e);
                }
                3 if len > 1 => {
                    let (a, b) = (rng.below(len) as usize, rng.below(len) as usize);
                    let x = v[a].1.clone();
                    v[a].1 = std::mem::replace(&mut v[b].1, x);
                }
                4 if len > 0 => {
                    let at = rng.below(len) as usize;
                    v[at].0 = Cbor::Uint(rng.below(64));
                }
                5 => v.push((Cbor::Uint(rng.range(60, 5000)), Cbor::Raw(hostile(rng)))),
                6 => *indefinite = !*indefinite,
                _ => v.push((
                    Cbor::Text(b"k".to_vec()),
                    Cbor::Array(vec![Cbor::Simple(22)], false),
                )),
            }
        }
        Cbor::Tag(t, _) => *t = rng.interesting(),
        Cbor::Simple(n) => {
            *n = match *n {
                20 => 21,
                21 => 20,
                _ => rng.pick(&[20, 21, 22, 23]),
            };
            if rng.chance(1, 8) {
                *node = Cbor::Uint(rng.interesting());
            }
        }
        Cbor::Float(_, bits) => *bits = rng.next(),
        Cbor::Raw(b) => *b = hostile(rng),
    }
    format!("{path}: {was} -> {}", node.short())
}
