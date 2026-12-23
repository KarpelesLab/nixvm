//! CBOR records: how every piece of snapshot state is written down.
//!
//! A record is a CBOR map from small unsigned integers to values. The rules
//! that keep snapshots readable across nixvm versions (docs/snapshot.md):
//!
//! * a reader skips a key it doesn't know (a newer writer's addition), and a
//!   key it knows but finds missing reads as the field's default (an older
//!   writer's snapshot) — so a field's default must mean "what an older
//!   nixvm did";
//! * a key, once used, keeps its meaning and type forever: a field whose
//!   meaning changes gets a new key;
//! * a top-level record carries `compat` at key 0: bumped only by a change
//!   an older reader can't skip safely, and refused by a reader that knows a
//!   lower one (most changes never bump it).
//!
//! The crate-internal `record!` macro declares such a struct and its encoding
//! in one place.

use minicbor::data::Type;

/// The encoder records are written with (into memory: a chunk at a time).
pub type Enc = minicbor::Encoder<Vec<u8>>;
/// The decoder records are read with.
pub type Dec<'b> = minicbor::Decoder<'b>;
/// A decoding failure.
pub type DecodeError = minicbor::decode::Error;

/// A value that can be a record's field.
pub trait Field: Sized {
    /// Append the value to `e`.
    fn put(&self, e: &mut Enc);
    /// Read the value at `d`'s position.
    fn get(d: &mut Dec<'_>) -> Result<Self, DecodeError>;
}

// Writing to a `Vec` can't fail: `minicbor`'s error type for it is
// `Infallible`, so its results are dropped.
macro_rules! int_field {
    ($($t:ty => $put:ident, $get:ident;)*) => {$(
        impl Field for $t {
            fn put(&self, e: &mut Enc) {
                let _ = e.$put(*self);
            }
            fn get(d: &mut Dec<'_>) -> Result<Self, DecodeError> {
                d.$get()
            }
        }
    )*};
}

int_field! {
    u8 => u8, u8;
    u16 => u16, u16;
    u32 => u32, u32;
    u64 => u64, u64;
    i32 => i32, i32;
    i64 => i64, i64;
    bool => bool, bool;
}

impl Field for u128 {
    fn put(&self, e: &mut Enc) {
        // Two words, low first: plain CBOR, no bignum tag to support.
        let _ = e.array(2);
        let _ = e.u64(*self as u64);
        let _ = e.u64((*self >> 64) as u64);
    }
    fn get(d: &mut Dec<'_>) -> Result<Self, DecodeError> {
        let v: Vec<u64> = Field::get(d)?;
        Ok(u128::from(v.first().copied().unwrap_or(0))
            | u128::from(v.get(1).copied().unwrap_or(0)) << 64)
    }
}

impl Field for String {
    fn put(&self, e: &mut Enc) {
        let _ = e.str(self);
    }
    fn get(d: &mut Dec<'_>) -> Result<Self, DecodeError> {
        Ok(d.str()?.to_owned())
    }
}

/// Raw bytes (a CBOR byte string, not an array of numbers).
#[derive(Clone, Default, PartialEq, Eq)]
pub struct Bytes(pub Vec<u8>);

impl std::fmt::Debug for Bytes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Bytes({} bytes)", self.0.len())
    }
}

impl Field for Bytes {
    fn put(&self, e: &mut Enc) {
        let _ = e.bytes(&self.0);
    }
    fn get(d: &mut Dec<'_>) -> Result<Self, DecodeError> {
        Ok(Self(d.bytes()?.to_vec()))
    }
}

/// How many bytes of array entries a record may decode to for each byte it
/// is written in, and how many on top of that whatever its size.
///
/// An entry takes a byte to write (an empty map, a `null`) and its type's
/// size to hold, hundreds of times that: a chunk of such entries, which
/// compresses to nothing, would otherwise be a file of a few kilobytes that
/// takes gigabytes to read. What nixvm writes stays far below both: every
/// field of a record is written, so its entries take under four bytes to
/// hold for each byte written, and the allowance is for tables of free
/// slots (`null`s: over a hundred thousand of them). A file from before a
/// record had all of today's fields is smaller for what it holds (file
/// nodes from before their nanoseconds, change and birth times and flags
/// were kept: under five bytes held for each one written), which is far
/// below too.
const ROOM_PER_BYTE: usize = 16;
const ROOM_ALLOWANCE: usize = 32 << 20;

std::thread_local! {
    /// What the record being decoded on this thread may still hold in array
    /// entries ([`from_slice`] sets it); `usize::MAX` outside of one.
    static ROOM: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) };
}

/// Take one entry of type `T` from what the record may hold.
fn charge<T>() -> Result<(), DecodeError> {
    ROOM.with(|room| match room.get() {
        usize::MAX => Ok(()),
        left => match left.checked_sub(std::mem::size_of::<T>()) {
            Some(left) => {
                room.set(left);
                Ok(())
            }
            None => Err(DecodeError::message(
                "more entries than a record of its size can hold",
            )),
        },
    })
}

impl<T: Field> Field for Vec<T> {
    fn put(&self, e: &mut Enc) {
        let _ = e.array(self.len() as u64);
        for v in self {
            v.put(e);
        }
    }
    fn get(d: &mut Dec<'_>) -> Result<Self, DecodeError> {
        let len = d.array()?;
        let mut out = Vec::new();
        if let Some(n) = len {
            for _ in 0..n {
                charge::<T>()?;
                out.push(T::get(d)?);
            }
        } else {
            while d.datatype()? != Type::Break {
                charge::<T>()?;
                out.push(T::get(d)?);
            }
            d.set_position(d.position() + 1);
        }
        Ok(out)
    }
}

impl<T: Field> Field for Option<T> {
    fn put(&self, e: &mut Enc) {
        match self {
            Some(v) => v.put(e),
            None => {
                let _ = e.null();
            }
        }
    }
    fn get(d: &mut Dec<'_>) -> Result<Self, DecodeError> {
        if d.datatype()? == Type::Null {
            d.null()?;
            return Ok(None);
        }
        T::get(d).map(Some)
    }
}

impl<A: Field, B: Field> Field for (A, B) {
    fn put(&self, e: &mut Enc) {
        let _ = e.array(2);
        self.0.put(e);
        self.1.put(e);
    }
    fn get(d: &mut Dec<'_>) -> Result<Self, DecodeError> {
        let n = d.array()?;
        if n != Some(2) {
            return Err(DecodeError::message("expected a pair"));
        }
        Ok((A::get(d)?, B::get(d)?))
    }
}

/// Read a map at `d`, handing each integer key to `f` with the decoder at
/// its value: `f` reads the value and says `true`, or says `false` for a key
/// it doesn't know, whose value is then skipped. Keys that aren't integers
/// are skipped too. Takes definite and indefinite maps alike.
pub fn read_map<'b>(
    d: &mut Dec<'b>,
    mut f: impl FnMut(u64, &mut Dec<'b>) -> Result<bool, DecodeError>,
) -> Result<(), DecodeError> {
    let len = d.map()?;
    let mut i = 0u64;
    loop {
        match len {
            Some(n) if i >= n => break,
            None if d.datatype()? == Type::Break => {
                d.set_position(d.position() + 1);
                break;
            }
            _ => {}
        }
        let key = match d.datatype()? {
            Type::U8 | Type::U16 | Type::U32 | Type::U64 => Some(d.u64()?),
            _ => {
                d.skip()?;
                None
            }
        };
        let used = match key {
            Some(k) => f(k, d)?,
            None => false,
        };
        if !used {
            d.skip()?;
        }
        i += 1;
    }
    Ok(())
}

/// Encode a record to bytes.
#[must_use]
pub fn to_vec<T: Field>(v: &T) -> Vec<u8> {
    let mut e = Enc::new(Vec::new());
    v.put(&mut e);
    e.into_writer()
}

/// Decode a record from bytes (trailing bytes are an error: a record is a
/// whole chunk).
///
/// What the record's arrays hold is bounded by its size: a record whose
/// entries would take more than 16 times its bytes and 32 MiB to hold is
/// refused, not held.
pub fn from_slice<T: Field>(b: &[u8]) -> Result<T, DecodeError> {
    let mut d = Dec::new(b);
    let room = b
        .len()
        .saturating_mul(ROOM_PER_BYTE)
        .saturating_add(ROOM_ALLOWANCE);
    let outer = ROOM.with(|r| r.replace(room));
    let v = T::get(&mut d);
    ROOM.with(|r| r.set(outer));
    let v = v?;
    if d.position() != b.len() {
        return Err(DecodeError::message("trailing bytes after a record"));
    }
    Ok(v)
}

/// How many bytes of array entries decoding `b` as a `T` holds: what it
/// takes of [`from_slice`]'s allowance (for the test that keeps the
/// allowance far above what real records need).
#[cfg(test)]
pub(crate) fn entry_bytes<T: Field>(b: &[u8]) -> usize {
    let mut d = Dec::new(b);
    let start = usize::MAX - 1;
    let outer = ROOM.with(|r| r.replace(start));
    let _ = T::get(&mut d);
    start - ROOM.with(|r| r.replace(outer))
}

/// Whether every value of `keys` is different (a `const fn`, so a record
/// with two fields on one key, or two chunk kinds on one number, fails to
/// compile).
#[must_use]
pub const fn keys_distinct(keys: &[u64]) -> bool {
    let mut i = 0;
    while i < keys.len() {
        let mut j = i + 1;
        while j < keys.len() {
            if keys[i] == keys[j] {
                return false;
            }
            j += 1;
        }
        i += 1;
    }
    true
}

/// Declare a record: a struct whose fields each have a fixed integer key,
/// with its [`Field`] encoding (a map, written in key order; unknown keys
/// skipped and missing ones defaulted when read). Every field type must be
/// `Default` and `Field`.
macro_rules! record {
    (
        $(#[$m:meta])*
        pub struct $name:ident {
            $( $(#[$fm:meta])* $key:literal => $field:ident : $ty:ty ),* $(,)?
        }
    ) => {
        $(#[$m])*
        #[derive(Debug, Clone, Default, PartialEq)]
        #[non_exhaustive]
        pub struct $name {
            $( $(#[$fm])* pub $field: $ty, )*
        }

        impl $name {
            /// Every key of this record with its field's name, in
            /// declaration order (for tests that pin the keys in use).
            #[allow(dead_code)]
            pub(crate) const KEYS: &'static [(u64, &'static str)] =
                &[$( ($key, stringify!($field)) ),*];
        }

        // Two fields sharing a key would silently drop one of them on read
        // (the first match arm wins): refused at compile time.
        const _: () = {
            let keys: &[u64] = &[$( $key ),*];
            if !$crate::snapshot::rec::keys_distinct(keys) {
                panic!(concat!(
                    "two fields of record `",
                    stringify!($name),
                    "` share a CBOR key"
                ));
            }
        };

        impl $crate::snapshot::rec::Field for $name {
            fn put(&self, e: &mut $crate::snapshot::rec::Enc) {
                let _ = e.begin_map();
                $(
                    let _ = e.u64($key);
                    $crate::snapshot::rec::Field::put(&self.$field, e);
                )*
                let _ = e.end();
            }
            fn get(
                d: &mut $crate::snapshot::rec::Dec<'_>,
            ) -> Result<Self, $crate::snapshot::rec::DecodeError> {
                let mut s = Self::default();
                $crate::snapshot::rec::read_map(d, |k, d| {
                    match k {
                        $( $key => {
                            s.$field = $crate::snapshot::rec::Field::get(d)?;
                            Ok(true)
                        } )*
                        _ => Ok(false),
                    }
                })?;
                Ok(s)
            }
        }
    };
}
pub(crate) use record;

#[cfg(test)]
mod tests {
    use super::*;

    record! {
        /// What an old nixvm wrote.
        pub struct Old {
            0 => compat: u32,
            1 => name: String,
            2 => list: Vec<u64>,
        }
    }

    record! {
        /// What a newer one writes: more fields, nested records, every kind.
        pub struct New {
            0 => compat: u32,
            1 => name: String,
            2 => list: Vec<u64>,
            3 => blob: Bytes,
            4 => nested: Vec<Old>,
            5 => maybe: Option<i64>,
            6 => big: u128,
            7 => pair: (i32, bool),
        }
    }

    /// What the committed snapshots' records hold in array entries is a
    /// small part of what [`from_slice`] allows a record of their size:
    /// under a quarter of it as nixvm writes them now, and under half as
    /// they are in the files, which are from before some of the fields
    /// their entries are read into (a field added to a record makes each
    /// entry larger to hold, and a file that is already written no longer).
    #[test]
    fn real_records_use_little_of_the_room_for_entries() {
        use crate::snapshot::{container, image, kind};
        /// A record's size as it is in the file and as it is written now,
        /// and what its entries take to hold.
        fn sizes<T: Field>(b: &[u8]) -> (usize, usize, usize) {
            let now = to_vec(&from_slice::<T>(b).unwrap());
            (b.len(), now.len(), entry_bytes::<T>(b))
        }
        for bytes in [
            &include_bytes!("../../tests/fixtures/snapshot-v1.nxs")[..],
            &include_bytes!("../../tests/fixtures/snapshot-v2.nxs")[..],
        ] {
            let mut r = container::Reader::new(bytes).unwrap();
            while let Some(c) = r.next_chunk().unwrap() {
                let (was, now, held) = match c.kind {
                    kind::MANIFEST => sizes::<image::Manifest>(&c.data),
                    kind::MACHINE => sizes::<image::MachineImage>(&c.data),
                    kind::FS_TREE => sizes::<image::FsTree>(&c.data),
                    _ => continue,
                };
                assert!(
                    held * 4 < ROOM_PER_BYTE * now && held * 2 < ROOM_PER_BYTE * was,
                    "a record of kind {} and {was} bytes ({now} as written now) holds \
                     {held} bytes of entries",
                    c.kind,
                );
            }
        }
    }

    #[test]
    fn a_record_round_trips() {
        let v = New {
            compat: 1,
            name: "x".into(),
            list: vec![1, u64::MAX],
            blob: Bytes(vec![0, 1, 2]),
            nested: vec![Old {
                compat: 0,
                name: "inner".into(),
                list: vec![],
            }],
            maybe: Some(-5),
            big: u128::MAX - 7,
            pair: (-3, true),
        };
        assert_eq!(from_slice::<New>(&to_vec(&v)).unwrap(), v);
    }

    #[test]
    fn an_old_reader_skips_new_fields_and_a_new_one_defaults_old_ones() {
        let new = New {
            name: "n".into(),
            list: vec![3],
            blob: Bytes(vec![9; 100]),
            maybe: Some(1),
            nested: vec![Old::default()],
            ..New::default()
        };
        let old: Old = from_slice(&to_vec(&new)).unwrap();
        assert_eq!(old.name, "n");
        assert_eq!(old.list, vec![3]);
        let back: New = from_slice(&to_vec(&old)).unwrap();
        assert_eq!(back.name, "n");
        assert_eq!(back.blob, Bytes::default());
        assert_eq!(back.maybe, None);
    }

    #[test]
    fn unknown_values_of_any_shape_are_skipped() {
        // {1: "a", 99: [1, {"k": h'00'}, tag(1) 5, 1.5], "s": 1, 2: [7]}, indefinite.
        let mut e = Enc::new(Vec::new());
        e.begin_map().unwrap();
        e.u64(1).unwrap().str("a").unwrap();
        e.u64(99).unwrap().begin_array().unwrap();
        e.u64(1).unwrap().map(1).unwrap().str("k").unwrap();
        e.bytes(&[0]).unwrap();
        e.tag(minicbor::data::Tag::new(1)).unwrap().u64(5).unwrap();
        e.f64(1.5).unwrap().end().unwrap();
        e.str("s").unwrap().u64(1).unwrap();
        e.u64(2).unwrap().array(1).unwrap().u64(7).unwrap();
        e.end().unwrap();
        let old: Old = from_slice(&e.into_writer()).unwrap();
        assert_eq!(old.name, "a");
        assert_eq!(old.list, vec![7]);
    }
}
