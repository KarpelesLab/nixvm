//! `tests/fuzz_snapshot.rs`'s `snapshot_target`, with libFuzzer choosing the bytes.
#![no_main]

#[path = "../../tests/fuzz_snapshot.rs"]
#[allow(dead_code, unused_imports)]
mod made;

libfuzzer_sys::fuzz_target!(|data: &[u8]| made::snapshot_target(data));
