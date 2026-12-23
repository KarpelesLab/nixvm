//! `tests/fuzz_loaders.rs`'s `darwin::macho_load_target`, with libFuzzer choosing the bytes.
#![no_main]

#[path = "../../tests/fuzz_loaders.rs"]
#[allow(dead_code, unused_imports)]
mod made;

libfuzzer_sys::fuzz_target!(|data: &[u8]| made::darwin::macho_load_target(data));
