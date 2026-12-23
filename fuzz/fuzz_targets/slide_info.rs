//! `tests/fuzz_loaders.rs`'s `darwin::slide_info_target`, with libFuzzer choosing the bytes.
#![no_main]

#[path = "../../tests/fuzz_loaders.rs"]
#[allow(dead_code, unused_imports)]
mod made;

libfuzzer_sys::fuzz_target!(|data: &[u8]| made::darwin::slide_info_target(data));
