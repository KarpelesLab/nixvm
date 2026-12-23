//! `tests/fuzz_images.rs`'s `image_archive_target`, with libFuzzer choosing the bytes.
#![no_main]

#[path = "../../tests/fuzz_images.rs"]
#[allow(dead_code, unused_imports)]
mod made;

libfuzzer_sys::fuzz_target!(|data: &[u8]| made::image_archive_target(data));
