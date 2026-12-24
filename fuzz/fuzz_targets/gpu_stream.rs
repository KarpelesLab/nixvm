//! `tests/fuzz_gpu.rs`'s `gpu_stream_target`, with libFuzzer choosing the bytes.
#![no_main]

#[path = "../../tests/fuzz_gpu.rs"]
#[allow(dead_code, unused_imports)]
mod made;

libfuzzer_sys::fuzz_target!(|data: &[u8]| made::gpu_stream_target(data));
