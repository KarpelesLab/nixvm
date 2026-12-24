//! `tests/fuzz_net.rs`'s `control_peer_target`, with libFuzzer choosing the bytes.
#![no_main]

#[path = "../../tests/fuzz_net.rs"]
#[allow(dead_code, unused_imports)]
mod made;

libfuzzer_sys::fuzz_target!(|data: &[u8]| made::control_peer_target(data));
