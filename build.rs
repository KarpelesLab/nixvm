//! Host-platform cfgs the crate keys its OS layer on.
//!
//! `cfg(unix)` / `target_os = "linux"` are not enough to recognise a Linux host:
//! the libc-free `x86_64-unknown-linux-fullrust` target speaks the Linux kernel
//! ABI but is `target_os = "fullrust"` and not in the `unix` family (its std has
//! its own raw-syscall platform layer, but still provides `std::os::{fd, unix,
//! linux}`). So this script works out what the host really is and emits:
//!
//! * `nixvm_linux` — the host runs the Linux kernel ABI: `target_os = "linux"`
//!   or `target_os = "fullrust"`. Host-directory mounts, KVM, egress socket
//!   options, the tty ioctls and guest-RAM `mmap` then go through `oscall`'s
//!   Linux layer (raw system calls, never libc).

use std::env;

fn main() {
    println!("cargo::rustc-check-cfg=cfg(nixvm_linux)");
    println!("cargo::rerun-if-changed=build.rs");

    let os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if os == "linux" || os == "fullrust" {
        println!("cargo::rustc-cfg=nixvm_linux");
    }
}
