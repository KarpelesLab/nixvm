//! nixvm — a portable, VM-style sandbox that runs a real Linux userland by
//! emulating Linux syscalls directly.
//!
//! There is no guest kernel and no device emulation. Guest processes run on the
//! host CPU (via Hypervisor.framework or KVM) or a software interpreter; when a
//! process makes a syscall the CPU traps out and [`kernel::Kernel`] services it
//! entirely in userspace, under nixvm's resource limits.
//!
//! # Module map
//!
//! * [`abi`]    — the Linux ABI as data: errno, per-arch syscall tables.
//! * [`vcpu`]   — execution backends (`hvf`, `kvm`, `interp`) behind one trait.
//! * [`loader`] — ELF loading, stack/auxv setup.
//! * [`fs`]     — the VFS mount table (squashfs, overlay, passthrough, …).
//! * [`kernel`] — the arch-agnostic syscall engine + process state.
//! * [`image`]  — guest root-image resolve/download/cache.
//! * `oci`      — Docker/OCI images: pull, flatten, run (`oci` feature).
//! * `azusa`    — AzusaOS roots from signed apkg packages (`apkg` feature).
//! * [`sandbox`]— the public [`Sandbox`] builder that wires it all together.
//! * [`snapshot`] — the snapshot format: save a machine, restore it elsewhere.
//! * `update`   — `nixvm update`: self-update from GitHub releases (`oci` +
//!   `fetch` features).
//!
//! `unsafe` is confined to the hardware backends (`vcpu::hvf`, `vcpu::kvm`)
//! and the host OS layer: what `std` doesn't wrap goes through the `oscall`
//! crate, which on a Linux-ABI host (glibc, musl, or the libc-free
//! `x86_64-unknown-linux-fullrust`) makes the system calls directly, never
//! through libc.
//!
//! ```no_run
//! use nixvm::Sandbox;
//!
//! // Run `npm install` in a sandbox with the cwd mounted at /work.
//! let status = Sandbox::builder()
//!     .command(["npm", "install"])
//!     .run()?;
//! std::process::exit(status);
//! # Ok::<(), nixvm::Error>(())
//! ```

pub mod abi;
#[cfg(all(feature = "actions", unix, not(target_arch = "wasm32")))]
pub mod actions;
#[cfg(all(feature = "apkg", not(target_arch = "wasm32")))]
pub mod azusa;
#[cfg(not(target_arch = "wasm32"))]
mod cachedir;
pub mod clock;
pub mod console;
#[cfg(feature = "darwin")]
pub mod darwin;
pub mod display;
pub mod entropy;
pub mod env;
pub mod fs;
#[cfg(feature = "gpu")]
pub mod gpu;
#[cfg(all(feature = "fetch", not(target_arch = "wasm32")))]
mod http;
pub mod image;
pub mod kernel;
pub mod limits;
pub mod loader;
pub mod nvidia;
#[cfg(feature = "oci")]
pub mod oci;
#[cfg(all(feature = "apkg", not(target_arch = "wasm32")))]
pub mod oneshot;
pub mod policy;
pub mod resources;
pub mod sandbox;
pub mod snapshot;
pub mod timing;
#[cfg(feature = "tunnel")]
pub mod tunnel;
#[cfg(all(feature = "fetch", feature = "oci", not(target_arch = "wasm32")))]
pub mod update;
pub mod vcpu;
pub mod vm;
#[cfg(all(feature = "vnc", not(target_arch = "wasm32")))]
pub mod vnc;
#[cfg(feature = "wasm")]
pub mod wasm;

pub use abi::Arch;
pub use resources::{ResizeError, Resources};
pub use sandbox::{Capture, Config, Network, RunOutcome, Sandbox};

/// The crate's top-level error.
#[derive(Debug)]
pub enum Error {
    Vcpu(vcpu::VcpuError),
    Load(loader::LoadError),
    Image(image::ImageError),
    #[cfg(feature = "oci")]
    Oci(oci::OciError),
    Config(String),
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Vcpu(e) => write!(f, "{e}"),
            Self::Load(e) => write!(f, "{e}"),
            Self::Image(e) => write!(f, "{e}"),
            #[cfg(feature = "oci")]
            Self::Oci(e) => write!(f, "{e}"),
            Self::Config(m) => write!(f, "configuration error: {m}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<vcpu::VcpuError> for Error {
    fn from(e: vcpu::VcpuError) -> Self {
        Self::Vcpu(e)
    }
}
impl From<loader::LoadError> for Error {
    fn from(e: loader::LoadError) -> Self {
        Self::Load(e)
    }
}
impl From<image::ImageError> for Error {
    fn from(e: image::ImageError) -> Self {
        Self::Image(e)
    }
}
#[cfg(feature = "oci")]
impl From<oci::OciError> for Error {
    fn from(e: oci::OciError) -> Self {
        Self::Oci(e)
    }
}
