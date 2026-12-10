//! Linux syscall ABI surface: the *facts* of the kernel ABI — error numbers,
//! syscall numbers, and C struct layouts — so the loader, kernel, and backends
//! all agree on the same numbers. Pure data + tiny helpers; nothing executes.

pub mod arch;
pub mod errno;

pub use errno::Errno;

/// Guest target architecture nixvm can host.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Arch {
    Aarch64,
    X86_64,
}

impl Arch {
    /// The architecture matching the host CPU, if nixvm can run it with
    /// hardware virtualization here.
    #[must_use]
    pub const fn host_native() -> Option<Self> {
        #[cfg(target_arch = "aarch64")]
        {
            Some(Self::Aarch64)
        }
        #[cfg(target_arch = "x86_64")]
        {
            Some(Self::X86_64)
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            None
        }
    }

    /// The architecture whose kernel runs an ELF image, from its header's
    /// `e_machine` (offset 18): `EM_AARCH64` (183) or `EM_X86_64` (62), and
    /// the 32-bit programs their kernels run in compatibility mode
    /// ([`Abi32`]): `EM_386` (3) on x86-64, `EM_ARM` (40) on aarch64.
    /// `None` for anything else, or a truncated header.
    #[must_use]
    pub fn from_elf(elf: &[u8]) -> Option<Self> {
        const EM_X86_64: u16 = 62;
        const EM_AARCH64: u16 = 183;
        match u16::from_le_bytes([*elf.get(18)?, *elf.get(19)?]) {
            EM_AARCH64 | Abi32::EM_ARM => Some(Self::Aarch64),
            EM_X86_64 | Abi32::EM_386 => Some(Self::X86_64),
            _ => None,
        }
    }

    /// Parse an architecture name as users spell it: `aarch64`/`arm64`,
    /// `x86_64`/`x86-64`/`amd64` (case-insensitive).
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "aarch64" | "arm64" => Some(Self::Aarch64),
            "x86_64" | "x86-64" | "amd64" | "x64" => Some(Self::X86_64),
            _ => None,
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Aarch64 => "aarch64",
            Self::X86_64 => "x86_64",
        }
    }
}

/// The ABI of a 32-bit program a 64-bit kernel runs (`CONFIG_COMPAT`): its
/// system calls, structure layouts, signal frames and address space.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Abi32 {
    /// An i386 program (`EM_386`) on x86-64, in compatibility mode
    /// (`CONFIG_IA32_EMULATION`): [`arch::i386`].
    I386,
    /// A 32-bit ARM EABI program (`EM_ARM`: armv7/armhf, armv6, armel) on
    /// aarch64, an AArch32 EL0 task: [`arch::arm`].
    Arm,
}

impl Abi32 {
    /// `EM_386`.
    pub const EM_386: u16 = 3;
    /// `EM_ARM`.
    pub const EM_ARM: u16 = 40;

    /// The 32-bit ABI of an ELFCLASS32 image's `e_machine`.
    #[must_use]
    pub const fn from_machine(machine: u16) -> Option<Self> {
        match machine {
            Self::EM_386 => Some(Self::I386),
            Self::EM_ARM => Some(Self::Arm),
            _ => None,
        }
    }

    /// The architecture whose kernel runs it.
    #[must_use]
    pub const fn arch(self) -> Arch {
        match self {
            Self::I386 => Arch::X86_64,
            Self::Arm => Arch::Aarch64,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thirty_two_bit_programs_run_on_their_64_bit_kernel() {
        let elf = |m: u16| {
            let mut h = vec![0u8; 20];
            h[18..20].copy_from_slice(&m.to_le_bytes());
            h
        };
        assert_eq!(Arch::from_elf(&elf(40)), Some(Arch::Aarch64));
        assert_eq!(Arch::from_elf(&elf(3)), Some(Arch::X86_64));
        assert_eq!(Arch::from_elf(&elf(183)), Some(Arch::Aarch64));
        assert_eq!(Arch::from_elf(&elf(62)), Some(Arch::X86_64));
        assert_eq!(Arch::from_elf(&elf(8)), None); // MIPS
        assert_eq!(
            Abi32::from_machine(40).map(Abi32::arch),
            Some(Arch::Aarch64)
        );
        assert_eq!(Abi32::from_machine(3).map(Abi32::arch), Some(Arch::X86_64));
        assert_eq!(Abi32::from_machine(183), None);
    }
}
