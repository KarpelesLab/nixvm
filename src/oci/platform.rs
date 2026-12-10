//! Which of an image's builds a guest takes: `linux/amd64`, `linux/arm64`,
//! and 32-bit ARM's `linux/arm/v7` and `linux/arm/v6`.

use crate::abi::Arch;

/// An image platform nixvm runs, as an OCI image index names it
/// (`architecture` and `variant`).
///
/// A 32-bit ARM image boots on [`Arch::Aarch64`]: its programs are `EM_ARM`
/// ELF files, which the kernel runs as 32-bit tasks, as Linux on an arm64
/// machine does.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Platform {
    /// `linux/amd64`: x86-64.
    Amd64,
    /// `linux/arm64` (variant `v8` or none).
    Arm64,
    /// `linux/arm/v7`: 32-bit ARM, hard float (Debian's `armhf`). An image
    /// without it may still have a `v6` (or `v5`) build, which an ARMv7
    /// machine runs too.
    ArmV7,
    /// `linux/arm/v6`: 32-bit ARM, as on the first Raspberry Pi.
    ArmV6,
}

impl Platform {
    /// The guest architecture an image of this platform boots on.
    #[must_use]
    pub const fn arch(self) -> Arch {
        match self {
            Self::Amd64 => Arch::X86_64,
            Self::Arm64 | Self::ArmV7 | Self::ArmV6 => Arch::Aarch64,
        }
    }

    /// The OCI `architecture`: `amd64`, `arm64` or `arm`.
    #[must_use]
    pub const fn architecture(self) -> &'static str {
        match self {
            Self::Amd64 => "amd64",
            Self::Arm64 => "arm64",
            Self::ArmV7 | Self::ArmV6 => "arm",
        }
    }

    /// The OCI `variant` asked for: `v7`, `v6`, or none.
    #[must_use]
    pub const fn variant(self) -> Option<&'static str> {
        match self {
            Self::ArmV7 => Some("v7"),
            Self::ArmV6 => Some("v6"),
            Self::Amd64 | Self::Arm64 => None,
        }
    }

    /// Whether this is 32-bit ARM.
    #[must_use]
    pub const fn is_arm32(self) -> bool {
        matches!(self, Self::ArmV7 | Self::ArmV6)
    }

    /// Parse a platform name: `amd64` (`x86_64`, `x86-64`, `x64`), `arm64`
    /// (`aarch64`), `armv7` (`armhf`, `arm`, `arm/v7`), `armv6` (`arm/v6`),
    /// each optionally `linux/`-prefixed, in any case.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        let lower = name.to_ascii_lowercase();
        let name = lower.strip_prefix("linux/").unwrap_or(&lower);
        match name {
            "arm" | "armv7" | "armv7l" | "armhf" | "arm/v7" | "arm32v7" => Some(Self::ArmV7),
            "armv6" | "armv6l" | "arm/v6" | "arm32v6" => Some(Self::ArmV6),
            "arm64/v8" => Some(Self::Arm64),
            _ => Arch::from_name(name).map(Self::from),
        }
    }

    /// The variants of an `arm` image this platform takes, best first: its
    /// own, then an unmarked one, then older ones it also runs.
    pub(super) fn arm_variants(self) -> &'static [Option<&'static str>] {
        match self {
            Self::ArmV7 => &[Some("v7"), None, Some("v6"), Some("v5")],
            Self::ArmV6 => &[Some("v6"), None, Some("v5")],
            Self::Amd64 | Self::Arm64 => &[],
        }
    }
}

impl From<Arch> for Platform {
    fn from(arch: Arch) -> Self {
        match arch {
            Arch::X86_64 => Self::Amd64,
            Arch::Aarch64 => Self::Arm64,
        }
    }
}

impl core::fmt::Display for Platform {
    /// `linux/amd64`, `linux/arm/v7`, …
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "linux/{}", self.architecture())?;
        match self.variant() {
            Some(v) => write!(f, "/{v}"),
            None => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_parse_to_platforms() {
        for (name, p) in [
            ("amd64", Platform::Amd64),
            ("x86_64", Platform::Amd64),
            ("AArch64", Platform::Arm64),
            ("linux/arm64/v8", Platform::Arm64),
            ("armv7", Platform::ArmV7),
            ("armhf", Platform::ArmV7),
            ("arm", Platform::ArmV7),
            ("linux/arm/v7", Platform::ArmV7),
            ("armv6", Platform::ArmV6),
            ("arm/v6", Platform::ArmV6),
        ] {
            assert_eq!(Platform::from_name(name), Some(p), "{name}");
        }
        assert_eq!(Platform::from_name("riscv64"), None);
        assert_eq!(Platform::ArmV7.to_string(), "linux/arm/v7");
        assert_eq!(Platform::Amd64.to_string(), "linux/amd64");
        assert_eq!(Platform::ArmV6.arch(), Arch::Aarch64);
        assert_eq!(Platform::from(Arch::X86_64), Platform::Amd64);
        assert_eq!(Platform::from(Arch::Aarch64).arch(), Arch::Aarch64);
    }
}
