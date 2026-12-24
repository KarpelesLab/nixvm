//! x86-64 Darwin tasks: what differs from arm64 at the kernel's edge.
//!
//! # The call
//!
//! A `syscall` instruction with the class in the top byte of `eax`
//! (`osfmk/mach/i386/syscall_sw.h`) and the number below it:
//!
//! | `eax`                | Class                                         |
//! | -------------------- | --------------------------------------------- |
//! | `0x1000000 \| n`     | Mach trap `n` (arm64's `x16` = `-n`)          |
//! | `0x2000000 \| n`     | BSD call `n` (0: `syscall(2)`, number in `rdi`) |
//! | `0x3000000 \| n`     | machine-dependent call `n` ([`Kernel::darwin_machdep`]) |
//! | `0x4000000 \| n`     | diagnostics: not offered                      |
//!
//! Arguments are in `rdi`, `rsi`, `rdx`, `r10`, `r8`, `r9`, the seventh and
//! later on the stack above the return address the libsyscall stub was
//! called with (`rsp + 8`). A BSD call answers in `rax` (and `rdx`, the
//! second value of `pipe` and `fork`) with the carry flag clear, or the
//! `errno` in `rax` with carry set; a Mach trap or machine-dependent call in
//! `rax` alone. `rcx` and `r11` are the `syscall` instruction's.
//!
//! # Threads
//!
//! A thread's TSD is at `gs` base, which libpthread sets with the
//! machine-dependent call 3 (`thread_fast_set_cthread_self`) and the kernel
//! sets for a thread it starts. `bsdthread_create` and the workqueue start a
//! thread as a function call would, in `rdi`, `rsi`, `rdx`, `rcx`, `r8`,
//! `r9` (arm64's `x0`–`x5`), its stack 16-aligned at the entry.
//!
//! # The clock
//!
//! `mach_absolute_time` reads the commpage and the time-stamp counter, not
//! the kernel ([`crate::darwin::commpage_x86`]): [`Kernel::darwin_clock_x86`]
//! publishes the counter's rate once it knows it, or keeps the page's time
//! moving where the counter isn't a clock.

use super::thread::Start;
use super::{Call, Kernel, Post, ServiceCtx};
use crate::darwin::abi;
use crate::darwin::commpage_x86::{Nanotime, off};
use crate::vcpu::{GuestMemory, Vcpu};

/// The classes (`SYSCALL_CLASS_*`), in bits 24–31 of `eax`.
const CLASS_SHIFT: u32 = 24;
const CLASS_MACH: u64 = 1;
const CLASS_UNIX: u64 = 2;
const CLASS_MDEP: u64 = 3;
/// `SYSCALL_NUMBER_MASK`.
const NUMBER_MASK: u64 = 0x00ff_ffff;

/// A machine-dependent call's number as [`Call`] keeps it for the trace
/// (above any arm64 `w16`).
pub(super) const MACHDEP: u64 = 1 << 32;

/// [`Vcpu::reg`]'s numbering: the instruction encoding's.
const RAX: usize = 0;
const RCX: usize = 1;
const RDX: usize = 2;
const RBX: usize = 3;
const RSP: usize = 4;
const RBP: usize = 5;
const RSI: usize = 6;
const RDI: usize = 7;
/// Where a system call's arguments are, and a function call's.
const SYSCALL_ARGS: [usize; 6] = [RDI, RSI, RDX, 10, 8, 9];
const CALL_ARGS: [usize; 6] = [RDI, RSI, RDX, RCX, 8, 9];
/// The order of the general registers in `x86_thread_state64_t`: `rax`,
/// `rbx`, `rcx`, `rdx`, `rdi`, `rsi`, `rbp`, `rsp`, `r8`–`r15` (then `rip`,
/// `rflags`, `cs`, `fs`, `gs`).
pub(super) const THREAD_STATE: [usize; 16] = [
    RAX, RBX, RCX, RDX, RDI, RSI, RBP, RSP, 8, 9, 10, 11, 12, 13, 14, 15,
];

/// `thread_fast_set_cthread_self64`'s number, and what it answers
/// (`USER_CTHREAD`, the selector 32-bit threads load: not a `kern_return_t`).
const MDEP_SET_CTHREAD_SELF: u64 = 3;
const USER_CTHREAD: i64 = 0x0f;
/// `KERN_INVALID_ARGUMENT`: what an empty slot of the table answers.
const KERN_INVALID_ARGUMENT: i64 = 4;

/// Argument `i` of the system call `vcpu` is making, changed for when it
/// makes it again (a call that parks having done part of its work).
pub(super) fn set_arg(arch: crate::abi::Arch, vcpu: &mut dyn Vcpu, i: usize, v: u64) {
    match arch {
        crate::abi::Arch::Aarch64 => vcpu.set_reg(i, v),
        crate::abi::Arch::X86_64 => vcpu.set_reg(SYSCALL_ARGS[i], v),
    }
}

/// Where the instruction of the system call `vcpu` is making is.
pub(super) fn call_pc(arch: crate::abi::Arch, vcpu: &dyn Vcpu) -> u64 {
    match arch {
        crate::abi::Arch::Aarch64 => vcpu.pc(),
        // `syscall` is two bytes, and the call returns after it.
        crate::abi::Arch::X86_64 => vcpu.syscall_ip().wrapping_sub(2),
    }
}

/// A BSD call's way back: the second value in `rdx` and carry clear, or
/// (the `errno` already in `rax`) carry set.
pub(super) fn bsd_return(vcpu: &mut dyn Vcpu, second: u64, failed: bool) {
    if !failed {
        vcpu.set_reg(RDX, second);
    }
    vcpu.set_syscall_carry(failed);
}

/// A `fork` child as `do_clone` left it (`rax` 0, past the call): `rdx` 1
/// tells libsyscall's `fork` it is the child, and no error.
pub(super) fn fork_child(v: &mut dyn Vcpu) {
    v.set_reg(RDX, 1);
    v.set_syscall_carry(false);
}

/// A child as `do_clone` left it makes nixvm's own call `nr` (a number no
/// class has, taken whole: `posix_spawn`'s continuation) from `pc`, where
/// its parent's `syscall` is, its other registers its parent's.
pub(super) fn reissue(v: &mut dyn Vcpu, pc: u64, nr: u64) {
    v.settle_syscall_return();
    v.set_reg(RAX, nr);
    v.set_pc(pc);
}

/// The call `vcpu` is making becomes BSD call `nr` of `arg`: it hasn't
/// returned, and is read again.
pub(super) fn replace_call(vcpu: &mut dyn Vcpu, nr: u64, arg: u64) {
    vcpu.set_reg(RAX, CLASS_UNIX << CLASS_SHIFT | nr);
    vcpu.set_reg(RDI, arg);
}

/// Start a thread at `s` on `v` (in a system call, or a clone of a thread
/// in one): the entry's arguments as a function's, `port` the second.
pub(super) fn start_thread(s: &Start, v: &mut dyn Vcpu, port: u32) {
    v.settle_syscall_return();
    for (i, r) in s.regs.iter().enumerate() {
        v.set_reg(CALL_ARGS[i], if i == 1 { u64::from(port) } else { *r });
    }
    v.set_sp(s.sp);
    // No frame above the entry, and a clean set of flags.
    v.set_reg(RBP, 0);
    v.set_rflags(0);
    v.set_gs_base(s.tsd);
    v.set_pc(s.pc);
}

/// The CPU count and memory size an x86-64 task's commpage says, if `mem`
/// has one.
pub(super) fn host_facts(mem: &GuestMemory) -> Option<(u32, u64)> {
    let (mut n, mut size) = ([0u8; 1], [0u8; 8]);
    if !mem.high_page_read(off::NCPUS, &mut n) || !mem.high_page_read(off::MEMORY_SIZE, &mut size) {
        return None;
    }
    Some((u32::from(n[0]).max(1), u64::from_le_bytes(size)))
}

/// The value of a `sysctl` an x86-64 task is told something else for than
/// an arm64 one (`None`: the same for both).
pub(super) fn sysctl(name: &str) -> Option<Vec<u8>> {
    let int = |v: i32| Some(v.to_le_bytes().to_vec());
    let quad = |v: i64| Some(v.to_le_bytes().to_vec());
    match name {
        "hw.machine" => Some(b"x86_64\0".to_vec()),
        "hw.pagesize" => quad(crate::darwin::load::DARWIN_PAGE_X86 as i64),
        "vm.pagesize" => int(crate::darwin::load::DARWIN_PAGE_X86 as i32),
        "hw.cputype" => int(crate::darwin::macho::CPU_TYPE_X86_64 as i32 & 0x00ff_ffff),
        "sysctl.proc_cputype" => int(crate::darwin::macho::CPU_TYPE_X86_64 as i32),
        // CPU_SUBTYPE_X86_ARCH1: an x86-64 CPU that isn't told to take
        // `x86_64h` slices.
        "hw.cpusubtype" => int(4),
        "hw.cpufamily" => int(crate::darwin::commpage_x86::CPUFAMILY as i32),
        "hw.l1icachesize" | "hw.l1dcachesize" => quad(32_768),
        "hw.l2cachesize" => quad(262_144),
        "hw.optional.neon"
        | "hw.optional.AdvSIMD"
        | "hw.optional.arm64"
        | "hw.optional.armv8_crc32"
        | "hw.optional.armv8_1_atomics"
        | "hw.optional.arm.FEAT_CRC32"
        | "hw.optional.arm.FEAT_LSE" => int(0),
        _ => None,
    }
}

/// The Mach trap the task is making, if its call is one (on either
/// architecture: arm64's is a negative `w16`).
pub(super) fn mach_trap(arch: crate::abi::Arch, vcpu: &dyn Vcpu) -> Option<u64> {
    match arch {
        crate::abi::Arch::X86_64 => {
            let eax = u64::from(vcpu.syscall_nr() as u32);
            (eax >> CLASS_SHIFT == CLASS_MACH).then_some(eax & NUMBER_MASK)
        }
        crate::abi::Arch::Aarch64 => {
            let nr = vcpu.reg(16) as u32 as i32;
            (nr < 0).then(|| u64::from(nr.unsigned_abs()))
        }
    }
}

impl Kernel {
    /// Read the call an x86-64 Darwin task is making and decide what it is
    /// ([`Kernel::darwin_enter`]'s work, this CPU's way).
    pub(super) fn darwin_enter_x86(
        &self,
        cx: &mut ServiceCtx,
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Call {
        // XNU reads the call as an `int`: `eax`.
        let eax = u64::from(vcpu.syscall_nr() as u32);
        let (class, number) = if eax == super::process::SPAWN_CONTINUE {
            // nixvm's own, which a `posix_spawn` child makes ([`reissue`]).
            (CLASS_UNIX, eax)
        } else {
            (eax >> CLASS_SHIFT, eax & NUMBER_MASK)
        };
        let regs = vcpu.syscall_args();
        // The words above the stub's return address: arguments 7 and on (an
        // unreadable one reads 0, and the call that needs it fails on it).
        let sp = vcpu.sp();
        let word = |i: usize| {
            if i < 6 {
                regs[i]
            } else {
                mem.read_u64(sp + 8 + 8 * (i as u64 - 6)).unwrap_or(0)
            }
        };
        let all: [u64; 9] = std::array::from_fn(word);
        let args: [u64; 8] = std::array::from_fn(|i| all[i]);
        let mut call = if vcpu.syscall_ia32() {
            // `int $0x80` and its like: the 32-bit entries.
            self.note_unsupported("Darwin x86-64 call through a 32-bit entry", eax);
            Call::fail(crate::abi::errno::Errno::ENOSYS)
        } else {
            match class {
                // syscall(2): the number in rdi, the arguments after it.
                CLASS_UNIX if number == abi::sys::SYSCALL => {
                    let shifted = std::array::from_fn(|i| all[i + 1]);
                    self.darwin_bsd(cx, u64::from(all[0] as u32), shifted, vcpu, mem)
                }
                CLASS_UNIX => self.darwin_bsd(cx, number, args, vcpu, mem),
                CLASS_MACH => self.darwin_trap(cx, number, args, vcpu, mem),
                CLASS_MDEP => self.darwin_machdep(number, args, vcpu),
                _ => {
                    self.note_unsupported("Darwin x86-64 system call class", class);
                    Call::fail(crate::abi::errno::Errno::ENOSYS)
                }
            }
        };
        call.nr = match class {
            // As arm64 numbers them, which the trace names.
            CLASS_MACH => u64::from((number as u32).wrapping_neg()),
            CLASS_MDEP => MACHDEP | number,
            _ => number,
        };
        call.args = args;
        call
    }

    /// `kern.version`, naming the kernel build this CPU's XNU is.
    pub(super) fn darwin_kernel_version(&self, cx: &ServiceCtx) -> String {
        let version = self.darwin_versions(cx).kernel_version();
        if self.arch == crate::abi::Arch::X86_64 {
            version.replace("RELEASE_ARM64", "RELEASE_X86_64")
        } else {
            version
        }
    }

    /// A machine-dependent call (`machdep_call_table64`): the one libpthread
    /// makes, `thread_fast_set_cthread_self(self)`, which puts a thread's
    /// TSD at `gs` base. The rest of the table (the LDT calls, the
    /// hypervisor traps) isn't offered.
    fn darwin_machdep(&self, number: u64, a: [u64; 8], vcpu: &mut dyn Vcpu) -> Call {
        if number != MDEP_SET_CTHREAD_SELF {
            self.note_unsupported("Darwin x86-64 machine-dependent call", number);
            return Call::done(KERN_INVALID_ARGUMENT, Post::Raw);
        }
        // XNU takes an address that isn't canonical as none.
        let base = if a[0] < 1 << 47 { a[0] } else { 0 };
        if !vcpu.set_gs_base(base) {
            self.note_unsupported("Darwin x86-64 TSD base on this CPU backend", number);
            return Call::done(KERN_INVALID_ARGUMENT, Post::Raw);
        }
        Call::done(USER_CTHREAD, Post::Raw)
    }

    /// Keep the clock in an x86-64 Darwin task's commpage right, each time
    /// the task is back in the kernel: publish the time-stamp counter's rate
    /// the first time (KVM: the page is exact from then on, the same for
    /// every process of the VM), or, on a CPU whose counter isn't a clock,
    /// store the time it is. Nothing for a task without that commpage.
    pub(in crate::kernel) fn darwin_clock_x86(&self, vcpu: &dyn Vcpu, mem: &GuestMemory) {
        let mut scale = [0u8; 4];
        if !mem.high_page_read(off::NT_SCALE, &mut scale) || u32::from_le_bytes(scale) != 0 {
            return;
        }
        let clock = self.darwin_nanotime.get_or_init(|| {
            vcpu.vdso_calibration()
                .as_ref()
                .and_then(Nanotime::from_calibration)
        });
        if let Some(c) = clock {
            // A reader waits while the generation is 0, and starts over
            // when it changed.
            mem.high_page_write(off::NT_GENERATION, &0u32.to_le_bytes());
            mem.high_page_write(off::NT_TSC_BASE, &c.bytes());
            mem.high_page_write(off::NT_GENERATION, &2u32.to_le_bytes());
        } else {
            let now = crate::clock::now_monotonic().as_nanos() as u64;
            mem.high_page_write(off::NT_NS_BASE, &now.to_le_bytes());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn x86_values_differ_where_the_cpu_does() {
        assert_eq!(sysctl("hw.machine").unwrap(), b"x86_64\0");
        assert_eq!(sysctl("hw.pagesize").unwrap(), 4096i64.to_le_bytes());
        assert_eq!(sysctl("hw.cputype").unwrap(), 7i32.to_le_bytes());
        assert_eq!(sysctl("hw.optional.arm64").unwrap(), 0i32.to_le_bytes());
        assert_eq!(sysctl("kern.ostype"), None);
    }

    #[test]
    fn the_thread_state_lists_every_general_register_once() {
        let mut seen = THREAD_STATE;
        seen.sort_unstable();
        assert_eq!(seen, std::array::from_fn::<usize, 16, _>(|i| i));
        // Arguments: a system call's fourth is r10, a function's rcx.
        assert_eq!(SYSCALL_ARGS[3], 10);
        assert_eq!(CALL_ARGS[3], RCX);
    }
}
