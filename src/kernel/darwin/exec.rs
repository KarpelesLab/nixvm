//! `execve` of a Mach-O program: what XNU's `exec_mach_imgact` does, on
//! the kernel's exec path (`Kernel::exec_image`) — the checks before the
//! point of no return, then the load and a new Darwin task state after it.

use super::{Kernel, ServiceCtx, Task};
use crate::abi::errno::Errno;
use crate::darwin::{load, macho};
use crate::fs::MountTable;
use crate::loader::{LoadedImage, ProcessSpec};
use crate::vcpu::{GuestMemory, Vcpu};

/// A Mach-O program found good to exec: what loading it needs.
pub(in crate::kernel) struct DarwinExec {
    /// Its dynamic linker's file, if it names one.
    dyld: Option<Vec<u8>>,
    /// The slices this CPU may run, best first.
    accept: &'static [macho::Cpu],
}

impl Kernel {
    /// Check Mach-O `file` before the caller's image is torn down: a slice
    /// this vcpu runs, an executable, its dynamic linker readable.
    pub(in crate::kernel) fn darwin_exec_prepare(
        &self,
        vfs: &mut MountTable,
        cx: &ServiceCtx,
        file: &[u8],
        vcpu: &dyn Vcpu,
    ) -> Result<DarwinExec, i64> {
        let enoexec = -i64::from(Errno::ENOEXEC.0);
        let arch = load::arch_of(file).ok_or(enoexec)?;
        if arch != self.arch {
            return Err(enoexec);
        }
        let accept = load::accepted(arch, vcpu.pauth_capable());
        let exe = macho::select(file, accept)
            .and_then(|s| macho::MachO::parse(s.data))
            .map_err(|_| enoexec)?;
        let dyld = match &exe.dylinker {
            Some(name) => {
                let path = Self::under_root(&cx.cur.root, name);
                Some(
                    self.read_file(vfs, &path)
                        .ok_or(-i64::from(Errno::ENOENT.0))?,
                )
            }
            None => None,
        };
        Ok(DarwinExec { dyld, accept })
    }

    /// Load the program into `mem` (just reset): its image, and whether it
    /// is arm64e. An error is past the point of no return: the task dies.
    pub(in crate::kernel) fn darwin_exec_load(
        &self,
        mem: &mut GuestMemory,
        file: &[u8],
        prep: &DarwinExec,
        path: &str,
        spec: &ProcessSpec,
    ) -> Result<(LoadedImage, bool), load::LoadError> {
        let ncpus = u32::try_from(self.resources.cpus()).unwrap_or(1);
        let l = load::load(
            mem,
            file,
            prep.dyld.as_deref(),
            prep.accept,
            path,
            spec,
            ncpus,
        )?;
        Ok((l.image, l.cpu == macho::Cpu::Arm64e))
    }

    /// After the vcpu was reset for the new program: a Darwin task's state
    /// (a new port name space) and, for arm64e, a new process's keys; for
    /// any other program, none. Whether the vcpu took the keys.
    pub(in crate::kernel) fn darwin_exec_finish(
        cx: &mut ServiceCtx,
        darwin: Option<bool>,
        vcpu: &mut dyn Vcpu,
    ) -> bool {
        match darwin {
            None => {
                cx.cur.darwin = None;
                true
            }
            Some(arm64e) => {
                cx.cur.darwin = Some(Box::new(Task::new(cx.cur.tgid, cx.cur.pid)));
                !arm64e || vcpu.set_pauth(Some(crate::darwin::process_keys()))
            }
        }
    }
}
