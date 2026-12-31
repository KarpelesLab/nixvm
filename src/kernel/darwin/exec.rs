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
                let path = Self::under_root(&cx.cur.root.get(), name);
                Some(
                    self.read_file(vfs, &path)
                        .ok_or(-i64::from(Errno::ENOENT.0))?,
                )
            }
            None => None,
        };
        Ok(DarwinExec { dyld, accept })
    }

    /// Load the program into `mem` (just reset): its image, and the pointer
    /// authentication it wants ([`crate::darwin::keys_for`]). An error is
    /// past the point of no return: the task dies.
    pub(in crate::kernel) fn darwin_exec_load(
        &self,
        mem: &mut GuestMemory,
        file: &[u8],
        prep: &DarwinExec,
        path: &str,
        spec: &ProcessSpec,
    ) -> Result<(LoadedImage, Option<crate::vcpu::PauthKeys>), load::LoadError> {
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
        // (An x86-64 program reads its CPU from the commpage.)
        load::set_commpage_cpu(mem, &self.cpu_features, ncpus);
        Ok((l.image, crate::darwin::keys_for(l.cpu, l.dyld_cpu)))
    }

    /// After the vcpu was reset for the new program: a Darwin task's state
    /// (a new port name space) and the keys it wants (or none); for any
    /// other program, none. Whether the vcpu took the keys.
    // `None`: not a Darwin program; `Some(keys)`: one, with the pointer
    // authentication it wants (or none).
    #[allow(clippy::option_option)]
    pub(in crate::kernel) fn darwin_exec_finish(
        sh: &mut crate::kernel::Shared,
        cx: &mut ServiceCtx,
        darwin: Option<Option<crate::vcpu::PauthKeys>>,
        vcpu: &mut dyn Vcpu,
    ) -> bool {
        // A `posix_spawn` child got this far: its caller goes on.
        let mut kept = None;
        if let Some(old) = cx.cur.darwin.as_mut() {
            super::process::spawn_exec_done(sh, old);
            kept = Some((
                std::sync::Arc::clone(&old.watch),
                std::sync::Arc::clone(&old.ports),
                old.born,
                old.exc_proc.lock().unwrap().forked(),
            ));
            // The old image's port names go (XNU's exec makes a new task):
            // its rights are released now.
            old.thread_exited();
            old.kport.destroy_receive();
            old.space.lock().unwrap().destroy();
            // EVFILT_PROC's NOTE_EXEC.
            old.watch.note(true);
        }
        Kernel::darwin_flush_wakes_locked(sh);
        match darwin {
            None => {
                cx.cur.darwin = None;
                true
            }
            Some(keys) => {
                let mut task = Task::new(cx.cur.tgid, cx.cur.pid);
                // Watchers of the process go on watching it; its special
                // and registered ports stay.
                // It is as old as it was, and its exceptions are told to
                // whom they were (its threads' own handlers went with the
                // old image's threads).
                if let Some((w, p, born, exc)) = kept {
                    task.watch = w;
                    task.ports = p;
                    task.born = born;
                    task.exc_proc = std::sync::Arc::new(std::sync::Mutex::new(exc));
                }
                cx.cur.darwin = Some(Box::new(task));
                keys.is_none() || vcpu.set_pauth(keys)
            }
        }
    }
}
