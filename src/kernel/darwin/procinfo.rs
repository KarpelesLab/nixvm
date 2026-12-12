//! `proc_info`: what a process learns of itself (`libproc`'s
//! `proc_pidinfo`, `proc_pidpath`, `proc_name`; the identifiers libtrace
//! and libdispatch's firehose buffer want), and naming a thread.
//!
//! Only the calling process is answered (another one is `ESRCH`): the
//! flavours `PROC_PIDTBSDINFO`, `PROC_PIDT_SHORTBSDINFO`,
//! `PROC_PIDUNIQIDENTIFIERINFO`, `PROC_PIDPATHINFO`; and `setcontrol`'s
//! `PROC_SELFSET_THREADNAME`.

use super::{Call, Kernel, Post, ServiceCtx};
use crate::abi::arch::Sysno;
use crate::abi::errno::Errno;
use crate::darwin::abi;
use crate::vcpu::GuestMemory;

/// `PROC_INFO_CALL_PIDINFO`, `PROC_INFO_CALL_SETCONTROL`.
const CALL_PIDINFO: u64 = 2;
const CALL_SETCONTROL: u64 = 5;
/// `PROC_PIDTBSDINFO`, `PROC_PIDPATHINFO`, `PROC_PIDT_SHORTBSDINFO`,
/// `PROC_PIDUNIQIDENTIFIERINFO`.
const TBSDINFO: u64 = 3;
const PATHINFO: u64 = 11;
const SHORTBSDINFO: u64 = 13;
const UNIQIDENTIFIERINFO: u64 = 17;
/// `PROC_SELFSET_THREADNAME`.
const THREADNAME: u64 = 2;

/// `PROC_FLAG_LP64`: a 64-bit process.
const FLAG_LP64: u32 = 0x10;
/// `SRUN`.
const RUNNING: u32 = 2;

impl Kernel {
    /// `proc_info(callnum, pid, flavor, arg, buffer, buffersize)`.
    pub(super) fn darwin_proc_info(
        &self,
        cx: &mut ServiceCtx,
        a: [u64; 8],
        mem: &mut GuestMemory,
    ) -> Call {
        let (call, pid, flavor, buf, size) = (a[0], a[1] as i32, a[2], a[4], a[5]);
        if call == CALL_SETCONTROL {
            if flavor == THREADNAME {
                return Call::linux(Sysno::Prctl, [15, buf, 0, 0, 0, 0], Post::Bsd);
            }
            return Call::fail(Errno::EINVAL);
        }
        if call != CALL_PIDINFO {
            self.note_unsupported("Darwin proc_info call", call);
            return Call::fail(Errno::EOPNOTSUPP);
        }
        let me = abi::pid_from_linux(i64::from(cx.cur.tgid)) as i32;
        if pid != me && pid != 0 {
            return Call::fail(Errno::ESRCH);
        }
        let info = &cx.cur;
        let comm = {
            let base = info.exe.rsplit('/').next().unwrap_or_default();
            let mut c = [0u8; 16];
            let n = base.len().min(15);
            c[..n].copy_from_slice(&base.as_bytes()[..n]);
            c
        };
        let ppid = abi::pid_from_linux(i64::from(info.ppid)).max(1) as u32;
        let pgid = abi::pid_from_linux(i64::from(crate::kernel::pgid_of(info))) as u32;
        let c = &info.creds;
        let out: Vec<u8> = match flavor {
            TBSDINFO => {
                let mut b = Vec::with_capacity(136);
                for w in [
                    FLAG_LP64, RUNNING, 0, me as u32, ppid, c.euid, c.egid, c.ruid, c.rgid, c.suid,
                    c.sgid, 0,
                ] {
                    b.extend_from_slice(&w.to_le_bytes());
                }
                b.extend_from_slice(&comm);
                let mut name = [0u8; 32];
                name[..16].copy_from_slice(&comm);
                b.extend_from_slice(&name);
                for w in [info.fds.len() as u32, pgid, 0, u32::MAX, 0, 0] {
                    b.extend_from_slice(&w.to_le_bytes());
                }
                b.extend_from_slice(&[0; 16]); // start time
                b
            }
            SHORTBSDINFO => {
                let mut b = Vec::with_capacity(64);
                for w in [me as u32, ppid, pgid, RUNNING] {
                    b.extend_from_slice(&w.to_le_bytes());
                }
                b.extend_from_slice(&comm);
                for w in [FLAG_LP64, c.euid, c.egid, c.ruid, c.rgid, c.suid, c.sgid, 0] {
                    b.extend_from_slice(&w.to_le_bytes());
                }
                b
            }
            UNIQIDENTIFIERINFO => {
                // p_uuid (the program's: none known), p_uniqueid,
                // p_puniqueid, p_idversion, p_orig_ppidversion, reserved.
                let mut b = vec![0u8; 16];
                b.extend_from_slice(&info.serial.to_le_bytes());
                b.extend_from_slice(&u64::from(ppid).to_le_bytes());
                b.extend_from_slice(&(me as u32).to_le_bytes());
                b.extend_from_slice(&ppid.to_le_bytes());
                b.extend_from_slice(&[0; 16]);
                b
            }
            PATHINFO => {
                let mut b = info.exe.clone().into_bytes();
                b.push(0);
                b
            }
            other => {
                self.note_unsupported("Darwin proc_info flavor", other);
                return Call::fail(Errno::EOPNOTSUPP);
            }
        };
        if (size as usize) < out.len() && flavor != PATHINFO {
            return Call::fail(Errno::ENOMEM);
        }
        let n = out.len().min(size as usize);
        if mem.write(buf, &out[..n]).is_err() {
            return Call::fail(Errno::EFAULT);
        }
        Call::done(n as i64, Post::Bsd)
    }
}
