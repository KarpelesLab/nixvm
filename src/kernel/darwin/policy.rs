//! `process_policy`: the resource and importance policies of a process or
//! a thread. Its argument checks are XNU's, and so is every answer that
//! needs none of the machinery behind it: the policies XNU itself no
//! longer serves (`ENOTSUP`), a CPU usage limit read back (there is none)
//! or cleared, the marks that change nothing a VM has (importance to
//! donate, one thread per core, CPU security mitigations). Setting a CPU
//! usage limit, which nothing here would enforce, and holding an
//! importance assertion are refused and recorded as unsupported.

use super::{Call, Kernel, Post, ServiceCtx};
use crate::abi::errno::Errno;
use crate::vcpu::GuestMemory;

/// `PROC_POLICY_SCOPE_PROCESS`, `_THREAD`.
const SCOPE_PROCESS: u32 = 1;
const SCOPE_THREAD: u32 = 2;
/// `PROC_POLICY_ACTION_*`.
const APPLY: u32 = 1;
const RESTORE: u32 = 2;
const ENABLE: u32 = 5;
const SET: u32 = 10;
const GET: u32 = 11;
/// The policies: `PROC_POLICY_BACKGROUND`, `_HARDWARE_ACCESS`,
/// `_RESOURCE_STARVATION`, `_RESOURCE_USAGE`, `_APPTYPE`, `_BOOST`,
/// `_NO_SMT`, `_TECS`.
const BACKGROUND: u32 = 1;
const HARDWARE_ACCESS: u32 = 2;
const RESOURCE_STARVATION: u32 = 3;
const RESOURCE_USAGE: u32 = 4;
const APPTYPE: u32 = 6;
const BOOST: u32 = 7;
const NO_SMT: u32 = 8;
const TECS: u32 = 9;
/// `PROC_POLICY_RUSAGE_CPU`, among the resource usage subtypes 0 to 6.
const RUSAGE_CPU: u32 = 3;
/// `PROC_POLICY_IOS_DONATEIMP`, `_HOLDIMP`, `_DROPIMP`.
const DONATEIMP: u32 = 6;
const HOLDIMP: u32 = 7;
const DROPIMP: u32 = 8;
/// `PROC_POLICY_IMP_IMPORTANT`, `_DONATION`.
#[cfg(test)]
const IMP_IMPORTANT: u32 = 1;
const IMP_DONATION: u32 = 3;

/// What a request is answered with.
#[derive(Debug, PartialEq, Eq)]
enum Answer {
    Done,
    /// A `proc_policy_cpuusage_attr_t` of no limit goes to `attrp`.
    NoCpuLimit,
    Fail(Errno),
    /// Refused for want of the machinery, and recorded.
    Unsupported,
}

/// Whose policy is asked about: the caller's own process's, with the
/// calling thread named or another, or another process's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Target {
    OwnThread,
    Own,
    Other,
}

/// Who asks of whom.
#[derive(Debug, Clone, Copy)]
struct Who {
    target: Target,
    root: bool,
    /// The machine has two threads to a core somewhere (no VM does), and
    /// its kernel was built to keep some tasks off them (x86-64's).
    smt: bool,
}

/// `process_policy(scope, action, policy, subtype)` on a process there
/// is, as macOS's XNU answers it.
fn decide(scope: u32, action: u32, policy: u32, subtype: u32, who: Who) -> Answer {
    use Answer::{Done, Fail, NoCpuLimit, Unsupported};
    let own = who.target != Target::Other;
    if policy != RESOURCE_STARVATION && policy != APPTYPE && !who.root && !own {
        return Fail(Errno::EPERM);
    }
    let own_scope = match scope {
        SCOPE_PROCESS => own,
        _ => who.target == Target::OwnThread,
    };
    match policy {
        BACKGROUND | HARDWARE_ACCESS => Fail(Errno::EOPNOTSUPP),
        // What a process that ran the machine out of memory is told to do
        // can be reset by root: none is ever told anything here.
        RESOURCE_STARVATION => match (subtype, action) {
            (0 | 1, RESTORE) if who.root => Done,
            (0 | 1, RESTORE) => Fail(Errno::EPERM),
            _ => Fail(Errno::EINVAL),
        },
        RESOURCE_USAGE => match (subtype, action) {
            (0..=2 | 4..=6, _) => Fail(Errno::EOPNOTSUPP),
            (RUSAGE_CPU, APPLY | RESTORE) if !own => Fail(Errno::EPERM),
            (RUSAGE_CPU, GET) => NoCpuLimit,
            (RUSAGE_CPU, RESTORE) => Done,
            (RUSAGE_CPU, APPLY | SET | ENABLE) => Unsupported,
            _ => Fail(Errno::EINVAL),
        },
        APPTYPE => match subtype {
            _ if scope != SCOPE_PROCESS => Fail(Errno::EINVAL),
            DONATEIMP | HOLDIMP | DROPIMP if action != ENABLE || !own => Fail(Errno::EINVAL),
            // Its importance is the process's to give to those it sends
            // messages to: nothing has any here.
            DONATEIMP => Done,
            HOLDIMP | DROPIMP => Unsupported,
            _ => Fail(Errno::EINVAL),
        },
        BOOST => match (subtype, action) {
            _ if scope != SCOPE_PROCESS || !own => Fail(Errno::EINVAL),
            (IMP_DONATION, SET) => Done,
            // (`IMP_IMPORTANT` among them: no process here is one that
            // receives importance.)
            _ => Fail(Errno::EINVAL),
        },
        // An arm64 kernel has no such scheduler, and takes anything.
        NO_SMT if !who.smt => Done,
        NO_SMT | TECS => match action {
            APPLY if own_scope => Done,
            _ => Fail(Errno::EINVAL),
        },
        _ => Fail(Errno::EINVAL),
    }
}

impl Kernel {
    /// `process_policy(scope, action, policy, policy_subtype, attrp,
    /// target_pid, target_threadid)`.
    pub(super) fn darwin_process_policy(
        &self,
        cx: &ServiceCtx,
        a: [u64; 8],
        mem: &mut GuestMemory,
    ) -> Call {
        let [scope, action, policy, subtype] = [a[0], a[1], a[2], a[3]].map(|v| v as u32);
        if scope != SCOPE_PROCESS && scope != SCOPE_THREAD {
            return Call::fail(Errno::EINVAL);
        }
        let me = self.darwin_pid(cx, cx.cur.tgid);
        let pid = a[5] as i32;
        let own = pid == 0 || pid == me;
        if !own && self.darwin_proc(cx, pid, mem).is_none() {
            return Call::fail(Errno::ESRCH);
        }
        let target = match own {
            true if a[6] == self.visible_pid(cx, cx.cur.pid) as u64 => Target::OwnThread,
            true => Target::Own,
            false => Target::Other,
        };
        let who = Who {
            target,
            root: cx.cur.creds.euid == 0,
            smt: self.arch == crate::abi::Arch::X86_64,
        };
        match decide(scope, action, policy, subtype, who) {
            Answer::Done => Call::done(0, Post::Bsd),
            // No action, no percentage, no interval, no deadline.
            Answer::NoCpuLimit => match mem.write(a[4], &[0; 24]) {
                Ok(()) => Call::done(0, Post::Bsd),
                Err(_) => Call::fail(Errno::EFAULT),
            },
            Answer::Fail(e) => Call::fail(e),
            Answer::Unsupported => {
                let what = u64::from(policy) << 16 | u64::from(subtype) << 8 | u64::from(action);
                self.note_unsupported("Darwin process_policy", what);
                Call::fail(Errno::EOPNOTSUPP)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_policy_is_answered_as_xnu_answers_it() {
        use Answer::{Done, Fail, NoCpuLimit, Unsupported};
        let me = Who {
            target: Target::OwnThread,
            root: false,
            smt: false,
        };
        let other = Who {
            target: Target::Other,
            ..me
        };
        let root = Who {
            root: true,
            ..other
        };
        let p = SCOPE_PROCESS;
        // Another's policies are root's to touch.
        assert_eq!(
            decide(p, GET, RESOURCE_USAGE, RUSAGE_CPU, other),
            Fail(Errno::EPERM)
        );
        assert_eq!(decide(p, GET, RESOURCE_USAGE, RUSAGE_CPU, root), NoCpuLimit);
        assert_eq!(decide(p, GET, RESOURCE_USAGE, RUSAGE_CPU, me), NoCpuLimit);
        // A limit is the process's own to set or clear, root or not; and
        // there is nothing here to hold a process to one.
        assert_eq!(decide(p, RESTORE, RESOURCE_USAGE, RUSAGE_CPU, me), Done);
        assert_eq!(
            decide(p, APPLY, RESOURCE_USAGE, RUSAGE_CPU, root),
            Fail(Errno::EPERM)
        );
        assert_eq!(decide(p, SET, RESOURCE_USAGE, RUSAGE_CPU, me), Unsupported);
        assert_eq!(
            decide(p, 13, RESOURCE_USAGE, RUSAGE_CPU, me),
            Fail(Errno::EINVAL)
        );
        assert_eq!(
            decide(p, GET, RESOURCE_USAGE, 4, me),
            Fail(Errno::EOPNOTSUPP)
        );
        assert_eq!(decide(p, GET, RESOURCE_USAGE, 7, me), Fail(Errno::EINVAL));
        // What XNU no longer serves.
        assert_eq!(decide(p, APPLY, BACKGROUND, 0, me), Fail(Errno::EOPNOTSUPP));
        assert_eq!(
            decide(p, APPLY, HARDWARE_ACCESS, 0, me),
            Fail(Errno::EOPNOTSUPP)
        );
        assert_eq!(
            decide(p, RESTORE, RESOURCE_STARVATION, 1, other),
            Fail(Errno::EPERM)
        );
        assert_eq!(decide(p, RESTORE, RESOURCE_STARVATION, 1, root), Done);
        assert_eq!(
            decide(p, APPLY, RESOURCE_STARVATION, 1, root),
            Fail(Errno::EINVAL)
        );
        // Importance: given, never received.
        assert_eq!(decide(p, ENABLE, APPTYPE, DONATEIMP, me), Done);
        assert_eq!(
            decide(p, ENABLE, APPTYPE, DONATEIMP, other),
            Fail(Errno::EINVAL)
        );
        assert_eq!(decide(p, ENABLE, APPTYPE, HOLDIMP, me), Unsupported);
        assert_eq!(decide(p, SET, BOOST, IMP_DONATION, me), Done);
        assert_eq!(decide(p, 14, BOOST, IMP_IMPORTANT, me), Fail(Errno::EINVAL));
        // The calling thread's, or the process's own.
        let x86 = Who { smt: true, ..me };
        assert_eq!(decide(SCOPE_THREAD, APPLY, TECS, 0, me), Done);
        assert_eq!(
            decide(
                SCOPE_THREAD,
                APPLY,
                TECS,
                0,
                Who {
                    target: Target::Own,
                    ..me
                }
            ),
            Fail(Errno::EINVAL)
        );
        assert_eq!(decide(p, RESTORE, NO_SMT, 0, me), Done);
        assert_eq!(decide(p, RESTORE, NO_SMT, 0, x86), Fail(Errno::EINVAL));
        assert_eq!(decide(p, APPLY, NO_SMT, 0, x86), Done);
        assert_eq!(decide(p, APPLY, 12, 0, me), Fail(Errno::EINVAL));
    }
}
