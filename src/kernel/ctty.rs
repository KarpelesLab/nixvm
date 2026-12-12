//! Controlling terminals and job control, as Linux keeps them
//! (`drivers/tty/tty_jobctrl.c`).
//!
//! A session has at most one controlling terminal, and a terminal belongs to
//! at most one session: the pty records the session it controls
//! ([`super::pty::Ptys::session`]), and a session's terminal is the pty that
//! names it — or, for the boot session, the console when the VM has one
//! (the CLI's host terminal, an interactive embedder's).
//!
//! * A session leader without a terminal that opens a pty slave without
//!   `O_NOCTTY` acquires it (what xterm's child does after `setsid`), as does
//!   `TIOCSCTTY` (`login_tty`); either makes the leader's group the
//!   foreground one. `TIOCNOTTY` and the leader's exit give it up, sending
//!   the foreground group `SIGHUP`.
//! * `/dev/tty` opens the caller's session's terminal (`ENXIO` without one).
//! * Job control: a background group that reads its terminal is sent
//!   `SIGTTIN` (`EIO` if it ignores or blocks it, or is orphaned); one that
//!   writes it with `TOSTOP` set, or changes its settings or foreground
//!   group, `SIGTTOU` (allowed if it ignores or blocks it). The call
//!   waits, and runs again once the group is continued.

use super::pty::Ptys;
use super::{Kernel, ProcInfo, QueuedSig, RunState, ServiceCtx, Shared, err, pgid_of};
use crate::abi::errno::Errno;

/// The session the VM's first task starts (and every task that never called
/// `setsid` stays) in: the one the console, if any, controls.
const BOOT_SID: i32 = 1;

pub(super) const SIGHUP: u64 = 1;
pub(super) const SIGCONT: u64 = 18;
pub(super) const SIGTTIN: u64 = 21;
pub(super) const SIGTTOU: u64 = 22;

/// `SI_KERNEL`: a signal the kernel itself sends.
const SI_KERNEL: i32 = 0x80;

/// A task's session id (`0` stored means its own pid).
pub(super) fn sid_of(p: &ProcInfo) -> i32 {
    if p.sid == 0 { p.pid } else { p.sid }
}

/// Whether the task's process leads its session.
fn leads_session(p: &ProcInfo) -> bool {
    sid_of(p) == p.tgid
}

/// A session's controlling terminal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Ctty {
    None,
    /// The console (`/dev/tty` is [`super::Fd::Tty`]).
    Console,
    /// Pty `n` (`/dev/tty` is its slave).
    Pty(usize),
}

impl Kernel {
    /// The controlling terminal of `p`'s session, with the pty table held.
    pub(super) fn ctty_in(&self, ptys: &Ptys, p: &ProcInfo) -> Ctty {
        let sid = sid_of(p);
        if sid == BOOT_SID && (self.interactive || self.host_tty) {
            return Ctty::Console;
        }
        ptys.ctty_of(sid).map_or(Ctty::None, Ctty::Pty)
    }

    /// Opening pty slave `n` with `flags` (`tty_open`): a session leader
    /// without a terminal, not saying `O_NOCTTY`, takes a free one.
    pub(super) fn tty_open_acquire(&self, ptys: &mut Ptys, p: &ProcInfo, n: usize, flags: u64) {
        const O_NOCTTY: u64 = 0o400;
        if flags & O_NOCTTY == 0
            && leads_session(p)
            && self.ctty_in(ptys, p) == Ctty::None
            && ptys.session(n) == 0
        {
            ptys.set_ctty(n, sid_of(p), pgid_of(p));
        }
    }

    /// `TIOCSCTTY` on an end of pty `n` (`tiocsctty`): it becomes the
    /// caller's session's terminal, its group the foreground one. Only a
    /// session leader without another terminal may, and only of a terminal
    /// no other session has — unless `arg` is 1 and it holds
    /// `CAP_SYS_ADMIN`, which takes it from that session.
    pub(super) fn tiocsctty(&self, cx: &ServiceCtx, n: usize, arg: u64) -> i64 {
        let mut ptys = self.ptys.lock().unwrap();
        let sid = sid_of(&cx.cur);
        let leader = leads_session(&cx.cur);
        if leader && ptys.session(n) == sid {
            return 0;
        }
        if !leader || self.ctty_in(&ptys, &cx.cur) != Ctty::None {
            return err(Errno::EPERM);
        }
        if ptys.session(n) != 0 && !(arg == 1 && Self::capable(cx, super::caps::CAP_SYS_ADMIN)) {
            return err(Errno::EPERM);
        }
        ptys.set_ctty(n, sid, pgid_of(&cx.cur));
        0
    }

    /// `TIOCNOTTY` on pty `n`: `ENOTTY` unless it's the caller's terminal.
    /// The session leader gives it up for the whole session, its
    /// foreground group hung up (`SIGHUP`, `SIGCONT`); anyone else just
    /// stops using it (which nixvm, keeping terminals per session, doesn't
    /// track).
    pub(super) fn tiocnotty(&self, sh: &mut Shared, cx: &mut ServiceCtx, n: usize) -> i64 {
        let fg = {
            let mut ptys = self.ptys.lock().unwrap();
            if self.ctty_in(&ptys, &cx.cur) != Ctty::Pty(n) {
                return err(Errno::ENOTTY);
            }
            if !leads_session(&cx.cur) {
                return 0;
            }
            let fg = ptys.fg_pgrp(n);
            ptys.set_ctty(n, 0, 0);
            fg
        };
        if fg > 0 {
            self.kernel_signal_pgrp(sh, cx, fg, SIGHUP);
            self.kernel_signal_pgrp(sh, cx, fg, SIGCONT);
        }
        0
    }

    /// `TIOCGPGRP`/`TIOCGSID` on pty `n`: through the slave only for the
    /// caller's own terminal (`ENOTTY` otherwise); the master always.
    /// `sid` asks for the session instead of the foreground group.
    pub(super) fn tty_get_owner(&self, cx: &ServiceCtx, n: usize, master: bool, sid: bool) -> i64 {
        let ptys = self.ptys.lock().unwrap();
        if !master && self.ctty_in(&ptys, &cx.cur) != Ctty::Pty(n) {
            return err(Errno::ENOTTY);
        }
        if sid {
            match ptys.session(n) {
                0 => err(Errno::ENOTTY),
                s => i64::from(s),
            }
        } else {
            i64::from(ptys.fg_pgrp(n))
        }
    }

    /// `TIOCSPGRP` (`tcsetpgrp`) on pty `n`: the caller's own terminal only
    /// (`ENOTTY`), a group of its session (`EPERM`; `ESRCH` if there's no
    /// such group). Subject to job control first (`SIGTTOU`).
    pub(super) fn tiocspgrp(
        &self,
        sh: &mut Shared,
        cx: &mut ServiceCtx,
        n: usize,
        pgrp: i32,
    ) -> i64 {
        if let Some(r) = self.tty_check_change(sh, cx, n, SIGTTOU) {
            return r;
        }
        let sid = sid_of(&cx.cur);
        {
            let ptys = self.ptys.lock().unwrap();
            if self.ctty_in(&ptys, &cx.cur) != Ctty::Pty(n) || ptys.session(n) != sid {
                return err(Errno::ENOTTY);
            }
        }
        if pgrp < 0 {
            return err(Errno::EINVAL);
        }
        let members = std::iter::once(&cx.cur)
            .chain(sh.procs.iter().flatten().map(|s| &s.info))
            .filter(|p| pgid_of(p) == pgrp && !matches!(p.run, RunState::Zombie(_)));
        let mut found = false;
        for p in members {
            if sid_of(p) != sid {
                return err(Errno::EPERM);
            }
            found = true;
        }
        if !found {
            return err(Errno::ESRCH);
        }
        self.ptys.lock().unwrap().set_fg_pgrp(n, pgrp);
        0
    }

    /// Job control (`__tty_check_change`): may the caller use pty `n` this
    /// way? `None` if so — it's not the caller's terminal, there's no
    /// foreground group, the caller is in it, or (`SIGTTOU`) it ignores or
    /// blocks the signal. Otherwise what the call returns: `EIO` for an
    /// ignored `SIGTTIN` or an orphaned group, else the signal goes to the
    /// caller's group and the call waits (to run again once continued, or
    /// to be interrupted by a handler).
    pub(super) fn tty_check_change(
        &self,
        sh: &mut Shared,
        cx: &mut ServiceCtx,
        n: usize,
        sig: u64,
    ) -> Option<i64> {
        if !self.tty_background(cx, n) {
            return None;
        }
        const SIG_IGN: u64 = 1;
        let ignored = cx.cur.blocked & (1 << (sig - 1)) != 0
            || cx.cur.handlers.get(sig as usize).handler == SIG_IGN;
        if ignored {
            return (sig == SIGTTIN).then(|| err(Errno::EIO));
        }
        let pgrp = pgid_of(&cx.cur);
        if pgrp_orphaned(sh, cx, pgrp) {
            return Some(err(Errno::EIO));
        }
        self.kernel_signal_pgrp(sh, cx, pgrp, sig);
        cx.block = true;
        Some(0)
    }

    /// [`Self::tty_check_change`] for a read or write, which don't hold
    /// `sh`: taken only for a background group's use.
    pub(super) fn tty_check_io(&self, cx: &mut ServiceCtx, n: usize, sig: u64) -> Option<i64> {
        if !self.tty_background(cx, n) {
            return None;
        }
        let mut sh = self.shared.lock().unwrap();
        self.tty_check_change(&mut sh, cx, n, sig)
    }

    /// Whether pty `n` is the caller's terminal with another group in the
    /// foreground.
    fn tty_background(&self, cx: &ServiceCtx, n: usize) -> bool {
        let fg = {
            let ptys = self.ptys.lock().unwrap();
            if self.ctty_in(&ptys, &cx.cur) != Ctty::Pty(n) {
                return false;
            }
            ptys.fg_pgrp(n)
        };
        fg != 0 && fg != pgid_of(&cx.cur)
    }

    /// Whether a write to pty `n`'s slave is subject to job control:
    /// `TOSTOP` is set.
    pub(super) fn tty_write_check(&self, cx: &mut ServiceCtx, n: usize) -> Option<i64> {
        if !self.ptys.lock().unwrap().tostop(n) {
            return None;
        }
        self.tty_check_io(cx, n, SIGTTOU)
    }

    /// A session leader's process exits (`disassociate_ctty(1)`): its
    /// terminal's foreground group is sent `SIGHUP`, and the terminal is
    /// free for another session.
    pub(super) fn session_leader_exit(&self, sh: &mut Shared, cx: &mut ServiceCtx) {
        if !leads_session(&cx.cur) {
            return;
        }
        let fg = {
            let mut ptys = self.ptys.lock().unwrap();
            let Some(n) = ptys.ctty_of(sid_of(&cx.cur)) else {
                return;
            };
            let fg = ptys.fg_pgrp(n);
            ptys.set_ctty(n, 0, 0);
            fg
        };
        if fg > 0 {
            self.kernel_signal_pgrp(sh, cx, fg, SIGHUP);
        }
    }

    /// Send `sig` to process group `pgrp` from the kernel (`SI_KERNEL`):
    /// as `kill(-pgrp, sig)`, stops and continues included.
    pub(super) fn kernel_signal_pgrp(
        &self,
        sh: &mut Shared,
        cx: &mut ServiceCtx,
        pgrp: i32,
        sig: u64,
    ) {
        let info = QueuedSig {
            code: SI_KERNEL,
            errno: 0,
            pid: 0,
            uid: 0,
            value: 0,
        };
        let _ = self.post_signal(sh, cx, -i64::from(pgrp), sig, info);
    }
}

/// Whether process group `pgrp` is orphaned (`will_become_orphaned_pgrp`):
/// no member has a parent in another group of the same session (a parent
/// that is init doesn't count). Job control can't continue such a group,
/// so it isn't stopped.
fn pgrp_orphaned(sh: &Shared, cx: &ServiceCtx, pgrp: i32) -> bool {
    let all = || std::iter::once(&cx.cur).chain(sh.procs.iter().flatten().map(|s| &s.info));
    for p in all() {
        if pgid_of(p) != pgrp || matches!(p.run, RunState::Zombie(_)) || p.ppid <= 1 {
            continue;
        }
        let Some(parent) = all().find(|q| q.pid == p.ppid) else {
            continue;
        };
        if pgid_of(parent) != pgrp && sid_of(parent) == sid_of(p) {
            return false;
        }
    }
    true
}
