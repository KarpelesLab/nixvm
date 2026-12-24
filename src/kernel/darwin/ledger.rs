//! `ledger(cmd, arg1, arg2, arg3)`: a task's resource ledger, the table of
//! named counters XNU keeps for each task, read by the tools that report a
//! process's memory (`heap`, `leaks`, `vmmap`, `footprint`).
//!
//! XNU's ledger has some sixty entries; this one has the few the VM counts
//! for a task ([`ENTRIES`]), and a tool finds the entry it wants by the
//! name in the template, not by a place in it. The numbers are those
//! `proc_info` and `task_info` tell: the CPU time the process has used, and
//! what is resident of its mappings, which is its internal memory and its
//! footprint (nothing here is compressed, wired, purgeable or a device's).

use super::{Call, Kernel, Post, ServiceCtx};
use crate::abi::errno::Errno;
use crate::vcpu::GuestMemory;

/// `LEDGER_INFO(pid, struct ledger_info *)`: the ledger's name, its number
/// and how many entries it has.
const INFO: u64 = 0;
/// `LEDGER_ENTRY_INFO(pid, struct ledger_entry_info *, int *count)`: the
/// entries, as many as `count` has room for; `count` is set to how many.
const ENTRY_INFO: u64 = 1;
/// `LEDGER_TEMPLATE_INFO(struct ledger_template_info *, int *count)`: each
/// entry's name, group and unit, likewise.
const TEMPLATE_INFO: u64 = 2;
/// `LEDGER_ENTRY_INFO_V2`: the entries with their lifetime maximum.
const ENTRY_INFO_V2: u64 = 4;

/// `LEDGER_NAME_MAX`.
const NAME: usize = 32;
/// `LEDGER_LIMIT_INFINITY`: an entry nothing limits.
const NO_LIMIT: u64 = u64::MAX >> 1;
/// `sizeof(struct ledger_entry_info)`: balance, credit, debit, limit,
/// refill period, last refill.
const ENTRY_LEN: usize = 48;
/// `sizeof(struct ledger_entry_info_v2)`: the same, the lifetime maximum
/// and four reserved words.
const ENTRY_V2_LEN: usize = 88;

/// What an entry counts.
#[derive(Clone, Copy)]
enum What {
    Cpu,
    Resident,
    Nothing,
}

/// The template: name, group, unit (XNU's for each) and what is told.
const ENTRIES: [(&str, &str, &str, What); 6] = [
    ("cpu_time", "sched", "ns", What::Cpu),
    ("phys_mem", "physmem", "bytes", What::Resident),
    ("wired_mem", "physmem", "bytes", What::Nothing),
    ("internal", "physmem", "bytes", What::Resident),
    ("phys_footprint", "physmem", "bytes", What::Resident),
    ("internal_compressed", "physmem", "bytes", What::Nothing),
];

/// `name` in a field of [`NAME`] bytes.
fn field(name: &str) -> [u8; NAME] {
    let mut f = [0; NAME];
    f[..name.len()].copy_from_slice(name.as_bytes());
    f
}

impl Kernel {
    /// `ledger(cmd, arg1, arg2, arg3)`.
    pub(super) fn darwin_ledger(
        &self,
        cx: &ServiceCtx,
        a: [u64; 8],
        mem: &mut GuestMemory,
    ) -> Call {
        let cmd = a[0] & 0xffff_ffff;
        // How many entries the caller has room for.
        let room = |mem: &GuestMemory, at: u64| -> Result<usize, Errno> {
            let mut b = [0; 4];
            mem.read(at, &mut b).map_err(|_| Errno::EFAULT)?;
            let n = i32::from_le_bytes(b);
            usize::try_from(n).map_err(|_| Errno::EINVAL)
        };
        let told = |mem: &mut GuestMemory, buf: u64, out: &[u8], count_at: u64, n: usize| {
            if mem.write(buf, out).is_err()
                || mem.write(count_at, &(n as u32).to_le_bytes()).is_err()
            {
                return Call::fail(Errno::EFAULT);
            }
            Call::done(0, Post::Bsd)
        };
        if cmd == TEMPLATE_INFO {
            let n = match room(mem, a[2]) {
                Ok(n) => n.min(ENTRIES.len()),
                Err(e) => return Call::fail(e),
            };
            let mut out = Vec::with_capacity(n * 3 * NAME);
            for (name, group, units, _) in &ENTRIES[..n] {
                for f in [name, group, units] {
                    out.extend_from_slice(&field(f));
                }
            }
            return told(mem, a[1], &out, a[2], n);
        }
        if !matches!(cmd, INFO | ENTRY_INFO | ENTRY_INFO_V2) {
            // (LEDGER_LIMIT is a debug kernel's.)
            return Call::fail(Errno::EINVAL);
        }
        let n = if cmd == INFO {
            0
        } else {
            match room(mem, a[3]) {
                Ok(n) => n.min(ENTRIES.len()),
                Err(e) => return Call::fail(e),
            }
        };
        let Some(p) = self.darwin_proc(cx, a[1] as i32, mem) else {
            return Call::fail(Errno::ESRCH);
        };
        if let Err(e) = Self::darwin_may_inspect(cx, &p) {
            return Call::fail(e);
        }
        if cmd == INFO {
            // struct ledger_info: li_name, li_id, li_entries.
            let mut out = field("Per-task ledger").to_vec();
            out.extend_from_slice(&i64::from(p.pid).to_le_bytes());
            out.extend_from_slice(&(ENTRIES.len() as i64).to_le_bytes());
            if mem.write(a[2], &out).is_err() {
                return Call::fail(Errno::EFAULT);
            }
            return Call::done(0, Post::Bsd);
        }
        let resident = self.darwin_resident(cx, &p, mem);
        let len = if cmd == ENTRY_INFO_V2 {
            ENTRY_V2_LEN
        } else {
            ENTRY_LEN
        };
        let mut out = Vec::with_capacity(n * len);
        for (.., what) in &ENTRIES[..n] {
            let v = match what {
                What::Cpu => p.cpu_ns,
                What::Resident => resident,
                What::Nothing => 0,
            };
            // What it has now is all that was ever credited to it: what
            // was given back is not kept apart.
            let mut e = Vec::with_capacity(len);
            for w in [v, v, 0, NO_LIMIT, 0, 0] {
                e.extend_from_slice(&w.to_le_bytes());
            }
            // (The most it ever was is not kept either: what it is now.)
            if matches!(what, What::Resident) && len > ENTRY_LEN {
                e.extend_from_slice(&v.to_le_bytes());
            }
            e.resize(len, 0);
            out.extend_from_slice(&e);
        }
        told(mem, a[2], &out, a[3], n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_template_names_fit_their_fields() {
        for (name, group, units, _) in ENTRIES {
            for f in [name, group, units] {
                assert!(f.len() < NAME, "{f}");
                assert_eq!(&field(f)[..f.len()], f.as_bytes());
            }
        }
    }
}
