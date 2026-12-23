//! Signing pointers with given keys on the CPU itself.
//!
//! The kernel must sometimes make pointers a task will authenticate — the
//! dyld shared cache's authenticated pointers, which XNU signs as it slides
//! the cache's pages in. Apple's cores compute pointer-authentication codes
//! with their own algorithm, which nixvm couldn't (and shouldn't) redo in
//! software; so it has the CPU do it: a small guest of its own — one code
//! page, one buffer — runs `PACIA`/`PACIB`/`PACDA`/`PACDB` (or `PACGA`) over
//! a batch at EL0 with the keys asked for, on a host thread of its own (its `hv_vcpu`
//! never holds a task's registers). What it computes is exactly what the
//! task's own `PAC*` instructions would with the same keys and the same
//! translation regime (top-byte-ignore as [`HvfVcpu`] sets it for a task
//! with pointer authentication).
//!
//! [`HvfVcpu`]: super::vcpu::HvfVcpu

use std::sync::Mutex;
use std::sync::mpsc::{Sender, channel};

use crate::vcpu::mem::PAGE_SIZE;
use crate::vcpu::{Exit, GuestMemory, PacKey, PauthKeys, Prot, Vcpu};

/// Where the signer's code is, in its own address space.
const CODE: u64 = 0x1_0000;
/// Its buffer: `(value, modifier)` pairs in, signed values out (over the
/// values).
const BUF: u64 = CODE + 0x1_0000;
/// The buffer's length.
const BUF_LEN: u64 = 0x4_0000;
/// Pairs per run.
const BATCH: usize = (BUF_LEN / 16) as usize;

/// One loop per key, 0x20 bytes apart (key `k` at `CODE + 0x20 * k`), and
/// the `svc` they all end at:
///
/// ```text
/// loop: cbz  x1, done
///       ldp  x3, x4, [x0]
///       pac* x3, x4      (the generic key: pacga x3, x3, x4)
///       str  x3, [x0], #16
///       sub  x1, x1, #1
///       b    loop
/// done: svc  #0          (at CODE + 0xA0)
/// ```
fn code() -> Vec<u8> {
    /// `PACIA`, `PACIB`, `PACDA`, `PACDB` and `PACGA`, in [`PacKey`]'s order.
    const PAC: [u32; 5] = [
        0xDAC1_0083,
        0xDAC1_0483,
        0xDAC1_0883,
        0xDAC1_0C83,
        0x9AC4_3063,
    ];
    const DONE: u32 = 0x20 * PAC.len() as u32;
    let mut words = Vec::new();
    for (k, pac) in PAC.iter().enumerate() {
        let to_done = (DONE - 0x20 * k as u32) / 4;
        words.extend([
            0xB400_0001 | to_done << 5, // cbz x1, done
            0xA940_1003,                // ldp x3, x4, [x0]
            *pac,
            0xF801_0403, // str x3, [x0], #16
            0xD100_0421, // sub x1, x1, #1
            0x17FF_FFFB, // b loop
            0xD503_201F, // nop
            0xD503_201F, // nop
        ]);
    }
    words.push(0xD400_0001); // svc #0
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// A batch to sign, and where its answer goes.
struct Job {
    keys: PauthKeys,
    key: PacKey,
    pairs: Vec<(u64, u64)>,
    reply: Sender<Result<Vec<u64>, String>>,
}

/// The signer thread's queue, once started.
static SIGNER: Mutex<Option<Sender<Job>>> = Mutex::new(None);

/// Sign each `(value, modifier)` of `pairs` with `key` of `keys`, as an EL0
/// `PAC*` instruction would: the signed values, in order.
///
/// # Errors
/// The signer couldn't run (no hypervisor, an unexpected exit).
pub fn sign(keys: PauthKeys, key: PacKey, pairs: &[(u64, u64)]) -> Result<Vec<u64>, String> {
    if pairs.is_empty() {
        return Ok(Vec::new());
    }
    let (reply, answer) = channel();
    {
        let mut signer = SIGNER.lock().unwrap();
        if signer.is_none() {
            *signer = Some(start()?);
        }
        let job = Job {
            keys,
            key,
            pairs: pairs.to_vec(),
            reply,
        };
        if signer.as_ref().expect("just started").send(job).is_err() {
            *signer = None;
            return Err("the pointer signer stopped".into());
        }
    }
    answer
        .recv()
        .map_err(|_| "the pointer signer stopped".to_string())?
}

/// Start the signer thread: its guest, its vcpu, and the loop serving jobs.
fn start() -> Result<Sender<Job>, String> {
    let (tx, rx) = channel::<Job>();
    let (ready_tx, ready) = channel();
    std::thread::Builder::new()
        .name("nixvm-pac".into())
        .spawn(move || {
            let setup = || -> Result<(GuestMemory, Box<dyn Vcpu>), String> {
                let mut mem = GuestMemory::new(CODE, 64 * PAGE_SIZE + BUF_LEN);
                mem.set_guest_arch(crate::abi::Arch::Aarch64)
                    .map_err(|e| format!("{e:?}"))?;
                mem.map(CODE, PAGE_SIZE, Prot::rx())
                    .map_err(|e| format!("{e:?}"))?;
                mem.write_init(CODE, &code())
                    .map_err(|e| format!("{e:?}"))?;
                mem.map(BUF, BUF_LEN, Prot::rw())
                    .map_err(|e| format!("{e:?}"))?;
                mem.write_init(BUF, &vec![0; BUF_LEN as usize])
                    .map_err(|e| format!("{e:?}"))?;
                let vcpu = super::vcpu::HvfVcpu::new(CODE, BUF).map_err(|e| e.to_string())?;
                Ok((mem, vcpu))
            };
            let (mut mem, mut vcpu) = match setup() {
                Ok(s) => {
                    let _ = ready_tx.send(Ok(()));
                    s
                }
                Err(e) => {
                    let _ = ready_tx.send(Err(e));
                    return;
                }
            };
            let mut loaded = None;
            while let Ok(job) = rx.recv() {
                if loaded != Some(job.keys) {
                    vcpu.set_pauth(Some(job.keys));
                    loaded = Some(job.keys);
                }
                let out = run(&mut mem, vcpu.as_mut(), job.key, &job.pairs);
                let _ = job.reply.send(out);
            }
        })
        .map_err(|e| e.to_string())?;
    ready
        .recv()
        .map_err(|_| "the pointer signer didn't start".to_string())??;
    Ok(tx)
}

/// Sign `pairs` with `key` on the signer's vcpu, a buffer's worth at a time.
fn run(
    mem: &mut GuestMemory,
    vcpu: &mut dyn Vcpu,
    key: PacKey,
    pairs: &[(u64, u64)],
) -> Result<Vec<u64>, String> {
    let mut out = Vec::with_capacity(pairs.len());
    for chunk in pairs.chunks(BATCH) {
        let mut bytes = Vec::with_capacity(chunk.len() * 16);
        for &(v, m) in chunk {
            bytes.extend_from_slice(&v.to_le_bytes());
            bytes.extend_from_slice(&m.to_le_bytes());
        }
        mem.write(BUF, &bytes).map_err(|e| format!("{e:?}"))?;
        vcpu.set_reg(0, BUF);
        vcpu.set_reg(1, chunk.len() as u64);
        vcpu.set_pc(CODE + 0x20 * key as u64);
        loop {
            match vcpu.run(mem).map_err(|e| e.to_string())? {
                Exit::Syscall => {
                    vcpu.set_syscall_ret(0);
                    break;
                }
                // The quantum ran out: carry on.
                Exit::Interrupted => {}
                other => return Err(format!("the pointer signer stopped: {other:?}")),
            }
        }
        let back = mem
            .read_vec(BUF, bytes.len())
            .map_err(|e| format!("{e:?}"))?;
        out.extend(
            back.chunks(16)
                .map(|p| u64::from_le_bytes(p[..8].try_into().unwrap())),
        );
    }
    Ok(out)
}
