//! Terminals, Darwin's way: `struct termios` (64-bit flag words, 20
//! control characters, the speeds as numbers), the `TIOC*` requests, and a
//! pseudo-terminal's (`TIOCPTYGRANT`, `TIOCPTYUNLK`, `TIOCPTYGNAME` — what
//! `grantpt`, `unlockpt` and `ptsname` are).
//!
//! nixvm's terminals are Linux's (`kernel::pty`, the console), so a
//! `termios` is translated both ways: each flag to the Linux bit that
//! means the same, each control character to its Linux slot (Darwin's
//! "disabled" is 0xff, Linux's 0), the speed to and from Linux's `Bxxx`
//! code. What only Darwin has reads as off and is dropped when set:
//! `ALTWERASE`, `NOKERNINFO` and the status character (`^T`), the delayed
//! suspend character (`^Y`), `ONOEOT`, `CIGNORE`, the DTR/DSR/DCD flow
//! controls. What only Linux has (`IUCLC`, `OLCUC`, `XCASE`) is cleared by
//! a Darwin program's `tcsetattr`.
//!
//! A pseudo-terminal's slave is `/dev/pts/N` here, which a Darwin task
//! knows as `/dev/ttysNNN` (see [`super::ttyname`]): its master's
//! `ptsname` says so.

use super::files::After;
use super::{Call, Kernel, Post, ServiceCtx};
use crate::abi::arch::Sysno;
use crate::abi::errno::Errno;
use crate::darwin::abi;
use crate::vcpu::{GuestMemory, Vcpu};

/// `sizeof(struct termios)`: Darwin's, and Linux's (the kernel's, without
/// speeds).
pub(super) const DARWIN_LEN: usize = 72;
pub(super) const LINUX_LEN: usize = 36;

/// Linux's requests.
const TCGETS: u64 = 0x5401;
const TCSETS: u64 = 0x5402;
const TCSBRK: u64 = 0x5409;
const TCXONC: u64 = 0x540a;
const TCFLSH: u64 = 0x540b;
const TIOCSCTTY: u64 = 0x540e;
const TIOCGPGRP: u64 = 0x540f;
const TIOCSPGRP: u64 = 0x5410;
const TIOCOUTQ: u64 = 0x5411;
const TIOCNOTTY: u64 = 0x5422;
const TIOCGPTN: u64 = 0x8004_5430;
const TIOCSPTLCK: u64 = 0x4004_5431;

/// Darwin's, beyond the ones `abi` names.
const D_TIOCSCTTY: u64 = 0x2000_7461;
const D_TIOCNOTTY: u64 = 0x2000_7471;
const D_TIOCGPGRP: u64 = 0x4004_7477;
const D_TIOCSPGRP: u64 = 0x8004_7476;
const D_TIOCOUTQ: u64 = 0x4004_7473;
const D_TIOCDRAIN: u64 = 0x2000_745e;
const D_TIOCFLUSH: u64 = 0x8004_7410;
const D_TIOCSTOP: u64 = 0x2000_746f;
const D_TIOCSTART: u64 = 0x2000_746e;
const D_TIOCGETD: u64 = 0x4004_741a;
const D_TIOCPTYGRANT: u64 = 0x2000_7454;
const D_TIOCPTYGNAME: u64 = 0x4080_7453;
const D_TIOCPTYUNLK: u64 = 0x2000_7452;
const D_FIODTYPE: u64 = 0x4004_667a;

/// `(Darwin, Linux)` bits of `c_iflag` that differ (the low nine —
/// `IGNBRK` to `ICRNL` — `IXANY`, `IMAXBEL` and `IUTF8` are the same).
const IFLAG_SAME: u64 = 0x1ff | 0x800 | 0x2000 | 0x4000;
const IFLAG: [(u64, u32); 2] = [(0x200, 0x400), (0x400, 0x1000)];
/// `c_oflag`: `OPOST` is the same; `ONLCR`, `OCRNL`, `ONOCR`, `ONLRET`,
/// `OFILL`, `OFDEL`, `NL1`, `FF1`, `BS1`, `VT1`. The tab and return delays
/// are fields: see [`oflag_to_linux`].
const OFLAG: [(u64, u32); 10] = [
    (0x2, 0x4),
    (0x10, 0x8),
    (0x20, 0x10),
    (0x40, 0x20),
    (0x80, 0x40),
    (0x2_0000, 0x80),
    (0x100, 0x100),
    (0x4000, 0x8000),
    (0x8000, 0x2000),
    (0x1_0000, 0x4000),
];
/// `c_cflag`: `CSTOPB`, `CREAD`, `PARENB`, `PARODD`, `HUPCL`, `CLOCAL`
/// (the character size is a field, the flow control two bits for Linux's
/// one: see [`cflag_to_linux`]).
const CFLAG: [(u64, u32); 6] = [
    (0x400, 0x40),
    (0x800, 0x80),
    (0x1000, 0x100),
    (0x2000, 0x200),
    (0x4000, 0x400),
    (0x8000, 0x800),
];
/// `c_lflag`: `ECHOKE`, `ECHOE`, `ECHOK`, `ECHO`, `ECHONL`, `ECHOPRT`,
/// `ECHOCTL`, `ISIG`, `ICANON`, `IEXTEN`, `EXTPROC`, `TOSTOP`, `FLUSHO`,
/// `PENDIN`, `NOFLSH`.
const LFLAG: [(u64, u32); 15] = [
    (0x1, 0x800),
    (0x2, 0x10),
    (0x4, 0x20),
    (0x8, 0x8),
    (0x10, 0x40),
    (0x20, 0x400),
    (0x40, 0x200),
    (0x80, 0x1),
    (0x100, 0x2),
    (0x400, 0x8000),
    (0x800, 0x1_0000),
    (0x40_0000, 0x100),
    (0x80_0000, 0x1000),
    (0x2000_0000, 0x4000),
    (0x8000_0000, 0x80),
];
/// `c_cc`: the Linux slot of each Darwin one (`VEOF`, `VEOL`, `VEOL2`,
/// `VERASE`, `VWERASE`, `VKILL`, `VREPRINT`, -, `VINTR`, `VQUIT`, `VSUSP`,
/// `VDSUSP`, `VSTART`, `VSTOP`, `VLNEXT`, `VDISCARD`, `VMIN`, `VTIME`,
/// `VSTATUS`, -); `None`: Linux has none.
const CC: [Option<usize>; 20] = [
    Some(4),
    Some(11),
    Some(16),
    Some(2),
    Some(14),
    Some(3),
    Some(12),
    None,
    Some(0),
    Some(1),
    Some(10),
    None,
    Some(8),
    Some(9),
    Some(15),
    Some(13),
    Some(6),
    Some(5),
    None,
    None,
];
/// Darwin's `VMIN` and `VTIME`: counts, not characters.
const VMIN: usize = 16;
const VTIME: usize = 17;
/// Linux's `CBAUD` codes and the speeds they are.
const SPEEDS: [(u32, u64); 31] = [
    (0, 0),
    (1, 50),
    (2, 75),
    (3, 110),
    (4, 134),
    (5, 150),
    (6, 200),
    (7, 300),
    (8, 600),
    (9, 1200),
    (10, 1800),
    (11, 2400),
    (12, 4800),
    (13, 9600),
    (14, 19200),
    (15, 38400),
    (0x1001, 57600),
    (0x1002, 115_200),
    (0x1003, 230_400),
    (0x1004, 460_800),
    (0x1005, 500_000),
    (0x1006, 576_000),
    (0x1007, 921_600),
    (0x1008, 1_000_000),
    (0x1009, 1_152_000),
    (0x100a, 1_500_000),
    (0x100b, 2_000_000),
    (0x100c, 2_500_000),
    (0x100d, 3_000_000),
    (0x100e, 3_500_000),
    (0x100f, 4_000_000),
];
const CBAUD: u32 = 0x100f;
/// Linux's `CRTSCTS`; Darwin's `CCTS_OFLOW | CRTS_IFLOW`.
const CRTSCTS: u32 = 0x8000_0000;
const D_CRTSCTS: u64 = 0x3_0000;

fn bits_to_linux(d: u64, map: &[(u64, u32)]) -> u32 {
    map.iter()
        .filter(|(dbit, _)| d & dbit != 0)
        .fold(0, |l, (_, lbit)| l | lbit)
}

fn bits_from_linux(l: u32, map: &[(u64, u32)]) -> u64 {
    map.iter()
        .filter(|(_, lbit)| l & lbit != 0)
        .fold(0, |d, (dbit, _)| d | dbit)
}

/// The tab delay is `TAB1` 0x400, `TAB2` 0x800 on Darwin, `TAB3` (expand
/// tabs) its `OXTABS`, 0x4; Linux's field is 0x800, 0x1000, 0x1800. The
/// return delay is 0x1000–0x3000 on Darwin, 0x200–0x600 on Linux.
fn oflag_to_linux(d: u64) -> u32 {
    let tab = match d & 0xc04 {
        0x400 => 0x800,
        0x800 => 0x1000,
        0 => 0,
        _ => 0x1800,
    };
    (d & 1) as u32 | bits_to_linux(d, &OFLAG) | tab | (((d >> 12) & 3) as u32) << 9
}

fn oflag_from_linux(l: u32) -> u64 {
    let tab = match l & 0x1800 {
        0x800 => 0x400,
        0x1000 => 0x800,
        0x1800 => 0x4,
        _ => 0,
    };
    u64::from(l & 1) | bits_from_linux(l, &OFLAG) | tab | u64::from((l >> 9) & 3) << 12
}

/// The character size is 0x300 on Darwin, 0x30 on Linux; `speed` is the
/// Linux code to carry.
fn cflag_to_linux(d: u64, speed: u32) -> u32 {
    let flow = if d & D_CRTSCTS != 0 { CRTSCTS } else { 0 };
    bits_to_linux(d, &CFLAG) | (((d >> 8) & 3) as u32) << 4 | flow | speed
}

fn cflag_from_linux(l: u32) -> u64 {
    let flow = if l & CRTSCTS != 0 { D_CRTSCTS } else { 0 };
    bits_from_linux(l, &CFLAG) | u64::from((l >> 4) & 3) << 8 | flow
}

/// A Darwin `struct termios` as Linux's: `None` for a speed Linux has no
/// code for.
pub(super) fn to_linux(d: &[u8]) -> Option<[u8; LINUX_LEN]> {
    let word = |o: usize| u64::from_le_bytes(d[o..o + 8].try_into().unwrap());
    let speed = SPEEDS.iter().find(|(_, s)| *s == word(64))?.0;
    let iflag = (word(0) & IFLAG_SAME) as u32 | bits_to_linux(word(0), &IFLAG);
    let flags = [
        iflag,
        oflag_to_linux(word(8)),
        cflag_to_linux(word(16), speed),
        bits_to_linux(word(24), &LFLAG),
    ];
    let mut l = [0u8; LINUX_LEN];
    for (i, f) in flags.iter().enumerate() {
        l[i * 4..i * 4 + 4].copy_from_slice(&f.to_le_bytes());
    }
    // c_line (16) stays 0: the terminal discipline. c_cc follows.
    for (i, slot) in CC.iter().enumerate() {
        let Some(slot) = slot else { continue };
        let c = d[32 + i];
        l[17 + slot] = if c == 0xff && i != VMIN && i != VTIME {
            0
        } else {
            c
        };
    }
    Some(l)
}

/// A Linux `struct termios` as Darwin's.
pub(super) fn from_linux(l: &[u8]) -> [u8; DARWIN_LEN] {
    let word = |o: usize| u32::from_le_bytes(l[o..o + 4].try_into().unwrap());
    let iflag = u64::from(word(0)) & IFLAG_SAME | bits_from_linux(word(0), &IFLAG);
    let flags = [
        iflag,
        oflag_from_linux(word(4)),
        cflag_from_linux(word(8)),
        bits_from_linux(word(12), &LFLAG),
    ];
    let mut d = [0u8; DARWIN_LEN];
    for (i, f) in flags.iter().enumerate() {
        d[i * 8..i * 8 + 8].copy_from_slice(&f.to_le_bytes());
    }
    for (i, slot) in CC.iter().enumerate() {
        d[32 + i] = match slot {
            Some(slot) => {
                let c = l[17 + slot];
                if c == 0 && i != VMIN && i != VTIME {
                    0xff
                } else {
                    c
                }
            }
            // The unused ones are 0; what only Darwin has is disabled.
            None if matches!(i, 7 | 19) => 0,
            None => 0xff,
        };
    }
    let code = word(8) & CBAUD;
    let speed = SPEEDS
        .iter()
        .find(|(c, _)| *c == code)
        .map_or(38400, |(_, s)| *s);
    d[56..64].copy_from_slice(&speed.to_le_bytes());
    d[64..72].copy_from_slice(&speed.to_le_bytes());
    d
}

impl Kernel {
    /// A terminal's `ioctl` request `req` on `fd`, if it is one.
    pub(super) fn darwin_tty_ioctl(
        &self,
        cx: &mut ServiceCtx,
        fd: u64,
        req: u64,
        arg: u64,
        vcpu: &mut dyn Vcpu,
        mem: &mut GuestMemory,
    ) -> Option<Call> {
        let l = |req: u64, arg: u64, post| Call::linux(Sysno::Ioctl, [fd, req, arg, 0, 0, 0], post);
        let known = matches!(
            req,
            abi::TIOCGETA
                | abi::TIOCSETA
                | abi::TIOCSETAW
                | abi::TIOCSETAF
                | D_TIOCSCTTY
                | D_TIOCNOTTY
                | D_TIOCGPGRP
                | D_TIOCSPGRP
                | D_TIOCOUTQ
                | D_TIOCDRAIN
                | D_TIOCFLUSH
                | D_TIOCSTOP
                | D_TIOCSTART
                | D_TIOCGETD
                | D_TIOCPTYGRANT
                | D_TIOCPTYGNAME
                | D_TIOCPTYUNLK
                | D_FIODTYPE
        );
        if !known {
            return None;
        }
        let Some(s) = self.darwin_scratch(cx, vcpu, mem) else {
            return Some(Call::fail(Errno::ENOMEM));
        };
        let after = |a: After| Post::After(a);
        Some(match req {
            abi::TIOCGETA => l(
                TCGETS,
                s,
                after(After::Termios {
                    user: arg,
                    scratch: s,
                }),
            ),
            abi::TIOCSETA | abi::TIOCSETAW | abi::TIOCSETAF => {
                let Ok(d) = mem.read_vec(arg, DARWIN_LEN) else {
                    return Some(Call::fail(Errno::EFAULT));
                };
                let Some(t) = to_linux(&d) else {
                    return Some(Call::fail(Errno::EINVAL));
                };
                if mem.write(s, &t).is_err() {
                    return Some(Call::fail(Errno::EFAULT));
                }
                // TCSETS, TCSETSW, TCSETSF follow one another, as Darwin's.
                l(TCSETS + (req - abi::TIOCSETA), s, Post::Zero)
            }
            D_TIOCSCTTY => l(TIOCSCTTY, 0, Post::Zero),
            D_TIOCNOTTY => l(TIOCNOTTY, 0, Post::Zero),
            D_TIOCGPGRP => l(TIOCGPGRP, arg, after(After::PidAt { user: arg })),
            D_TIOCSPGRP => {
                let Ok(pgrp) = mem.read_u32(arg) else {
                    return Some(Call::fail(Errno::EFAULT));
                };
                // launchd's group isn't a terminal's to have.
                let Some(pgrp) = abi::pid_to_linux(u64::from(pgrp)) else {
                    return Some(Call::fail(Errno::EPERM));
                };
                if mem.write(s, &(pgrp as u32).to_le_bytes()).is_err() {
                    return Some(Call::fail(Errno::EFAULT));
                }
                l(TIOCSPGRP, s, Post::Zero)
            }
            D_TIOCOUTQ => l(TIOCOUTQ, arg, Post::Zero),
            // tcdrain: Linux's TCSBRK with a nonzero argument.
            D_TIOCDRAIN => l(TCSBRK, 1, Post::Zero),
            D_TIOCFLUSH => {
                // FREAD (1) and FWRITE (2), neither meaning both, as
                // TCIFLUSH (0), TCOFLUSH (1), TCIOFLUSH (2).
                let Ok(what) = mem.read_u32(arg) else {
                    return Some(Call::fail(Errno::EFAULT));
                };
                let queue = match what & 3 {
                    1 => 0,
                    2 => 1,
                    _ => 2,
                };
                l(TCFLSH, queue, Post::Zero)
            }
            // TCOOFF, TCOON.
            D_TIOCSTOP => l(TCXONC, 0, Post::Zero),
            D_TIOCSTART => l(TCXONC, 1, Post::Zero),
            // Its line discipline: the terminal one (TTYDISC, 0), if it is
            // a terminal.
            D_TIOCGETD => l(
                TCGETS,
                s,
                after(After::Word {
                    user: arg,
                    value: 0,
                }),
            ),
            // What kind of device it is: a terminal (D_TTY), if it is one.
            D_FIODTYPE => l(
                TCGETS,
                s,
                after(After::Word {
                    user: arg,
                    value: 3,
                }),
            ),
            // grantpt: the slave is already its opener's. Only a master
            // (which has a slave number) has one to grant.
            D_TIOCPTYGRANT => l(TIOCGPTN, s, Post::Zero),
            D_TIOCPTYUNLK => {
                if mem.write(s, &0u32.to_le_bytes()).is_err() {
                    return Some(Call::fail(Errno::EFAULT));
                }
                l(TIOCSPTLCK, s, Post::Zero)
            }
            _ => l(
                TIOCGPTN,
                s,
                after(After::PtyName {
                    user: arg,
                    scratch: s,
                }),
            ),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn darwin(flags: [u64; 4], cc: [u8; 20], speed: u64) -> [u8; DARWIN_LEN] {
        let mut d = [0u8; DARWIN_LEN];
        for (i, f) in flags.iter().enumerate() {
            d[i * 8..i * 8 + 8].copy_from_slice(&f.to_le_bytes());
        }
        d[32..52].copy_from_slice(&cc);
        d[56..64].copy_from_slice(&speed.to_le_bytes());
        d[64..72].copy_from_slice(&speed.to_le_bytes());
        d
    }

    /// A Mac terminal's usual modes: ICRNL|IXON|IMAXBEL|IUTF8, OPOST|ONLCR,
    /// CS8|CREAD|HUPCL, the echoes with ICANON|ISIG|IEXTEN|PENDIN, and its
    /// control characters.
    fn cooked() -> [u8; DARWIN_LEN] {
        darwin(
            [
                0x100 | 0x200 | 0x2000 | 0x4000,
                0x1 | 0x2,
                0x300 | 0x800 | 0x4000,
                0x1 | 0x2 | 0x4 | 0x8 | 0x40 | 0x80 | 0x100 | 0x400 | 0x2000_0000,
            ],
            [
                4, 0xff, 0xff, 0x7f, 23, 21, 18, 0, 3, 28, 26, 0xff, 17, 19, 22, 15, 1, 0, 0xff, 0,
            ],
            9600,
        )
    }

    #[test]
    fn a_cooked_terminal_translates_to_linuxs() {
        let l = to_linux(&cooked()).unwrap();
        let word = |o: usize| u32::from_le_bytes(l[o..o + 4].try_into().unwrap());
        // ICRNL|IXON|IMAXBEL|IUTF8, OPOST|ONLCR, B9600|CS8|CREAD|HUPCL,
        // ISIG|ICANON|ECHO|ECHOE|ECHOK|ECHOCTL|ECHOKE|IEXTEN|PENDIN.
        assert_eq!(word(0), 0x100 | 0x400 | 0x2000 | 0x4000);
        assert_eq!(word(4), 0x1 | 0x4);
        assert_eq!(word(8), 0xd | 0x30 | 0x80 | 0x400);
        assert_eq!(
            word(12),
            0x1 | 0x2 | 0x8 | 0x10 | 0x20 | 0x200 | 0x800 | 0x8000 | 0x4000
        );
        // VINTR ^C, VQUIT ^\, VERASE DEL, VKILL ^U, VEOF ^D, VTIME 0,
        // VMIN 1, -, VSTART ^Q, VSTOP ^S, VSUSP ^Z, VEOL off (0 on Linux).
        assert_eq!(&l[17..29], &[3, 28, 0x7f, 21, 4, 0, 1, 0, 17, 19, 26, 0]);
        // And back, unchanged.
        assert_eq!(from_linux(&l), cooked());
    }

    #[test]
    fn raw_mode_keeps_its_counts() {
        // cfmakeraw, then VMIN 0 and VTIME 0xff: counts, not "disabled".
        let mut d = darwin([0, 0, 0x300 | 0x800, 0], [0xff; 20], 115_200);
        d[32 + VMIN] = 0;
        d[32 + VTIME] = 0xff;
        let l = to_linux(&d).unwrap();
        assert_eq!((l[17 + 6], l[17 + 5]), (0, 0xff));
        assert_eq!(
            u32::from_le_bytes(l[8..12].try_into().unwrap()) & CBAUD,
            0x1002
        );
        let back = from_linux(&l);
        assert_eq!((back[32 + VMIN], back[32 + VTIME]), (0, 0xff));
        assert_eq!(
            u64::from_le_bytes(back[64..72].try_into().unwrap()),
            115_200
        );
        // Every other character is disabled: 0xff here, 0 there.
        assert_eq!(l[17], 0);
        assert_eq!(back[32 + 8], 0xff);
    }

    #[test]
    fn the_fields_that_moved_are_moved() {
        // OXTABS is Linux's TAB3; CR2 and CS7 are fields elsewhere; the
        // two hardware flow bits are Linux's one.
        let d = darwin(
            [
                0x400,
                0x4 | 0x2000,
                0x200 | 0x3_0000,
                0x40_0000 | 0x8000_0000,
            ],
            [0; 20],
            0,
        );
        let l = to_linux(&d).unwrap();
        let word = |o: usize| u32::from_le_bytes(l[o..o + 4].try_into().unwrap());
        assert_eq!(word(0), 0x1000, "IXOFF");
        assert_eq!(word(4), 0x1800 | 0x400);
        assert_eq!(word(8), 0x20 | CRTSCTS);
        assert_eq!(word(12), 0x100 | 0x80, "TOSTOP, NOFLSH");
        let back = from_linux(&l);
        assert_eq!(&back[..32], &d[..32]);
        // A speed Linux has no code for can't be set.
        assert!(to_linux(&darwin([0; 4], [0; 20], 12345)).is_none());
    }
}
