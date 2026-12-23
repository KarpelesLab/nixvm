//! Socket addresses, BSD's way. A Darwin `sockaddr` starts with its own
//! length in one byte and its family in the next (Linux: a 16-bit family),
//! `AF_INET6` is 30 (Linux: 10), and a `sockaddr_un` holds 104 bytes of
//! path (Linux: 108). The address families a VM has are the three the
//! socket layer does; the others Darwin knows (`AF_ROUTE`, `AF_SYSTEM`,
//! `AF_NDRV`…) are refused where a socket is made.
//!
//! The numbers and layouts are XNU's `sys/socket.h`, `sys/un.h`,
//! `netinet/in.h` and `netinet6/in6.h`.

use crate::abi::errno::Errno;

/// Darwin's address families.
pub(super) mod af {
    pub(in crate::kernel::darwin) const UNSPEC: u8 = 0;
    pub(in crate::kernel::darwin) const UNIX: u8 = 1;
    pub(in crate::kernel::darwin) const INET: u8 = 2;
    pub(in crate::kernel::darwin) const INET6: u8 = 30;
    /// One past the last family XNU has (`AF_MAX`).
    pub(in crate::kernel::darwin) const MAX: u64 = 41;
}

/// Linux's families, as the socket layer reads them.
pub(super) const LINUX_UNIX: u16 = 1;
pub(super) const LINUX_INET: u16 = 2;
pub(super) const LINUX_INET6: u16 = 10;

/// Room for any Linux address the socket layer writes
/// (`sockaddr_storage`).
pub(super) const ROOM: usize = 128;
/// The longest address a Darwin call takes (`SOCK_MAXADDRLEN`).
const MAXADDRLEN: usize = 255;
/// `sizeof(sun_path)`.
const UNIX_PATH: usize = 104;

/// The Linux family of Darwin family `d`, if the VM has it.
pub(super) fn family_to_linux(d: u64) -> Option<u16> {
    match u8::try_from(d).ok()? {
        af::UNIX => Some(LINUX_UNIX),
        af::INET => Some(LINUX_INET),
        af::INET6 => Some(LINUX_INET6),
        _ => None,
    }
}

/// A Darwin address (the `len` bytes a call passed) in Linux's layout.
/// XNU takes the call's length over the address's own `sa_len` byte.
///
/// An `AF_UNIX` address with no path is `ENOENT` (there is no such node;
/// Linux would bind an abstract name, which Darwin doesn't have).
pub(super) fn to_linux(raw: &[u8]) -> Result<Vec<u8>, Errno> {
    if raw.len() > MAXADDRLEN {
        return Err(Errno::ENAMETOOLONG);
    }
    if raw.len() < 2 {
        return Err(Errno::EINVAL);
    }
    let body = &raw[2..];
    match raw[1] {
        af::UNIX => {
            let path = body.split(|&b| b == 0).next().unwrap_or(&[]);
            if path.len() > UNIX_PATH {
                return Err(Errno::ENAMETOOLONG);
            }
            if path.is_empty() {
                return Err(Errno::ENOENT);
            }
            let mut l = LINUX_UNIX.to_le_bytes().to_vec();
            l.extend_from_slice(path);
            l.push(0);
            Ok(l)
        }
        af::INET => {
            if raw.len() < 16 {
                return Err(Errno::EINVAL);
            }
            let mut l = LINUX_INET.to_le_bytes().to_vec();
            l.extend_from_slice(&body[..6]);
            l.extend_from_slice(&[0; 8]);
            Ok(l)
        }
        af::INET6 => {
            if raw.len() < 28 {
                return Err(Errno::EINVAL);
            }
            let mut l = LINUX_INET6.to_le_bytes().to_vec();
            l.extend_from_slice(&body[..26]);
            Ok(l)
        }
        // `connect` to no family: a datagram socket's peer forgotten.
        af::UNSPEC => Ok(vec![0; 16]),
        _ => Err(Errno::EAFNOSUPPORT),
    }
}

/// A Linux address (as the socket layer wrote it) in Darwin's layout:
/// empty for none.
pub(super) fn from_linux(raw: &[u8]) -> Vec<u8> {
    if raw.len() < 2 {
        return Vec::new();
    }
    let body = &raw[2..];
    match u16::from_le_bytes([raw[0], raw[1]]) {
        LINUX_UNIX => {
            let path = body.split(|&b| b == 0).next().unwrap_or(&[]);
            let path = &path[..path.len().min(UNIX_PATH - 1)];
            if path.is_empty() {
                // An unnamed socket's address, as XNU's `sun_noname`.
                let mut d = vec![0; 16];
                (d[0], d[1]) = (16, af::UNIX);
                return d;
            }
            let mut d = vec![(2 + path.len() + 1) as u8, af::UNIX];
            d.extend_from_slice(path);
            d.push(0);
            d
        }
        LINUX_INET if body.len() >= 6 => {
            let mut d = vec![16, af::INET];
            d.extend_from_slice(&body[..6]);
            d.extend_from_slice(&[0; 8]);
            d
        }
        LINUX_INET6 if body.len() >= 26 => {
            let mut d = vec![28, af::INET6];
            d.extend_from_slice(&body[..26]);
            d
        }
        _ => Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inet_addresses_swap_the_length_byte_for_a_wide_family() {
        let d = [16, 2, 0x1f, 0x90, 127, 0, 0, 1, 9, 9, 9, 9, 9, 9, 9, 9];
        let l = to_linux(&d).unwrap();
        assert_eq!(l, [2, 0, 0x1f, 0x90, 127, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(
            from_linux(&l),
            [16, 2, 0x1f, 0x90, 127, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0]
        );
        // Too short for a `sockaddr_in`.
        assert_eq!(to_linux(&d[..8]), Err(Errno::EINVAL));
    }

    #[test]
    fn inet6_is_family_30_there_and_10_here() {
        let mut d = vec![28, 30, 0, 80];
        d.extend_from_slice(&[0, 0, 0, 7]); // flowinfo
        d.extend_from_slice(&[0; 15]);
        d.push(1); // ::1
        d.extend_from_slice(&[4, 0, 0, 0]); // scope
        let l = to_linux(&d).unwrap();
        assert_eq!(l.len(), 28);
        assert_eq!(&l[..4], [10, 0, 0, 80]);
        assert_eq!(&l[4..], &d[4..]);
        assert_eq!(from_linux(&l), d);
        assert_eq!(to_linux(&d[..27]), Err(Errno::EINVAL));
    }

    #[test]
    fn unix_paths_end_at_the_call_length_or_a_nul() {
        // SUN_LEN-style: no terminator inside the length.
        let mut d = vec![0, 1];
        d.extend_from_slice(b"/tmp/s");
        assert_eq!(to_linux(&d).unwrap(), b"\x01\0/tmp/s\0");
        // A full `sockaddr_un`: the path ends at its NUL.
        let mut full = vec![106, 1];
        full.extend_from_slice(b"/tmp/s\0");
        full.resize(106, 0xaa);
        assert_eq!(to_linux(&full).unwrap(), b"\x01\0/tmp/s\0");
        // Back: the length counts the terminator.
        assert_eq!(from_linux(b"\x01\0/tmp/s\0"), b"\x09\x01/tmp/s\0");
        // No path: no such node (not Linux's abstract autobind).
        assert_eq!(to_linux(&[2, 1]), Err(Errno::ENOENT));
        assert_eq!(to_linux(&[3, 1, 0]), Err(Errno::ENOENT));
        // An unnamed socket reads as a 16-byte address of the family alone.
        let unnamed = from_linux(&[1, 0]);
        assert_eq!((unnamed.len(), unnamed[0], unnamed[1]), (16, 16, 1));
        assert!(unnamed[2..].iter().all(|&b| b == 0));
        // A Linux abstract name (which no Darwin task can make) shows none.
        assert_eq!(from_linux(b"\x01\0\0abc").len(), 16);
    }

    #[test]
    fn other_families_and_bad_lengths_are_refused() {
        assert_eq!(to_linux(&[16, 32, 0, 0]), Err(Errno::EAFNOSUPPORT));
        assert_eq!(to_linux(&[16, 17, 0, 0]), Err(Errno::EAFNOSUPPORT));
        assert_eq!(to_linux(&[1]), Err(Errno::EINVAL));
        assert_eq!(to_linux(&[0; 256]), Err(Errno::ENAMETOOLONG));
        assert_eq!(to_linux(&[16, 0, 0, 0]).unwrap(), [0; 16]);
        assert_eq!(from_linux(&[]), Vec::<u8>::new());
        assert_eq!(family_to_linux(30), Some(10));
        assert_eq!(family_to_linux(32), None);
        assert_eq!(family_to_linux(0x1_0000_0001), None);
    }
}
