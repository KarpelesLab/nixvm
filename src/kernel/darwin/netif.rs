//! The VM's network interfaces, the ways a Darwin task asks for them:
//! `sysctl`'s `NET_RT_IFLIST` and `NET_RT_IFLIST2` (what `getifaddrs` and
//! `ifconfig` read: routing-socket messages, one `RTM_IFINFO` per
//! interface and one `RTM_NEWADDR` per address) and the `SIOCGIF*` socket
//! ioctls. The interfaces are the ones the VM's socket layer has
//! ([`Interface`]): `lo0`, and `utun0` while the network the embedder
//! granted shows the guest a link.
//!
//! The layouts (`if_msghdr`, `if_msghdr2`, `ifa_msghdr`, `if_data`,
//! `if_data64`, `sockaddr_dl`, `ifreq`, `ifconf`, each address padded to
//! four bytes in a message) are those of the SDK's `net/if.h`, `net/route.h`,
//! `net/if_var.h` and `net/if_dl.h`.

use super::{Call, Post};
use crate::abi::errno::Errno;
use crate::kernel::net::darwin::Interface;
use crate::kernel::{Fd, Kernel, ServiceCtx};
use crate::vcpu::GuestMemory;

/// `CTL_NET`, `PF_ROUTE`, and the two lists.
const CTL_NET: i32 = 4;
const PF_ROUTE: i32 = 17;
const NET_RT_IFLIST: i32 = 3;
const NET_RT_IFLIST2: i32 = 6;

const RTM_VERSION: u8 = 5;
const RTM_NEWADDR: u8 = 0xc;
const RTM_IFINFO: u8 = 0xe;
const RTM_IFINFO2: u8 = 0x12;
const RTA_NETMASK: u32 = 0x4;
const RTA_IFP: u32 = 0x10;
const RTA_IFA: u32 = 0x20;
const RTA_BRD: u32 = 0x80;

const AF_INET: u8 = 2;
const AF_LINK: u8 = 18;
const AF_INET6: u8 = 30;
/// Interface types: a loopback, and anything else.
const IFT_OTHER: u8 = 1;
const IFT_LOOP: u8 = 0x18;

const IFF_UP: u32 = 0x1;
const IFF_LOOPBACK: u32 = 0x8;
const IFF_POINTOPOINT: u32 = 0x10;
const IFF_RUNNING: u32 = 0x40;
const IFF_MULTICAST: u32 = 0x8000;

/// The interface ioctls: `_IOWR('i', n, struct ifreq)`, and `SIOCGIFCONF`
/// with its 12-byte `struct ifconf`.
const SIOCGIFFLAGS: u64 = 0xc020_6911;
const SIOCGIFADDR: u64 = 0xc020_6921;
const SIOCGIFDSTADDR: u64 = 0xc020_6922;
const SIOCGIFBRDADDR: u64 = 0xc020_6923;
const SIOCGIFCONF: u64 = 0xc00c_6924;
const SIOCGIFNETMASK: u64 = 0xc020_6925;
const SIOCGIFMTU: u64 = 0xc020_6933;
/// `struct ifreq`: a 16-byte name and 16 bytes of whatever is asked.
const IFREQ: usize = 32;
const IFNAMSIZ: usize = 16;

fn flags(i: &Interface) -> u32 {
    let mut f = IFF_MULTICAST;
    if i.up {
        f |= IFF_UP | IFF_RUNNING;
    }
    if i.loopback {
        f |= IFF_LOOPBACK;
    }
    if i.point_to_point {
        f |= IFF_POINTOPOINT;
    }
    f
}

fn if_type(i: &Interface) -> u8 {
    if i.loopback { IFT_LOOP } else { IFT_OTHER }
}

/// The interface's link-level address: a `sockaddr_dl` with its name and
/// no hardware address.
fn sockaddr_dl(i: &Interface) -> Vec<u8> {
    let name = &i.name.as_bytes()[..i.name.len().min(12)];
    let mut s = vec![0u8; 20];
    s[0] = 20;
    s[1] = AF_LINK;
    s[2..4].copy_from_slice(&i.index.to_le_bytes());
    s[4] = if_type(i);
    s[5] = name.len() as u8;
    s[8..8 + name.len()].copy_from_slice(name);
    s
}

fn sockaddr_in(ip: [u8; 4]) -> Vec<u8> {
    let mut s = vec![0u8; 16];
    s[0] = 16;
    s[1] = AF_INET;
    s[4..8].copy_from_slice(&ip);
    s
}

fn sockaddr_in6(ip: [u8; 16]) -> Vec<u8> {
    let mut s = vec![0u8; 28];
    s[0] = 28;
    s[1] = AF_INET6;
    s[8..24].copy_from_slice(&ip);
    s
}

fn mask4(prefix: u8) -> [u8; 4] {
    (u32::MAX
        .checked_shl(32 - u32::from(prefix.min(32)))
        .unwrap_or(0))
    .to_be_bytes()
}

fn mask6(prefix: u8) -> [u8; 16] {
    (u128::MAX
        .checked_shl(128 - u32::from(prefix.min(128)))
        .unwrap_or(0))
    .to_be_bytes()
}

/// An IPv4 netmask as an interface keeps it: cut after its last byte that
/// is not zero.
fn netmask_in(prefix: u8) -> Vec<u8> {
    let mut s = sockaddr_in(mask4(prefix));
    let len = s[4..8].iter().rposition(|&b| b != 0).map_or(0, |at| at + 5);
    s.truncate(len);
    if let Some(l) = s.first_mut() {
        *l = len as u8;
    }
    s
}

/// `sa` in a message: padded to four bytes (an empty one takes four).
fn padded(sa: &[u8]) -> Vec<u8> {
    let mut v = sa.to_vec();
    v.resize(sa.len().next_multiple_of(4).max(4), 0);
    v
}

/// `struct if_data` (`wide`: `if_data64`), all but the type and MTU zero:
/// the VM counts no packets.
fn if_data(i: &Interface, wide: bool) -> Vec<u8> {
    let mut d = vec![0u8; if wide { 128 } else { 96 }];
    d[0] = if_type(i);
    d[8..12].copy_from_slice(&i.mtu.to_le_bytes());
    d
}

/// The message header every routing message starts with, then `rest`.
fn message(kind: u8, addrs: u32, flags: u32, index: u16, rest: &[u8]) -> Vec<u8> {
    let mut m = vec![0u8; 16];
    m[2] = RTM_VERSION;
    m[3] = kind;
    m[4..8].copy_from_slice(&addrs.to_le_bytes());
    m[8..12].copy_from_slice(&flags.to_le_bytes());
    m[12..14].copy_from_slice(&index.to_le_bytes());
    m.extend_from_slice(rest);
    let len = m.len() as u16;
    m[..2].copy_from_slice(&len.to_le_bytes());
    m
}

/// One address of an interface: an `ifa_msghdr` (the header, then its
/// metric), and the netmask, the address and (IPv4) its far end.
fn address(i: &Interface, mask: &[u8], addr: &[u8], dst: Option<&[u8]>) -> Vec<u8> {
    let mut rest = vec![0u8; 4];
    rest.extend(padded(mask));
    rest.extend(padded(addr));
    let mut addrs = RTA_NETMASK | RTA_IFA;
    if let Some(d) = dst {
        rest.extend(padded(d));
        addrs |= RTA_BRD;
    }
    message(RTM_NEWADDR, addrs, flags(i), i.index, &rest)
}

/// The `NET_RT_IFLIST` (`wide`: `NET_RT_IFLIST2`) answer for `list`:
/// addresses of family `af` (0: all), of interface `only` (0: all).
fn iflist(list: &[Interface], wide: bool, af: i32, only: i32) -> Vec<u8> {
    let mut out = Vec::new();
    for i in list
        .iter()
        .filter(|i| only == 0 || i32::from(i.index) == only)
    {
        let mut rest = Vec::new();
        if wide {
            // The send queue: its length, its limit (`IFQ_MAXLEN`), its
            // drops, and the timer.
            rest.extend_from_slice(&[0u8; 4]);
            rest.extend_from_slice(&50u32.to_le_bytes());
            rest.extend_from_slice(&[0u8; 8]);
        }
        rest.extend(if_data(i, wide));
        rest.extend(padded(&sockaddr_dl(i)));
        let kind = if wide { RTM_IFINFO2 } else { RTM_IFINFO };
        out.extend(message(kind, RTA_IFP, flags(i), i.index, &rest));
        if let Some((ip, prefix)) = i.v4.filter(|_| af == 0 || af == i32::from(AF_INET)) {
            // A loopback's and a tunnel's far end is the address itself.
            let dst = sockaddr_in(ip);
            out.extend(address(
                i,
                &netmask_in(prefix),
                &sockaddr_in(ip),
                Some(&dst),
            ));
        }
        if let Some((ip, prefix)) = i.v6.filter(|_| af == 0 || af == i32::from(AF_INET6)) {
            let mask = sockaddr_in6(mask6(prefix));
            out.extend(address(i, &mask, &sockaddr_in6(ip), None));
        }
    }
    out
}

impl Kernel {
    /// The interfaces the calling task's network namespace has.
    fn darwin_interfaces(&self, cx: &ServiceCtx) -> Vec<Interface> {
        self.net.lock().unwrap().darwin_interfaces(cx.cur.ns.net)
    }

    /// `sysctl`'s interface lists: `{CTL_NET, PF_ROUTE, 0, family,
    /// NET_RT_IFLIST or NET_RT_IFLIST2, interface}`. `None` for any other
    /// name.
    pub(super) fn darwin_iflist(&self, cx: &ServiceCtx, mib: &[i32]) -> Option<Vec<u8>> {
        let &[
            CTL_NET,
            PF_ROUTE,
            0,
            af,
            what @ (NET_RT_IFLIST | NET_RT_IFLIST2),
            only,
        ] = mib
        else {
            return None;
        };
        let list = self.darwin_interfaces(cx);
        Some(iflist(&list, what == NET_RT_IFLIST2, af, only))
    }

    /// The interface ioctls, on a socket: `None` for any other request or
    /// descriptor.
    pub(super) fn darwin_if_ioctl(
        &self,
        cx: &ServiceCtx,
        fd: u64,
        req: u64,
        arg: u64,
        mem: &mut GuestMemory,
    ) -> Option<Call> {
        if !matches!(
            req,
            SIOCGIFFLAGS
                | SIOCGIFADDR
                | SIOCGIFDSTADDR
                | SIOCGIFBRDADDR
                | SIOCGIFCONF
                | SIOCGIFNETMASK
                | SIOCGIFMTU
        ) || !matches!(cx.cur.fds.get(fd as i32), Some(Fd::Socket { .. }))
        {
            return None;
        }
        let list = self.darwin_interfaces(cx);
        let done = |ok: bool| {
            if ok {
                Call::done(0, Post::Bsd)
            } else {
                Call::fail(Errno::EFAULT)
            }
        };
        if req == SIOCGIFCONF {
            // `{int len; char *buf}`, packed: as many whole records as fit,
            // each a name and an address (the link's first).
            let (Ok(room), Ok(buf)) = (mem.read_u32(arg), mem.read_u64(arg + 4)) else {
                return Some(Call::fail(Errno::EFAULT));
            };
            let mut out = Vec::new();
            for i in &list {
                let mut addrs = vec![sockaddr_dl(i)];
                addrs.extend(i.v4.map(|(ip, _)| sockaddr_in(ip)));
                addrs.extend(i.v6.map(|(ip, _)| sockaddr_in6(ip)));
                for sa in addrs {
                    let mut rec = vec![0u8; IFNAMSIZ];
                    let name = &i.name.as_bytes()[..i.name.len().min(IFNAMSIZ - 1)];
                    rec[..name.len()].copy_from_slice(name);
                    rec.extend_from_slice(&sa);
                    rec.resize(rec.len().max(IFREQ), 0);
                    if out.len() + rec.len() <= room as usize {
                        out.extend(rec);
                    }
                }
            }
            let ok = mem.write(buf, &out).is_ok()
                && mem.write(arg, &(out.len() as u32).to_le_bytes()).is_ok();
            return Some(done(ok));
        }
        let Ok(raw) = mem.read_vec(arg, IFREQ) else {
            return Some(Call::fail(Errno::EFAULT));
        };
        let name = raw[..IFNAMSIZ]
            .split(|&b| b == 0)
            .next()
            .unwrap_or_default();
        let Some(i) = list.iter().find(|i| i.name.as_bytes() == name) else {
            return Some(Call::fail(Errno::ENXIO));
        };
        let mut value = [0u8; 16];
        match req {
            SIOCGIFFLAGS => value[..2].copy_from_slice(&(flags(i) as u16).to_le_bytes()),
            SIOCGIFMTU => value[..4].copy_from_slice(&i.mtu.to_le_bytes()),
            _ => {
                // An IPv4 address of the interface, which it may not have;
                // only a loopback or a tunnel has a far end, and neither
                // a broadcast address.
                let Some((ip, prefix)) = i.v4 else {
                    return Some(Call::fail(Errno::EADDRNOTAVAIL));
                };
                let far = i.loopback || i.point_to_point;
                let sa = match req {
                    SIOCGIFADDR => sockaddr_in(ip),
                    SIOCGIFNETMASK => sockaddr_in(mask4(prefix)),
                    SIOCGIFDSTADDR if far => sockaddr_in(ip),
                    _ => return Some(Call::fail(Errno::EADDRNOTAVAIL)),
                };
                value.copy_from_slice(&sa);
            }
        }
        Some(done(mem.write(arg + IFNAMSIZ as u64, &value).is_ok()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lo0() -> Interface {
        let mut one = [0u8; 16];
        one[15] = 1;
        Interface {
            name: "lo0".into(),
            index: 1,
            up: true,
            loopback: true,
            point_to_point: false,
            mtu: 16384,
            v4: Some(([127, 0, 0, 1], 8)),
            v6: Some((one, 128)),
        }
    }

    /// The messages of a list: (type, addrs, index, what follows the
    /// 16-byte header).
    fn messages(mut list: &[u8]) -> Vec<(u8, u32, u16, Vec<u8>)> {
        let mut out = Vec::new();
        while !list.is_empty() {
            let len = usize::from(u16::from_le_bytes([list[0], list[1]]));
            assert_eq!(list[2], RTM_VERSION);
            let addrs = u32::from_le_bytes(list[4..8].try_into().unwrap());
            let index = u16::from_le_bytes([list[12], list[13]]);
            out.push((list[3], addrs, index, list[16..len].to_vec()));
            list = &list[len..];
        }
        out
    }

    #[test]
    fn an_interface_list_is_one_info_message_and_one_per_address() {
        let list = iflist(&[lo0()], false, 0, 0);
        let m = messages(&list);
        assert_eq!(m.len(), 3);
        // if_msghdr: 112 bytes, then the 20-byte link address.
        let (kind, addrs, index, rest) = &m[0];
        assert_eq!(
            (*kind, *addrs, *index, rest.len()),
            (RTM_IFINFO, RTA_IFP, 1, 96 + 20)
        );
        assert_eq!(
            (rest[0], &rest[8..12]),
            (IFT_LOOP, &16384u32.to_le_bytes()[..])
        );
        assert_eq!(&rest[96..104], &[20, AF_LINK, 1, 0, IFT_LOOP, 3, 0, 0]);
        assert_eq!(&rest[104..107], b"lo0");
        let flags = u32::from_le_bytes(list[8..12].try_into().unwrap());
        assert_eq!(flags, IFF_UP | IFF_LOOPBACK | IFF_RUNNING | IFF_MULTICAST);
        // ifa_msghdr: 20 bytes, then the mask (cut to its one byte and
        // padded), the address and the far end.
        let (kind, addrs, _, rest) = &m[1];
        assert_eq!(
            (*kind, *addrs),
            (RTM_NEWADDR, RTA_NETMASK | RTA_IFA | RTA_BRD)
        );
        assert_eq!(&rest[4..12], &[5, AF_INET, 0, 0, 255, 0, 0, 0]);
        assert_eq!(&rest[12..20], &[16, AF_INET, 0, 0, 127, 0, 0, 1]);
        assert_eq!(rest.len(), 4 + 8 + 16 + 16);
        let (_, addrs, _, rest) = &m[2];
        assert_eq!((*addrs, rest.len()), (RTA_NETMASK | RTA_IFA, 4 + 28 + 28));
        assert_eq!(
            (rest[4], rest[5], &rest[12..28]),
            (28, AF_INET6, &[255u8; 16][..])
        );
        // One family, another interface, the wide form.
        assert_eq!(
            messages(&iflist(&[lo0()], false, i32::from(AF_INET6), 0)).len(),
            2
        );
        assert_eq!(iflist(&[lo0()], false, 0, 2), [] as [u8; 0]);
        let wide = messages(&iflist(&[lo0()], true, 0, 0));
        assert_eq!((wide[0].0, wide[0].3.len()), (RTM_IFINFO2, 16 + 128 + 20));
    }

    #[test]
    fn netmasks_are_cut_after_their_last_byte() {
        assert_eq!(netmask_in(24), [7, AF_INET, 0, 0, 255, 255, 255]);
        assert_eq!(netmask_in(32), [8, AF_INET, 0, 0, 255, 255, 255, 255]);
        assert_eq!(netmask_in(10), [6, AF_INET, 0, 0, 255, 192]);
        assert_eq!(mask6(64)[..9], [255, 255, 255, 255, 255, 255, 255, 255, 0]);
        assert_eq!(mask4(0), [0; 4]);
        // No mask at all is an empty address: four zero bytes in a message.
        assert_eq!(padded(&netmask_in(0)), [0; 4]);
    }
}
