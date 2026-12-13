//! Device policies for cgroup v2. Decode the rule format produced by
//! opencontainers/cgroups into a list of comparisons. No guest instruction
//! is ever executed, JITed, or passed to the host kernel.

use super::CgroupTree;
use crate::fs::blockdev;
use std::sync::Arc;

#[derive(Debug)]
struct Rule {
    kind: Option<u32>,
    access: u32,
    major: Option<u32>,
    minor: Option<u32>,
    allow: bool,
}

#[derive(Clone, Debug)]
pub struct DeviceFilter(Arc<[Rule]>);

const EXIT: u64 = 0x95;
const HEADER: [u64; 6] = [
    0x1261, // device type (low 16 bits)
    0x0000_ffff_0000_0254,
    0x1361, // access (high 16 bits)
    0x0000_0010_0000_0374,
    0x0004_1461, // major
    0x0008_1561, // minor
];

impl DeviceFilter {
    pub(crate) const MAX_INSNS: usize = 512;

    /// Only accept complete rules ending in a constant verdict. Every
    /// mismatch must skip exactly to the start of the following rule.
    pub(crate) fn decode(bytes: &[u8]) -> Option<Self> {
        if !bytes.len().is_multiple_of(8) || bytes.len() > Self::MAX_INSNS * 8 {
            return None;
        }
        let insns: Vec<_> = bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| u64::from_le_bytes(*b))
            .collect();
        let mut rest = if insns.len() == 2 {
            &insns[..]
        } else {
            insns.strip_prefix(&HEADER)?
        };
        let mut rules = Vec::new();
        while !rest.is_empty() {
            let end = rest.iter().position(|&i| i == EXIT)?;
            let (body, next) = rest.split_at(end + 1);
            let (&verdict, mut tests) = body[..end].split_last()?;
            if !matches!(verdict as u32, 0xb4 | 0xb7) || verdict >> 32 > 1 {
                return None;
            }
            // An unconditional default is required and must be last.
            if tests.is_empty() != next.is_empty() {
                return None;
            }
            let mut rule = Rule {
                kind: None,
                access: 7,
                major: None,
                minor: None,
                allow: verdict >> 32 == 1,
            };
            while let Some((&op, tail)) = tests.split_first() {
                let value = (op >> 32) as u32;
                let expected = ((tests.len() + 1) as u32) << 16;
                match op as u32 {
                    // mov32 r1,r3; and32 r1,mask; jne r1,r3,next
                    0x31bc if op == 0x31bc && tail.len() >= 2 => {
                        if tail[0] as u32 != 0x0154
                            || tail[0] >> 32 > 7
                            || tail[1] != u64::from((expected - (2 << 16)) | 0x315d)
                        {
                            return None;
                        }
                        rule.access &= (tail[0] >> 32) as u32;
                        tests = &tail[2..];
                    }
                    code if code == expected | 0x0255 && rule.kind.is_none() => {
                        rule.kind = Some(value);
                        tests = tail;
                    }
                    code if code == expected | 0x0455 && rule.major.is_none() => {
                        rule.major = Some(value);
                        tests = tail;
                    }
                    code if code == expected | 0x0555 && rule.minor.is_none() => {
                        rule.minor = Some(value);
                        tests = tail;
                    }
                    _ => return None,
                }
            }
            rules.push(rule);
            rest = next;
        }
        (!rules.is_empty()).then(|| Self(rules.into()))
    }

    fn allows(&self, kind: u32, dev: u64, access: u32) -> bool {
        self.0
            .iter()
            .find(|r| {
                r.kind.is_none_or(|k| k == kind)
                    && access & !r.access == 0
                    && r.major.is_none_or(|m| m == blockdev::major(dev))
                    && r.minor.is_none_or(|m| m == blockdev::minor(dev))
            })
            .is_some_and(|r| r.allow)
    }
}

impl CgroupTree {
    pub(crate) fn has_device_filters(&self) -> bool {
        self.nodes.values().any(|n| n.devices.is_some())
    }

    pub(crate) fn device_filter(&self, node: u32) -> Option<&DeviceFilter> {
        self.nodes.get(&node)?.devices.as_ref()
    }

    pub(crate) fn attach_device_filter(
        &mut self,
        node: u32,
        filter: DeviceFilter,
    ) -> Result<(), crate::abi::errno::Errno> {
        use crate::abi::errno::Errno;
        let n = self.nodes.get_mut(&node).ok_or(Errno::ENOENT)?;
        if n.devices.is_some() {
            return Err(Errno::EEXIST);
        }
        n.devices = Some(filter);
        Ok(())
    }

    pub(crate) fn device_allowed(&self, tid: i32, kind: u32, dev: u64, access: u32) -> bool {
        self.chain(self.node_of(tid)).into_iter().all(|id| {
            self.device_filter(id)
                .is_none_or(|f| f.allows(kind, dev, access))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode(code: &[u64]) -> Option<DeviceFilter> {
        DeviceFilter::decode(
            &code
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
    }

    #[test]
    fn only_the_selected_device_and_access_are_allowed() {
        let mut code = HEADER.to_vec();
        // Character 1:3, read only, deny all others.
        code.extend([
            0x0000_0002_0007_0255,
            0x31bc,
            0x0000_0002_0000_0154,
            0x0004_315d,
            0x0000_0001_0003_0455,
            0x0000_0003_0002_0555,
            0x0000_0001_0000_00b4,
            EXIT,
            0xb4,
            EXIT,
        ]);
        let f = decode(&code).unwrap();
        let null = blockdev::makedev(1, 3);
        assert!(f.allows(2, null, 2));
        assert!(!f.allows(2, null, 4));
        assert!(!f.allows(2, null, 6));
        assert!(!f.allows(1, null, 2));
        assert!(!f.allows(2, blockdev::makedev(1, 5), 2));
        assert!(!f.allows(2, blockdev::makedev(2, 3), 2));
        assert!(decode(&code[..code.len() - 2]).is_none());
        code[6] -= 1 << 16;
        assert!(decode(&code).is_none());
    }

    #[test]
    fn reject_other_instructions_and_partial_rules() {
        for code in [
            &[][..],
            &[EXIT],
            &[0x85, EXIT],
            &[0xb7, EXIT, 0xb4, EXIT],
            &HEADER,
        ] {
            assert!(decode(code).is_none());
        }
        assert!(DeviceFilter::decode(&[0; 9]).is_none());
        assert!(decode(&[0xb7, EXIT]).is_some());
    }
}
