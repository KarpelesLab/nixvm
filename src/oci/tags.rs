//! What an image cache remembers of a tag, and when a start asks the registry
//! again.
//!
//! A tag (`python:3.13`) is the registry's to say: only it knows which image
//! the name stands for today. Asking costs a round trip at every start, and
//! fails without a network, so the cache keeps a [`TagRecord`] of the answer
//! — the digest the tag named, and when — and a [`PullPolicy`] says whether a
//! start may go by it, as `docker run --pull` does.
//!
//! The record is a small text file anyone who can write the cache can write,
//! and a disk can damage: [`TagRecord::parse`] takes nothing from it on
//! trust, and what it names is only ever a digest — the content is checked
//! against it exactly as for a reference that named the digest itself.

use super::{Platform, Reference, is_digest};

/// Whether a start asks the registry what a tag names
/// (`nixvm run --pull`, `NIXVM_PULL`), as `docker run --pull` does.
///
/// A reference by digest names its content itself: once that is in the
/// cache it is started from there under every policy.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum PullPolicy {
    /// Ask only for what the cache doesn't have: a tag resolved before, whose
    /// image is still in the cache, starts from there with no request at
    /// all.
    #[default]
    Missing,
    /// Ask what a tag names at every start, and pull what it names now if
    /// that changed.
    Always,
    /// Never touch the network: what isn't in the cache is an error.
    Never,
}

impl PullPolicy {
    /// `missing`, `always` or `never`, in any case.
    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "missing" | "if-not-present" | "ifnotpresent" => Some(Self::Missing),
            "always" => Some(Self::Always),
            "never" => Some(Self::Never),
            _ => None,
        }
    }

    /// The policy `NIXVM_PULL` names in the installed settings
    /// ([`crate::env::Env`]), if it is set to anything.
    ///
    /// # Errors
    /// A value that is none of the three: said, rather than taken for the
    /// default, since `never` is a promise not to touch the network.
    pub fn from_env() -> Result<Option<Self>, String> {
        match crate::env::var("NIXVM_PULL").filter(|v| !v.trim().is_empty()) {
            None => Ok(None),
            Some(v) => Self::parse(&v).map(Some).ok_or_else(|| {
                format!("NIXVM_PULL is `{v}`: it is one of missing, always and never")
            }),
        }
    }

    /// The name [`PullPolicy::parse`] reads.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Missing => "missing",
            Self::Always => "always",
            Self::Never => "never",
        }
    }
}

impl core::fmt::Display for PullPolicy {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.name())
    }
}

/// The first line of a record: what it is, and the version of its layout.
const MAGIC: &str = "nixvm-tag 1";

/// No record is longer than this: a name (a registry, a repository and a tag
/// of 128 bytes at most), a platform, a digest and a time.
pub const MAX_TAG_RECORD: usize = 1024;

/// What a tag named when the registry was last asked.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TagRecord {
    /// The image as named, in full: `docker.io/library/python:3.13`.
    pub name: String,
    /// The platform it was resolved for (an index names one image each).
    pub platform: Platform,
    /// The digest the registry gave for the tag: an index's, or an image
    /// manifest's.
    pub digest: String,
    /// When, in seconds since the Unix epoch.
    pub resolved: u64,
}

impl TagRecord {
    /// The record of `reference` (which names a tag) for `platform`.
    #[must_use]
    pub fn new(reference: &Reference, platform: Platform, digest: &str, resolved: u64) -> Self {
        Self {
            name: reference.to_string(),
            platform,
            digest: digest.to_ascii_lowercase(),
            resolved,
        }
    }

    /// The name of the file a cache keeps the record of `reference` for
    /// `platform` in: the hex SHA-256 of the two, so that no tag — a
    /// registry's word, up to 128 bytes of nearly anything — is ever a path.
    #[must_use]
    pub fn file_name(reference: &Reference, platform: Platform) -> String {
        crate::image::hex(&crate::image::sha256_bytes(
            format!("{reference} {platform}").as_bytes(),
        ))
    }

    /// The record as its file holds it.
    #[must_use]
    pub fn encode(&self) -> String {
        format!(
            "{MAGIC}\n{}\n{}\n{}\n{}\n",
            self.name, self.platform, self.digest, self.resolved
        )
    }

    /// Read a record's file. `None` for anything that isn't exactly one: too
    /// long, not text, another version, a name that isn't an image's by tag
    /// in the form [`TagRecord::new`] writes, a platform or a digest that
    /// isn't one, a time that isn't a number, or a line too many.
    #[must_use]
    pub fn parse(data: &[u8]) -> Option<Self> {
        if data.len() > MAX_TAG_RECORD {
            return None;
        }
        let text = core::str::from_utf8(data).ok()?;
        let text = text.strip_suffix('\n')?;
        let mut lines = text.split('\n');
        if lines.next()? != MAGIC {
            return None;
        }
        let (name, platform, digest, resolved) =
            (lines.next()?, lines.next()?, lines.next()?, lines.next()?);
        if lines.next().is_some() {
            return None;
        }
        // The name as written: what parses to itself, and names a tag.
        if name.chars().any(|c| c.is_control() || c.is_whitespace()) {
            return None;
        }
        let reference = Reference::parse(name).ok()?;
        if reference.is_digest() || reference.to_string() != name {
            return None;
        }
        let platform = Platform::from_name(platform).filter(|p| p.to_string() == platform)?;
        if !is_digest(digest) || digest.bytes().any(|b| b.is_ascii_uppercase()) {
            return None;
        }
        // (A leading `+` or zeros are no number `encode` writes.)
        if resolved.is_empty()
            || resolved.len() > 20
            || !resolved.bytes().all(|b| b.is_ascii_digit())
            || (resolved.len() > 1 && resolved.starts_with('0'))
        {
            return None;
        }
        Some(Self {
            name: name.to_string(),
            platform,
            digest: digest.to_string(),
            resolved: resolved.parse().ok()?,
        })
    }

    /// Whether this is the record of `reference` for `platform`: a file
    /// under another's name (moved there, or written there) says nothing
    /// about this one.
    #[must_use]
    pub fn is_for(&self, reference: &Reference, platform: Platform) -> bool {
        !reference.is_digest() && self.platform == platform && self.name == reference.to_string()
    }

    /// The image this record stands for, by digest:
    /// `docker.io/library/python@sha256:…`.
    #[must_use]
    pub fn pinned(&self) -> Option<String> {
        let reference = Reference::parse(&self.name).ok()?;
        Some(format!(
            "{}/{}@{}",
            reference.registry, reference.repository, self.digest
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DIGEST: &str = "sha256:49340b346798875b5592e5d420241f2f9cfba5f47e62ebb1446a1b34734e898f";

    fn record() -> TagRecord {
        let r = Reference::parse("python:3.13").unwrap();
        TagRecord::new(&r, Platform::Amd64, DIGEST, 1_766_000_000)
    }

    #[test]
    fn a_policy_reads_its_names() {
        assert_eq!(PullPolicy::parse("missing"), Some(PullPolicy::Missing));
        assert_eq!(PullPolicy::parse("Always"), Some(PullPolicy::Always));
        assert_eq!(PullPolicy::parse(" never "), Some(PullPolicy::Never));
        assert_eq!(
            PullPolicy::parse("if-not-present"),
            Some(PullPolicy::Missing)
        );
        assert_eq!(PullPolicy::parse(""), None);
        assert_eq!(PullPolicy::parse("sometimes"), None);
        assert_eq!(PullPolicy::default(), PullPolicy::Missing);
        for p in [PullPolicy::Missing, PullPolicy::Always, PullPolicy::Never] {
            assert_eq!(PullPolicy::parse(p.name()), Some(p));
            assert_eq!(p.to_string(), p.name());
        }
    }

    #[test]
    fn a_record_reads_back_what_was_written() {
        let rec = record();
        assert_eq!(rec.name, "docker.io/library/python:3.13");
        let text = rec.encode();
        assert_eq!(TagRecord::parse(text.as_bytes()), Some(rec.clone()));
        assert_eq!(
            rec.pinned().as_deref(),
            Some(format!("docker.io/library/python@{DIGEST}").as_str())
        );
        let r = Reference::parse("python:3.13").unwrap();
        assert!(rec.is_for(&r, Platform::Amd64));
        assert!(!rec.is_for(&r, Platform::Arm64));
        assert!(!rec.is_for(&Reference::parse("python:3.12").unwrap(), Platform::Amd64));
        // Each name and platform has a file of its own, named by no part of
        // either.
        let name = TagRecord::file_name(&r, Platform::Amd64);
        assert_eq!(name.len(), 64);
        assert!(name.bytes().all(|b| b.is_ascii_hexdigit()));
        assert_ne!(name, TagRecord::file_name(&r, Platform::Arm64));
        assert_ne!(
            name,
            TagRecord::file_name(&Reference::parse("python:3.12").unwrap(), Platform::Amd64)
        );
    }

    #[test]
    fn a_record_that_is_not_exactly_one_is_no_record() {
        let good = record().encode();
        assert!(TagRecord::parse(good.as_bytes()).is_some());
        let lines: Vec<&str> = good.lines().collect();
        let with = |i: usize, line: &str| {
            let mut l = lines.clone();
            l[i] = line;
            l.join("\n") + "\n"
        };
        let upper = DIGEST.to_ascii_uppercase().replace("SHA256", "sha256");
        let long = format!("docker.io/library/python:{}", "a".repeat(MAX_TAG_RECORD));
        let bad = [
            String::new(),
            "\n".to_string(),
            good.trim_end().to_string(),
            good.clone() + "\n",
            good.clone() + "more\n",
            good.replace('\n', "\r\n"),
            with(0, "nixvm-tag 2"),
            with(0, "nixvm-tag"),
            // Not a tag, not as written, not a name.
            with(1, &format!("docker.io/library/python@{DIGEST}")),
            with(1, "python:3.13"),
            with(1, "docker.io/library/python"),
            with(1, "docker.io/library/Python:3.13"),
            with(1, "docker.io/library/python:3.13 "),
            with(1, "docker.io/library/python:3\t13"),
            with(1, "docker.io/library/python:3\u{1b}[2J"),
            with(1, "../../etc/passwd"),
            with(1, &long),
            with(2, "amd64"),
            with(2, "linux/s390x"),
            with(2, "linux/arm"),
            with(2, ""),
            with(3, "sha256:1234"),
            with(3, &DIGEST.replace("sha256", "sha512")),
            with(3, &upper),
            with(3, &format!("{DIGEST}/../x")),
            with(3, ""),
            with(4, ""),
            with(4, "-1"),
            with(4, "+1"),
            with(4, "01"),
            with(4, "1.5"),
            with(4, "99999999999999999999999"),
            with(4, "18446744073709551616"),
        ];
        for b in &bad {
            assert_eq!(TagRecord::parse(b.as_bytes()), None, "{b:?}");
        }
        assert_eq!(TagRecord::parse(&[0xff, 0xfe, b'\n']), None);
        assert_eq!(TagRecord::parse(&vec![b'a'; MAX_TAG_RECORD + 1]), None);
        // The newest time a record can hold reads back.
        let last = with(4, "18446744073709551615");
        assert_eq!(
            TagRecord::parse(last.as_bytes()).map(|r| r.resolved),
            Some(u64::MAX)
        );
    }
}
