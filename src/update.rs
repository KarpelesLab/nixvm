//! Self-update from GitHub releases, on demand.
//!
//! Official builds are made by the release workflow, which sets
//! `NIXVM_RELEASE_TARGET` at compile time to the platform of the archive they
//! ship in (`linux-x86_64`, `linux-aarch64`, `macos-universal`); the CLI
//! passes that target here. Nothing in this module runs unless asked: there's
//! no background check, since nixvm runs in scripts and is a sandbox tool.
//!
//! An update ([`update`]) reads the repository's latest release, and when it
//! is newer:
//!
//! 1. downloads the release's `SHA256SUMS` and the archive for this target
//!    (`nixvm-<tag>-<target>.tar.gz`), and checks the archive's SHA-256
//!    against the sums before anything reads it;
//! 2. decompresses it and takes `bin/nixvm` out of it;
//! 3. writes that next to the running executable (same permissions, synced
//!    to disk), runs it with `--version` and requires the exact version line
//!    it should print (`nixvm <version> (<target>)`);
//! 4. renames it over the executable atomically, so the path holds the old
//!    binary or the new one, never half of one. The running process keeps
//!    its own copy. The new one takes effect on the next run.
//!
//! For a live handoff, [`prepare`] stops before step 4. The caller can start
//! the staged executable and wait for successful restore before calling
//! [`Prepared::commit`]. Dropping the update discards the staged executable.
//!
//! The bytes are installed as shipped, so the macOS binary keeps its
//! embedded code signature (with the hypervisor entitlement); a fresh file
//! rather than an overwrite also keeps macOS's per-file signature cache
//! honest. Only `nixvm` is replaced: the archive's `run-elf` / `run-elf-x86`
//! development harnesses are not.

use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use crate::http::Http;
use crate::image::{hex, sha256_bytes};
use crate::oci::json;

/// Where releases are published.
pub const REPO: &str = "KarpelesLab/nixvm";
/// GitHub's API.
pub const DEFAULT_API: &str = "https://api.github.com";
/// The checksums file published with each release (`sha256sum` output).
pub const SUMS_ASSET: &str = "SHA256SUMS";
/// The archive member that is the binary.
const BINARY_MEMBER: &str = "bin/nixvm";

/// The most the release JSON / checksums may weigh.
const MAX_META: usize = 4 << 20;
/// The most an archive download may weigh.
const MAX_ARCHIVE: usize = 512 << 20;
/// The most an archive may decompress to.
const MAX_TAR: u64 = 1 << 30;
/// How long the new binary gets to print its version.
const TEST_RUN_TIMEOUT: Duration = Duration::from_secs(30);

/// A release version: `major.minor.patch`. Ordered as versions are.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Version(pub u64, pub u64, pub u64);

impl Version {
    /// `v1.2.3` or `1.2.3`. Anything else (pre-releases such as `1.2.3-rc1`
    /// included) is `None`: those aren't offered as updates.
    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        let mut parts = s.strip_prefix('v').unwrap_or(s).split('.');
        let mut next = || {
            let p = parts.next()?;
            // `+1` / `-1` / empty parse as u64 or fail oddly; digits only.
            if p.is_empty() || !p.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            p.parse::<u64>().ok()
        };
        let v = Self(next()?, next()?, next()?);
        parts.next().is_none().then_some(v)
    }
}

impl core::fmt::Display for Version {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}.{}.{}", self.0, self.1, self.2)
    }
}

/// What `nixvm --version` prints: `nixvm 0.0.11 (linux-x86_64)` for an
/// official build of that target, `nixvm 0.0.11 (built from source)`
/// otherwise.
#[must_use]
pub fn version_line(version: &str, target: Option<&str>) -> String {
    match target {
        Some(t) => format!("nixvm {version} ({t})"),
        None => format!("nixvm {version} (built from source)"),
    }
}

/// A downloadable file of a release.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Asset {
    pub name: String,
    pub url: String,
}

/// A published release: its tag, version and files.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Release {
    /// As tagged: `v0.0.12`.
    pub tag: String,
    pub version: Version,
    pub assets: Vec<Asset>,
}

impl Release {
    /// Parse GitHub's release JSON (`/repos/…/releases/latest`).
    pub fn parse(json: &[u8]) -> Result<Self, String> {
        let v = json::parse(json).map_err(|e| format!("the release isn't JSON: {e}"))?;
        let tag = v
            .str_at("tag_name")
            .ok_or("the release has no tag_name")?
            .to_string();
        let version =
            Version::parse(&tag).ok_or_else(|| format!("unrecognized release tag {tag:?}"))?;
        let assets = v
            .get("assets")
            .map(json::Value::as_array)
            .unwrap_or_default()
            .iter()
            .filter_map(|a| {
                Some(Asset {
                    name: a.str_at("name")?.to_string(),
                    url: a.str_at("browser_download_url")?.to_string(),
                })
            })
            .collect();
        Ok(Self {
            tag,
            version,
            assets,
        })
    }

    /// The archive holding the build for `target` (`linux-x86_64`, …), as
    /// the release workflow names it.
    #[must_use]
    pub fn archive_name(&self, target: &str) -> String {
        format!("nixvm-{}-{target}.tar.gz", self.tag)
    }

    /// The asset called `name`.
    #[must_use]
    pub fn asset(&self, name: &str) -> Option<&Asset> {
        self.assets.iter().find(|a| a.name == name)
    }
}

/// The SHA-256 `sums` (`sha256sum` output: `<hex>  <name>`, or
/// `<hex> *<name>` in binary mode) gives for `name`.
#[must_use]
pub fn checksum_for(sums: &str, name: &str) -> Option<[u8; 32]> {
    sums.lines().find_map(|l| {
        let (hash, file) = l.trim_end_matches('\r').split_once(char::is_whitespace)?;
        let file = file.trim_start();
        let file = file.strip_prefix('*').unwrap_or(file);
        if file != name {
            return None;
        }
        crate::image::parse_hex(&hash.to_ascii_lowercase())
    })
}

/// The latest release, from the API at `api` (normally [`DEFAULT_API`]).
pub fn latest_release(api: &str) -> Result<Release, String> {
    let url = format!("{}/repos/{REPO}/releases/latest", api.trim_end_matches('/'));
    let body = get(&url, MAX_META, &[("Accept", "application/vnd.github+json")])?;
    Release::parse(&body)
}

/// Download `release`'s archive for `target`, verify it against the
/// release's `SHA256SUMS`, and take the `nixvm` binary out of it.
/// `progress` hears what's happening, a line at a time.
pub fn fetch_binary(
    release: &Release,
    target: &str,
    progress: &mut dyn FnMut(&str),
) -> Result<Vec<u8>, String> {
    let tag = &release.tag;
    let name = release.archive_name(target);
    let archive = release
        .asset(&name)
        .ok_or_else(|| format!("release {tag} has no {name} (no build for {target}?)"))?;
    let sums = release
        .asset(SUMS_ASSET)
        .ok_or_else(|| format!("release {tag} has no {SUMS_ASSET}; not installing unverified"))?;

    let sums = get(&sums.url, MAX_META, &[])?;
    let sums = String::from_utf8(sums).map_err(|_| format!("{SUMS_ASSET} isn't text"))?;
    let expected = checksum_for(&sums, &name)
        .ok_or_else(|| format!("{SUMS_ASSET} of {tag} doesn't list {name}"))?;

    progress(&format!("downloading {name}"));
    let data = get(&archive.url, MAX_ARCHIVE, &[])?;
    // Nothing reads the download before its digest matches.
    let actual = sha256_bytes(&data);
    if actual != expected {
        return Err(format!(
            "{name}: sha256 {} doesn't match {SUMS_ASSET} ({}); not installing it",
            hex(&actual),
            hex(&expected)
        ));
    }
    progress(&format!("sha256 {} matches {SUMS_ASSET}", hex(&actual)));

    let tar = crate::fs::tar::gunzip(&data, MAX_TAR).map_err(|e| format!("{name}: {e}"))?;
    let binary = crate::fs::tar::find_file(&tar, BINARY_MEMBER)
        .ok_or_else(|| format!("{name} has no {BINARY_MEMBER}"))?;
    if binary.is_empty() {
        return Err(format!("{name}: {BINARY_MEMBER} is empty"));
    }
    Ok(binary.to_vec())
}

/// Keep each path's file open to prevent inode reuse. Commit can lock the
/// original installation without creating a persistent lock file.
#[derive(Debug)]
struct TrackedFile {
    path: PathBuf,
    file: fs::File,
    metadata: fs::Metadata,
}

impl TrackedFile {
    fn open(exe: &Path) -> Result<Self, String> {
        let fail = |e| format!("{}: {e}", exe.display());
        let path = std::path::absolute(exe).map_err(fail)?;
        let metadata = fs::symlink_metadata(&path).map_err(fail)?;
        if !metadata.is_file() {
            return Err(format!("{} is not a regular file", path.display()));
        }
        let file = fs::File::open(&path).map_err(fail)?;
        if !same_file(&file.metadata().map_err(fail)?, &metadata) {
            return Err(format!("{} changed during update", path.display()));
        }
        Ok(Self {
            path,
            file,
            metadata,
        })
    }

    fn stage(self, binary: &[u8], expect: &str) -> Result<Staged, String> {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static NEXT: AtomicUsize = AtomicUsize::new(0);

        let exe = &self.path;
        let dir = exe
            .parent()
            .ok_or_else(|| format!("{} has no directory", exe.display()))?;
        let mut opts = fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(any(unix, nixvm_linux))]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o700);
        }
        // Multiple handoffs can be in flight in a single process. Never
        // remove a stale name or a sibling update to make room for this one.
        let (tmp, file) = loop {
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let tmp = dir.join(format!(".nixvm.update-{}-{n}", std::process::id()));
            match opts.open(&tmp) {
                Ok(file) => break (tmp, file),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(e) => {
                    let why = match e.kind() {
                        std::io::ErrorKind::PermissionDenied => "permission denied",
                        std::io::ErrorKind::ReadOnlyFilesystem => "read-only filesystem",
                        _ => return Err(format!("{}: {e}", tmp.display())),
                    };
                    return Err(format!(
                        "can't write to {} ({why}): run `nixvm update` as a user \
                         who can replace {}",
                        dir.display(),
                        exe.display()
                    ));
                }
            }
        };
        let metadata = file.metadata().map_err(|e| {
            let _ = fs::remove_file(&tmp);
            format!("{}: {e}", tmp.display())
        })?;
        let mut staged = Staged {
            dest: self,
            tmp: Self {
                path: tmp,
                file,
                metadata,
            },
        };
        let tmp = &staged.tmp.path;
        let file = &mut staged.tmp.file;
        file.write_all(binary)
            .map_err(|e| format!("writing {}: {e}", tmp.display()))?;
        // Preserve executable permissions but never carry over set-id bits.
        #[cfg(any(unix, nixvm_linux))]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = (staged.dest.metadata.permissions().mode() & 0o777) | 0o100;
            file.set_permissions(fs::Permissions::from_mode(mode))
                .map_err(|e| format!("{}: {e}", tmp.display()))?;
        }
        file.sync_all()
            .map_err(|e| format!("syncing {}: {e}", tmp.display()))?;
        staged.tmp.metadata = file
            .metadata()
            .map_err(|e| format!("{}: {e}", tmp.display()))?;
        // Executing requires closing the writer. Retain a read handle
        // throughout validation and the handoff, including cleanup.
        *file = fs::File::open(tmp).map_err(|e| format!("{}: {e}", tmp.display()))?;
        staged.tmp.check_unchanged()?;
        let got = test_run(tmp)?;
        if got != expect {
            return Err(format!(
                "the downloaded binary reports {got:?}, not {expect:?}; not installing it"
            ));
        }
        staged.tmp.check_unchanged()?;
        staged.dest.check_unchanged()?;
        Ok(staged)
    }

    fn check_unchanged(&self) -> Result<(), String> {
        let path = &self.path;
        let expected = &self.metadata;
        let now = fs::symlink_metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let unchanged = same_file(&now, expected)
            && now.is_file()
            && now.len() == expected.len()
            && now.modified().ok() == expected.modified().ok()
            && now.permissions() == expected.permissions();
        #[cfg(any(unix, nixvm_linux))]
        let unchanged = {
            use std::os::unix::fs::MetadataExt;
            unchanged
                && (now.ctime(), now.ctime_nsec()) == (expected.ctime(), expected.ctime_nsec())
        };
        if !unchanged {
            return Err(format!(
                "{} changed during update, refusing to install",
                path.display()
            ));
        }
        Ok(())
    }
}

#[cfg(any(unix, nixvm_linux))]
fn same_file(a: &fs::Metadata, b: &fs::Metadata) -> bool {
    use std::os::unix::fs::MetadataExt;
    a.dev() == b.dev() && a.ino() == b.ino()
}

#[cfg(not(any(unix, nixvm_linux)))]
fn same_file(a: &fs::Metadata, b: &fs::Metadata) -> bool {
    a.created().ok() == b.created().ok()
}

#[derive(Debug)]
struct Staged {
    dest: TrackedFile,
    tmp: TrackedFile,
}

impl Drop for Staged {
    fn drop(&mut self) {
        if fs::symlink_metadata(&self.tmp.path).is_ok_and(|m| same_file(&m, &self.tmp.metadata)) {
            let _ = fs::remove_file(&self.tmp.path);
        }
    }
}

impl Staged {
    fn commit(self) -> Result<(), String> {
        let exe = &self.dest.path;
        // Serialize the final check and rename across nixvm processes, never
        // across network I/O or waiting for a child to restore.
        self.dest
            .file
            .try_lock()
            .map_err(|e| format!("locking {} for update: {e}", exe.display()))?;
        self.tmp.check_unchanged()?;
        self.dest.check_unchanged()?;
        fs::rename(&self.tmp.path, exe).map_err(|e| format!("replacing {}: {e}", exe.display()))?;
        // Best effort: some operating systems cannot sync directories.
        if let Some(dir) = exe.parent()
            && let Ok(d) = fs::File::open(dir)
        {
            let _ = d.sync_all();
        }
        Ok(())
    }
}

/// Write and sync `binary` beside `exe`, verify its `--version` output against
/// `expect`, then atomically replace `exe`. Pass the resolved path of a
/// readable executable in a trusted directory.
pub fn install(exe: &Path, binary: &[u8], expect: &str) -> Result<(), String> {
    TrackedFile::open(exe)?.stage(binary, expect)?.commit()
}

/// The first line `<bin> --version` prints, if it exits successfully within
/// [`TEST_RUN_TIMEOUT`].
fn test_run(bin: &Path) -> Result<String, String> {
    let fail = |e: &dyn core::fmt::Display| format!("the downloaded binary doesn't run here: {e}");
    // A file just written can briefly be "busy" when another thread forked
    // while it was open (the child holds the descriptor until it execs).
    let mut tries = 0;
    let mut child = loop {
        match Command::new(bin)
            .arg("--version")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
        {
            Ok(c) => break c,
            Err(e) if e.kind() == std::io::ErrorKind::ExecutableFileBusy && tries < 50 => {
                tries += 1;
                std::thread::sleep(Duration::from_millis(20));
            }
            Err(e) => return Err(fail(&e)),
        }
    };
    let start = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(s)) => break s,
            Ok(None) if start.elapsed() < TEST_RUN_TIMEOUT => {
                std::thread::sleep(Duration::from_millis(20));
            }
            Ok(None) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(fail(&"`--version` didn't finish"));
            }
            Err(e) => return Err(fail(&e)),
        }
    };
    let mut out = Vec::new();
    if let Some(mut s) = child.stdout.take() {
        use std::io::Read as _;
        let _ = s.by_ref().take(4096).read_to_end(&mut out);
    }
    if !status.success() {
        return Err(fail(&format!("`--version` failed ({status})")));
    }
    Ok(String::from_utf8_lossy(&out)
        .lines()
        .next()
        .unwrap_or("")
        .trim()
        .to_string())
}

/// What [`update`] did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Outcome {
    /// Nothing newer than `current` is released.
    UpToDate { latest: Release },
    /// `latest` was installed.
    Installed { latest: Release },
}

/// A verified release ready to launch. Dropping it without committing
/// removes the staged executable and leaves the current installation intact.
#[derive(Debug)]
#[must_use]
pub struct Prepared {
    staged: Staged,
    version: Version,
}

impl Prepared {
    /// Absolute path to the staged executable, valid until commit or drop.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.staged.tmp.path
    }

    /// The release version verified by running the staged executable.
    #[must_use]
    pub fn version(&self) -> Version {
        self.version
    }

    /// Atomically install this release if the original and staged files
    /// are still unchanged. A failed commit also discards the staged file.
    pub fn commit(self) -> Result<(), String> {
        self.staged.commit()
    }
}

fn prepare_release(
    api: &str,
    target: &str,
    current: &str,
    exe: &Path,
    progress: &mut dyn FnMut(&str),
) -> Result<(Release, Option<Prepared>), String> {
    let current = Version::parse(current)
        .ok_or_else(|| format!("this build's version {current:?} isn't a release version"))?;
    // Capture before any network operation, but up-to-date checks do not
    // require a readable or writable installation.
    let dest = TrackedFile::open(exe);
    let latest = latest_release(api)?;
    let version = latest.version;
    if version <= current {
        return Ok((latest, None));
    }
    let dest = dest?;
    progress(&format!("updating nixvm {current} to {version}"));
    let binary = fetch_binary(&latest, target, progress)?;
    let expect = version_line(&version.to_string(), Some(target));
    let staged = dest.stage(&binary, &expect)?;
    Ok((latest, Some(Prepared { staged, version })))
}

/// Download and verify a newer release, staging it beside `exe` for a live
/// handoff. Returns `None` if the latest release is at or below `current`.
/// As with [`install`], pass a resolved executable path in a trusted directory.
pub fn prepare(
    api: &str,
    target: &str,
    current: &str,
    exe: &Path,
    progress: &mut dyn FnMut(&str),
) -> Result<Option<Prepared>, String> {
    prepare_release(api, target, current, exe, progress).map(|(_, prepared)| prepared)
}

/// Update the executable at `exe`, an official build of `target` at version
/// `current`, to the latest release from the API at `api`, if that's newer.
pub fn update(
    api: &str,
    target: &str,
    current: &str,
    exe: &Path,
    progress: &mut dyn FnMut(&str),
) -> Result<Outcome, String> {
    let (latest, prepared) = prepare_release(api, target, current, exe, progress)?;
    if let Some(prepared) = prepared {
        prepared.commit()?;
        Ok(Outcome::Installed { latest })
    } else {
        Ok(Outcome::UpToDate { latest })
    }
}

/// `GET url`, at most `limit` bytes; anything but a `200` is an error.
fn get(url: &str, limit: usize, headers: &[(&str, &str)]) -> Result<Vec<u8>, String> {
    let headers: Vec<(String, String)> = headers
        .iter()
        .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
        .collect();
    let reply = Http::default().get(url, &headers, limit)?;
    match reply.status {
        200 => Ok(reply.body),
        403 | 429 if url.contains("api.github.com") => Err(format!(
            "{url}: HTTP {} (GitHub's API rate limit? try again later)",
            reply.status
        )),
        s => Err(format!("{url}: HTTP {s}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::test_server::{Req, Resp, serve_later};
    use std::path::PathBuf;
    use std::sync::Arc;

    #[test]
    fn versions() {
        assert_eq!(Version::parse("v1.2.3"), Some(Version(1, 2, 3)));
        assert_eq!(Version::parse("0.10.0"), Some(Version(0, 10, 0)));
        assert!(Version::parse("v0.10.0") > Version::parse("v0.9.9"));
        assert!(Version::parse("v0.0.12") > Version::parse("0.0.11"));
        assert!(Version::parse("1.0.0") > Version::parse("0.99.99"));
        assert_eq!(Version::parse("v0.0.11"), Version::parse("0.0.11"));
        for bad in [
            "v1.2.3-rc1",
            "v1.2",
            "v1.2.3.4",
            "",
            "v",
            "1..3",
            "+1.2.3",
            "1.2.+3",
        ] {
            assert_eq!(Version::parse(bad), None, "{bad}");
        }
        assert!(Version::parse(env!("CARGO_PKG_VERSION")).is_some());
        assert_eq!(Version(0, 0, 12).to_string(), "0.0.12");
    }

    #[test]
    fn version_lines() {
        assert_eq!(
            version_line("0.0.11", Some("linux-x86_64")),
            "nixvm 0.0.11 (linux-x86_64)"
        );
        assert_eq!(
            version_line("0.0.11", None),
            "nixvm 0.0.11 (built from source)"
        );
    }

    #[test]
    fn checksums() {
        let a = "AB".repeat(32);
        let b = "cd".repeat(32);
        let sums = format!(
            "{a}  nixvm-v0.0.12-linux-x86_64.tar.gz\n\
             {b} *nixvm-v0.0.12-macos-universal.tar.gz\r\n\
             12  nixvm-v0.0.12-linux-aarch64.tar.gz\n"
        );
        assert_eq!(
            checksum_for(&sums, "nixvm-v0.0.12-linux-x86_64.tar.gz"),
            Some([0xab; 32])
        );
        assert_eq!(
            checksum_for(&sums, "nixvm-v0.0.12-macos-universal.tar.gz"),
            Some([0xcd; 32])
        );
        // Not a whole digest.
        assert_eq!(
            checksum_for(&sums, "nixvm-v0.0.12-linux-aarch64.tar.gz"),
            None
        );
        // Names match whole, not by prefix.
        assert_eq!(checksum_for(&sums, "nixvm-v0.0.12-linux-x86_64.tar"), None);
        assert_eq!(checksum_for(&sums, "other"), None);
    }

    const RELEASE_JSON: &str = r#"{
        "url": "https://api.github.com/repos/KarpelesLab/nixvm/releases/1",
        "tag_name": "v0.0.12",
        "name": "v0.0.12",
        "assets": [
            {"name": "nixvm-v0.0.12-linux-x86_64.tar.gz", "size": 3,
             "browser_download_url": "https://example.invalid/x86"},
            {"name": "nixvm-v0.0.12-linux-aarch64.tar.gz",
             "browser_download_url": "https://example.invalid/arm"},
            {"name": "nixvm-v0.0.12-macos-universal.tar.gz",
             "browser_download_url": "https://example.invalid/mac"},
            {"name": "SHA256SUMS", "browser_download_url": "https://example.invalid/sums"},
            {"name": "no-url"}
        ]
    }"#;

    #[test]
    fn picks_the_asset_for_the_target() {
        let r = Release::parse(RELEASE_JSON.as_bytes()).unwrap();
        assert_eq!(r.tag, "v0.0.12");
        assert_eq!(r.version, Version(0, 0, 12));
        assert_eq!(r.assets.len(), 4);
        for (target, url) in [
            ("linux-x86_64", "https://example.invalid/x86"),
            ("linux-aarch64", "https://example.invalid/arm"),
            ("macos-universal", "https://example.invalid/mac"),
        ] {
            let name = r.archive_name(target);
            assert_eq!(name, format!("nixvm-v0.0.12-{target}.tar.gz"));
            assert_eq!(r.asset(&name).unwrap().url, url);
        }
        assert!(r.asset(&r.archive_name("linux-riscv64")).is_none());
        assert!(r.asset(SUMS_ASSET).is_some());

        assert!(Release::parse(br#"{"tag_name": "v1.0.0-rc1"}"#).is_err());
        assert!(Release::parse(br#"{"message": "Not Found"}"#).is_err());
        assert!(Release::parse(b"<html>").is_err());
        assert_eq!(
            Release::parse(br#"{"tag_name": "v1.0.0"}"#).unwrap().assets,
            []
        );
    }

    /// A fresh, empty directory for one test.
    fn temp_dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("nixvm-update-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    /// A stand-in for a nixvm binary: prints `line` for `--version`.
    fn fake_binary(line: &str) -> Vec<u8> {
        format!("#!/bin/sh\necho '{line}'\n").into_bytes()
    }

    #[test]
    fn install_swaps_in_a_working_binary_only() {
        use std::os::unix::fs::PermissionsExt;
        let dir = temp_dir("install");
        let exe = dir.join("nixvm");
        fs::write(&exe, "old").unwrap();
        fs::set_permissions(&exe, fs::Permissions::from_mode(0o750)).unwrap();
        let expect = "nixvm 9.9.9 (linux-x86_64)";
        let only_exe = || fs::read_dir(&dir).unwrap().count() == 1;

        // Doesn't run: refused, old binary left alone, no temp file left.
        assert!(install(&exe, b"#!/bin/sh\nexit 1\n", expect).is_err());
        assert_eq!(fs::read_to_string(&exe).unwrap(), "old");
        assert!(only_exe());

        // Runs, but is another version or target: refused the same way.
        for wrong in ["nixvm 9.9.8 (linux-x86_64)", "nixvm 9.9.9 (linux-aarch64)"] {
            let e = install(&exe, &fake_binary(wrong), expect).unwrap_err();
            assert!(e.contains("reports"), "{e}");
            assert_eq!(fs::read_to_string(&exe).unwrap(), "old");
            assert!(only_exe());
        }

        // Says what it should: installed, with the old permissions.
        let new = fake_binary(expect);
        install(&exe, &new, expect).unwrap();
        assert_eq!(fs::read(&exe).unwrap(), new);
        assert_eq!(
            fs::metadata(&exe).unwrap().permissions().mode() & 0o7777,
            0o750
        );
        assert!(only_exe());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn install_reports_an_unwritable_directory() {
        use std::os::unix::fs::PermissionsExt;
        let dir = temp_dir("readonly");
        let exe = dir.join("nixvm");
        fs::write(&exe, "old").unwrap();
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o555)).unwrap();
        let r = install(&exe, b"new", "nixvm 9.9.9 (linux-x86_64)");
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o755)).unwrap();
        match r {
            // Root writes anywhere (and `b"new"` doesn't run, so it's an
            // error all the same, just not this one).
            Err(e) if !e.contains("permission denied") => {
                eprintln!("skipping: the directory was writable anyway (root?): {e}");
            }
            Err(_) => {}
            Ok(()) => panic!("installed something that doesn't run"),
        }
        assert_eq!(fs::read_to_string(&exe).unwrap(), "old");
        let _ = fs::remove_dir_all(&dir);
    }

    /// One ustar record (header and padded data).
    fn tar_entry(name: &str, typeflag: u8, data: &[u8]) -> Vec<u8> {
        let mut h = vec![0u8; 512];
        h[..name.len()].copy_from_slice(name.as_bytes());
        h[100..107].copy_from_slice(b"0000755");
        h[124..135].copy_from_slice(format!("{:011o}", data.len()).as_bytes());
        h[156] = typeflag;
        h[257..263].copy_from_slice(b"ustar\0");
        h[263..265].copy_from_slice(b"00");
        let sum: u32 = h.iter().map(|&b| u32::from(b)).sum::<u32>() + 8 * u32::from(b' ');
        h[148..156].copy_from_slice(format!("{sum:06o}\0 ").as_bytes());
        h.extend_from_slice(data);
        h.resize(h.len().div_ceil(512) * 512, 0);
        h
    }

    /// A gzip stream of `data` in stored (uncompressed) deflate blocks,
    /// which any inflater reads.
    fn gzip_stored(data: &[u8]) -> Vec<u8> {
        let mut out = vec![0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 0xff];
        let mut chunks = data.chunks(0xffff).peekable();
        if chunks.peek().is_none() {
            out.extend_from_slice(&[1, 0, 0, 0xff, 0xff]);
        }
        while let Some(c) = chunks.next() {
            out.push(u8::from(chunks.peek().is_none()));
            let n = c.len() as u16;
            out.extend_from_slice(&n.to_le_bytes());
            out.extend_from_slice(&(!n).to_le_bytes());
            out.extend_from_slice(c);
        }
        out.extend_from_slice(&crc32(data).to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out
    }

    fn crc32(data: &[u8]) -> u32 {
        let mut crc = !0u32;
        for &b in data {
            crc ^= u32::from(b);
            for _ in 0..8 {
                crc = (crc >> 1) ^ (0xedb8_8320 & (crc & 1).wrapping_neg());
            }
        }
        !crc
    }

    /// The archive layout the release workflow packs (`tar -C staging -czf
    /// … .`), `bin/nixvm` being `nixvm`.
    fn release_archive(nixvm: &[u8]) -> Vec<u8> {
        let mut tar = Vec::new();
        tar.extend(tar_entry("./", b'5', &[]));
        tar.extend(tar_entry("./README.md", b'0', b"# nixvm\n"));
        tar.extend(tar_entry("./bin/", b'5', &[]));
        tar.extend(tar_entry(
            "./bin/run-elf",
            b'0',
            b"#!/bin/sh\necho run-elf\n",
        ));
        tar.extend(tar_entry("./bin/nixvm", b'0', nixvm));
        tar.extend(vec![0u8; 1024]);
        gzip_stored(&tar)
    }

    /// A fake GitHub: the latest-release JSON at the API path, and the assets
    /// the JSON points at, on loopback.
    struct FakeGitHub {
        api: String,
        server: crate::image::test_server::Server,
    }

    fn fake_github(tag: &str, target: &str, archive: Vec<u8>, sums: String) -> FakeGitHub {
        let (server, later) = serve_later(None);
        let base = format!("http://{}", server.addr);
        let api = base.clone();
        let name = format!("nixvm-{tag}-{target}.tar.gz");
        let json = format!(
            r#"{{"tag_name": "{tag}", "assets": [
                {{"name": "{name}", "browser_download_url": "{base}/dl/{name}"}},
                {{"name": "SHA256SUMS", "browser_download_url": "{base}/dl/SHA256SUMS"}}
            ]}}"#
        );
        let archive = Arc::new(archive);
        let _ = later.set(Arc::new(move |r: &Req| {
            if r.path == format!("/repos/{REPO}/releases/latest") {
                Resp::ok(json.clone())
            } else if r.path == "/dl/SHA256SUMS" {
                Resp::ok(sums.clone())
            } else if r.path == format!("/dl/{name}") {
                // GitHub redirects downloads to its storage.
                Resp::status(302).with("Location", &format!("{base}/storage/{name}"))
            } else if r.path == format!("/storage/{name}") {
                Resp::ok(archive.as_slice())
            } else {
                Resp::status(404)
            }
        }));
        FakeGitHub { api, server }
    }

    #[test]
    fn prepare_defers_install_until_commit() {
        let dir = temp_dir("prepare");
        let exe = dir.join("nixvm");
        fs::write(&exe, "old").unwrap();
        let target = "linux-x86_64";
        let good = fake_binary(&version_line("0.0.12", Some(target)));
        let archive = release_archive(&good);
        let sums = format!(
            "{}  nixvm-v0.0.12-{target}.tar.gz\n",
            hex(&sha256_bytes(&archive))
        );
        let gh = fake_github("v0.0.12", target, archive, sums);
        let prepare_at =
            |current: &str| prepare(&gh.api, target, current, &exe, &mut |_| {}).unwrap();

        for current in ["0.0.12", "0.1.0"] {
            assert!(prepare_at(current).is_none());
        }
        assert_eq!(
            gh.server.take_log(),
            vec![format!("/repos/{REPO}/releases/latest"); 2]
        );
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);

        let pending = prepare_at("0.0.11").unwrap();
        assert_eq!(pending.version(), Version(0, 0, 12));
        assert_eq!(pending.path().parent(), Some(dir.as_path()));
        assert_eq!(fs::read(pending.path()).unwrap(), good);
        assert_eq!(fs::read(&exe).unwrap(), b"old");

        // A failed restore can be abandoned independently of another handoff.
        let abandoned = prepare_at("0.0.11").unwrap();
        let other = abandoned.path().to_owned();
        assert_ne!(pending.path(), other);
        drop(abandoned);
        assert!(!other.exists());
        assert_eq!(fs::read(&exe).unwrap(), b"old");

        pending.commit().unwrap();
        assert_eq!(fs::read(&exe).unwrap(), good);
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);

        // Detect a concurrent installation during the download before a
        // live VM has to stop.
        let mut changed = false;
        let err = prepare(&gh.api, target, "0.0.11", &exe, &mut |_| {
            if !changed {
                fs::write(&exe, "external").unwrap();
                changed = true;
            }
        })
        .unwrap_err();
        assert!(err.contains("changed during update"), "{err}");
        assert_eq!(fs::read(&exe).unwrap(), b"external");
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn commit_checks_both_paths_and_serializes_competing_installs() {
        let dir = temp_dir("commit");
        let exe = dir.join("nixvm");
        fs::write(&exe, "old").unwrap();
        let stage = |line: &str| {
            TrackedFile::open(&exe)
                .unwrap()
                .stage(&fake_binary(line), line)
                .unwrap()
        };

        let stale = stage("candidate");
        let other = dir.join("other");
        fs::write(&other, "new").unwrap();
        fs::rename(&other, &exe).unwrap();
        assert!(stale.commit().is_err());
        assert_eq!(fs::read(&exe).unwrap(), b"new");
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);

        let stale = stage("candidate");
        fs::write(&stale.tmp.path, "changed").unwrap();
        assert!(stale.commit().is_err());
        assert_eq!(fs::read(&exe).unwrap(), b"new");
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);

        // Discarding a replaced staging path must preserve its new occupant.
        let stale = stage("candidate");
        let tmp = stale.tmp.path.clone();
        fs::remove_file(&tmp).unwrap();
        fs::write(&tmp, "external").unwrap();
        assert!(stale.commit().is_err());
        assert_eq!(fs::read(&tmp).unwrap(), b"external");
        fs::remove_file(tmp).unwrap();

        let a = stage("one");
        let b = stage("two");
        let barrier = std::sync::Barrier::new(2);
        let run = |pending: Staged| {
            barrier.wait();
            pending.commit()
        };
        let (first, second) = std::thread::scope(|scope| {
            let worker = scope.spawn(|| run(a));
            let second = run(b);
            (worker.join().unwrap(), second)
        });
        assert_ne!(first.is_ok(), second.is_ok());
        assert_eq!(
            fs::read(&exe).unwrap(),
            fake_binary(if first.is_ok() { "one" } else { "two" })
        );
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn updates_from_a_fake_github() {
        let target = "linux-x86_64";
        let dir = temp_dir("e2e");
        let exe = dir.join("nixvm");
        fs::write(&exe, "old").unwrap();

        let good = fake_binary(&version_line("0.0.12", Some(target)));
        let archive = release_archive(&good);
        let sums = format!(
            "{}  nixvm-v0.0.12-{target}.tar.gz\n{}  nixvm-v0.0.12-linux-aarch64.tar.gz\n",
            hex(&sha256_bytes(&archive)),
            "0".repeat(64)
        );
        let gh = fake_github("v0.0.12", target, archive.clone(), sums);

        // Already at (or past) the latest release: nothing downloaded.
        for current in ["0.0.12", "0.1.0"] {
            let out = update(&gh.api, target, current, &exe, &mut |_| {}).unwrap();
            assert!(matches!(out, Outcome::UpToDate { .. }));
        }
        assert_eq!(
            gh.server.take_log(),
            vec![format!("/repos/{REPO}/releases/latest"); 2]
        );
        assert_eq!(fs::read_to_string(&exe).unwrap(), "old");

        // Older: the archive is fetched, verified and its bin/nixvm installed.
        let mut said = Vec::new();
        let out = update(&gh.api, target, "0.0.11", &exe, &mut |s| {
            said.push(s.to_string());
        })
        .unwrap();
        let Outcome::Installed { latest } = out else {
            panic!("{out:?}")
        };
        assert_eq!(latest.version, Version(0, 0, 12));
        assert_eq!(fs::read(&exe).unwrap(), good);
        assert!(
            said.iter().any(|s| s.contains("matches SHA256SUMS")),
            "{said:?}"
        );
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);

        // No build for this target: refused before downloading anything.
        let e = update(&gh.api, "linux-riscv64", "0.0.11", &exe, &mut |_| {}).unwrap_err();
        assert!(
            e.contains("has no nixvm-v0.0.12-linux-riscv64.tar.gz"),
            "{e}"
        );

        // Not a release version: refused.
        assert!(update(&gh.api, target, "0.0.11-dev", &exe, &mut |_| {}).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn refuses_what_does_not_verify() {
        let target = "linux-x86_64";
        let dir = temp_dir("verify");
        let exe = dir.join("nixvm");
        fs::write(&exe, "old").unwrap();
        let good = fake_binary(&version_line("0.0.12", Some(target)));
        let archive = release_archive(&good);
        let name = format!("nixvm-v0.0.12-{target}.tar.gz");

        // The archive doesn't match its checksum (tampered, or a rebuild
        // raced the sums).
        let mut other = sha256_bytes(&archive);
        other[0] ^= 1;
        let gh = fake_github(
            "v0.0.12",
            target,
            archive.clone(),
            format!("{}  {name}\n", hex(&other)),
        );
        let e = update(&gh.api, target, "0.0.11", &exe, &mut |_| {}).unwrap_err();
        assert!(e.contains("doesn't match SHA256SUMS"), "{e}");

        // The sums don't list it.
        let gh = fake_github("v0.0.12", target, archive.clone(), String::new());
        let e = update(&gh.api, target, "0.0.11", &exe, &mut |_| {}).unwrap_err();
        assert!(e.contains("doesn't list"), "{e}");

        // Verified, but the binary inside reports another version.
        let liar = release_archive(&fake_binary("nixvm 0.0.11 (linux-x86_64)"));
        let sums = format!("{}  {name}\n", hex(&sha256_bytes(&liar)));
        let gh = fake_github("v0.0.12", target, liar, sums);
        let e = update(&gh.api, target, "0.0.11", &exe, &mut |_| {}).unwrap_err();
        assert!(e.contains("reports"), "{e}");

        // The API is down.
        let e = update(
            &format!("{}/nowhere", gh.api),
            target,
            "0.0.11",
            &exe,
            &mut |_| {},
        )
        .unwrap_err();
        assert!(e.contains("HTTP 404"), "{e}");

        assert_eq!(fs::read_to_string(&exe).unwrap(), "old");
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);
        let _ = fs::remove_dir_all(&dir);
    }
}
