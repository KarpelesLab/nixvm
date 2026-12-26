//! The repository a workflow runs for: what git says of it (the commit, the
//! branch, where it is hosted) and the copy of its files a job's
//! `actions/checkout` step starts from.

use std::path::{Path, PathBuf};
use std::process::Command;

/// What `github.sha`, `github.ref` and `github.repository` are made of.
#[derive(Debug, Clone, Default)]
pub struct RepoInfo {
    pub sha: String,
    /// `refs/heads/main`, `refs/tags/v1`; empty with a detached head.
    pub git_ref: String,
    pub owner: String,
    pub name: String,
}

fn git(repo: &Path, args: &[&str]) -> Option<Vec<u8>> {
    let out = Command::new("git")
        .arg("-C")
        .arg(repo)
        .args(args)
        .stderr(std::process::Stdio::null())
        .output()
        .ok()?;
    out.status.success().then_some(out.stdout)
}

fn git_line(repo: &Path, args: &[&str]) -> Option<String> {
    let out = String::from_utf8(git(repo, args)?).ok()?;
    let line = out.trim();
    (!line.is_empty()).then(|| line.to_owned())
}

/// `owner` and `name` of a remote's URL (`https://host/owner/name.git`,
/// `git@host:owner/name`).
fn owner_and_name(url: &str) -> Option<(String, String)> {
    let url = url.trim().trim_end_matches('/');
    let url = url.strip_suffix(".git").unwrap_or(url);
    let path = match url.split_once("://") {
        Some((_, rest)) => rest.split_once('/')?.1,
        None => url.split_once(':')?.1,
    };
    let mut parts = path.rsplit('/');
    let name = parts.next().filter(|n| !n.is_empty())?;
    let owner = parts.next().filter(|o| !o.is_empty())?;
    Some((owner.to_owned(), name.to_owned()))
}

impl RepoInfo {
    /// What git knows of the repository at `repo`; names made from the
    /// directory's where it knows nothing (no git, no remote).
    #[must_use]
    pub fn read(repo: &Path) -> Self {
        let dir_name = std::fs::canonicalize(repo)
            .ok()
            .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
            .unwrap_or_else(|| "repository".into());
        let (owner, name) = git_line(repo, &["config", "--get", "remote.origin.url"])
            .and_then(|url| owner_and_name(&url))
            .unwrap_or_else(|| ("local".into(), dir_name));
        Self {
            sha: git_line(repo, &["rev-parse", "HEAD"]).unwrap_or_else(|| "0".repeat(40)),
            git_ref: git_line(repo, &["symbolic-ref", "-q", "HEAD"])
                .or_else(|| {
                    git_line(repo, &["describe", "--tags", "--exact-match"])
                        .map(|t| format!("refs/tags/{t}"))
                })
                .unwrap_or_default(),
            owner,
            name,
        }
    }
}

/// Put `from` at `to`: a hard link where the filesystem allows one (the
/// copy is shared read-only), a copy otherwise.
fn link_or_copy(from: &Path, to: &Path) -> std::io::Result<()> {
    let meta = std::fs::symlink_metadata(from)?;
    if meta.file_type().is_symlink() {
        return std::os::unix::fs::symlink(std::fs::read_link(from)?, to);
    }
    if !meta.is_file() {
        return Ok(());
    }
    if std::fs::hard_link(from, to).is_ok() {
        return Ok(());
    }
    std::fs::copy(from, to).map(|_| ())
}

fn link_tree(from: &Path, to: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(to)?;
    for entry in std::fs::read_dir(from)? {
        let entry = entry?;
        let (src, dst) = (entry.path(), to.join(entry.file_name()));
        if entry.file_type()?.is_dir() {
            link_tree(&src, &dst)?;
        } else {
            link_or_copy(&src, &dst)?;
        }
    }
    Ok(())
}

/// Make at `dest` the tree a checkout gives: the files git tracks in `repo`
/// and those it neither tracks nor ignores, as they are now in the working
/// tree, and `.git`. Without git (or outside a repository), every file.
/// Returns what to tell the user, if anything.
///
/// # Errors
/// A file that can't be linked or copied.
pub fn stage(repo: &Path, dest: &Path) -> Result<Option<String>, String> {
    let fail = |e: std::io::Error| format!("staging {}: {e}", repo.display());
    std::fs::create_dir_all(dest).map_err(fail)?;
    let Some(list) = git(
        repo,
        &[
            "ls-files",
            "-z",
            "--cached",
            "--others",
            "--exclude-standard",
        ],
    ) else {
        link_tree(repo, dest).map_err(fail)?;
        return Ok(Some(
            "not a git repository (or no git): the checkout has every file of the directory".into(),
        ));
    };
    for rel in list.split(|b| *b == 0).filter(|p| !p.is_empty()) {
        let rel = PathBuf::from(String::from_utf8_lossy(rel).into_owned());
        if rel.is_absolute() || rel.components().any(|c| c.as_os_str() == "..") {
            continue;
        }
        let src = repo.join(&rel);
        // Deleted in the working tree, or a submodule's directory.
        if !std::fs::symlink_metadata(&src).is_ok_and(|m| !m.is_dir()) {
            continue;
        }
        let dst = dest.join(&rel);
        if let Some(parent) = dst.parent() {
            std::fs::create_dir_all(parent).map_err(fail)?;
        }
        link_or_copy(&src, &dst).map_err(fail)?;
    }
    let dot_git = repo.join(".git");
    if dot_git.is_dir() {
        link_tree(&dot_git, &dest.join(".git")).map_err(fail)?;
        Ok(None)
    } else {
        Ok(Some(
            "this is a linked worktree or a submodule: the checkout has no .git".into(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn remotes_name_an_owner_and_a_repository() {
        let on = |u| owner_and_name(u).map(|(o, n)| format!("{o}/{n}"));
        assert_eq!(on("https://github.com/o/r.git").as_deref(), Some("o/r"));
        assert_eq!(on("git@github.com:o/r").as_deref(), Some("o/r"));
        assert_eq!(
            on("ssh://git@host:22/group/o/r.git/").as_deref(),
            Some("o/r")
        );
        assert_eq!(on("nonsense"), None);
    }
}
