//! Build the tiny static guest used by the library and wire protocol tests.
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

pub fn guest_dir(name: &str) -> Option<&'static Path> {
    static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
    DIR.get_or_init(|| {
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
        std::fs::create_dir_all(&dir).unwrap();
        let result = Command::new("gcc")
            .args(["-static", "-O1", "tests/guest/attached.c", "-o"])
            .arg(dir.join("attached"))
            .output();
        if result.is_ok_and(|out| out.status.success()) {
            Some(dir)
        } else {
            eprintln!("skipping, no static gcc");
            None
        }
    })
    .as_deref()
}
