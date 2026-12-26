//! What a step tells its runner: workflow commands on its output
//! (`::set-output name=x::y`, `::error::…`, `::add-mask::…`) and the files
//! `GITHUB_OUTPUT`, `GITHUB_ENV`, `GITHUB_PATH` and `GITHUB_STATE` name.

/// A workflow command read from a line of output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Command {
    pub name: String,
    pub properties: Vec<(String, String)>,
    pub message: String,
}

impl Command {
    #[must_use]
    pub fn property(&self, key: &str) -> Option<&str> {
        self.properties
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }
}

fn unescape(s: &str, property: bool) -> String {
    let mut out = s
        .replace("%0D", "\r")
        .replace("%0d", "\r")
        .replace("%0A", "\n")
        .replace("%0a", "\n");
    if property {
        out = out
            .replace("%3A", ":")
            .replace("%3a", ":")
            .replace("%2C", ",")
            .replace("%2c", ",");
    }
    out.replace("%25", "%")
}

/// The command `line` is, if it is one (`::name key=value,…::message`).
#[must_use]
pub fn parse_command(line: &str) -> Option<Command> {
    let rest = line.trim_start().strip_prefix("::")?;
    let end = rest.find("::")?;
    let (head, message) = (&rest[..end], &rest[end + 2..]);
    let (name, props) = match head.split_once(' ') {
        Some((n, p)) => (n, p),
        None => (head, ""),
    };
    if name.is_empty() || !name.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'-') {
        return None;
    }
    let properties = props
        .split(',')
        .filter_map(|p| p.split_once('='))
        .map(|(k, v)| (k.trim().to_owned(), unescape(v, true)))
        .collect();
    Some(Command {
        name: name.to_ascii_lowercase(),
        properties,
        message: unescape(message.trim_end_matches('\r'), false),
    })
}

/// The `name=value` and `name<<DELIMITER` … `DELIMITER` entries of a
/// `GITHUB_OUTPUT`, `GITHUB_ENV` or `GITHUB_STATE` file, in order.
///
/// # Errors
/// A line that is neither, a heredoc that never ends.
pub fn parse_key_values(text: &str) -> Result<Vec<(String, String)>, String> {
    let mut out = Vec::new();
    let mut lines = text.split('\n').map(|l| l.strip_suffix('\r').unwrap_or(l));
    while let Some(line) = lines.next() {
        if line.is_empty() {
            continue;
        }
        let eq = line.find('=');
        let heredoc = line.find("<<");
        match (eq, heredoc) {
            (eq, Some(h)) if eq.is_none_or(|e| h < e) => {
                let (name, delimiter) = (line[..h].trim(), &line[h + 2..]);
                if name.is_empty() || delimiter.is_empty() {
                    return Err(format!("a bad line `{line}`"));
                }
                let mut value: Vec<&str> = Vec::new();
                loop {
                    match lines.next() {
                        Some(l) if l == delimiter => break,
                        Some(l) => value.push(l),
                        None => return Err(format!("no `{delimiter}` ends the value of {name}")),
                    }
                }
                out.push((name.to_owned(), value.join("\n")));
            }
            (Some(e), _) if e > 0 => out.push((line[..e].to_owned(), line[e + 1..].to_owned())),
            _ => return Err(format!("a bad line `{line}`")),
        }
    }
    Ok(out)
}

/// Text with secrets replaced by `***`.
#[derive(Debug, Clone, Default)]
pub struct Masks(Vec<String>);

impl Masks {
    /// Hide `secret` from now on (each of its lines, too).
    pub fn add(&mut self, secret: &str) {
        for part in std::iter::once(secret).chain(secret.lines()) {
            let part = part.trim();
            if !part.is_empty() && !self.0.iter().any(|m| m == part) {
                self.0.push(part.to_owned());
            }
        }
        // The longest first: one secret may hold another.
        self.0.sort_by_key(|m| std::cmp::Reverse(m.len()));
    }

    #[must_use]
    pub fn apply(&self, text: &str) -> String {
        let mut out = text.to_owned();
        for m in &self.0 {
            if out.contains(m.as_str()) {
                out = out.replace(m.as_str(), "***");
            }
        }
        out
    }
}

/// Whether the path `path` matches the glob `pattern`: `*` and `?` stay
/// within a directory, `**` crosses them (`hashFiles`).
#[must_use]
pub fn glob_match(pattern: &str, path: &str) -> bool {
    fn go(p: &[u8], s: &[u8]) -> bool {
        match p.first() {
            None => s.is_empty(),
            Some(b'*') if p.get(1) == Some(&b'*') => {
                // `**/` also matches no directory at all.
                if p.get(2) == Some(&b'/') {
                    (0..=s.len()).any(|i| (i == 0 || s[i - 1] == b'/') && go(&p[3..], &s[i..]))
                } else {
                    (0..=s.len()).any(|i| go(&p[2..], &s[i..]))
                }
            }
            Some(b'*') => {
                let mut i = 0;
                loop {
                    if go(&p[1..], &s[i..]) {
                        return true;
                    }
                    if i == s.len() || s[i] == b'/' {
                        return false;
                    }
                    i += 1;
                }
            }
            Some(b'?') => !s.is_empty() && s[0] != b'/' && go(&p[1..], &s[1..]),
            Some(c) => s.first() == Some(c) && go(&p[1..], &s[1..]),
        }
    }
    let pattern = pattern.strip_prefix("./").unwrap_or(pattern);
    go(pattern.as_bytes(), path.as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn commands_are_read_from_output_lines() {
        let c = parse_command("::set-output name=id::a%0Ab%25").unwrap();
        assert_eq!(
            (c.name.as_str(), c.property("name"), c.message.as_str()),
            ("set-output", Some("id"), "a\nb%")
        );
        let c = parse_command("::error file=a.rs,line=3,title=x%2Cy::broken").unwrap();
        assert_eq!(c.property("title"), Some("x,y"));
        assert_eq!(c.message, "broken");
        assert_eq!(parse_command("::group::Build").unwrap().name, "group");
        assert_eq!(parse_command("::endgroup::").unwrap().message, "");
        assert!(parse_command("plain :: text").is_none());
        assert!(parse_command("::not a command").is_none());
    }

    #[test]
    fn file_commands_take_lines_and_heredocs() {
        assert_eq!(
            parse_key_values("a=1\nb<<EOF\nx=y\n\nz\nEOF\nc=d=e\n").unwrap(),
            [
                ("a".to_owned(), "1".to_owned()),
                ("b".to_owned(), "x=y\n\nz".to_owned()),
                ("c".to_owned(), "d=e".to_owned())
            ]
        );
        assert!(parse_key_values("b<<EOF\nx\n").is_err());
        assert!(parse_key_values("nothing\n").is_err());
    }

    #[test]
    fn masks_hide_secrets() {
        let mut m = Masks::default();
        m.add("hunter2");
        m.add("hunter2-long");
        m.add("");
        assert_eq!(m.apply("pw hunter2-long and hunter2"), "pw *** and ***");
    }

    #[test]
    fn globs_match_paths() {
        assert!(glob_match("**/Cargo.lock", "Cargo.lock"));
        assert!(glob_match("**/Cargo.lock", "a/b/Cargo.lock"));
        assert!(!glob_match("**/Cargo.lock", "a/xCargo.lock"));
        assert!(glob_match("*.toml", "Cargo.toml"));
        assert!(!glob_match("*.toml", "a/Cargo.toml"));
        assert!(glob_match("src/**", "src/a/b.rs"));
        assert!(glob_match("src/**/*.rs", "src/b.rs"));
        assert!(glob_match("a?c", "abc") && !glob_match("a?c", "a/c"));
    }
}
