//! A YAML reader for workflow and action files: block and flow collections,
//! plain, quoted and block scalars, comments, anchors, aliases and merge
//! keys. Scalars resolve as YAML 1.2's core schema says (`on` and `yes` are
//! strings). Tags, complex keys and several documents in a file are not
//! read.

use std::collections::HashMap;

use super::value::Value;

/// Parse one YAML document.
///
/// # Errors
/// A message with the line of what could not be read.
pub fn parse(text: &str) -> Result<Value, String> {
    let lines: Vec<String> = text
        .lines()
        .map(|l| l.trim_end_matches('\r').to_owned())
        .collect();
    let mut p = Parser {
        lines,
        pos: 0,
        anchors: HashMap::new(),
    };
    // A leading `---` (and directives before it) starts the document.
    while let Some(l) = p.lines.get(p.pos) {
        let t = l.trim();
        if t.is_empty() || t.starts_with('#') || t.starts_with('%') {
            p.pos += 1;
        } else if t == "---" {
            p.pos += 1;
            break;
        } else {
            break;
        }
    }
    let v = p.block(0)?;
    if let Some((_, rest)) = p.peek()
        && rest != "..."
        && rest != "---"
    {
        return Err(p.error("unexpected content"));
    }
    Ok(v)
}

struct Parser {
    lines: Vec<String>,
    pos: usize,
    anchors: HashMap<String, Value>,
}

/// The number of leading spaces.
fn indent_of(line: &str) -> usize {
    line.len() - line.trim_start_matches(' ').len()
}

/// `text` without a trailing comment (a `#` at the start or after a space).
fn strip_comment(text: &str) -> &str {
    let b = text.as_bytes();
    for i in 0..b.len() {
        if b[i] == b'#' && (i == 0 || b[i - 1] == b' ' || b[i - 1] == b'\t') {
            return text[..i].trim_end();
        }
    }
    text.trim_end()
}

/// Where a quoted scalar starting at byte 0 of `s` ends (the byte after its
/// closing quote), if it closes on this line.
fn quoted_end(s: &str) -> Option<usize> {
    let b = s.as_bytes();
    let q = *b.first()?;
    let mut i = 1;
    while i < b.len() {
        if q == b'"' && b[i] == b'\\' {
            i += 2;
            continue;
        }
        if b[i] == q {
            if q == b'\'' && b.get(i + 1) == Some(&b'\'') {
                i += 2;
                continue;
            }
            return Some(i + 1);
        }
        i += 1;
    }
    None
}

/// Split `key: rest` of a mapping line: the key and what follows its colon.
fn split_key(content: &str) -> Option<(String, &str)> {
    let b = content.as_bytes();
    match b.first()? {
        b'"' | b'\'' => {
            let end = quoted_end(content)?;
            let after = content[end..].trim_start();
            let rest = after.strip_prefix(':')?;
            if !(rest.is_empty() || rest.starts_with(' ') || rest.starts_with('\t')) {
                return None;
            }
            Some((unquote(&content[..end]).ok()?, rest.trim_start()))
        }
        b'[' | b'{' | b'-' if content.starts_with("- ") || b[0] != b'-' => None,
        b'|' | b'>' | b'*' | b'&' | b'!' | b'#' => None,
        _ => {
            for i in 0..b.len() {
                if b[i] == b':' && (i + 1 == b.len() || b[i + 1] == b' ' || b[i + 1] == b'\t') {
                    return Some((
                        content[..i].trim_end().to_owned(),
                        content[i + 1..].trim_start(),
                    ));
                }
                if b[i] == b'#' && i > 0 && b[i - 1] == b' ' {
                    return None;
                }
            }
            None
        }
    }
}

/// A quoted scalar's text.
fn unquote(s: &str) -> Result<String, String> {
    let inner = &s[1..s.len() - 1];
    if s.starts_with('\'') {
        return Ok(inner.replace("''", "'"));
    }
    let mut out = String::new();
    let mut chars = inner.chars();
    while let Some(c) = chars.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        let hex = |chars: &mut std::str::Chars<'_>, n: usize| -> Result<char, String> {
            let digits: String = chars.take(n).collect();
            u32::from_str_radix(&digits, 16)
                .ok()
                .and_then(char::from_u32)
                .ok_or_else(|| format!("a bad escape \\{digits}"))
        };
        match chars.next() {
            Some('n') => out.push('\n'),
            Some('t') => out.push('\t'),
            Some('r') => out.push('\r'),
            Some('0') => out.push('\0'),
            Some('a') => out.push('\x07'),
            Some('b') => out.push('\x08'),
            Some('e') => out.push('\x1b'),
            Some('f') => out.push('\x0c'),
            Some('v') => out.push('\x0b'),
            Some(' ') => out.push(' '),
            Some('/') => out.push('/'),
            Some('"') => out.push('"'),
            Some('\\') => out.push('\\'),
            Some('N') => out.push('\u{85}'),
            Some('_') => out.push('\u{a0}'),
            Some('x') => out.push(hex(&mut chars, 2)?),
            Some('u') => out.push(hex(&mut chars, 4)?),
            Some('U') => out.push(hex(&mut chars, 8)?),
            // An escaped line break (a folded line inside the quotes).
            Some('\n') | None => {}
            Some(c) => return Err(format!("an unknown escape \\{c}")),
        }
    }
    Ok(out)
}

/// What a plain (unquoted) scalar is: null, a boolean, a number or a string.
#[must_use]
pub fn resolve(s: &str) -> Value {
    match s {
        "" | "~" | "null" | "Null" | "NULL" => return Value::Null,
        "true" | "True" | "TRUE" => return Value::Bool(true),
        "false" | "False" | "FALSE" => return Value::Bool(false),
        ".inf" | ".Inf" | ".INF" | "+.inf" => return Value::Num(f64::INFINITY),
        "-.inf" | "-.Inf" | "-.INF" => return Value::Num(f64::NEG_INFINITY),
        ".nan" | ".NaN" | ".NAN" => return Value::Num(f64::NAN),
        _ => {}
    }
    if let Some(h) = s.strip_prefix("0x")
        && let Ok(n) = u32::from_str_radix(h, 16)
    {
        return Value::Num(f64::from(n));
    }
    if let Some(o) = s.strip_prefix("0o")
        && let Ok(n) = u32::from_str_radix(o, 8)
    {
        return Value::Num(f64::from(n));
    }
    let digits = s.strip_prefix(['-', '+']).unwrap_or(s);
    let numeric = digits.starts_with(|c: char| c.is_ascii_digit() || c == '.')
        && digits.bytes().any(|c| c.is_ascii_digit())
        && digits
            .bytes()
            .all(|c| c.is_ascii_digit() || matches!(c, b'.' | b'e' | b'E' | b'+' | b'-'));
    if numeric && let Ok(n) = s.parse::<f64>() {
        return Value::Num(n);
    }
    Value::Str(s.to_owned())
}

impl Parser {
    fn error(&self, what: &str) -> String {
        format!(
            "line {}: {what}",
            self.pos.min(self.lines.len().max(1) - 1) + 1
        )
    }

    /// The next line with content: its indentation and its text. Blank and
    /// comment lines before it are passed.
    fn peek(&mut self) -> Option<(usize, String)> {
        while let Some(l) = self.lines.get(self.pos) {
            let t = l.trim_start_matches(' ');
            if t.is_empty() || t.starts_with('#') {
                self.pos += 1;
                continue;
            }
            return Some((indent_of(l), t.to_owned()));
        }
        None
    }

    /// The node that starts at the next line, if it is indented by at least
    /// `min` (null otherwise: a key with nothing under it).
    fn block(&mut self, min: usize) -> Result<Value, String> {
        let Some((ind, content)) = self.peek() else {
            return Ok(Value::Null);
        };
        if ind < min {
            return Ok(Value::Null);
        }
        if content.starts_with('\t') {
            return Err(self.error("a tab in the indentation"));
        }
        if content == "-" || content.starts_with("- ") {
            return self.seq(ind);
        }
        if split_key(&content).is_some() {
            return self.map(ind);
        }
        self.pos += 1;
        self.inline(&content, min)
    }

    fn seq(&mut self, ind: usize) -> Result<Value, String> {
        let mut items = Vec::new();
        while let Some((i, content)) = self.peek() {
            if i != ind || !(content == "-" || content.starts_with("- ")) {
                if i > ind {
                    return Err(self.error("unexpected indentation"));
                }
                break;
            }
            let rest = content[1..].trim_start_matches(' ');
            if strip_comment(rest).is_empty() {
                self.pos += 1;
                items.push(self.block(ind + 1)?);
                continue;
            }
            // The item starts on the dash's line: read it as a line of its
            // own, at the column its text is in.
            let col = ind + (content.len() - rest.len());
            self.lines[self.pos] = format!("{}{rest}", " ".repeat(col));
            items.push(self.block(ind + 1)?);
        }
        Ok(Value::Seq(items))
    }

    fn map(&mut self, ind: usize) -> Result<Value, String> {
        let mut entries: Vec<(String, Value)> = Vec::new();
        while let Some((i, content)) = self.peek() {
            if i != ind {
                if i > ind {
                    return Err(self.error("unexpected indentation"));
                }
                break;
            }
            let Some((key, rest)) = split_key(&content) else {
                if content == "-" || content.starts_with("- ") {
                    break;
                }
                return Err(self.error("expected `key: value`"));
            };
            let rest = rest.to_owned();
            self.pos += 1;
            let value = self.value_after_key(&rest, ind)?;
            if key == "<<" {
                // A merge key: the entries of the map (or maps) it names,
                // where this map has none of its own by that name.
                let sources = match value {
                    Value::Seq(s) => s,
                    v => vec![v],
                };
                for src in sources {
                    for (k, v) in src.entries() {
                        if !entries.iter().any(|(e, _)| e == k) {
                            entries.push((k.clone(), v.clone()));
                        }
                    }
                }
                continue;
            }
            match entries.iter_mut().find(|(k, _)| *k == key) {
                Some(e) => e.1 = value,
                None => entries.push((key, value)),
            }
        }
        Ok(Value::Map(entries))
    }

    /// The value of a key at indentation `ind` whose line goes on with
    /// `rest` (the line itself is passed already).
    fn value_after_key(&mut self, rest: &str, ind: usize) -> Result<Value, String> {
        let mut rest = strip_leading_tag(rest);
        let mut anchor = None;
        if let Some(a) = rest.strip_prefix('&') {
            let end = a.find([' ', '\t']).unwrap_or(a.len());
            anchor = Some(a[..end].to_owned());
            rest = strip_leading_tag(a[end..].trim_start());
        }
        let value = if strip_comment(rest).is_empty() {
            match self.peek() {
                Some((i, _)) if i > ind => self.block(ind + 1)?,
                // A sequence may sit at its key's own indentation.
                Some((i, c)) if i == ind && (c == "-" || c.starts_with("- ")) => self.seq(ind)?,
                _ => Value::Null,
            }
        } else {
            self.inline(rest, ind + 1)?
        };
        if let Some(a) = anchor {
            self.anchors.insert(a, value.clone());
        }
        Ok(value)
    }

    /// A value written on a line: a flow collection, a quoted, block or
    /// plain scalar, an alias. Lines it runs onto are indented by `cont` or
    /// more.
    fn inline(&mut self, text: &str, cont: usize) -> Result<Value, String> {
        let text = text.trim_start();
        match text.as_bytes().first() {
            None => Ok(Value::Null),
            Some(b'|' | b'>') => self.block_scalar(text, cont),
            Some(b'*') => {
                let name = strip_comment(&text[1..]);
                self.anchors
                    .get(name)
                    .cloned()
                    .ok_or_else(|| self.error(&format!("no anchor named {name}")))
            }
            Some(b'&') => {
                let a = &text[1..];
                let end = a.find([' ', '\t']).unwrap_or(a.len());
                let name = a[..end].to_owned();
                let v = self.inline(a[end..].trim_start(), cont)?;
                self.anchors.insert(name, v.clone());
                Ok(v)
            }
            Some(b'[' | b'{') => {
                let mut buf = text.to_owned();
                // A flow collection may run over several lines.
                while !flow_closed(&buf) {
                    let Some(l) = self.lines.get(self.pos) else {
                        return Err(self.error("an unclosed [ or {"));
                    };
                    buf.push(' ');
                    buf.push_str(l.trim());
                    self.pos += 1;
                }
                let mut f = Flow {
                    s: buf.as_bytes(),
                    i: 0,
                    anchors: &self.anchors,
                };
                let v = f.value().map_err(|e| self.error(&e))?;
                f.ws();
                if f.i != f.s.len() && f.s[f.i] != b'#' {
                    return Err(self.error("text after a closed [ or {"));
                }
                Ok(v)
            }
            Some(b'"' | b'\'') => {
                let mut buf = text.to_owned();
                let end = loop {
                    if let Some(end) = quoted_end(&buf) {
                        break end;
                    }
                    let Some(l) = self.lines.get(self.pos) else {
                        return Err(self.error("an unclosed quote"));
                    };
                    // A line break inside quotes folds to a space, an empty
                    // line to a line break.
                    if l.trim().is_empty() {
                        buf.push('\n');
                    } else {
                        if !buf.ends_with('\n') {
                            buf.push(' ');
                        }
                        buf.push_str(l.trim());
                    }
                    self.pos += 1;
                };
                if !strip_comment(buf[end..].trim_start()).is_empty() {
                    return Err(self.error("text after a closing quote"));
                }
                unquote(&buf[..end])
                    .map(Value::Str)
                    .map_err(|e| self.error(&e))
            }
            Some(_) => {
                let mut s = strip_comment(text).to_owned();
                let mut folded = false;
                // A plain scalar goes on over the more indented lines below.
                while let Some(l) = self.lines.get(self.pos) {
                    let t = l.trim();
                    if t.is_empty() || t.starts_with('#') || indent_of(l) < cont {
                        break;
                    }
                    if split_key(t).is_some() || t.starts_with("- ") {
                        return Err(self.error("unexpected indentation"));
                    }
                    s.push(' ');
                    s.push_str(strip_comment(t));
                    folded = true;
                    self.pos += 1;
                }
                Ok(if folded { Value::Str(s) } else { resolve(&s) })
            }
        }
    }

    /// A `|` or `>` scalar whose header is `header`; its lines are indented
    /// by `min` or more.
    fn block_scalar(&mut self, header: &str, min: usize) -> Result<Value, String> {
        let literal = header.starts_with('|');
        let mut chomp = ' ';
        let mut explicit = None;
        for c in strip_comment(&header[1..]).chars() {
            match c {
                '-' | '+' => chomp = c,
                '1'..='9' => explicit = Some(c as usize - '0' as usize),
                _ => return Err(self.error("a bad block scalar header")),
            }
        }
        let mut indent = explicit.map(|n| min.saturating_sub(1) + n);
        let mut lines: Vec<String> = Vec::new();
        while let Some(l) = self.lines.get(self.pos) {
            if l.trim().is_empty() {
                // Kept (as an empty line, or with what it has past the
                // block's indentation).
                let keep = indent.map_or("", |n| l.get(n..).unwrap_or(""));
                lines.push(keep.to_owned());
                self.pos += 1;
                continue;
            }
            let i = indent_of(l);
            let n = *indent.get_or_insert(i.max(min));
            if i < n || i < min {
                break;
            }
            lines.push(l[n..].to_owned());
            self.pos += 1;
        }
        let mut trailing = 0;
        while lines.last().is_some_and(|l| l.trim().is_empty()) {
            lines.pop();
            trailing += 1;
        }
        let mut out = String::new();
        if literal {
            out = lines.join("\n");
        } else {
            let mut prev_normal = false;
            let mut blanks = 0;
            for (n, l) in lines.iter().enumerate() {
                if l.is_empty() {
                    blanks += 1;
                    continue;
                }
                let normal = !l.starts_with([' ', '\t']);
                if n == blanks {
                    // Nothing but empty lines came before.
                    out.push_str(&"\n".repeat(blanks));
                } else if blanks > 0 {
                    out.push_str(&"\n".repeat(blanks));
                    if !(prev_normal && normal) {
                        out.push('\n');
                    }
                } else if prev_normal && normal {
                    out.push(' ');
                } else {
                    out.push('\n');
                }
                out.push_str(l);
                prev_normal = normal;
                blanks = 0;
            }
        }
        match chomp {
            '-' => {}
            '+' => out.push_str(&"\n".repeat(trailing + 1)),
            _ if !out.is_empty() => out.push('\n'),
            _ => {}
        }
        Ok(Value::Str(out))
    }
}

/// `text` past a `!tag` or `!!tag` (which is not interpreted).
fn strip_leading_tag(text: &str) -> &str {
    if text.starts_with('!') {
        let end = text.find([' ', '\t']).unwrap_or(text.len());
        text[end..].trim_start()
    } else {
        text
    }
}

/// Whether every `[` and `{` of `s` (outside quotes) is closed.
fn flow_closed(s: &str) -> bool {
    let b = s.as_bytes();
    let mut depth = 0i32;
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b'"' | b'\'' => match quoted_end(&s[i..]) {
                Some(end) => {
                    i += end;
                    continue;
                }
                None => return false,
            },
            b'[' | b'{' => depth += 1,
            b']' | b'}' => depth -= 1,
            b'#' if i > 0 && b[i - 1] == b' ' => break,
            _ => {}
        }
        i += 1;
    }
    depth <= 0
}

/// A flow collection's reader (`[a, b]`, `{a: b}`).
struct Flow<'a> {
    s: &'a [u8],
    i: usize,
    anchors: &'a HashMap<String, Value>,
}

impl Flow<'_> {
    fn ws(&mut self) {
        while self.s.get(self.i).is_some_and(u8::is_ascii_whitespace) {
            self.i += 1;
        }
    }

    fn text(&self, from: usize, to: usize) -> &str {
        std::str::from_utf8(&self.s[from..to]).unwrap_or("")
    }

    fn value(&mut self) -> Result<Value, String> {
        self.ws();
        match self.s.get(self.i) {
            Some(b'[') => {
                self.i += 1;
                let mut items = Vec::new();
                loop {
                    self.ws();
                    match self.s.get(self.i) {
                        Some(b']') => {
                            self.i += 1;
                            return Ok(Value::Seq(items));
                        }
                        Some(b',') => self.i += 1,
                        Some(_) => items.push(self.value()?),
                        None => return Err("an unclosed [".into()),
                    }
                }
            }
            Some(b'{') => {
                self.i += 1;
                let mut entries = Vec::new();
                loop {
                    self.ws();
                    match self.s.get(self.i) {
                        Some(b'}') => {
                            self.i += 1;
                            return Ok(Value::Map(entries));
                        }
                        Some(b',') => self.i += 1,
                        Some(_) => {
                            let key = self.scalar(true)?.text();
                            self.ws();
                            let value = if self.s.get(self.i) == Some(&b':') {
                                self.i += 1;
                                self.value()?
                            } else {
                                Value::Null
                            };
                            entries.push((key, value));
                        }
                        None => return Err("an unclosed {".into()),
                    }
                }
            }
            Some(_) => self.scalar(false),
            None => Ok(Value::Null),
        }
    }

    fn scalar(&mut self, key: bool) -> Result<Value, String> {
        let start = self.i;
        if matches!(self.s.get(start), Some(b'"' | b'\'')) {
            let rest = self.text(start, self.s.len());
            let end = quoted_end(rest).ok_or("an unclosed quote")?;
            let text = unquote(&rest[..end]).map(Value::Str);
            self.i += end;
            return text;
        }
        while let Some(&c) = self.s.get(self.i) {
            let next_ends = self
                .s
                .get(self.i + 1)
                .is_none_or(|n| n.is_ascii_whitespace() || matches!(n, b',' | b']' | b'}'));
            if matches!(c, b',' | b']' | b'}') || (c == b':' && (key || next_ends)) {
                break;
            }
            self.i += 1;
        }
        let text = self.text(start, self.i).trim();
        if let Some(name) = text.strip_prefix('*') {
            return self
                .anchors
                .get(name)
                .cloned()
                .ok_or_else(|| format!("no anchor named {name}"));
        }
        Ok(resolve(text))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(v: &str) -> Value {
        Value::Str(v.into())
    }

    #[test]
    fn a_workflow_reads_as_maps_sequences_and_scalars() {
        let v = parse(
            "name: CI # the name\non:\n  push:\n    branches: [master, 'rel/*']\n  pull_request:\n\
             env:\n  A: 1\n  B: \"x: y\"\njobs:\n  build:\n    runs-on: ubuntu-latest\n    steps:\n\
             \x20   - uses: actions/checkout@v4\n      with:\n        fetch-depth: 0\n\
             \x20   - name: Build\n      run: |\n        make\n        make test\n\
             \x20   - run: >-\n        echo a\n        b\n",
        )
        .unwrap();
        assert_eq!(v.get("name"), Some(&s("CI")));
        let on = v.get("on").unwrap();
        assert_eq!(
            on.get("push").unwrap().get("branches").unwrap().items(),
            [s("master"), s("rel/*")]
        );
        assert_eq!(on.get("pull_request"), Some(&Value::Null));
        assert_eq!(v.get("env").unwrap().get("A"), Some(&Value::Num(1.0)));
        assert_eq!(v.get("env").unwrap().get("B"), Some(&s("x: y")));
        let steps = v
            .get("jobs")
            .unwrap()
            .get("build")
            .unwrap()
            .get("steps")
            .unwrap()
            .items();
        assert_eq!(steps.len(), 3);
        assert_eq!(steps[0].get("uses"), Some(&s("actions/checkout@v4")));
        assert_eq!(
            steps[0].get("with").unwrap().get("fetch-depth"),
            Some(&Value::Num(0.0))
        );
        assert_eq!(steps[1].get("run"), Some(&s("make\nmake test\n")));
        assert_eq!(steps[2].get("run"), Some(&s("echo a b")));
    }

    #[test]
    fn sequences_at_the_keys_indentation_and_nested_ones() {
        let v = parse("a:\n- 1\n- - x\n  - y\n- k: v\n  l: w\nb: 2\n").unwrap();
        let a = v.get("a").unwrap().items();
        assert_eq!(a[0], Value::Num(1.0));
        assert_eq!(a[1].items(), [s("x"), s("y")]);
        assert_eq!(a[2].get("l"), Some(&s("w")));
        assert_eq!(v.get("b"), Some(&Value::Num(2.0)));
    }

    #[test]
    fn scalars_resolve_as_the_core_schema_says() {
        let v = parse("a: yes\nb: true\nc: ~\nd: 3.10\ne: '3.10'\nf: 0x1f\ng: 1e3\nh: v1.2\ni: -\nj: \"\\u00e9\\n\"\n")
            .unwrap();
        assert_eq!(v.get("a"), Some(&s("yes")));
        assert_eq!(v.get("b"), Some(&Value::Bool(true)));
        assert_eq!(v.get("c"), Some(&Value::Null));
        assert_eq!(v.get("d"), Some(&Value::Num(3.1)));
        assert_eq!(v.get("e"), Some(&s("3.10")));
        assert_eq!(v.get("f"), Some(&Value::Num(31.0)));
        assert_eq!(v.get("g"), Some(&Value::Num(1000.0)));
        assert_eq!(v.get("h"), Some(&s("v1.2")));
        assert_eq!(v.get("i"), Some(&s("-")));
        assert_eq!(v.get("j"), Some(&s("é\n")));
    }

    #[test]
    fn block_scalars_keep_fold_and_chomp() {
        let v = parse("a: |\n  x\n\n   y\n\nb: |-\n  x\nc: |+\n  x\n\nd: >\n  a\n  b\n\n  c\n    d\n  e\ne: |2\n   x\n")
            .unwrap();
        assert_eq!(v.get("a"), Some(&s("x\n\n y\n")));
        assert_eq!(v.get("b"), Some(&s("x")));
        assert_eq!(v.get("c"), Some(&s("x\n\n")));
        assert_eq!(v.get("d"), Some(&s("a b\nc\n  d\ne\n")));
        assert_eq!(v.get("e"), Some(&s(" x\n")));
    }

    #[test]
    fn flow_collections_anchors_and_merges() {
        let v = parse(
            "base: &b {os: linux, n: [1, 2,\n  3]}\nuse: *b\nmore:\n  <<: *b\n  os: mac\nurl: http://x/y:z\n\
             long: one\n  two\nq: 'it''s'\nexpr: ${{ a && 'b: c' }}\n",
        )
        .unwrap();
        assert_eq!(v.get("use"), v.get("base"));
        assert_eq!(v.get("base").unwrap().get("n").unwrap().items().len(), 3);
        assert_eq!(v.get("more").unwrap().get("os"), Some(&s("mac")));
        assert_eq!(
            v.get("more").unwrap().get("n"),
            v.get("base").unwrap().get("n")
        );
        assert_eq!(v.get("url"), Some(&s("http://x/y:z")));
        assert_eq!(v.get("long"), Some(&s("one two")));
        assert_eq!(v.get("q"), Some(&s("it's")));
        assert_eq!(v.get("expr"), Some(&s("${{ a && 'b: c' }}")));
    }

    #[test]
    fn what_is_not_yaml_is_an_error_with_its_line() {
        assert!(parse("a: 1\n  b: 2\n").is_err());
        assert!(parse("a: [1, 2\n").unwrap_err().contains("line"));
        assert!(parse("a: *nope\n").is_err());
    }
}
