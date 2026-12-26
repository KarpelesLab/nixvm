//! The values a workflow file and its expressions are made of.

use std::fmt::Write as _;

/// A YAML or expression value. Maps keep their keys in order.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum Value {
    #[default]
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Seq(Vec<Value>),
    Map(Vec<(String, Value)>),
}

impl Value {
    /// The member `key` of a map (the key as written).
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&Value> {
        match self {
            Self::Map(m) => m.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    /// The member `key` of a map, whatever the case of its letters: how
    /// expressions name properties.
    #[must_use]
    pub fn get_ci(&self, key: &str) -> Option<&Value> {
        match self {
            Self::Map(m) => m
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case(key))
                .map(|(_, v)| v),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s),
            _ => None,
        }
    }

    /// A map's entries (none for anything else).
    #[must_use]
    pub fn entries(&self) -> &[(String, Value)] {
        match self {
            Self::Map(m) => m,
            _ => &[],
        }
    }

    /// A sequence's items (none for anything else).
    #[must_use]
    pub fn items(&self) -> &[Value] {
        match self {
            Self::Seq(s) => s,
            _ => &[],
        }
    }

    #[must_use]
    pub fn is_null(&self) -> bool {
        matches!(self, Self::Null)
    }

    /// Set `key` of a map (anything else becomes one).
    pub fn set(&mut self, key: &str, value: Value) {
        if !matches!(self, Self::Map(_)) {
            *self = Self::Map(Vec::new());
        }
        if let Self::Map(m) = self {
            match m.iter_mut().find(|(k, _)| k == key) {
                Some(e) => e.1 = value,
                None => m.push((key.to_owned(), value)),
            }
        }
    }

    /// A map of strings.
    #[must_use]
    pub fn from_pairs<'a>(pairs: impl IntoIterator<Item = (&'a str, &'a str)>) -> Self {
        Self::Map(
            pairs
                .into_iter()
                .map(|(k, v)| (k.to_owned(), Self::Str(v.to_owned())))
                .collect(),
        )
    }

    /// What an expression's value is as text (`${{ }}` in a string): nothing
    /// for null, `Array` and `Object` for the collections.
    #[must_use]
    pub fn text(&self) -> String {
        match self {
            Self::Null => String::new(),
            Self::Bool(b) => b.to_string(),
            Self::Num(n) => number_text(*n),
            Self::Str(s) => s.clone(),
            Self::Seq(_) => "Array".into(),
            Self::Map(_) => "Object".into(),
        }
    }

    /// Whether an `if:` takes it for true.
    #[must_use]
    pub fn truthy(&self) -> bool {
        match self {
            Self::Null => false,
            Self::Bool(b) => *b,
            Self::Num(n) => *n != 0.0 && !n.is_nan(),
            Self::Str(s) => !s.is_empty(),
            Self::Seq(_) | Self::Map(_) => true,
        }
    }

    /// As JSON, indented by two spaces (`toJSON`).
    #[must_use]
    pub fn to_json(&self) -> String {
        let mut out = String::new();
        self.write_json(&mut out, 0);
        out
    }

    fn write_json(&self, out: &mut String, depth: usize) {
        let pad = |out: &mut String, d: usize| {
            out.push('\n');
            for _ in 0..d {
                out.push_str("  ");
            }
        };
        match self {
            Self::Bool(b) => {
                let _ = write!(out, "{b}");
            }
            Self::Num(n) if n.is_finite() => out.push_str(&number_text(*n)),
            // JSON has no NaN and no infinity.
            Self::Null | Self::Num(_) => out.push_str("null"),
            Self::Str(s) => json_string(out, s),
            Self::Seq(items) if items.is_empty() => out.push_str("[]"),
            Self::Seq(items) => {
                out.push('[');
                for (i, v) in items.iter().enumerate() {
                    if i != 0 {
                        out.push(',');
                    }
                    pad(out, depth + 1);
                    v.write_json(out, depth + 1);
                }
                pad(out, depth);
                out.push(']');
            }
            Self::Map(m) if m.is_empty() => out.push_str("{}"),
            Self::Map(m) => {
                out.push('{');
                for (i, (k, v)) in m.iter().enumerate() {
                    if i != 0 {
                        out.push(',');
                    }
                    pad(out, depth + 1);
                    json_string(out, k);
                    out.push_str(": ");
                    v.write_json(out, depth + 1);
                }
                pad(out, depth);
                out.push('}');
            }
        }
    }

    /// Read JSON (`fromJSON`, an event file).
    ///
    /// # Errors
    /// What is wrong with the text.
    pub fn from_json(text: &str) -> Result<Self, String> {
        fn convert(v: crate::oci::json::Value) -> Value {
            use crate::oci::json::Value as J;
            match v {
                J::Null => Value::Null,
                J::Bool(b) => Value::Bool(b),
                J::Num(n) => Value::Num(n),
                J::Str(s) => Value::Str(s),
                J::Arr(a) => Value::Seq(a.into_iter().map(convert).collect()),
                J::Obj(o) => Value::Map(o.into_iter().map(|(k, v)| (k, convert(v))).collect()),
            }
        }
        crate::oci::json::parse(text.as_bytes()).map(convert)
    }
}

impl From<&str> for Value {
    fn from(s: &str) -> Self {
        Self::Str(s.to_owned())
    }
}

impl From<String> for Value {
    fn from(s: String) -> Self {
        Self::Str(s)
    }
}

fn json_string(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// A number as expressions print it: whole ones without a fraction.
#[must_use]
pub fn number_text(n: f64) -> String {
    if n.is_nan() {
        "NaN".into()
    } else if n.is_infinite() {
        if n > 0.0 { "Infinity" } else { "-Infinity" }.into()
    } else if n.fract() == 0.0 && n.abs() < 1e15 {
        format!("{}", n as i64)
    } else {
        format!("{n}")
    }
}
