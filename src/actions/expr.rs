//! The expression language of workflow files (`${{ … }}`): literals,
//! contexts (`github.ref`, `matrix.os`, `steps.build.outputs.id`), the
//! operators `! < <= > >= == != && ||`, and the functions `contains`,
//! `startsWith`, `endsWith`, `format`, `join`, `toJSON`, `fromJSON`,
//! `hashFiles`, `success`, `failure`, `always` and `cancelled`.

use std::borrow::Cow;

use super::value::Value;

/// What expressions are evaluated against.
pub trait Scope {
    /// The context named `name` (`github`, `env`, …; lower case), if there
    /// is one by that name here.
    fn context(&self, name: &str) -> Option<&Value>;
    /// What `success`, `failure`, `always` or `cancelled` (lower case) says.
    fn status(&self, function: &str) -> bool;
    /// `hashFiles(patterns…)`.
    ///
    /// # Errors
    /// Why the files could not be hashed.
    fn hash_files(&self, patterns: &[String]) -> Result<String, String>;
}

/// A parsed expression.
#[derive(Debug, Clone, PartialEq)]
pub enum Node {
    Lit(Value),
    Ident(String),
    Prop(Box<Node>, String),
    Star(Box<Node>),
    Index(Box<Node>, Box<Node>),
    Call(String, Vec<Node>),
    Not(Box<Node>),
    Bin(Op, Box<Node>, Box<Node>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Op {
    Or,
    And,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Num(f64),
    Str(String),
    Ident(String),
    Sym(&'static str),
}

fn tokens(src: &str) -> Result<Vec<Tok>, String> {
    let b = src.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        if c.is_ascii_whitespace() {
            i += 1;
        } else if c == b'\'' {
            let mut s = Vec::new();
            i += 1;
            loop {
                match b.get(i) {
                    None => return Err(format!("an unclosed string in `{src}`")),
                    Some(b'\'') if b.get(i + 1) == Some(&b'\'') => {
                        s.push(b'\'');
                        i += 2;
                    }
                    Some(b'\'') => {
                        i += 1;
                        break;
                    }
                    Some(&c) => {
                        s.push(c);
                        i += 1;
                    }
                }
            }
            out.push(Tok::Str(String::from_utf8_lossy(&s).into_owned()));
        } else if c.is_ascii_digit()
            || ((c == b'-' || c == b'.') && b.get(i + 1).is_some_and(u8::is_ascii_digit))
        {
            let start = i;
            i += 1;
            while i < b.len()
                && (b[i].is_ascii_alphanumeric()
                    || b[i] == b'.'
                    || ((b[i] == b'-' || b[i] == b'+') && matches!(b[i - 1], b'e' | b'E')))
            {
                i += 1;
            }
            let text = &src[start..i];
            let n = match text.strip_prefix("0x") {
                Some(h) => u32::from_str_radix(h, 16).ok().map(f64::from),
                None => text.parse().ok(),
            };
            out.push(Tok::Num(n.ok_or_else(|| format!("a bad number `{text}`"))?));
        } else if c.is_ascii_alphabetic() || c == b'_' {
            let start = i;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_' || b[i] == b'-') {
                i += 1;
            }
            out.push(Tok::Ident(src[start..i].to_owned()));
        } else {
            let two = src.get(i..i + 2).unwrap_or("");
            let sym = match two {
                "&&" => "&&",
                "||" => "||",
                "==" => "==",
                "!=" => "!=",
                "<=" => "<=",
                ">=" => ">=",
                _ => match c {
                    b'(' => "(",
                    b')' => ")",
                    b'[' => "[",
                    b']' => "]",
                    b'.' => ".",
                    b',' => ",",
                    b'!' => "!",
                    b'<' => "<",
                    b'>' => ">",
                    b'*' => "*",
                    _ => return Err(format!("unexpected `{}` in `{src}`", c as char)),
                },
            };
            i += sym.len();
            out.push(Tok::Sym(sym));
        }
    }
    Ok(out)
}

struct Parser<'a> {
    toks: Vec<Tok>,
    i: usize,
    src: &'a str,
}

/// Parse an expression (what is between `${{` and `}}`).
///
/// # Errors
/// What is wrong with it.
pub fn parse(src: &str) -> Result<Node, String> {
    let mut p = Parser {
        toks: tokens(src)?,
        i: 0,
        src,
    };
    if p.toks.is_empty() {
        return Ok(Node::Lit(Value::Null));
    }
    let n = p.binary(0)?;
    if p.i != p.toks.len() {
        return Err(format!("unexpected text at the end of `{src}`"));
    }
    Ok(n)
}

impl Parser<'_> {
    fn eat(&mut self, sym: &str) -> bool {
        if matches!(self.toks.get(self.i), Some(Tok::Sym(s)) if *s == sym) {
            self.i += 1;
            true
        } else {
            false
        }
    }

    fn expect(&mut self, sym: &str) -> Result<(), String> {
        if self.eat(sym) {
            Ok(())
        } else {
            Err(format!("expected `{sym}` in `{}`", self.src))
        }
    }

    /// Binary operators of precedence `level` and above.
    fn binary(&mut self, level: usize) -> Result<Node, String> {
        const LEVELS: [&[(&str, Op)]; 4] = [
            &[("||", Op::Or)],
            &[("&&", Op::And)],
            &[("==", Op::Eq), ("!=", Op::Ne)],
            &[("<=", Op::Le), (">=", Op::Ge), ("<", Op::Lt), (">", Op::Gt)],
        ];
        if level == LEVELS.len() {
            return self.unary();
        }
        let mut left = self.binary(level + 1)?;
        'more: loop {
            for (sym, op) in LEVELS[level] {
                if self.eat(sym) {
                    let right = self.binary(level + 1)?;
                    left = Node::Bin(*op, Box::new(left), Box::new(right));
                    continue 'more;
                }
            }
            return Ok(left);
        }
    }

    fn unary(&mut self) -> Result<Node, String> {
        if self.eat("!") {
            return Ok(Node::Not(Box::new(self.unary()?)));
        }
        let mut n = self.primary()?;
        loop {
            if self.eat(".") {
                if self.eat("*") {
                    n = Node::Star(Box::new(n));
                    continue;
                }
                match self.toks.get(self.i) {
                    Some(Tok::Ident(name)) => {
                        n = Node::Prop(Box::new(n), name.clone());
                        self.i += 1;
                    }
                    _ => return Err(format!("expected a property name in `{}`", self.src)),
                }
            } else if self.eat("[") {
                if self.eat("*") {
                    n = Node::Star(Box::new(n));
                } else {
                    let index = self.binary(0)?;
                    n = Node::Index(Box::new(n), Box::new(index));
                }
                self.expect("]")?;
            } else {
                return Ok(n);
            }
        }
    }

    fn primary(&mut self) -> Result<Node, String> {
        let tok = self.toks.get(self.i).cloned();
        self.i += 1;
        match tok {
            Some(Tok::Num(n)) => Ok(Node::Lit(Value::Num(n))),
            Some(Tok::Str(s)) => Ok(Node::Lit(Value::Str(s))),
            Some(Tok::Sym("(")) => {
                let n = self.binary(0)?;
                self.expect(")")?;
                Ok(n)
            }
            Some(Tok::Ident(name)) => {
                if self.eat("(") {
                    let mut args = Vec::new();
                    if !self.eat(")") {
                        loop {
                            args.push(self.binary(0)?);
                            if self.eat(")") {
                                break;
                            }
                            self.expect(",")?;
                        }
                    }
                    return Ok(Node::Call(name.to_ascii_lowercase(), args));
                }
                Ok(match name.as_str() {
                    "true" => Node::Lit(Value::Bool(true)),
                    "false" => Node::Lit(Value::Bool(false)),
                    "null" => Node::Lit(Value::Null),
                    "NaN" => Node::Lit(Value::Num(f64::NAN)),
                    "Infinity" => Node::Lit(Value::Num(f64::INFINITY)),
                    _ => Node::Ident(name.to_ascii_lowercase()),
                })
            }
            _ => Err(format!("unexpected end or symbol in `{}`", self.src)),
        }
    }
}

/// Whether `node` calls one of the status functions (an `if:` that calls
/// none means `success() && (…)`).
#[must_use]
pub fn calls_status(node: &Node) -> bool {
    match node {
        Node::Lit(_) | Node::Ident(_) => false,
        Node::Prop(a, _) | Node::Star(a) | Node::Not(a) => calls_status(a),
        Node::Index(a, b) | Node::Bin(_, a, b) => calls_status(a) || calls_status(b),
        Node::Call(name, args) => {
            matches!(
                name.as_str(),
                "success" | "failure" | "always" | "cancelled"
            ) || args.iter().any(calls_status)
        }
    }
}

fn number(v: &Value) -> f64 {
    match v {
        Value::Null => 0.0,
        Value::Bool(b) => f64::from(u8::from(*b)),
        Value::Num(n) => *n,
        Value::Str(s) => {
            let t = s.trim();
            if t.is_empty() {
                0.0
            } else if let Some(h) = t.strip_prefix("0x") {
                u32::from_str_radix(h, 16).map_or(f64::NAN, f64::from)
            } else {
                t.parse().unwrap_or(f64::NAN)
            }
        }
        Value::Seq(_) | Value::Map(_) => f64::NAN,
    }
}

/// `==` as expressions have it: strings without regard to case, values of
/// different types as numbers.
#[must_use]
pub fn loose_eq(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Null, Value::Null) => true,
        (Value::Bool(x), Value::Bool(y)) => x == y,
        (Value::Str(x), Value::Str(y)) => x.to_lowercase() == y.to_lowercase(),
        (Value::Seq(_) | Value::Map(_), _) | (_, Value::Seq(_) | Value::Map(_)) => false,
        _ => number(a) == number(b),
    }
}

fn compare(a: &Value, b: &Value) -> Option<std::cmp::Ordering> {
    match (a, b) {
        (Value::Str(x), Value::Str(y)) => Some(x.to_lowercase().cmp(&y.to_lowercase())),
        _ => number(a).partial_cmp(&number(b)),
    }
}

/// Evaluate a parsed expression.
///
/// # Errors
/// An unknown context or function, a function called wrongly.
pub fn eval(node: &Node, scope: &dyn Scope) -> Result<Value, String> {
    Ok(eval_in(node, scope)?.0.into_owned())
}

/// The value, and whether it is the result of an object filter (`.*`), over
/// whose items a following property is taken.
fn eval_in<'a>(node: &Node, scope: &'a dyn Scope) -> Result<(Cow<'a, Value>, bool), String> {
    let owned = |v: Value| Ok((Cow::Owned(v), false));
    match node {
        Node::Lit(v) => owned(v.clone()),
        Node::Ident(name) => scope
            .context(name)
            .map(|v| (Cow::Borrowed(v), false))
            .ok_or_else(|| format!("unknown context `{name}`")),
        Node::Prop(base, name) => {
            let (base, filtered) = eval_in(base, scope)?;
            Ok(member(base, filtered, &|v| v.get_ci(name)))
        }
        Node::Index(base, index) => {
            let (base, filtered) = eval_in(base, scope)?;
            let index = eval(index, scope)?;
            Ok(member(base, filtered, &|v| match (v, &index) {
                (Value::Seq(items), Value::Num(n)) if *n >= 0.0 && n.fract() == 0.0 => {
                    items.get(*n as usize)
                }
                (Value::Map(_), Value::Str(key)) => v.get_ci(key),
                _ => None,
            }))
        }
        Node::Star(base) => {
            let (base, filtered) = eval_in(base, scope)?;
            let each = |v: &Value| -> Vec<Value> {
                match v {
                    Value::Seq(items) => items.clone(),
                    Value::Map(m) => m.iter().map(|(_, v)| v.clone()).collect(),
                    _ => Vec::new(),
                }
            };
            let items = if filtered {
                base.items().iter().flat_map(each).collect()
            } else {
                each(&base)
            };
            Ok((Cow::Owned(Value::Seq(items)), true))
        }
        Node::Not(a) => owned(Value::Bool(!eval_in(a, scope)?.0.truthy())),
        Node::Bin(Op::And, a, b) => {
            let (a, _) = eval_in(a, scope)?;
            if a.truthy() {
                Ok((eval_in(b, scope)?.0, false))
            } else {
                Ok((a, false))
            }
        }
        Node::Bin(Op::Or, a, b) => {
            let (a, _) = eval_in(a, scope)?;
            if a.truthy() {
                Ok((a, false))
            } else {
                Ok((eval_in(b, scope)?.0, false))
            }
        }
        Node::Bin(op, a, b) => {
            let (a, _) = eval_in(a, scope)?;
            let (b, _) = eval_in(b, scope)?;
            use std::cmp::Ordering::{Equal, Greater, Less};
            let ord = compare(&a, &b);
            owned(Value::Bool(match op {
                Op::Eq => loose_eq(&a, &b),
                Op::Ne => !loose_eq(&a, &b),
                Op::Lt => ord == Some(Less),
                Op::Le => matches!(ord, Some(Less | Equal)),
                Op::Gt => ord == Some(Greater),
                Op::Ge => matches!(ord, Some(Greater | Equal)),
                Op::And | Op::Or => unreachable!(),
            }))
        }
        Node::Call(name, args) => {
            if matches!(
                name.as_str(),
                "success" | "failure" | "always" | "cancelled"
            ) {
                return owned(Value::Bool(scope.status(name)));
            }
            let args: Vec<Value> = args
                .iter()
                .map(|a| eval(a, scope))
                .collect::<Result<_, _>>()?;
            owned(call(name, &args, scope)?)
        }
    }
}

/// `get` of `base`, or of each of its items when it is a filter's result.
fn member<'a>(
    base: Cow<'a, Value>,
    filtered: bool,
    get: &dyn Fn(&Value) -> Option<&Value>,
) -> (Cow<'a, Value>, bool) {
    if filtered {
        let items = base.items().iter().filter_map(get).cloned().collect();
        return (Cow::Owned(Value::Seq(items)), true);
    }
    let v = match base {
        Cow::Borrowed(b) => get(b).map_or(Cow::Owned(Value::Null), Cow::Borrowed),
        Cow::Owned(o) => Cow::Owned(get(&o).cloned().unwrap_or(Value::Null)),
    };
    (v, false)
}

fn call(name: &str, args: &[Value], scope: &dyn Scope) -> Result<Value, String> {
    let need = |n: usize| {
        if args.len() < n {
            Err(format!("{name}() needs {n} argument(s)"))
        } else {
            Ok(())
        }
    };
    let lower = |v: &Value| v.text().to_lowercase();
    match name {
        "contains" => {
            need(2)?;
            Ok(Value::Bool(match &args[0] {
                Value::Seq(items) => items.iter().any(|i| loose_eq(i, &args[1])),
                v => lower(v).contains(&lower(&args[1])),
            }))
        }
        "startswith" => {
            need(2)?;
            Ok(Value::Bool(lower(&args[0]).starts_with(&lower(&args[1]))))
        }
        "endswith" => {
            need(2)?;
            Ok(Value::Bool(lower(&args[0]).ends_with(&lower(&args[1]))))
        }
        "format" => {
            need(1)?;
            format(&args[0].text(), &args[1..]).map(Value::Str)
        }
        "join" => {
            need(1)?;
            let sep = args.get(1).map_or_else(|| ",".to_owned(), Value::text);
            Ok(Value::Str(match &args[0] {
                Value::Seq(items) => items.iter().map(Value::text).collect::<Vec<_>>().join(&sep),
                v => v.text(),
            }))
        }
        "tojson" => {
            need(1)?;
            Ok(Value::Str(args[0].to_json()))
        }
        "fromjson" => {
            need(1)?;
            Value::from_json(&args[0].text()).map_err(|e| format!("fromJSON: {e}"))
        }
        "hashfiles" => {
            need(1)?;
            let patterns: Vec<String> = args.iter().map(Value::text).collect();
            scope.hash_files(&patterns).map(Value::Str)
        }
        _ => Err(format!("unknown function `{name}`")),
    }
}

/// `format('{0} and {1}', a, b)`; `{{` and `}}` are braces.
fn format(template: &str, args: &[Value]) -> Result<String, String> {
    let b = template.as_bytes();
    let mut out = String::new();
    let mut i = 0;
    let mut from = 0;
    while i < b.len() {
        if b[i] == b'{' && b.get(i + 1) == Some(&b'{')
            || b[i] == b'}' && b.get(i + 1) == Some(&b'}')
        {
            out.push_str(&template[from..=i]);
            i += 2;
            from = i;
        } else if b[i] == b'{' {
            let end = template[i..]
                .find('}')
                .ok_or_else(|| format!("format: an unclosed {{ in `{template}`"))?;
            let n: usize = template[i + 1..i + end]
                .trim()
                .parse()
                .map_err(|_| format!("format: a bad placeholder in `{template}`"))?;
            let arg = args
                .get(n)
                .ok_or_else(|| format!("format: no argument {n} for `{template}`"))?;
            out.push_str(&template[from..i]);
            out.push_str(&arg.text());
            i += end + 1;
            from = i;
        } else {
            i += 1;
        }
    }
    out.push_str(&template[from..]);
    Ok(out)
}

/// A piece of a string with `${{ }}` in it.
enum Piece<'a> {
    Text(&'a str),
    Expr(&'a str),
}

fn pieces(template: &str) -> Result<Vec<Piece<'_>>, String> {
    let mut out = Vec::new();
    let mut rest = template;
    while let Some(start) = rest.find("${{") {
        if start > 0 {
            out.push(Piece::Text(&rest[..start]));
        }
        let body = &rest[start + 3..];
        let b = body.as_bytes();
        let mut i = 0;
        let mut quoted = false;
        let end = loop {
            match b.get(i) {
                None => return Err(format!("an unclosed ${{{{ in `{template}`")),
                Some(b'\'') => quoted = !quoted,
                Some(b'}') if !quoted && b.get(i + 1) == Some(&b'}') => break i,
                _ => {}
            }
            i += 1;
        };
        out.push(Piece::Expr(&body[..end]));
        rest = &body[end + 2..];
    }
    if !rest.is_empty() {
        out.push(Piece::Text(rest));
    }
    Ok(out)
}

/// `template` with each `${{ }}` replaced by its value's text.
///
/// # Errors
/// An expression that can't be read or evaluated.
pub fn interpolate(template: &str, scope: &dyn Scope) -> Result<String, String> {
    if !template.contains("${{") {
        return Ok(template.to_owned());
    }
    let mut out = String::new();
    for p in pieces(template)? {
        match p {
            Piece::Text(t) => out.push_str(t),
            Piece::Expr(e) => out.push_str(&eval(&parse(e)?, scope)?.text()),
        }
    }
    Ok(out)
}

/// The value `template` stands for: an expression's own value when the
/// string is nothing but one `${{ }}` (a matrix from `fromJSON`, a boolean),
/// the interpolated string otherwise.
///
/// # Errors
/// An expression that can't be read or evaluated.
pub fn evaluate(template: &str, scope: &dyn Scope) -> Result<Value, String> {
    if !template.contains("${{") {
        return Ok(Value::Str(template.to_owned()));
    }
    let p = pieces(template.trim())?;
    if let [Piece::Expr(e)] = p[..] {
        return eval(&parse(e)?, scope);
    }
    interpolate(template, scope).map(Value::Str)
}

/// [`evaluate`] for every string inside `value`.
///
/// # Errors
/// An expression that can't be read or evaluated.
pub fn evaluate_all(value: &Value, scope: &dyn Scope) -> Result<Value, String> {
    Ok(match value {
        Value::Str(s) => evaluate(s, scope)?,
        Value::Seq(items) => Value::Seq(
            items
                .iter()
                .map(|v| evaluate_all(v, scope))
                .collect::<Result<_, _>>()?,
        ),
        Value::Map(m) => Value::Map(
            m.iter()
                .map(|(k, v)| Ok((interpolate(k, scope)?, evaluate_all(v, scope)?)))
                .collect::<Result<_, String>>()?,
        ),
        v => v.clone(),
    })
}

/// Whether an `if:` holds. One that calls no status function holds only if
/// `success()` does too.
///
/// # Errors
/// An expression that can't be read or evaluated.
pub fn condition(text: &str, scope: &dyn Scope) -> Result<bool, String> {
    let text = text.trim();
    let src = if text.contains("${{") {
        match pieces(text)?[..] {
            [Piece::Expr(e)] => e.to_owned(),
            // Text around an expression: a string, true unless empty.
            _ => return Ok(scope.status("success") && !interpolate(text, scope)?.is_empty()),
        }
    } else {
        text.to_owned()
    };
    let node = parse(&src)?;
    if !calls_status(&node) && !scope.status("success") {
        return Ok(false);
    }
    Ok(eval(&node, scope)?.truthy())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Test {
        root: Value,
        ok: bool,
    }

    impl Scope for Test {
        fn context(&self, name: &str) -> Option<&Value> {
            self.root.get(name)
        }
        fn status(&self, f: &str) -> bool {
            match f {
                "success" => self.ok,
                "failure" => !self.ok,
                "always" => true,
                _ => false,
            }
        }
        fn hash_files(&self, p: &[String]) -> Result<String, String> {
            Ok(p.join("+"))
        }
    }

    fn scope() -> Test {
        let root = super::super::yaml::parse(
            "github: {ref: refs/heads/main, event_name: push, event: {commits: [{id: a}, {id: b}]}}\n\
             matrix: {os: ubuntu-latest, n: 3}\nenv: {EMPTY: '', X: 'Hello'}\n\
             steps: {build: {outputs: {v: '1.5'}, outcome: success}}\n",
        )
        .unwrap();
        Test { root, ok: true }
    }

    fn ev(src: &str) -> Value {
        eval(&parse(src).unwrap(), &scope()).unwrap()
    }

    #[test]
    fn literals_contexts_and_operators() {
        assert_eq!(ev("github.ref == 'refs/heads/main'"), Value::Bool(true));
        assert_eq!(ev("GitHub.Event_Name != 'PUSH'"), Value::Bool(false));
        assert_eq!(ev("matrix.n > 2 && matrix.n <= 3"), Value::Bool(true));
        assert_eq!(ev("matrix.missing"), Value::Null);
        assert_eq!(
            ev("matrix.missing.deeper || 'default'"),
            Value::Str("default".into())
        );
        assert_eq!(ev("env.EMPTY && 'x'"), Value::Str(String::new()));
        assert_eq!(ev("!env.EMPTY"), Value::Bool(true));
        assert_eq!(ev("steps.build.outputs.v == 1.5"), Value::Bool(true));
        assert_eq!(
            ev("steps['build']['outcome']"),
            Value::Str("success".into())
        );
        assert_eq!(ev("null == 0 && true == 1 && '' == 0"), Value::Bool(true));
        assert_eq!(ev("'it''s'"), Value::Str("it's".into()));
        assert_eq!(ev("-1 < 0x10"), Value::Bool(true));
        assert!(eval(&parse("nope.x").unwrap(), &scope()).is_err());
        assert!(parse("a ==").is_err());
        assert!(parse("a b").is_err());
    }

    #[test]
    fn functions() {
        assert_eq!(ev("contains(github.ref, 'HEADS')"), Value::Bool(true));
        assert_eq!(
            ev("contains(fromJSON('[1, \"two\"]'), 'TWO')"),
            Value::Bool(true)
        );
        assert_eq!(
            ev("startsWith(github.ref, 'refs/') && endsWith(github.ref, 'main')"),
            Value::Bool(true)
        );
        assert_eq!(
            ev("format('{0}-{1} {{x}}', matrix.os, matrix.n)"),
            Value::Str("ubuntu-latest-3 {x}".into())
        );
        assert_eq!(
            ev("join(github.event.commits.*.id, ' ')"),
            Value::Str("a b".into())
        );
        assert_eq!(
            ev("toJSON(matrix)"),
            Value::Str("{\n  \"os\": \"ubuntu-latest\",\n  \"n\": 3\n}".into())
        );
        assert_eq!(ev("fromJSON('{\"a\": [true]}').a[0]"), Value::Bool(true));
        assert_eq!(ev("hashFiles('a', 'b')"), Value::Str("a+b".into()));
        assert_eq!(
            ev("success() && !failure() && always() && !cancelled()"),
            Value::Bool(true)
        );
    }

    #[test]
    fn templates_and_conditions() {
        let s = scope();
        assert_eq!(
            interpolate("a ${{ matrix.os }}-${{ matrix.n }} ${{ '}}' }}", &s).unwrap(),
            "a ubuntu-latest-3 }}"
        );
        assert_eq!(evaluate("${{ matrix.n }}", &s).unwrap(), Value::Num(3.0));
        assert_eq!(
            evaluate("n${{ matrix.n }}", &s).unwrap(),
            Value::Str("n3".into())
        );
        assert!(interpolate("${{ matrix.os", &s).is_err());
        assert!(condition("matrix.os == 'ubuntu-latest'", &s).unwrap());
        assert!(condition("${{ matrix.n == 3 }}", &s).unwrap());
        assert!(!condition("failure()", &s).unwrap());
        let failed = Test {
            ok: false,
            ..scope()
        };
        assert!(!condition("true", &failed).unwrap());
        assert!(condition("always()", &failed).unwrap());
        assert!(condition("failure() && matrix.n == 3", &failed).unwrap());
    }
}
