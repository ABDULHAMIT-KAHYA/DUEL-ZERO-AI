//! Non-executing Lua syntax reader. Unsupported syntax is diagnosed, never ignored.
//! Expressions preserve names, literals, calls, operators and table fields.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Expr {
    Atom(String),
    Unary(String, Box<Expr>),
    Binary(String, Box<Expr>, Box<Expr>),
    Field(Box<Expr>, String),
    Index(Box<Expr>, Box<Expr>),
    Call(Box<Expr>, Vec<Expr>),
    Method(Box<Expr>, String, Vec<Expr>),
    Table(Vec<(Option<Expr>, Expr)>),
    Function(Vec<String>, Vec<Stmt>),
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Stmt {
    Assign(bool, Vec<Expr>, Vec<Expr>),
    Call(Expr),
    Function(bool, Expr, Vec<String>, Vec<Stmt>),
    If(Vec<(Expr, Vec<Stmt>)>, Vec<Stmt>),
    Loop(String, Vec<Expr>, Vec<Stmt>),
    Return(Vec<Expr>),
    Marker(String),
}
pub type ParseResult<T> = Result<T, String>;
fn long_open(b: &[u8], i: usize) -> Option<(usize, usize)> {
    if b.get(i) != Some(&b'[') {
        return None;
    }
    let mut j = i + 1;
    while b.get(j) == Some(&b'=') {
        j += 1
    }
    (b.get(j) == Some(&b'[')).then_some((j - i - 1, j + 1))
}
fn long_end(b: &[u8], mut i: usize, n: usize) -> ParseResult<usize> {
    while i < b.len() {
        if b[i] == b']' {
            let mut j = i + 1;
            while b.get(j) == Some(&b'=') {
                j += 1
            }
            if j - i - 1 == n && b.get(j) == Some(&b']') {
                return Ok(j + 1);
            }
        }
        i += 1
    }
    Err("unterminated long bracket".into())
}
pub fn lex(s: &str) -> ParseResult<Vec<String>> {
    if s.len() > 512 * 1024 {
        return Err("script too large".into());
    }
    let b = s.as_bytes();
    let mut i = 0;
    let mut out = Vec::new();
    while i < b.len() {
        if b[i].is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b.get(i..i + 2) == Some(b"--") {
            i += 2;
            if let Some((n, j)) = long_open(b, i) {
                i = long_end(b, j, n)?
            } else {
                while i < b.len() && b[i] != b'\n' {
                    i += 1
                }
            }
            continue;
        }
        let start = i;
        if let Some((n, j)) = long_open(b, i) {
            i = long_end(b, j, n)?
        } else if matches!(b[i], b'\'' | b'"') {
            let q = b[i];
            i += 1;
            let mut closed = false;
            while i < b.len() {
                if b[i] == b'\\' {
                    i = (i + 2).min(b.len())
                } else if b[i] == q {
                    i += 1;
                    closed = true;
                    break;
                } else {
                    i += 1
                }
            }
            if !closed {
                return Err("unterminated string".into());
            }
        } else if b[i].is_ascii_alphabetic() || b[i] == b'_' {
            i += 1;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1
            }
        } else if b[i].is_ascii_digit()
            || b[i] == b'.' && b.get(i + 1).is_some_and(u8::is_ascii_digit)
        {
            i += 1;
            while i < b.len() {
                let c = b[i];
                if c.is_ascii_alphanumeric()
                    || c == b'.' && b.get(i + 1) != Some(&b'.')
                    || matches!(c, b'+' | b'-') && matches!(b[i - 1], b'e' | b'E' | b'p' | b'P')
                {
                    i += 1
                } else {
                    break;
                }
            }
        } else if b[i].is_ascii() {
            let mut found = false;
            for op in ["...", "..", "==", "~=", "<=", ">=", "//", "<<", ">>", "::"] {
                if s[start..].starts_with(op) {
                    i += op.len();
                    found = true;
                    break;
                }
            }
            if !found {
                i += 1
            }
        } else {
            return Err(format!("unexpected non-ASCII syntax at byte {i}"));
        }
        out.push(s[start..i].to_owned());
        if out.len() > 100_000 {
            return Err("too many Lua tokens".into());
        }
    }
    Ok(out)
}
struct Parser {
    tokens: Vec<String>,
    i: usize,
    depth: usize,
}
impl Parser {
    fn p(&self) -> &str {
        self.tokens.get(self.i).map(String::as_str).unwrap_or("")
    }
    fn eat(&mut self, s: &str) -> bool {
        if self.p() == s {
            self.i += 1;
            true
        } else {
            false
        }
    }
    fn get(&mut self) -> ParseResult<String> {
        let t = self.tokens.get(self.i).cloned().ok_or("unexpected EOF")?;
        self.i += 1;
        Ok(t)
    }
    fn expect(&mut self, s: &str) -> ParseResult<()> {
        if self.eat(s) {
            Ok(())
        } else {
            Err(format!(
                "expected {s}, got {:?} at token {}",
                self.p(),
                self.i
            ))
        }
    }
    fn name(&mut self) -> ParseResult<String> {
        let n = self.get()?;
        if !n
            .as_bytes()
            .first()
            .is_some_and(|c| c.is_ascii_alphabetic() || *c == b'_')
            || [
                "end", "then", "else", "do", "function", "if", "return", "local", "while", "for",
                "repeat", "until", "in", "elseif", "break", "goto", "and", "or", "not", "true",
                "false", "nil",
            ]
            .contains(&n.as_str())
        {
            Err(format!("expected name, got {n}"))
        } else {
            Ok(n)
        }
    }
    fn list(&mut self) -> ParseResult<Vec<Expr>> {
        let mut v = vec![self.expr(0)?];
        while self.eat(",") {
            v.push(self.expr(0)?)
        }
        Ok(v)
    }
    fn args(&mut self) -> ParseResult<Vec<Expr>> {
        if self.eat("(") {
            let v = if self.p() == ")" {
                vec![]
            } else {
                self.list()?
            };
            self.expect(")")?;
            Ok(v)
        } else if self.p() == "{" {
            Ok(vec![self.expr(15)?])
        } else if self.p().starts_with(['"', '\'']) || self.p().starts_with("[[") {
            Ok(vec![Expr::Atom(self.get()?)])
        } else {
            Err("expected call arguments".into())
        }
    }
    fn func_body(&mut self) -> ParseResult<(Vec<String>, Vec<Stmt>)> {
        self.expect("(")?;
        let mut ns = Vec::new();
        if self.p() != ")" {
            loop {
                if self.eat("...") {
                    ns.push("...".into());
                    break;
                }
                ns.push(self.name()?);
                if !self.eat(",") {
                    break;
                }
            }
        }
        self.expect(")")?;
        let body = self.block(&["end"])?;
        self.expect("end")?;
        Ok((ns, body))
    }
    fn expr(&mut self, min: u8) -> ParseResult<Expr> {
        self.depth += 1;
        if self.depth > 128 {
            return Err("Lua nesting exceeds 128".into());
        }
        let r = self.expr_inner(min);
        self.depth -= 1;
        r
    }
    fn expr_inner(&mut self, min: u8) -> ParseResult<Expr> {
        let mut left = if ["not", "-", "~", "#"].contains(&self.p()) {
            let op = self.get()?;
            Expr::Unary(op, Box::new(self.expr(11)?))
        } else if self.eat("(") {
            let r = self.expr(0)?;
            self.expect(")")?;
            r
        } else if self.eat("function") {
            let (ns, body) = self.func_body()?;
            Expr::Function(ns, body)
        } else if self.eat("{") {
            let mut fields = Vec::new();
            while self.p() != "}" {
                if self.eat("[") {
                    let k = self.expr(0)?;
                    self.expect("]")?;
                    self.expect("=")?;
                    fields.push((Some(k), self.expr(0)?))
                } else {
                    let expr = self.expr(0)?;
                    if self.eat("=") {
                        fields.push((Some(expr), self.expr(0)?))
                    } else {
                        fields.push((None, expr))
                    }
                }
                if !self.eat(",") && !self.eat(";") {
                    break;
                }
            }
            self.expect("}")?;
            Expr::Table(fields)
        } else {
            let atom = self.get()?;
            if atom == "..."
                || ["nil", "true", "false"].contains(&atom.as_str())
                || atom.starts_with(['"', '\'', '[', '.'])
                || atom.as_bytes()[0].is_ascii_alphanumeric()
                || atom.starts_with('_')
            {
                Expr::Atom(atom)
            } else {
                return Err(format!("unexpected expression {atom}"));
            }
        };
        loop {
            if self.eat(".") {
                left = Expr::Field(Box::new(left), self.name()?)
            } else if self.eat("[") {
                let i = self.expr(0)?;
                self.expect("]")?;
                left = Expr::Index(Box::new(left), Box::new(i))
            } else if self.eat(":") {
                let n = self.name()?;
                left = Expr::Method(Box::new(left), n, self.args()?)
            } else if matches!(self.p(), "(" | "{")
                || self.p().starts_with(['"', '\''])
                || self.p().starts_with("[[")
            {
                left = Expr::Call(Box::new(left), self.args()?)
            } else {
                break;
            }
        }
        loop {
            let (prec, right) = match self.p() {
                "or" => (1, false),
                "and" => (2, false),
                "==" | "~=" | "<" | ">" | "<=" | ">=" => (3, false),
                "|" => (4, false),
                "~" => (5, false),
                "&" => (6, false),
                "<<" | ">>" => (7, false),
                ".." => (8, true),
                "+" | "-" => (9, false),
                "*" | "/" | "//" | "%" => (10, false),
                "^" => (12, true),
                _ => break,
            };
            if prec < min {
                break;
            }
            let op = self.get()?;
            let r = self.expr(if right { prec } else { prec + 1 })?;
            left = Expr::Binary(op, Box::new(left), Box::new(r))
        }
        Ok(left)
    }
    fn block(&mut self, end: &[&str]) -> ParseResult<Vec<Stmt>> {
        self.depth += 1;
        if self.depth > 128 {
            return Err("Lua block nesting exceeds 128".into());
        }
        let mut out = Vec::new();
        while !self.p().is_empty() && !end.contains(&self.p()) {
            if self.eat(";") {
                continue;
            }
            out.push(self.stmt()?)
        }
        self.depth -= 1;
        Ok(out)
    }
    fn stmt(&mut self) -> ParseResult<Stmt> {
        let local = self.eat("local");
        if self.eat("function") {
            let mut n = Expr::Atom(self.name()?);
            while self.eat(".") {
                n = Expr::Field(Box::new(n), self.name()?)
            }
            let method = self.eat(":");
            if method {
                n = Expr::Field(Box::new(n), self.name()?)
            }
            let (mut args, body) = self.func_body()?;
            if method {
                args.insert(0, "self".into())
            }
            return Ok(Stmt::Function(local, n, args, body));
        }
        if local {
            let mut names = vec![Expr::Atom(self.name()?)];
            while self.eat(",") {
                names.push(Expr::Atom(self.name()?))
            }
            let rhs = if self.eat("=") { self.list()? } else { vec![] };
            return Ok(Stmt::Assign(true, names, rhs));
        }
        if self.eat("if") {
            let mut branches = Vec::new();
            loop {
                let c = self.expr(0)?;
                self.expect("then")?;
                let body = self.block(&["elseif", "else", "end"])?;
                branches.push((c, body));
                if !self.eat("elseif") {
                    break;
                }
            }
            let otherwise = if self.eat("else") {
                self.block(&["end"])?
            } else {
                vec![]
            };
            self.expect("end")?;
            return Ok(Stmt::If(branches, otherwise));
        }
        if self.eat("while") {
            let cond = self.expr(0)?;
            self.expect("do")?;
            let body = self.block(&["end"])?;
            self.expect("end")?;
            return Ok(Stmt::Loop("while".into(), vec![cond], body));
        }
        if self.eat("repeat") {
            let body = self.block(&["until"])?;
            self.expect("until")?;
            return Ok(Stmt::Loop("repeat".into(), vec![self.expr(0)?], body));
        }
        if self.eat("for") {
            let mut head = vec![Expr::Atom(self.name()?)];
            while self.eat(",") {
                head.push(Expr::Atom(self.name()?))
            }
            let kind = if self.eat("=") {
                "for_numeric"
            } else {
                self.expect("in")?;
                "for_generic"
            };
            head.extend(self.list()?);
            self.expect("do")?;
            let body = self.block(&["end"])?;
            self.expect("end")?;
            return Ok(Stmt::Loop(kind.into(), head, body));
        }
        if self.eat("do") {
            let body = self.block(&["end"])?;
            self.expect("end")?;
            return Ok(Stmt::Loop("do".into(), vec![], body));
        }
        if self.eat("return") {
            let v = if ["", "end", "elseif", "else", "until", ";"].contains(&self.p()) {
                vec![]
            } else {
                self.list()?
            };
            return Ok(Stmt::Return(v));
        }
        if self.eat("break") {
            return Ok(Stmt::Marker("break".into()));
        }
        if self.eat("goto") {
            return Ok(Stmt::Marker(format!("goto {}", self.name()?)));
        }
        if self.eat("::") {
            let n = self.name()?;
            self.expect("::")?;
            return Ok(Stmt::Marker(format!("label {n}")));
        }
        let e = self.expr(0)?;
        if matches!(self.p(), "=" | ",") {
            let mut lhs = vec![e];
            while self.eat(",") {
                lhs.push(self.expr(0)?)
            }
            self.expect("=")?;
            Ok(Stmt::Assign(false, lhs, self.list()?))
        } else if matches!(e, Expr::Call(..) | Expr::Method(..)) {
            Ok(Stmt::Call(e))
        } else {
            Err(format!("unsupported statement at token {}", self.i))
        }
    }
}
pub fn parse(s: &str) -> ParseResult<Vec<Stmt>> {
    let mut p = Parser {
        tokens: lex(s)?,
        i: 0,
        depth: 0,
    };
    let body = p.block(&[])?;
    if p.i != p.tokens.len() {
        return Err("unconsumed Lua tokens".into());
    }
    Ok(body)
}
impl Expr {
    pub fn name(&self) -> Option<String> {
        match self {
            Self::Atom(s) => Some(s.clone()),
            Self::Field(base, n) => Some(format!("{}.{n}", base.name()?)),
            _ => None,
        }
    }
    pub fn call(&self) -> Option<(String, &[Expr])> {
        match self {
            Self::Call(f, a) => Some((f.name()?, a)),
            Self::Method(f, n, a) => Some((format!("{}:{n}", f.name()?), a)),
            _ => None,
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn syntax() {
        let p=parse("--[=[abc]=]\nlocal a,b=f(1,2)\nfunction x.y(a) if a>2 then return a else return 0 end end").unwrap();
        assert_eq!(p.len(), 2);
        assert!(matches!(&p[1], Stmt::Function(false, _, _, _)))
    }
    #[test]
    fn reject_truncated() {
        assert!(parse("function f() if x then end").is_err());
        assert!(parse("local a='bad").is_err())
    }
    #[test]
    fn loops_tables() {
        assert!(parse("local t={1,a=2,[3]=4}; for k,v in pairs(t) do t[k]=v+1 end").is_ok())
    }
}
