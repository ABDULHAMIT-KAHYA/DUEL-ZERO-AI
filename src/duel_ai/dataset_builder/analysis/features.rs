//! Inventory every branch, including unused helpers. A syntactic mention is not
//! evidence that a path is reachable or that executing it is safe.
use super::super::lua::{Expr as E, Stmt as S};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};
#[derive(Default, Serialize)]
pub(super) struct Features {
    pub counts: BTreeMap<String, usize>,
    pub risks: BTreeSet<String>,
    pub branches: usize,
    pub loops: usize,
    pub registrations: usize,
    pub max_depth: usize,
}
fn pattern(e: &E) -> String {
    match e {
        E::Binary(op, a, b) => format!("({}{}{})", pattern(a), op, pattern(b)),
        E::Atom(s)
            if s.starts_with("EFFECT_")
                || s.starts_with("EVENT_")
                || s.starts_with("LOCATION_")
                || s.starts_with("PHASE_") =>
        {
            s.clone()
        }
        _ => "?".into(),
    }
}
impl Features {
    fn hit(&mut self, k: &str, n: &str) {
        *self.counts.entry(format!("{k}/{n}")).or_default() += 1;
    }
    fn risk(&mut self, k: &str) {
        self.risks.insert(k.into());
    }
    fn call(&mut self, n: &str, a: &[E], init: bool) {
        let method = n.rsplit(':').next().unwrap_or(n);
        if n.starts_with("Duel.") || n.starts_with("Effect.") || n.starts_with("Card.") {
            self.hit("api", n);
            if n == "Effect.CreateEffect" && !init {
                self.risk("creation_outside_initializer")
            }
            if n.starts_with("Duel.") && !super::super::compiler::known_api(n) {
                self.risk(&format!("api:{n}"))
            }
        } else if n.contains(':') {
            self.hit("method", method);
        } else {
            self.hit("helper", n);
            if n.contains("Procedure") || n.starts_with("Pendulum.") {
                self.risk("summon_helper");
                self.hit("procedure", n)
            }
        }
        if method.starts_with("Set") && n.contains(':') {
            self.hit("setter", method);
            if !matches!(
                method,
                "SetType"
                    | "SetCode"
                    | "SetProperty"
                    | "SetRange"
                    | "SetTargetRange"
                    | "SetValue"
                    | "SetOperation"
                    | "SetTarget"
                    | "SetCost"
                    | "SetCondition"
                    | "SetDescription"
                    | "SetCountLimit"
                    | "SetCategory"
                    | "SetHintTiming"
            ) {
                self.risk(&format!("setter:{method}"))
            }
        }
        match method {
            "RegisterEffect" | "Duel.RegisterEffect" => {
                self.registrations += 1;
                if !init {
                    self.risk("registration_outside_initializer")
                }
            }
            "Clone" => self.hit("lifecycle", "clone"),
            "EnableReviveLimit" => self.risk("revive_limit"),
            "SetType" | "SetCode" | "SetProperty" | "SetRange" => {
                if let Some(v) = a.first() {
                    self.hit(method, &pattern(v));
                    if matches!(v, E::Binary(..)) {
                        self.risk(&format!("compound:{method}"))
                    }
                    if method == "SetType"
                        && !matches!(
                            v.name().as_deref(),
                            Some(
                                "EFFECT_TYPE_ACTIVATE"
                                    | "EFFECT_TYPE_IGNITION"
                                    | "EFFECT_TYPE_QUICK_O"
                            )
                        )
                    {
                        self.risk("other_or_dynamic_lifecycle")
                    }
                }
            }
            "SetOperation" | "SetTarget" | "SetCost" | "SetCondition" | "SetValue" => {
                let kind = match a.first() {
                    Some(E::Function(..)) => "inline",
                    Some(E::Field(..)) => "field",
                    Some(E::Atom(_)) => "atom",
                    _ => "computed",
                };
                self.hit("callback", &format!("{method}:{kind}"));
                if kind == "inline" {
                    self.risk("anonymous_callback")
                }
                if let Some(v) = a.first() {
                    if let Some(name) = v.name() {
                        self.hit("callback_binding", &format!("{method}:{name}"))
                    }
                }
            }
            "SetReset" => self.risk("reset_semantics"),
            "Duel.ChangeTargetCard" | "Duel.ChangeTargetPlayer" => self.risk("retargeting"),
            _ => {}
        }
    }
    fn expr(&mut self, e: &E, d: usize, init: bool) {
        if matches!(e, E::Call(..) | E::Method(..)) {
            if let Some((n, a)) = e.call() {
                self.call(&n, a, init)
            } else {
                self.risk("computed_call")
            }
        }
        match e {
            E::Atom(n) => {
                if n.contains('_')
                    && n.bytes()
                        .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == b'_')
                {
                    self.hit("constant", n);
                    if n.starts_with("EVENT_") {
                        self.hit("event", n)
                    }
                }
            }
            E::Unary(_, v) | E::Field(v, _) => self.expr(v, d, init),
            E::Index(a, b) | E::Binary(_, a, b) => {
                self.expr(a, d, init);
                self.expr(b, d, init)
            }
            E::Call(f, args) | E::Method(f, _, args) => {
                self.expr(f, d, init);
                for a in args {
                    self.expr(a, d, init)
                }
            }
            E::Table(entries) => {
                for (k, v) in entries {
                    if let Some(k) = k {
                        self.expr(k, d, init)
                    }
                    self.expr(v, d, init)
                }
            }
            E::Function(_, body) => {
                self.hit("function", "anonymous");
                self.walk(body, d + 1, false)
            }
        }
    }
    fn walk(&mut self, body: &[S], d: usize, init: bool) {
        self.max_depth = self.max_depth.max(d);
        for s in body {
            match s {
                S::Assign(_, l, r) => {
                    for e in l.iter().chain(r) {
                        self.expr(e, d, init)
                    }
                }
                S::Return(v) => {
                    for e in v {
                        self.expr(e, d, init)
                    }
                }
                S::Call(e) => self.expr(e, d, init),
                S::Function(_, name, params, b) => {
                    self.hit("function", &format!("arity:{}", params.len()));
                    self.walk(
                        b,
                        d + 1,
                        name.name().is_some_and(|n| n.ends_with(".initial_effect")),
                    )
                }
                S::If(bs, other) => {
                    self.branches += bs.len();
                    for (c, b) in bs {
                        self.expr(c, d, init);
                        self.walk(b, d + 1, init)
                    }
                    self.walk(other, d + 1, init)
                }
                S::Loop(k, head, b) => {
                    self.loops += 1;
                    self.risk(k);
                    for e in head {
                        self.expr(e, d, init)
                    }
                    self.walk(b, d + 1, init)
                }
                S::Marker(k) => self.risk(k),
            }
        }
    }
    pub fn scan(body: &[S]) -> Self {
        let mut f = Self::default();
        f.walk(body, 0, false);
        f
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn nested() {
        let ast=super::super::super::lua::parse("function s.initial_effect(c) e:SetType(A+B) e:SetCost(function(e) if flag then Duel.Draw(tp,1,REASON_EFFECT) else Duel.Other() end end) c:RegisterEffect(e) end").unwrap();
        let f = Features::scan(&ast);
        assert_eq!(f.registrations, 1);
        assert_eq!(f.branches, 1);
        assert!(f.risks.contains("api:Duel.Other"));
        assert_eq!(f.counts["api/Duel.Draw"], 1);
    }
}
