//! Restricted source normalization. Only pure expressions can be substituted.
//! Calls are never executed. Preserve unsupported statements for rejection.
use super::super::lua::{Expr as E, Stmt as S};
use std::collections::{BTreeMap, BTreeSet};
pub(super) fn known_api(n: &str) -> bool {
    matches!(
        n,
        "Duel.IsTurnPlayer"
            | "Duel.BreakEffect"
            | "Duel.CheckLPCost"
            | "Duel.Damage"
            | "Duel.Destroy"
            | "Duel.DiscardHand"
            | "Duel.Draw"
            | "Duel.GetChainInfo"
            | "Duel.GetFieldGroupCount"
            | "Duel.GetFirstTarget"
            | "Duel.GetLP"
            | "Duel.GetMatchingGroup"
            | "Duel.GetTargetCards"
            | "Duel.GetTurnPlayer"
            | "Duel.Hint"
            | "Duel.IsExistingMatchingCard"
            | "Duel.IsExistingTarget"
            | "Duel.IsPlayerCanDraw"
            | "Duel.NegateAttack"
            | "Duel.PayLPCost"
            | "Duel.Recover"
            | "Duel.Release"
            | "Duel.Remove"
            | "Duel.SelectTarget"
            | "Duel.SendtoGrave"
            | "Duel.SendtoHand"
            | "Duel.SetOperationInfo"
            | "Duel.SetPossibleOperationInfo"
            | "Duel.SetTargetParam"
            | "Duel.SetTargetPlayer"
            | "Duel.ShuffleDeck"
    )
}

type R<T> = Result<T, String>;
type Env = BTreeMap<String, E>;
pub(super) type Properties = BTreeMap<String, Vec<E>>;
#[derive(Default)]
struct Object {
    props: Properties,
    written: BTreeSet<String>,
    registered: bool,
}

fn integer(e: &E) -> Option<i32> {
    if let E::Atom(s) = e {
        s.parse().ok()
    } else {
        None
    }
}
fn rewrite(e: &mut E, env: &Env) -> R<()> {
    match e {
        E::Atom(n) => {
            if let Some(v) = env.get(n) {
                *e = v.clone()
            }
        }
        E::Field(v, _) | E::Unary(_, v) => rewrite(v, env)?,
        E::Call(v, a) | E::Method(v, _, a) => {
            rewrite(v, env)?;
            for arg in a {
                rewrite(arg, env)?
            }
        }
        E::Binary(op, l, r) => {
            rewrite(l, env)?;
            rewrite(r, env)?;
            if let (Some(x), Some(y)) = (integer(l), integer(r)) {
                let value = match op.as_str() {
                    "+" => x.checked_add(y),
                    "-" => x.checked_sub(y),
                    "*" => x.checked_mul(y),
                    "|" => Some(x | y),
                    "&" => Some(x & y),
                    _ => return Ok(()),
                }
                .ok_or("constant overflow")?;
                *e = E::Atom(value.to_string());
            }
        }
        E::Table(_) | E::Index(..) | E::Function(..) => {
            return Err("unresolved compound value or closure".into())
        }
    }
    Ok(())
}
fn constant(v: &E) -> bool {
    integer(v).is_some()
        || matches!(v,E::Atom(s) if s.contains('_') && s.bytes().all(|b|b.is_ascii_uppercase()||b.is_ascii_digit()||b==b'_'))
}
fn reserved(n: &str) -> bool {
    matches!(n, "Duel" | "Effect" | "Card" | "aux" | "_ENV" | "Cost")
        || n.bytes()
            .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
}

/// Resolve object identity independently of variable names. Registration order
/// determines effect IDs. Cloning copies the current setters, never future writes.
pub(super) fn registrations(body: &[S], card: &str, ns: &str, id: &str) -> R<Vec<Properties>> {
    if reserved(card) || card == ns || card == id || ns == id || reserved(ns) || reserved(id) {
        return Err("ambiguous script bindings".into());
    }
    let mut objects = Vec::<Object>::new();
    let mut aliases = BTreeMap::<String, usize>::new();
    let mut env = Env::new();
    let mut order = Vec::new();
    for s in body {
        match s {
            S::Assign(local, l, r) => {
                let ([E::Atom(n)], [rhs]) = (l.as_slice(), r.as_slice()) else {
                    return Err("complex initializer assignment".into());
                };
                if reserved(n)
                    || [card, ns, id].contains(&n.as_str())
                    || env.contains_key(n)
                    || *local == aliases.contains_key(n)
                {
                    return Err("shadowed or undeclared initializer binding".into());
                }
                if let E::Atom(a) = rhs {
                    if let Some(&idx) = aliases.get(a) {
                        aliases.insert(n.clone(), idx);
                        continue;
                    }
                }
                let mut rhs = rhs.clone();
                rewrite(&mut rhs, &env)?;
                if *local && constant(&rhs) {
                    env.insert(n.clone(), rhs);
                    continue;
                }
                let obj = match &rhs {
                    E::Call(f, a)
                        if f.name().as_deref() == Some("Effect.CreateEffect")
                            && matches!(a.as_slice(),[E::Atom(c)] if c==card) =>
                    {
                        Object::default()
                    }
                    E::Method(f, m, a) if m == "Clone" && a.is_empty() => {
                        let idx = aliases
                            .get(&f.name().ok_or("dynamic clone receiver")?)
                            .ok_or("unknown clone receiver")?;
                        Object {
                            props: objects[*idx].props.clone(),
                            ..Default::default()
                        }
                    }
                    _ => return Err("unsupported effect creation or initializer value".into()),
                };
                if objects.len() >= 128 {
                    return Err("effect analysis budget".into());
                }
                aliases.insert(n.clone(), objects.len());
                objects.push(obj);
            }
            S::Call(E::Method(f, m, args)) => {
                let name = f.name().ok_or("dynamic receiver")?;
                if name == card && m == "RegisterEffect" {
                    let [E::Atom(var)] = args.as_slice() else {
                        return Err("unsupported registration arguments".into());
                    };
                    let idx = *aliases.get(var).ok_or("unknown registered effect")?;
                    if objects[idx].registered {
                        return Err("duplicate registration".into());
                    }
                    objects[idx].registered = true;
                    order.push(idx);
                    continue;
                }
                let obj =
                    &mut objects[*aliases.get(&name).ok_or("unknown initializer receiver")?];
                if obj.registered || !obj.written.insert(m.clone()) {
                    return Err("post-registration mutation or duplicate setter".into());
                }
                let mut a = args.clone();
                for e in &mut a {
                    rewrite(e, &env)?
                }
                obj.props.insert(m.clone(), a);
            }
            _ => return Err("unsupported initializer control flow or helper".into()),
        }
    }
    if objects.is_empty() || order.len() != objects.len() {
        return Err("incomplete initializer".into());
    }
    Ok(order
        .into_iter()
        .map(|i| std::mem::take(&mut objects[i].props))
        .collect())
}

/// Bind the first two callback arguments by their API positions. Remaining
/// parameters must follow the known ABI when their names are used by lowering.
pub(super) fn callback(params: &[String], body: &[S]) -> R<Vec<S>> {
    let abi = ["e", "tp", "eg", "ep", "ev", "re", "r", "rp", "chk", "chkc"];
    let mut names = BTreeSet::new();
    let mut env = Env::new();
    if params.len() < 2 || params.len() > abi.len() {
        return Err("callback arity".into());
    }
    for (i, p) in params.iter().enumerate() {
        if reserved(p)
            || !names.insert(p.clone())
            || abi.iter().position(|x| *x == p).is_some_and(|pos| pos != i)
        {
            return Err("ambiguous callback parameters".into());
        }
        env.insert(p.clone(), E::Atom(abi[i].into()));
    }
    // Reject free uses of ABI names that renaming could capture.
    let forbidden: Vec<_> = abi
        .iter()
        .enumerate()
        .filter(|(i, n)| params.get(*i).map(String::as_str) != Some(**n))
        .map(|(_, n)| *n)
        .collect();
    block(body, env, names, &forbidden)
}
fn block(body: &[S], mut env: Env, mut names: BTreeSet<String>, forbidden: &[&str]) -> R<Vec<S>> {
    let mut out = Vec::new();
    for s in body {
        let mut s = s.clone();
        let sub = |e: &mut E, env: &Env| -> R<()> {
            fn check(e: &E, forbidden: &[&str]) -> bool {
                match e {
                    E::Atom(n) => forbidden.contains(&n.as_str()),
                    E::Unary(_, x) | E::Field(x, _) => check(x, forbidden),
                    E::Binary(_, x, y) => check(x, forbidden) || check(y, forbidden),
                    E::Call(x, a) | E::Method(x, _, a) => {
                        check(x, forbidden) || a.iter().any(|v| check(v, forbidden))
                    }
                    _ => false,
                }
            }
            if check(e, forbidden) {
                return Err("free callback ABI name".into());
            }
            rewrite(e, env)
        };
        match &mut s {
            S::Call(e) => sub(e, &env)?,
            S::Return(a) => {
                for e in a {
                    sub(e, &env)?
                }
            }
            S::If(bs, other) => {
                for (c, b) in bs {
                    sub(c, &env)?;
                    *b = block(b, env.clone(), names.clone(), forbidden)?
                }
                *other = block(other, env.clone(), names.clone(), forbidden)?
            }
            S::Assign(true, l, r) => {
                for e in r.iter_mut() {
                    sub(e, &env)?
                }
                for name in l.iter() {
                    let E::Atom(n) = name else {
                        return Err("dynamic local".into());
                    };
                    if reserved(n) || forbidden.contains(&n.as_str()) || !names.insert(n.clone()) {
                        return Err("shadowed callback local".into());
                    }
                }
                if let ([E::Atom(n)], [value]) = (l.as_slice(), r.as_slice()) {
                    if matches!(value.call(),Some((ref n,[])) if n=="e:GetHandler")
                        || constant(value)
                        || matches!(value,E::Atom(p) if p=="tp"||p=="e")
                    {
                        env.insert(n.clone(), value.clone());
                        continue;
                    }
                }
            }
            _ => return Err("unsupported callback mutation, loop or closure".into()),
        }
        out.push(s);
    }
    Ok(out)
}

/// Only combine known disjoint flags. Duplicate summands are not an OR.
pub(super) fn flags(e: &E) -> R<BTreeSet<String>> {
    fn add(e: &E, out: &mut BTreeSet<String>) -> R<()> {
        match e {
            E::Binary(op, a, b) if op == "|" || op == "+" => {
                add(a, out)?;
                add(b, out)
            }
            E::Atom(n) if out.insert(n.clone()) => Ok(()),
            _ => Err("dynamic or repeated flag".into()),
        }
    }
    let mut result = BTreeSet::new();
    add(e, &mut result)?;
    Ok(result)
}
