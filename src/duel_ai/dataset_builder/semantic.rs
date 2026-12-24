use super::lua::{self, Expr as E, Stmt as S};
use crate::{duel_ai::extraction::Card, duel_effect::*};
use std::collections::{BTreeMap, BTreeSet};
type R<T> = Result<T, String>;
fn atom(e: &E, s: &str) -> bool {
    e.name().as_deref() == Some(s)
}
fn call<'a>(e: &'a E, name: &str) -> Option<&'a [E]> {
    let (n, a) = e.call()?;
    (n == name).then_some(a)
}
fn num(e: &E) -> Option<i32> {
    e.name()?.parse().ok().filter(|n| *n >= 0)
}
fn expression(s: &S) -> Option<&E> {
    if let S::Call(e) = s {
        Some(e)
    } else {
        None
    }
}
fn assignment(s: &S) -> Option<(&[E], &[E])> {
    if let S::Assign(true, l, r) = s {
        Some((l, r))
    } else {
        None
    }
}
fn err<T>(s: &str) -> R<T> {
    Err(s.into())
}
#[derive(Clone)]
enum V {
    Player(Player),
    Number(i32),
    Cards(Cards),
}
type Env = BTreeMap<String, V>;
fn player(e: &E, env: &Env) -> R<Player> {
    if let Some(V::Player(p)) = e.name().and_then(|n| env.get(&n)) {
        return Ok(p.clone());
    }
    if atom(e, "tp") {
        return Ok(Player::You);
    }
    if let E::Binary(op, a, b) = e {
        if op == "-" && num(a) == Some(1) && atom(b, "tp") {
            return Ok(Player::Opponent);
        }
    }
    err("unsupported player expression")
}
fn number(e: &E, env: &Env) -> R<i32> {
    if let Some(V::Number(n)) = e.name().and_then(|n| env.get(&n)) {
        return Ok(*n);
    }
    num(e).ok_or("unsupported numeric expression".into())
}
fn location(e: &E) -> R<Option<Zone>> {
    Ok(match e.name().as_deref() {
        Some("0") => None,
        Some("LOCATION_MZONE") => Some(Zone::Monster),
        Some("LOCATION_HAND") => Some(Zone::Hand),
        Some("LOCATION_GRAVE") => Some(Zone::Grave),
        Some("LOCATION_DECK") => Some(Zone::Deck),
        Some("LOCATION_EXTRA") => Some(Zone::Extra),
        Some("LOCATION_REMOVED") => Some(Zone::Banished),
        Some("LOCATION_ONFIELD") => Some(Zone::Field),
        Some("LOCATION_SZONE") => Some(Zone::Backrow),
        _ => return err("unsupported location"),
    })
}
fn locations(e: &E, out: &mut Vec<Zone>) -> R<()> {
    if let E::Binary(op, a, b) = e {
        if matches!(op.as_str(), "|" | "+") {
            locations(a, out)?;
            return locations(b, out);
        }
    }
    if let Some(z) = location(e)? {
        if out.contains(&z)
            || (z == Zone::Field
                && out
                    .iter()
                    .any(|v| matches!(v, Zone::Monster | Zone::Backrow)))
            || (matches!(z, Zone::Monster | Zone::Backrow) && out.contains(&Zone::Field))
        {
            return err("overlapping location mask");
        }
        out.push(z);
    }
    Ok(())
}
fn group(filter: &E, relative: &E, own: &E, opp: &E, exclude: &E) -> R<Cards> {
    if !atom(relative, "tp")
        || !(atom(exclude, "nil") || call(exclude, "e:GetHandler").is_some_and(|a| a.is_empty()))
    {
        return err("unsupported group player or exclusion");
    }
    let mut parts = Vec::new();
    for (e, p) in [(own, Player::You), (opp, Player::Opponent)] {
        let mut zones = Vec::new();
        locations(e, &mut zones)?;
        for z in zones {
            parts.push(Cards::Zone(p.clone(), z));
        }
    }
    let base = match parts.len() {
        0 => return err("empty group locations"),
        1 => parts.remove(0),
        _ => Cards::Union(parts),
    };
    if atom(filter, "Card.IsSpellTrap") {
        let pool = if atom(exclude, "nil") {
            base
        } else {
            Cards::Except(Box::new(base), Box::new(Cards::Source))
        };
        return Ok(Cards::Filter(
            Box::new(pool),
            Box::new(Filter::Any(vec![
                Filter::Is(Tag::Spell),
                Filter::Is(Tag::Trap),
            ])),
        ));
    }
    if let Some([test, bits]) = call(filter, "aux.FaceupFilter") {
        let pool = if atom(exclude, "nil") {
            base
        } else {
            Cards::Except(Box::new(base), Box::new(Cards::Source))
        };
        let mask = super::modifiers::mask(&test.name().ok_or("dynamic filter")?, bits)?;
        return Ok(Cards::Filter(
            Box::new(pool),
            Box::new(Filter::All(vec![Filter::Is(Tag::FaceUp), mask])),
        ));
    }
    let tag = match filter.name().as_deref() {
        Some("aux.TRUE" | "nil") => None,
        Some("Card.IsFaceup") => Some(Tag::FaceUp),
        Some("Card.IsMonster") => Some(Tag::Monster),
        Some("Card.IsFacedown") => Some(Tag::FaceDown),
        Some("Card.IsSpell") => Some(Tag::Spell),
        Some("Card.IsTrap") => Some(Tag::Trap),
        _ => return err("unsupported group filter"),
    };
    let base = if atom(exclude, "nil") {
        base
    } else {
        Cards::Except(Box::new(base), Box::new(Cards::Source))
    };
    Ok(if let Some(tag) = tag {
        Cards::Filter(Box::new(base), Box::new(Filter::Is(tag)))
    } else {
        base
    })
}
fn pick(c: Cards, n: i32) -> Pick {
    Pick::Choose(Player::You, c, Num::Const(n), Num::Const(n))
}
fn step(a: Action) -> Step {
    Step::Do(Box::new(a))
}
fn reason(e: &E, cost: bool) -> bool {
    if let E::Binary(op, a, b) = e {
        matches!(op.as_str(), "|" | "+")
            && atom(a, if cost { "REASON_COST" } else { "REASON_EFFECT" })
            && atom(b, "REASON_DISCARD")
    } else {
        false
    }
}
fn action(e: &E, env: &Env) -> R<Action> {
    let (name, a) = e.call().ok_or("not an action call")?;
    match name.as_str() {
        "Duel.Draw" | "Duel.Damage" | "Duel.Recover"
            if a.len() == 3 && atom(&a[2], "REASON_EFFECT") =>
        {
            let p = player(&a[0], env)?;
            let n = Num::Const(number(&a[1], env)?);
            Ok(match name.as_str() {
                "Duel.Draw" => Action::Draw(p, n),
                "Duel.Damage" => Action::Damage(p, n),
                _ => Action::Recover(p, n),
            })
        }
        "Duel.NegateAttack" if a.is_empty() => {
            Ok(Action::Negate(EventRef::Current, Negation::Attack))
        }
        "Duel.ShuffleDeck" if a.len() == 1 => Ok(Action::Shuffle(player(&a[0], env)?, Zone::Deck)),
        "Duel.Destroy" | "Duel.Remove" | "Duel.SendtoHand" | "Duel.SendtoGrave"
        | "Duel.Release" => {
            let c = match a.first().and_then(E::name).and_then(|n| env.get(&n)) {
                Some(V::Cards(c)) => c.clone(),
                _ => return err("unsupported movement subject"),
            };
            let how = match name.as_str() {
                "Duel.Destroy" if a.len() == 2 => Move::Destroy,
                "Duel.Release" if a.len() == 2 => Move::Tribute,
                "Duel.Remove" if a.len() == 3 && atom(&a[1], "POS_FACEUP") => Move::BanishUp,
                "Duel.Remove" if a.len() == 3 && atom(&a[1], "POS_FACEDOWN") => Move::BanishDown,
                "Duel.SendtoHand" if a.len() == 3 && atom(&a[1], "nil") => Move::ReturnHand,
                "Duel.SendtoGrave" if a.len() == 2 => Move::SendGrave,
                _ => return err("unsupported movement options"),
            };
            if !a.last().is_some_and(|e| atom(e, "REASON_EFFECT")) {
                return err("not effect movement");
            }
            Ok(Action::Move(Pick::All(c), how))
        }
        "Duel.DiscardHand"
            if a.len() == 5 && atom(&a[1], "nil") && a[2] == a[3] && reason(&a[4], false) =>
        {
            Ok(Action::Move(
                Pick::Choose(
                    player(&a[0], env)?,
                    Cards::Zone(player(&a[0], env)?, Zone::Hand),
                    Num::Const(number(&a[2], env)?),
                    Num::Const(number(&a[3], env)?),
                ),
                Move::Discard,
            ))
        }
        _ => err("unsupported resolution action"),
    }
}
fn pure(e: &E) -> bool {
    match e {
        E::Atom(_) => true,
        E::Field(b, _) | E::Unary(_, b) => pure(b),
        E::Binary(_, a, b) => pure(a) && pure(b),
        _ => false,
    }
}
fn listed_metadata(s: &S, alias: &str, id_name: &str) -> Option<String> {
    let S::Assign(false, lhs, rhs) = s else {
        return None;
    };
    let ([E::Field(base, field)], [E::Table(entries)]) = (lhs.as_slice(), rhs.as_slice()) else {
        return None;
    };
    if !atom(base, alias) || !matches!(field.as_str(), "listed_names" | "listed_series") {
        return None;
    }
    if entries.is_empty() || !entries.iter().all(|(key, value)| {
        key.is_none() && (num(value).is_some_and(|n| n > 0)
            || matches!(value, E::Atom(n) if
                (field == "listed_names" && n == id_name)
                || (field == "listed_series" && n.starts_with("SET_")
                    && n.chars().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_'))))
    }) { return None; }
    Some(field.clone())
}

fn timing_mask(e: &E) -> bool {
    match e {
        E::Atom(n) => {
            n == "0"
                || ((n.starts_with("TIMING_") || n.starts_with("TIMINGS_"))
                    && n.chars()
                        .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_'))
        }
        E::Binary(op, a, b) if matches!(op.as_str(), "|" | "+") => timing_mask(a) && timing_mask(b),
        _ => false,
    }
}

fn meta(e: &E) -> bool {
    e.call().is_some_and(|(n, a)| {
        matches!(
            n.as_str(),
            "Duel.SetOperationInfo" | "Duel.SetPossibleOperationInfo" | "Duel.Hint"
        ) && a.iter().all(pure)
    })
}
fn chk_guard(s: &S) -> Option<&E> {
    let S::If(branches, otherwise) = s else {
        return None;
    };
    if branches.len() != 1 || !otherwise.is_empty() {
        return None;
    }
    let (condition, body) = &branches[0];
    if !matches!(condition,E::Binary(op,l,r) if op=="=="&&atom(l,"chk")&&num(r)==Some(0)) {
        return None;
    }
    match body.as_slice() {
        [S::Return(a)] if a.len() == 1 => Some(&a[0]),
        _ => None,
    }
}
fn discard_cost(body: &[S]) -> R<Setup> {
    if let [check, payment] = body {
        if let (Some(g), Some(a)) = (
            chk_guard(check).and_then(|e| call(e, "Duel.CheckLPCost")),
            expression(payment).and_then(|e| call(e, "Duel.PayLPCost")),
        ) {
            if g.len() == 2 && a == g && atom(&a[0], "tp") {
                let n = num(&a[1]).filter(|n| *n > 0).ok_or("invalid LP cost")?;
                return Ok(Setup::Pay(Cost::Life(Num::Const(n))));
            }
            return err("LP payment differs from check");
        }
    }
    if body.len() != 2 {
        return err("unsupported cost body");
    }
    let guard = chk_guard(&body[0]).ok_or("missing cost check")?;
    let g = call(guard, "Duel.IsExistingMatchingCard").ok_or("unsupported cost check")?;
    let a = expression(&body[1])
        .and_then(|e| call(e, "Duel.DiscardHand"))
        .ok_or("unsupported cost payment")?;
    if g.len() != 6
        || a.len() != 5
        || !atom(&a[0], "tp")
        || !atom(&a[1], "Card.IsDiscardable")
        || a[2] != a[3]
        || !reason(&a[4], true)
        || !atom(&g[0], "Card.IsDiscardable")
        || !atom(&g[1], "tp")
        || !atom(&g[2], "LOCATION_HAND")
        || !atom(&g[3], "0")
        || g[4] != a[2]
        || !call(&g[5], "e:GetHandler").is_some_and(|x| x.is_empty())
    {
        return err("unsupported discard constraint");
    }
    let n = num(&a[2])
        .filter(|n| *n > 0)
        .ok_or("invalid discard quantity")?;
    Ok(Setup::Pay(Cost::Move(
        pick(Cards::Zone(Player::You, Zone::Hand), n),
        Move::Discard,
    )))
}
#[derive(Default)]
struct Target {
    player: Option<Player>,
    n: Option<i32>,
    setup: Option<Setup>,
    guard: Option<E>,
    group: Option<Cards>,
}
fn target(body: &[S], card_target: bool) -> R<Target> {
    let mut t = Target::default();
    let mut retarget = None;
    let mut names = BTreeSet::new();
    for s in body {
        if let Some(g) = chk_guard(s) {
            if t.guard.replace(g.clone()).is_some() {
                return err("duplicate activation check");
            }
            continue;
        }
        if let S::If(bs, other) = s {
            if card_target && other.is_empty() && bs.len() == 1 && atom(&bs[0].0, "chkc") {
                if let [S::Return(v)] = bs[0].1.as_slice() {
                    if let [test] = v.as_slice() {
                        if retarget.replace(test).is_none() {
                            continue;
                        }
                    }
                }
            }
            return err("unsupported targeting branch");
        }
        if let Some(e) = expression(s) {
            if let Some(a) = call(e, "Duel.SetTargetPlayer") {
                if a.len() != 1 || t.player.is_some() {
                    return err("bad target player");
                }
                t.player = Some(player(&a[0], &Env::new())?);
                continue;
            }
            if let Some(a) = call(e, "Duel.SetTargetParam") {
                if a.len() != 1 || t.n.is_some() {
                    return err("bad target parameter");
                }
                t.n = num(&a[0]);
                if t.n.is_none() {
                    return err("dynamic target parameter");
                }
                continue;
            }
            if meta(e) {
                continue;
            }
        }
        if let Some((l, r)) = assignment(s) {
            if l.len() != 1
                || r.len() != 1
                || !names.insert(l[0].name().ok_or("invalid target variable")?)
            {
                return err("unsupported target assignment");
            }
            if let Some(a) = call(&r[0], "Duel.GetMatchingGroup") {
                if a.len() != 5 || t.group.is_some() {
                    return err("unsupported group assignment");
                }
                t.group = Some(group(&a[0], &a[1], &a[2], &a[3], &a[4])?);
                continue;
            }
            if let Some(a) = call(&r[0], "Duel.SelectTarget") {
                if a.len() != 8
                    || !card_target
                    || !atom(&a[0], "tp")
                    || a[5] != a[6]
                    || t.setup.is_some()
                {
                    return err("unsupported target selector");
                }
                let c = group(&a[1], &a[2], &a[3], &a[4], &a[7])?;
                let n = num(&a[5])
                    .filter(|n| *n > 0)
                    .ok_or("invalid target quantity")?;
                t.group = Some(c.clone());
                t.setup = Some(Setup::Target(Slot(1), pick(c, n)));
                continue;
            }
        }
        return err("unsupported target callback statement");
    }
    if let Some(test) = retarget {
        let expected = retarget_pool(test)?;
        if t.group.as_ref() != Some(&expected) {
            return err("retargeting pool mismatch");
        }
    }
    if card_target != t.setup.is_some() {
        return err("target property/selection mismatch");
    }
    let guard = t
        .guard
        .as_ref()
        .ok_or("missing activation feasibility check")?;
    if atom(guard, "true") {
        if t.group.is_some() {
            return err("unchecked target group");
        }
    } else if let Some(a) = call(guard, "Duel.IsPlayerCanDraw") {
        if a.len() != 2 || Some(player(&a[0], &Env::new())?) != t.player || num(&a[1]) != t.n {
            return err("draw check does not match stored target");
        }
    } else {
        let a = call(
            guard,
            if card_target {
                "Duel.IsExistingTarget"
            } else {
                "Duel.IsExistingMatchingCard"
            },
        )
        .ok_or("unsupported feasibility check")?;
        if a.len() != 6 || t.group.as_ref() != Some(&group(&a[0], &a[1], &a[2], &a[3], &a[5])?) {
            return err("feasibility group mismatch");
        }
        let min = num(&a[4]).ok_or("dynamic minimum")?;
        if let Some(Setup::Target(_, Pick::Choose(_, _, Num::Const(n), _))) = &t.setup {
            if min != *n {
                return err("target feasibility count mismatch");
            }
        } else if min != 1 {
            return err("unsupported minimum group size");
        }
    }
    Ok(t)
}
fn operation(body: &[S], t: &Target) -> R<Step> {
    let mut env = Env::new();
    let mut result = None;
    for s in body {
        if result.is_some() {
            return err("extra operation after resolved step");
        }
        if let Some((l, r)) = assignment(s) {
            if r.len() != 1 {
                return err("unsupported operation assignment");
            }
            if let Some(a) = call(&r[0], "Duel.GetChainInfo") {
                if l.len() != 2
                    || a.len() != 3
                    || num(&a[0]) != Some(0)
                    || !atom(&a[1], "CHAININFO_TARGET_PLAYER")
                    || !atom(&a[2], "CHAININFO_TARGET_PARAM")
                {
                    return err("unsupported chain binding");
                }
                env.insert(
                    l[0].name().ok_or("binding")?,
                    V::Player(t.player.clone().ok_or("missing captured player")?),
                );
                env.insert(
                    l[1].name().ok_or("binding")?,
                    V::Number(t.n.ok_or("missing captured number")?),
                );
                continue;
            }
            if l.len() != 1 {
                return err("unsupported variable arity");
            }
            if let Ok(n) = number(&r[0], &env) {
                env.insert(l[0].name().ok_or("variable")?, V::Number(n));
                continue;
            }
            let cards = if let Some(a) = call(&r[0], "Duel.GetMatchingGroup") {
                if a.len() != 5 {
                    return err("group arity");
                }
                let c = group(&a[0], &a[1], &a[2], &a[3], &a[4])?;
                if t.group.as_ref() != Some(&c) || t.setup.is_some() {
                    return err("operation group differs from checked group");
                }
                c
            } else if call(&r[0], "Duel.GetTargetCards")
                .is_some_and(|a| a.len() == 1 && atom(&a[0], "e"))
                && t.setup.is_some()
            {
                Cards::Bound(Slot(1))
            } else if call(&r[0], "Duel.GetFirstTarget").is_some_and(|a| a.is_empty())
                && matches!(
                    &t.setup,
                    Some(Setup::Target(
                        _,
                        Pick::Choose(_, _, Num::Const(1), Num::Const(1))
                    ))
                )
            {
                Cards::Bound(Slot(1))
            } else {
                return err("unsupported data flow");
            };
            env.insert(l[0].name().ok_or("variable")?, V::Cards(cards));
            continue;
        }
        if let Some(e) = expression(s) {
            result = Some(step(action(e, &env)?));
            continue;
        }
        if let S::If(bs, other) = s {
            if bs.len() != 1 || !other.is_empty() {
                return err("unsupported branching");
            }
            let (cond, then) = &bs[0];
            if let [S::Call(act)] = then.as_slice() {
                if let E::Method(receiver, method, args) = cond {
                    let name = receiver.name().ok_or("dynamic target")?;
                    if method == "IsRelateToEffect"
                        && matches!(args.as_slice(),[arg] if atom(arg,"e"))
                        && matches!(env.get(&name), Some(V::Cards(Cards::Bound(Slot(1)))))
                        && act
                            .call()
                            .is_some_and(|(_, a)| a.first().is_some_and(|v| atom(v, &name)))
                    {
                        result = Some(step(action(act, &env)?));
                        continue;
                    }
                }
                if let E::Binary(op, l, r) = cond {
                    if let E::Unary(hash, subject) = l.as_ref() {
                        let name = subject.name().ok_or("dynamic group")?;
                        if hash == "#"
                            && op == ">"
                            && num(r) == Some(0)
                            && matches!(env.get(&name), Some(V::Cards(_)))
                            && act
                                .call()
                                .is_some_and(|(_, a)| a.first().is_some_and(|v| atom(v, &name)))
                        {
                            let movement = action(act, &env)?;
                            if matches!(movement, Action::Move(..)) {
                                result = Some(step(movement));
                                continue;
                            }
                        }
                    }
                }
            }
            if let E::Binary(op, l, r) = cond {
                if op == "and"
                    && l.name()
                        .and_then(|v| env.get(&v))
                        .is_some_and(|v| matches!(v, V::Cards(Cards::Bound(Slot(1)))))
                {
                    let name = l.name().ok_or("target binding")?;
                    if !then
                        .first()
                        .and_then(expression)
                        .and_then(E::call)
                        .and_then(|(_, a)| a.first())
                        .is_some_and(|v| atom(v, &name))
                    {
                        return err("guarded action does not operate on target");
                    }
                    if call(r, &format!("{name}:IsRelateToEffect"))
                        .is_some_and(|a| a.len() == 1 && atom(&a[0], "e"))
                        && then.len() == 1
                    {
                        result = Some(step(action(
                            expression(&then[0]).ok_or("target resolution")?,
                            &env,
                        )?));
                        continue;
                    }
                }
                if let Ok(first) = action(l, &env) {
                    let count = match &first {
                        Action::Draw(_, Num::Const(n)) => *n,
                        _ => return err("unsupported conditional success action"),
                    };
                    if (op == ">" && num(r) == Some(0) && count == 1
                        || op == "==" && num(r) == Some(count))
                        && then.len() >= 2
                    {
                        let mut rest = then.as_slice();
                        if rest
                            .first()
                            .and_then(expression)
                            .and_then(|e| call(e, "Duel.BreakEffect"))
                            .is_some_and(|a| a.is_empty())
                        {
                            rest = &rest[1..]
                        } else {
                            return err("unrecognized timing boundary");
                        }
                        if rest.len() == 1 {
                            let second =
                                action(expression(&rest[0]).ok_or("nested operation")?, &env)?;
                            result = Some(Step::Join(
                                Join::Then,
                                Box::new(step(first)),
                                Box::new(step(second)),
                            ));
                            continue;
                        }
                    }
                }
            }
        }
        return err("unsupported resolution control flow");
    }
    result.ok_or("no resolution action".into())
}
fn predicate(e: &E) -> R<Pred> {
    if let Some([filter, relative, own, opp, min, exclude]) = call(e, "Duel.IsExistingMatchingCard")
    {
        let cards = group(filter, relative, own, opp, exclude)?;
        let min = num(min).filter(|n| *n > 0).ok_or("bad count guard")?;
        return Ok(Pred::Compare(Num::Count(cards), Cmp::Ge, Num::Const(min)));
    }
    if let Some([who]) = call(e, "Duel.IsTurnPlayer") {
        return Ok(Pred::IsTurn(player(who, &Env::new())?));
    }
    if atom(e, "true") {
        return Ok(Pred::Always);
    }
    if let E::Unary(op, x) = e {
        if op == "not" {
            return Ok(Pred::Not(Box::new(predicate(x)?)));
        }
    }
    if let E::Binary(op, l, r) = e {
        if op == "and" || op == "or" {
            let parts = vec![predicate(l)?, predicate(r)?];
            return Ok(if op == "and" {
                Pred::All(parts)
            } else {
                Pred::Any(parts)
            });
        }
        if let Some(a) = call(l, "Duel.GetTurnPlayer") {
            if a.is_empty() && op == "==" {
                return Ok(Pred::IsTurn(player(r, &Env::new())?));
            }
        }
        let cmp = match op.as_str() {
            "==" => Cmp::Eq,
            "~=" => Cmp::Ne,
            ">=" => Cmp::Ge,
            "<=" => Cmp::Le,
            ">" => Cmp::Gt,
            "<" => Cmp::Lt,
            _ => return err("unsupported predicate operator"),
        };
        let left = if let Some(a) = call(l, "Duel.GetLP") {
            if a.len() != 1 {
                return err("LP arity");
            }
            Num::Life(player(&a[0], &Env::new())?)
        } else if let Some(a) = call(l, "Duel.GetFieldGroupCount") {
            if a.len() != 3 {
                return err("field count arity");
            }
            let c = group(
                &E::Field(Box::new(E::Atom("aux".into())), "TRUE".into()),
                &a[0],
                &a[1],
                &a[2],
                &E::Atom("nil".into()),
            )?;
            Num::Count(c)
        } else {
            return err("unsupported predicate subject");
        };
        return Ok(Pred::Compare(
            left,
            cmp,
            Num::Const(num(r).ok_or("dynamic predicate threshold")?),
        ));
    }
    err("unsupported activation condition")
}
fn condition(body: &[S]) -> R<Pred> {
    if let [S::Return(v)] = body {
        if v.len() == 1 {
            return predicate(&v[0]);
        }
    }
    err("unsupported activation condition")
}

type Functions<'a> = BTreeMap<String, (&'a Vec<String>, &'a Vec<S>)>;
fn map_registration(
    face: Face,
    props: &super::compiler::Properties,
    functions: &Functions<'_>,
    used: &mut BTreeSet<String>,
    id_name: &str,
    effect_id: u16,
) -> R<Effect> {
    let one = |n: &str| {
        props
            .get(n)
            .and_then(|a| if a.len() == 1 { a.first() } else { None })
    };
    for name in ["SetRange", "SetCode"] {
        if one(name).is_some_and(|e| e.name().is_none()) {
            return err("dynamic range or event");
        }
    }
    let range = one("SetRange").and_then(E::name);
    let code = one("SetCode").and_then(E::name);
    let ty = super::compiler::flags(one("SetType").ok_or("missing effect type")?)?;
    let flags = one("SetProperty")
        .map(super::compiler::flags)
        .transpose()?
        .unwrap_or_default();
    let mut choice = Choice::Optional;
    let mut damage = DamageWindow::Excluded;
    let (kind, window, origin) = if ty.len() == 2
        && ty.contains("EFFECT_TYPE_SINGLE")
        && face == Face::Monster
        && range.is_none()
    {
        if ty.contains("EFFECT_TYPE_TRIGGER_F") {
            choice = Choice::Mandatory
        } else if !ty.contains("EFFECT_TYPE_TRIGGER_O") {
            return err("unsupported single lifecycle");
        }
        let event = Event::Summoned(match code.as_deref() {
            Some("EVENT_SUMMON_SUCCESS") => Method::Normal,
            Some("EVENT_SPSUMMON_SUCCESS") => Method::Special,
            Some("EVENT_FLIP_SUMMON_SUCCESS") => Method::Flip,
            _ => return err("unsupported single trigger event"),
        });
        damage = DamageWindow::Standard;
        let window = if choice == Choice::Mandatory || flags.contains("EFFECT_FLAG_DELAY") {
            Window::If(event)
        } else {
            Window::When(event)
        };
        (Kind::Trigger, window, Origin::Standard)
    } else {
        if ty.len() != 1 {
            return err("unsupported effect type combination");
        }
        match ty.first().ok_or("missing type")?.as_str() {
            "EFFECT_TYPE_ACTIVATE" if face != Face::Monster && range.is_none() => {
                let window = match code.as_deref() {
                    Some("EVENT_FREE_CHAIN") => Window::Open,
                    Some("EVENT_SUMMON_SUCCESS") if face == Face::Trap => {
                        Window::When(Event::Summoned(Method::Normal))
                    }
                    Some("EVENT_SPSUMMON_SUCCESS") if face == Face::Trap => {
                        Window::When(Event::Summoned(Method::Special))
                    }
                    Some("EVENT_FLIP_SUMMON_SUCCESS") if face == Face::Trap => {
                        Window::When(Event::Summoned(Method::Flip))
                    }
                    Some("EVENT_ATTACK_ANNOUNCE") if face == Face::Trap => {
                        Window::When(Event::Attack)
                    }
                    Some("EVENT_CHAINING") if face == Face::Trap => Window::Chain(Event::Activated),
                    _ => return err("unsupported card activation timing"),
                };
                (Kind::Card, window, Origin::Standard)
            }
            "EFFECT_TYPE_IGNITION" if face == Face::Monster && code.is_none() => {
                let origin = match range.as_deref() {
                    Some("LOCATION_MZONE") => Origin::Standard,
                    Some("LOCATION_HAND") => Origin::In(Zone::Hand),
                    Some("LOCATION_GRAVE") => Origin::In(Zone::Grave),
                    _ => return err("unsupported ignition range"),
                };
                (Kind::Ignition, Window::Open, origin)
            }
            "EFFECT_TYPE_QUICK_O" if face == Face::Monster => {
                let origin = match range.as_deref() {
                    Some("LOCATION_MZONE") => Origin::Standard,
                    Some("LOCATION_HAND") => Origin::In(Zone::Hand),
                    Some("LOCATION_GRAVE") => Origin::In(Zone::Grave),
                    _ => return err("unsupported quick range"),
                };
                let window = match code.as_deref() {
                    Some("EVENT_FREE_CHAIN") => Window::Open,
                    Some("EVENT_CHAINING") => Window::Chain(Event::Activated),
                    _ => return err("unsupported quick timing"),
                };
                (Kind::Quick, window, origin)
            }
            _ => return err("unsupported effect lifecycle"),
        }
    };
    for (k, a) in props {
        match k.as_str() {
            "SetType" | "SetCode" | "SetTarget" | "SetOperation" | "SetCost" | "SetCondition"
            | "SetProperty" | "SetRange"
                if a.len() == 1 => {}
            "SetCountLimit" if matches!(a.len(), 1 | 2) => {}
            "SetCategory" if a.len() == 1 && pure(&a[0]) => {}
            "SetHintTiming" if matches!(a.len(), 1 | 2) && a.iter().all(timing_mask) => {}
            "SetDescription"
                if a.len() == 1
                    && call(&a[0], "aux.Stringid").is_some_and(|x| {
                        x.len() == 2 && atom(&x[0], id_name) && num(&x[1]).is_some()
                    }) => {}
            _ => return err("unsupported registration property"),
        }
    }
    let card_target = flags.contains("EFFECT_FLAG_CARD_TARGET");
    for flag in flags {
        match flag.as_str() {
            "EFFECT_FLAG_CARD_TARGET" | "EFFECT_FLAG_PLAYER_TARGET" => {}
            "EFFECT_FLAG_DELAY" if kind == Kind::Trigger && choice == Choice::Optional => {}
            _ => return err("unsupported effect flags"),
        }
    }
    let mut callback = |key: &str| -> R<Vec<S>> {
        let name = one(key).and_then(E::name).ok_or("missing callback")?;
        used.insert(name.clone());
        functions
            .get(&name)
            .ok_or("unresolved callback".into())
            .and_then(|(params, body)| super::compiler::callback(params, body))
    };
    let t = if props.contains_key("SetTarget") {
        target(&callback("SetTarget")?, card_target)?
    } else if !card_target {
        Target::default()
    } else {
        return err("targeting effect has no target callback");
    };
    let mut setups = Vec::new();
    if props.contains_key("SetCost") {
        if let Some([amount]) = one("SetCost").and_then(|e| call(e, "Cost.PayLP")) {
            setups.push(Setup::Pay(Cost::Life(Num::Const(
                num(amount).filter(|n| *n > 0).ok_or("invalid LP cost")?,
            ))));
        } else {
            setups.push(discard_cost(&callback("SetCost")?)?)
        }
    }
    if let Some(s) = t.setup.clone() {
        setups.push(s)
    }
    let cond = if props.contains_key("SetCondition") {
        condition(&callback("SetCondition")?)?
    } else {
        Pred::Always
    };
    let cond = if kind == Kind::Trigger {
        let source = Pred::InEvent(Cards::Source);
        if cond == Pred::Always {
            source
        } else {
            Pred::All(vec![source, cond])
        }
    } else {
        cond
    };
    let body = operation(&callback("SetOperation")?, &t)?;
    if matches!(&body, Step::Do(a) if matches!(a.as_ref(), Action::Negate(_, Negation::Attack)))
        && !matches!(&window, Window::When(Event::Attack))
    {
        return err("attack negation outside supported attack window");
    }
    let mut limits = Vec::new();
    if let Some(a) = props.get("SetCountLimit") {
        let Some(n) = a
            .first()
            .and_then(num)
            .and_then(|n| u16::try_from(n).ok())
            .filter(|n| *n > 0)
        else {
            return err("unsupported usage limit");
        };
        let key = if a.len() == 1 {
            Key::Instance
        } else if a.len() == 2 && atom(&a[1], id_name) {
            Key::NameEffect
        } else {
            return err("unsupported count-limit flags");
        };
        limits.push(Limit::Times(n, key, Period::Turn, Accounting::Use));
    }
    Ok(Effect {
        id: EffectId(effect_id),
        face,
        origin,
        damage,
        condition: cond,
        mode: Mode::Activate(kind, window, choice, Response::Normal, setups),
        limits,
        body,
    })
}
pub fn convert(card: &Card, program: &[S]) -> R<Tree> {
    let subtype = card.metadata.get("race").and_then(|v| v.as_str());
    let face = match card.card_type.as_str() {
        "Spell Card" if matches!(subtype, Some("Normal" | "Quick-Play" | "Field")) => Face::Spell,
        "Trap Card" if subtype == Some("Normal") => Face::Trap,
        "Effect Monster"
        | "Tuner Monster"
        | "XYZ Monster"
        | "Synchro Monster"
        | "Fusion Monster"
        | "Ritual Effect Monster"
        | "Link Monster" => Face::Monster,
        _ => return err("card kind not mapped"),
    };
    let mut functions = BTreeMap::new();
    let mut alias: Option<String> = None;
    let mut id_name: Option<String> = None;
    let mut metadata_fields = BTreeSet::new();
    for s in program {
        if let (Some(namespace), Some(id)) = (alias.as_deref(), id_name.as_deref()) {
            if let Some(field) = listed_metadata(s, namespace, id) {
                if !metadata_fields.insert(field) {
                    return err("duplicate listed metadata");
                }
                continue;
            }
        }
        if let Some((l, r)) = assignment(s) {
            if alias.is_some()
                || l.len() != 2
                || r.len() != 1
                || !call(&r[0], "GetID").is_some_and(|a| a.is_empty())
            {
                return err("unsupported top-level declaration");
            }
            alias = l[0].name();
            id_name = l[1].name();
            continue;
        }
        if let S::Function(false, n, args, body) = s {
            if !matches!(n, E::Field(base, field) if alias.as_deref().is_some_and(|a| atom(base, a)) && !matches!(field.as_str(), "listed_names" | "listed_series"))
            {
                return err("unsupported function namespace");
            }
            if functions
                .insert(n.name().ok_or("function path")?, (args, body))
                .is_some()
            {
                return err("duplicate function");
            }
            continue;
        }
        return err("unsupported top-level statement");
    }
    let alias = alias.ok_or("missing script namespace")?;
    let id_name = id_name.ok_or("missing ID variable")?;
    let (args, init) = functions
        .remove(&format!("{alias}.initial_effect"))
        .ok_or("missing initial_effect")?;
    let [card_arg] = args.as_slice() else {
        return err("unsupported initialization signature");
    };
    let mut effects = Vec::new();
    let mut used = BTreeSet::new();
    let field = face == Face::Spell && subtype == Some("Field");
    for props in super::compiler::registrations(init, card_arg, &alias, &id_name)? {
        let named = |key: &str, n: &str| {
            props
                .get(key)
                .is_some_and(|v| matches!(v.as_slice(),[a] if atom(a,n)))
        };
        if field && effects.is_empty() {
            if props.len() != 2
                || !named("SetType", "EFFECT_TYPE_ACTIVATE")
                || !named("SetCode", "EVENT_FREE_CHAIN")
            {
                return err("complex field activation");
            }
            effects.push(Effect {
                id: EffectId(1),
                face: Face::Spell,
                origin: Origin::Standard,
                damage: DamageWindow::Excluded,
                condition: Pred::Always,
                mode: Mode::Activate(
                    Kind::Card,
                    Window::Open,
                    Choice::Optional,
                    Response::Normal,
                    vec![],
                ),
                limits: vec![],
                body: Step::Pass,
            });
            continue;
        }
        if named("SetType", "EFFECT_TYPE_FIELD") || named("SetType", "EFFECT_TYPE_SINGLE") {
            effects.push(super::modifiers::lower(
                &props,
                face.clone(),
                (effects.len() + 1) as u16,
                field,
            )?);
            continue;
        }
        if field {
            return err("unmodeled field effect");
        }
        effects.push(map_registration(
            face.clone(),
            &props,
            &functions,
            &mut used,
            &id_name,
            (effects.len() + 1) as u16,
        )?);
    }
    if field && effects.len() < 2 {
        return err("field spell without modeled modifiers");
    }
    if functions.keys().any(|n| !used.contains(n)) {
        return err("unresolved helper declarations");
    }
    let tree = Tree::new(CardId(card.id), effects);
    tree.encode().map_err(|e| e.to_string())?;
    Ok(tree)
}
pub fn from_source(card: &Card, text: &str) -> R<Tree> {
    convert(card, &lua::parse(text)?)
}
#[cfg(test)]
mod tests {
    use super::*;
    fn card() -> Card {
        Card {
            id: 123,
            name: "Original example".into(),
            text: "Draw 4 cards.".into(),
            card_type: "Spell Card".into(),
            metadata: BTreeMap::from([("race".into(), serde_json::json!("Normal"))]),
        }
    }
    fn script(n: u32) -> String {
        format!(
            r#"
        local ns,code=GetID()
        function ns.initial_effect(c)
            local x=Effect.CreateEffect(c)
            x:SetType(EFFECT_TYPE_ACTIVATE)
            x:SetCode(EVENT_FREE_CHAIN)
            x:SetOperation(ns.resolve)
            c:RegisterEffect(x)
        end
        function ns.resolve(e,tp)
            Duel.Draw(tp,{n},REASON_EFFECT)
        end
    "#
        )
    }
    #[test]
    fn resolve_aliases_constants_clones_and_renaming() {
        let source=script(2).replace("initial_effect(c)","initial_effect(owner)").replace("CreateEffect(c)","CreateEffect(owner)").replace("c:RegisterEffect(x)","local y=x:Clone() local alias=x owner:RegisterEffect(alias) owner:RegisterEffect(y)").replace("ns.resolve(e,tp)","ns.resolve(effect,player)").replace("Duel.Draw(tp,2,","local n=1+1 Duel.Draw(player,n,");
        let t = from_source(&card(), &source).unwrap();
        assert_eq!(t.effects.len(), 2);
        assert_eq!(
            t.effects[1].body,
            from_source(&card(), &script(2)).unwrap().effects[0].body
        );
        assert!(from_source(
            &card(),
            &source.replace(
                "owner:RegisterEffect(y)",
                "owner:RegisterEffect(y) y:SetCode(EVENT_FREE_CHAIN)"
            )
        )
        .is_err());
        assert!(from_source(&card(), &source.replace("1+1", "2147483647+1")).is_err());
    }
    #[test]
    fn compound_trigger_is_scoped_to_source() {
        let mut c = card();
        c.card_type = "Effect Monster".into();
        let src = script(2)
            .replace(
                "EFFECT_TYPE_ACTIVATE",
                "EFFECT_TYPE_SINGLE|EFFECT_TYPE_TRIGGER_O",
            )
            .replace(
                "EVENT_FREE_CHAIN)",
                "EVENT_SUMMON_SUCCESS) x:SetProperty(EFFECT_FLAG_DELAY)",
            );
        let t = from_source(&c, &src).unwrap();
        assert_eq!(t.effects[0].condition, Pred::InEvent(Cards::Source));
        assert!(matches!(
            t.effects[0].mode,
            Mode::Activate(
                Kind::Trigger,
                Window::If(Event::Summoned(Method::Normal)),
                Choice::Optional,
                ..
            )
        ));
        assert!(from_source(
            &c,
            &src.replace("EFFECT_FLAG_DELAY", "EFFECT_FLAG_DELAY|UNKNOWN")
        )
        .is_err());
    }
    #[test]
    fn field_modifiers_cross_check() {
        let mut c = card();
        c.text = "All FIRE monsters gain 500 ATK and lose 400 DEF.".into();
        c.metadata.insert("race".into(), serde_json::json!("Field"));
        let src="local s,id=GetID() function s.initial_effect(c) local a=Effect.CreateEffect(c) a:SetCode(EVENT_FREE_CHAIN) a:SetType(EFFECT_TYPE_ACTIVATE) c:RegisterEffect(a) local x=Effect.CreateEffect(c) x:SetType(EFFECT_TYPE_FIELD) x:SetRange(LOCATION_FZONE) x:SetTargetRange(LOCATION_MZONE,LOCATION_MZONE) x:SetTarget(aux.TargetBoolFunction(Card.IsAttribute,ATTRIBUTE_FIRE)) x:SetCode(EFFECT_UPDATE_ATTACK) x:SetValue(500) c:RegisterEffect(x) local y=x:Clone() y:SetCode(EFFECT_UPDATE_DEFENSE) y:SetValue(-400) c:RegisterEffect(y) end";
        let tree = from_source(&c, src).unwrap();
        assert!(
            matches!(crate::duel_ai::extraction::parse_rule(&c),crate::duel_ai::extraction::RuleResult::Candidate{tree:other,..} if other==tree)
        );
        assert!(from_source(
            &c,
            &src.replace("x:SetValue(500)", "x:SetValue(500) x:SetReset(1)")
        )
        .is_err());
    }
    #[test]
    fn accepts_listed_metadata_and_hint_timing() {
        let text = script(4)
            .replace(
                "local ns,code=GetID()",
                "local ns,code=GetID()\nns.listed_names={code,12345}\nns.listed_series={SET_TEST}",
            )
            .replace(
                "x:SetCode(EVENT_FREE_CHAIN)",
                "x:SetCode(EVENT_FREE_CHAIN)\nx:SetHintTiming(0,TIMING_END_PHASE|TIMING_MAIN_END)",
            );
        assert_eq!(
            from_source(&card(), &text).unwrap().encode().unwrap(),
            from_source(&card(), &script(4)).unwrap().encode().unwrap()
        );
    }
    #[test]
    fn rejects_executable_metadata() {
        let text = script(4).replace(
            "local ns,code=GetID()",
            "local ns,code=GetID()\nns.listed_names={Duel.Draw(0,1,REASON_EFFECT)}",
        );
        assert!(from_source(&card(), &text).is_err());
    }
    #[test]
    fn rejects_executable_hint() {
        let text = script(4).replace(
            "x:SetCode(EVENT_FREE_CHAIN)",
            "x:SetCode(EVENT_FREE_CHAIN)\nx:SetHintTiming(Duel.Draw(0,1,REASON_EFFECT))",
        );
        assert!(from_source(&card(), &text).is_err());
    }
    #[test]
    fn reusable_draw() {
        for n in 1..5 {
            let t = from_source(&card(), &script(n)).unwrap();
            assert_eq!(
                t.effects[0].body,
                step(Action::Draw(Player::You, Num::Const(n as i32)))
            )
        }
    }
    #[test]
    fn reuse_local_effect_variable() {
        let text = script(4).replace(
            "c:RegisterEffect(x)",
            r#"c:RegisterEffect(x)
            x=Effect.CreateEffect(c)
            x:SetType(EFFECT_TYPE_ACTIVATE)
            x:SetCode(EVENT_FREE_CHAIN)
            x:SetOperation(ns.resolve)
            c:RegisterEffect(x)"#,
        );
        assert_eq!(from_source(&card(), &text).unwrap().effects.len(), 2);
    }
    #[test]
    fn reject_undeclared_effect_variable() {
        assert!(from_source(&card(), &script(4).replace("local x=", "x=")).is_err());
    }
    #[test]
    fn reject_malformed_setter() {
        assert!(from_source(
            &card(),
            &script(4).replace(
                "x:SetCode(EVENT_FREE_CHAIN)",
                "x:SetCode(EVENT_FREE_CHAIN,0)"
            )
        )
        .is_err());
    }
    #[test]
    fn reject_unknown_extra_effect() {
        let text = script(4).replace(
            "Duel.Draw(tp,4,REASON_EFFECT)",
            "Duel.Draw(tp,4,REASON_EFFECT)\nDuel.Unknown(tp)",
        );
        assert!(from_source(&card(), &text).is_err());
    }
    #[test]
    fn reject_hidden_callback() {
        let mut text = script(2);
        text.push_str("function ns.unused() return true end");
        assert!(from_source(&card(), &text).is_err());
    }
}

#[cfg(test)]
mod gameplay_tests {
    use super::*;
    #[test]
    fn disjoint_locations() {
        let e = E::Binary(
            "|".into(),
            Box::new(E::Atom("LOCATION_HAND".into())),
            Box::new(E::Atom("LOCATION_GRAVE".into())),
        );
        let mut zones = Vec::new();
        locations(&e, &mut zones).unwrap();
        assert_eq!(zones, vec![Zone::Hand, Zone::Grave]);
    }
    #[test]
    fn reject_overlapping_locations() {
        let e = E::Binary(
            "|".into(),
            Box::new(E::Atom("LOCATION_ONFIELD".into())),
            Box::new(E::Atom("LOCATION_MZONE".into())),
        );
        assert!(locations(&e, &mut Vec::new()).is_err());
    }
}

fn retarget_pool(test: &E) -> R<Cards> {
    let mut terms = Vec::new();
    fn collect<'a>(e: &'a E, terms: &mut Vec<&'a E>) {
        if let E::Binary(op, a, b) = e {
            if op == "and" {
                collect(a, terms);
                collect(b, terms);
                return;
            }
        }
        terms.push(e)
    }
    collect(test, &mut terms);
    let mut zone = None;
    let mut exclude = false;
    let mut spells = false;
    for term in terms {
        if let Some([v]) = call(term, "chkc:IsLocation") {
            if zone.is_some() {
                return err("duplicate retarget zone");
            }
            zone = Some(location(v)?.ok_or("invalid retarget zone")?);
        } else if !spells && call(term, "chkc:IsSpellTrap").is_some_and(|a| a.is_empty()) {
            spells = true
        } else if zone.is_none() && call(term, "chkc:IsOnField").is_some_and(|a| a.is_empty()) {
            zone = Some(Zone::Field)
        } else if !exclude
            && matches!(term,E::Binary(op,a,b) if op=="~=" && atom(a,"chkc") && call(b,"e:GetHandler").is_some_and(|x|x.is_empty()))
        {
            exclude = true
        } else {
            return err("unsupported retarget condition");
        }
    }
    let z = zone.ok_or("missing retarget zone")?;
    let mut pool = Cards::Union(vec![
        Cards::Zone(Player::You, z.clone()),
        Cards::Zone(Player::Opponent, z),
    ]);
    if exclude {
        pool = Cards::Except(Box::new(pool), Box::new(Cards::Source))
    }
    if spells {
        pool = Cards::Filter(
            Box::new(pool),
            Box::new(Filter::Any(vec![
                Filter::Is(Tag::Spell),
                Filter::Is(Tag::Trap),
            ])),
        )
    }
    Ok(pool)
}

pub(crate) fn convert_with_compiler(
    card: &Card,
    program: &[S],
    compiler: &super::compiler::Compiler,
) -> R<Tree> {
    match convert(card, program) {
        Ok(tree) => Ok(tree),
        Err(legacy_error) => convert_symbolic(card, program, compiler)
            .map_err(|error| format!("{legacy_error}; symbolic: {error}")),
    }
}

fn symbolic_initializer_body(body: &[S]) -> R<()> {
    for statement in body {
        match statement {
            S::Assign(true, left, _) if left.iter().all(|e| matches!(e, E::Atom(_))) => {}
            S::Call(_) | S::Return(_) => {}
            S::If(branches, otherwise) => {
                for (_, branch) in branches {
                    symbolic_initializer_body(branch)?;
                }
                symbolic_initializer_body(otherwise)?;
            }
            S::Function(true, E::Atom(_), _, body) => symbolic_initializer_body(body)?,
            _ => return err("unsupported symbolic statement mutation"),
        }
    }
    Ok(())
}

fn convert_symbolic(
    card: &Card,
    program: &[S],
    compiler: &super::compiler::Compiler,
) -> R<Tree> {
    use super::compiler::values::Value;

    if card.card_type != "Spell Card"
        || card.metadata.get("race").and_then(|v| v.as_str()) != Some("Normal")
    {
        return err("symbolic card kind not supported");
    }

    let (first, rest) = program.split_first().ok_or("empty script")?;
    let S::Assign(true, bindings, _) = first else {
        return err("missing symbolic namespace");
    };
    let [E::Atom(namespace), E::Atom(_)] = bindings.as_slice() else {
        return err("invalid symbolic namespace");
    };
    let mut names = BTreeSet::new();
    for statement in rest {
        let S::Function(false, E::Field(base, name), _, body) = statement else {
            return err("unsupported symbolic top-level statement");
        };
        if !matches!(base.as_ref(), E::Atom(n) if n == namespace)
            || !names.insert(name.clone())
        {
            return err("invalid symbolic function declaration");
        }
        symbolic_initializer_body(body)?;
    }

    let interpreter = compiler.compile_program(program, u64::from(card.id))?;
    let mut effects = Vec::new();
    for registered in interpreter.effects.registered_effects()? {
        let object = registered.object;
        object.require_supported_properties(&["SetType", "SetCode", "SetOperation"])?;
        if object.source != Value::Cards(Cards::Source) {
            return err("unsupported symbolic effect owner");
        }
        for (setter, expected) in [
            ("SetType", "EFFECT_TYPE_ACTIVATE"),
            ("SetCode", "EVENT_FREE_CHAIN"),
        ] {
            let expected = compiler.constants().get(expected).ok_or("missing official constant")?;
            if compiler.constants().numeric(object.require_single(setter)?)? != expected {
                return err("unsupported symbolic activation lifecycle");
            }
        }
        let callback = object.resolve_callback("SetOperation", &interpreter.functions)?
            .ok_or("missing symbolic operation")?;
        let [_, player] = callback.params.as_slice() else {
            return err("unsupported symbolic operation ABI");
        };
        let captures = callback.captured_values(&interpreter.symbols)?;
        if captures.contains_key("Duel") || captures.contains_key("REASON_EFFECT")
            || callback.params.iter().any(|p| matches!(p.as_str(), "Duel" | "REASON_EFFECT"))
        {
            return err("shadowed symbolic operation API");
        }
        let [S::Call(expression)] = callback.body.as_slice() else {
            return err("unsupported symbolic operation body");
        };
        let E::Call(function, arguments) = expression else {
            return err("unsupported symbolic operation call");
        };
        let name = function.name().ok_or("missing symbolic operation name")?;
        if !matches!(name.as_str(), "Duel.Draw" | "Duel.Damage" | "Duel.Recover") {
            return err("unsupported symbolic gameplay operation");
        }
        let [E::Atom(p), E::Atom(amount), E::Atom(reason)] = arguments.as_slice() else {
            return err("unsupported symbolic operation arguments");
        };
        if p != player || reason != "REASON_EFFECT" {
            return err("unsupported symbolic operation operands");
        }
        let amount = amount.parse::<i32>().map_err(|_| "unsupported symbolic amount")?;
        if amount <= 0 {
            return err("invalid symbolic amount");
        }
        let body = super::compiler::lowering::gameplay_action(&name, &[
            Value::Player(Player::You),
            Value::integer(i64::from(amount)),
            Value::named("REASON_EFFECT"),
        ])?;
        effects.push(Effect {
            id: EffectId(u16::try_from(registered.index + 1).map_err(|_| "effect ID overflow")?),
            face: Face::Spell,
            origin: Origin::Standard,
            damage: DamageWindow::Excluded,
            condition: Pred::Always,
            mode: Mode::Activate(Kind::Card, Window::Open, Choice::Optional, Response::Normal, vec![]),
            limits: vec![],
            body,
        });
    }
    let tree = Tree::new(CardId(card.id), effects);
    tree.encode().map_err(|e| e.to_string())?;
    Ok(tree)
}
