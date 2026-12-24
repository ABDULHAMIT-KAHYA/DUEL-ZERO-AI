use super::Card;
use crate::duel_effect::*;
pub const RULE_VERSION: u16 = 3;

#[derive(Debug)]
pub enum RuleResult {
    Candidate { rule: &'static str, tree: Tree },
    Unsupported(&'static str),
}
fn positive(s: &str) -> Option<i32> {
    let n: i32 = s.replace(',', "").parse().ok()?;
    let plain = n.to_string();
    let grouped = plain
        .as_bytes()
        .rchunks(3)
        .rev()
        .map(|x| std::str::from_utf8(x).unwrap_or(""))
        .collect::<Vec<_>>()
        .join(",");
    (n > 0 && (s == plain || s == grouped)).then_some(n)
}
fn number_between(text: &str, prefix: &str, suffix: &str) -> Option<i32> {
    positive(text.strip_prefix(prefix)?.strip_suffix(suffix)?)
}
fn count(text: &str, prefix: &str, noun: &str) -> Option<i32> {
    number_between(text, prefix, &format!(" {noun}s"))
        .filter(|n| *n > 1)
        .or_else(|| number_between(text, prefix, &format!(" {noun}")).filter(|n| *n == 1))
}
fn choose(cards: Cards, n: i32) -> Pick {
    Pick::Choose(Player::You, cards, Num::Const(n), Num::Const(n))
}
fn hand() -> Cards {
    Cards::Zone(Player::You, Zone::Hand)
}
fn both(zone: Zone) -> Cards {
    Cards::Union(vec![
        Cards::Zone(Player::You, zone.clone()),
        Cards::Zone(Player::Opponent, zone),
    ])
}
fn filtered(cards: Cards, tag: Tag) -> Cards {
    Cards::Filter(Box::new(cards), Box::new(Filter::Is(tag)))
}
fn do_action(action: Action) -> Step {
    Step::Do(Box::new(action))
}
fn discard(text: &str) -> Option<i32> {
    count(text, "Discard ", "card").or_else(|| count(text, "discard ", "card"))
}
fn atomic(text: &str) -> Option<Action> {
    if let Some(n) = count(text, "Your opponent draws ", "card") {
        return Some(Action::Draw(Player::Opponent, Num::Const(n)));
    }
    if let Some(n) = number_between(text, "Your opponent gains ", " Life Points")
        .or_else(|| number_between(text, "Your opponent gains ", " LP"))
    {
        return Some(Action::Recover(Player::Opponent, Num::Const(n)));
    }
    if let Some(n) = count(text, "Draw ", "card").or_else(|| count(text, "draw ", "card")) {
        return Some(Action::Draw(Player::You, Num::Const(n)));
    }
    if let Some(n) = discard(text) {
        return Some(Action::Move(choose(hand(), n), Move::Discard));
    }
    if let Some(n) = number_between(text, "Gain ", " LP")
        .or_else(|| number_between(text, "Increase your Life Points by ", " points"))
    {
        return Some(Action::Recover(Player::You, Num::Const(n)));
    }
    if let Some(n) = number_between(text, "your opponent gains ", " LP") {
        return Some(Action::Recover(Player::Opponent, Num::Const(n)));
    }
    if let Some(n) = number_between(text, "Inflict ", " damage to your opponent").or_else(|| {
        number_between(
            text,
            "Inflict ",
            " points of damage to your opponent's Life Points",
        )
    }) {
        return Some(Action::Damage(Player::Opponent, Num::Const(n)));
    }
    // Whole-set movement: select by zone and optional face-up filter.
    let (verb, rest) = text.split_once(" all ")?;
    let how = match verb {
        "Destroy" | "destroy" => Move::Destroy,
        "Return" | "return" => Move::ReturnHand,
        _ => return None,
    };
    let (rest, face_up) = rest
        .strip_prefix("face-up ")
        .map_or((rest, false), |s| (s, true));
    let rest = if how == Move::ReturnHand {
        rest.strip_suffix(" to the hand")?
    } else {
        rest
    };
    let (zone, opponent) = match rest {
        "monsters on the field" => (Zone::Monster, false),
        "monsters your opponent controls" => (Zone::Monster, true),
        "Spell and Trap Cards on the field" | "Spell and Trap Cards your opponent controls" =>
        // Pendulum/Field zone treatment depends on ruleset; filter Field by card type.
        {
            (Zone::Field, rest.ends_with("your opponent controls"))
        }
        _ => return None,
    };
    let mut cards = if opponent {
        Cards::Zone(Player::Opponent, zone.clone())
    } else {
        both(zone.clone())
    };
    if zone == Zone::Field {
        cards = Cards::Filter(
            Box::new(cards),
            Box::new(Filter::Any(vec![
                Filter::Is(Tag::Spell),
                Filter::Is(Tag::Trap),
            ])),
        );
    }
    if face_up {
        cards = filtered(cards, Tag::FaceUp);
    }
    Some(Action::Move(Pick::All(cards), how))
}
fn resolution(text: &str) -> Option<Step> {
    if let Some((a, b)) = text.split_once(", then ") {
        return Some(Step::Join(
            Join::Then,
            Box::new(do_action(atomic(a)?)),
            Box::new(do_action(atomic(b)?)),
        ));
    }
    Some(do_action(atomic(text)?))
}
fn target(text: &str) -> Option<Setup> {
    let rest = text
        .strip_prefix("target ")
        .or_else(|| text.strip_prefix("Target "))?;
    let (n, rest) = rest.split_once(' ')?;
    let n = positive(n)?;
    let (rest, face_up) = rest
        .strip_prefix("face-up ")
        .map_or((rest, false), |s| (s, true));
    if !face_up
        && rest
            == if n == 1 {
                "Spell/Trap on the field"
            } else {
                "Spells/Traps on the field"
            }
    {
        let pool = Cards::Except(Box::new(both(Zone::Field)), Box::new(Cards::Source));
        let pool = Cards::Filter(
            Box::new(pool),
            Box::new(Filter::Any(vec![
                Filter::Is(Tag::Spell),
                Filter::Is(Tag::Trap),
            ])),
        );
        return Some(Setup::Target(Slot(1), choose(pool, n)));
    }
    if !face_up
        && rest
            == if n == 1 {
                "card on the field"
            } else {
                "cards on the field"
            }
    {
        return Some(Setup::Target(
            Slot(1),
            choose(
                Cards::Except(Box::new(both(Zone::Field)), Box::new(Cards::Source)),
                n,
            ),
        ));
    }
    let noun = if n == 1 { "monster " } else { "monsters " };
    let location = rest.strip_prefix(noun)?;
    let cards = match location {
        "on the field" => both(Zone::Monster),
        "your opponent controls" => Cards::Zone(Player::Opponent, Zone::Monster),
        "in your GY" | "in your Graveyard" => {
            filtered(Cards::Zone(Player::You, Zone::Grave), Tag::Monster)
        }
        "in either GY" => filtered(both(Zone::Grave), Tag::Monster),
        _ => return None,
    };
    let cards = if face_up {
        filtered(cards, Tag::FaceUp)
    } else {
        cards
    };
    Some(Setup::Target(Slot(1), choose(cards, n)))
}
fn targeted_resolution(text: &str) -> Option<Step> {
    let how = match text {
        "destroy it" | "destroy that target" | "destroy them" | "destroy those targets" => {
            Move::Destroy
        }
        "banish it" | "banish that target" | "banish them" => Move::BanishUp,
        "add it to your hand"
        | "add that target to your hand"
        | "add them to your hand"
        | "add those targets to your hand" => Move::ReturnHand,
        _ => return None,
    };
    Some(do_action(Action::Move(
        Pick::All(Cards::Bound(Slot(1))),
        how,
    )))
}
fn cost(text: &str) -> Option<Setup> {
    if let Some(n) = discard(text) {
        return Some(Setup::Pay(Cost::Move(choose(hand(), n), Move::Discard)));
    }
    if let Some(n) = number_between(text, "Pay ", " LP") {
        return Some(Setup::Pay(Cost::Life(Num::Const(n))));
    }
    None
}
fn spell(text: &str) -> Option<(&'static str, Vec<Setup>, Step)> {
    let text = text.strip_suffix('.')?;
    if let Some((setup, body)) = text.split_once("; ") {
        // Only one known setup production, or one payment followed by a target.
        if let Some((first, second)) = setup.split_once(", then ") {
            return Some((
                "pay_target_move",
                vec![cost(first)?, target(second)?],
                targeted_resolution(body)?,
            ));
        }
        if let Some(t) = target(setup) {
            return Some(("target_move", vec![t], targeted_resolution(body)?));
        }
        return Some(("pay_then_resolve", vec![cost(setup)?], resolution(body)?));
    }
    Some(("normal_spell_resolution", vec![], resolution(text)?))
}
pub fn parse_rule(card: &Card) -> RuleResult {
    if let Some(tree) = stat_clause(card) {
        return RuleResult::Candidate {
            rule: "continuous_stat_clause",
            tree,
        };
    }
    let text = card.text.trim();
    if matches!(
        card.card_type.as_str(),
        "Normal Monster" | "Normal Tuner Monster"
    ) && card.metadata.get("frameType").and_then(|v| v.as_str()) == Some("normal")
    {
        return RuleResult::Candidate {
            rule: "normal_monster_no_program",
            tree: Tree::new(CardId(card.id), vec![]),
        };
    }
    let face = match (
        card.card_type.as_str(),
        card.metadata.get("race").and_then(|v| v.as_str()),
    ) {
        ("Spell Card", Some("Normal" | "Quick-Play")) => Face::Spell,
        ("Trap Card", Some("Normal")) => Face::Trap,
        _ => return RuleResult::Unsupported("no full-description rule for this card kind"),
    };
    let (condition, text) =
        if let Some(body) = text.strip_prefix("If you have no Trap Cards in your Graveyard: ") {
            (
                Pred::Not(Box::new(Pred::Compare(
                    Num::Count(filtered(Cards::Zone(Player::You, Zone::Grave), Tag::Trap)),
                    Cmp::Ge,
                    Num::Const(1),
                ))),
                body,
            )
        } else if let Some((guard, body)) = text.split_once(": ") {
            if let Some(n) =
                number_between(guard, "If your opponent's Life Points are higher than ", "")
            {
                (
                    Pred::Compare(Num::Life(Player::Opponent), Cmp::Gt, Num::Const(n)),
                    body,
                )
            } else {
                return RuleResult::Unsupported("unknown activation window");
            }
        } else {
            (Pred::Always, text)
        };
    let Some((rule, setup, body)) = spell(text) else {
        return RuleResult::Unsupported(
            "no complete exact-text production; never parse a partial effect",
        );
    };
    RuleResult::Candidate {
        rule,
        tree: Tree::new(
            CardId(card.id),
            vec![Effect {
                id: EffectId(1),
                face,
                origin: Origin::Standard,
                damage: DamageWindow::Excluded,
                condition,
                mode: Mode::Activate(
                    Kind::Card,
                    Window::Open,
                    Choice::Optional,
                    Response::Normal,
                    setup,
                ),
                limits: vec![],
                body,
            }],
        ),
    }
}

/// Recognize complete constant stat clauses. Use the same ordering of race
/// predicates as the script compiler without consulting the script itself.
fn stat_clause(card: &Card) -> Option<Tree> {
    let (face, origin, pool, clause) = match (
        card.card_type.as_str(),
        card.metadata.get("race").and_then(|v| v.as_str()),
    ) {
        ("Spell Card", Some("Field")) => (
            Face::Spell,
            Origin::In(Zone::FieldSpell),
            both(Zone::Monster),
            " monsters ",
        ),
        ("Effect Monster" | "Tuner Monster", _) => (
            Face::Monster,
            Origin::Standard,
            Cards::Zone(Player::You, Zone::Monster),
            " monsters you control ",
        ),
        _ => return None,
    };
    let (subjects, body) = card
        .text
        .trim()
        .strip_prefix("All ")?
        .strip_suffix('.')?
        .split_once(clause)?;
    let mut tags = std::collections::BTreeMap::new();
    let subjects = subjects.replace(", and ", ", ").replace(" and ", ", ");
    for name in subjects.split(", ") {
        let (key, tag) = match name.strip_suffix("-Type").unwrap_or(name) {
            "FIRE" => ("attr", Tag::Attribute(Attribute::Fire)),
            "WATER" => ("attr", Tag::Attribute(Attribute::Water)),
            "DARK" => ("attr", Tag::Attribute(Attribute::Dark)),
            "EARTH" => ("attr", Tag::Attribute(Attribute::Earth)),
            "WIND" => ("attr", Tag::Attribute(Attribute::Wind)),
            "LIGHT" => ("attr", Tag::Attribute(Attribute::Light)),
            "Warrior" => ("warrior", Tag::Race(Race::Warrior)),
            "Beast-Warrior" => ("beastwarrior", Tag::Race(Race::BeastWarrior)),
            "Dinosaur" => ("dinosaur", Tag::Race(Race::Dinosaur)),
            "Zombie" => ("zombie", Tag::Race(Race::Zombie)),
            "Rock" => ("rock", Tag::Race(Race::Rock)),
            "Insect" => ("insect", Tag::Race(Race::Insect)),
            "Beast" => ("beast", Tag::Race(Race::Beast)),
            "Plant" => ("plant", Tag::Race(Race::Plant)),
            _ => return None,
        };
        if tags.insert(key, Filter::Is(tag)).is_some() {
            return None;
        }
    }
    if tags.len() > 1 && tags.contains_key("attr") {
        return None;
    }
    let mut tags: Vec<_> = tags.into_values().collect();
    let test = if tags.len() == 1 {
        tags.remove(0)
    } else {
        Filter::Any(tags)
    };
    let cards = Cards::Filter(
        Box::new(pool),
        Box::new(Filter::All(vec![Filter::Is(Tag::FaceUp), test])),
    );
    let signed = |s: &str| -> Option<i32> {
        let (verb, n) = s.split_once(' ')?;
        match verb {
            "gain" => positive(n),
            "lose" => positive(n)?.checked_neg(),
            _ => None,
        }
    };
    let body = body.strip_prefix("on the field ").unwrap_or(body);
    let (atk, def) = if let Some(amount) = body
        .strip_suffix(" ATK/DEF")
        .or_else(|| body.strip_suffix(" ATK and DEF"))
    {
        let n = signed(amount)?;
        (n, Some(n))
    } else if let Some((a, b)) = body.split_once(" ATK and ") {
        (signed(a)?, Some(signed(b.strip_suffix(" DEF")?)?))
    } else {
        (signed(body.strip_suffix(" ATK")?)?, None)
    };
    let mut effects = Vec::new();
    if face == Face::Spell {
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
        })
    }
    for (stat, value) in [(Stat::Atk, Some(atk)), (Stat::Def, def)] {
        if let Some(value) = value {
            effects.push(Effect {
                id: EffectId(effects.len() as u16 + 1),
                face: face.clone(),
                origin: origin.clone(),
                damage: DamageWindow::Standard,
                condition: Pred::Always,
                mode: Mode::Continuous,
                limits: vec![],
                body: do_action(Action::Modify(
                    cards.clone(),
                    stat,
                    Change::Add,
                    Num::Const(value),
                    Duration::WhileActive,
                )),
            })
        }
    }
    Some(Tree::new(CardId(card.id), effects))
}
