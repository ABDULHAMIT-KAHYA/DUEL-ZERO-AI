//! Original generated lessons, not copied card scripts or reviewed real-card labels.
//! Each sentence and tree are constructed together. Split by parameter blocks,
//! never by paraphrased rows of the same synthetic example.
use crate::{duel_ai::effect_parser::dataset::Example, duel_effect::*};
use std::collections::BTreeSet;
pub const SYNTHETIC_VERSION: u16 = 3;
pub const BASE: u64 = 9_000_000_000;
pub fn input_context(card_type: &str, race: &str, text: &str) -> String {
    format!("Card type: {card_type}; subtype: {race}. Effect: {text}")
}
fn do_(a: Action) -> Step {
    Step::Do(Box::new(a))
}
fn n(v: i32) -> Num {
    Num::Const(v)
}
fn choose(c: Cards, k: i32) -> Pick {
    Pick::Choose(Player::You, c, n(k), n(k))
}
fn zone(p: Player, z: Zone) -> Cards {
    Cards::Zone(p, z)
}
fn field() -> Cards {
    zone(Player::Opponent, Zone::Monster)
}
fn hand() -> Cards {
    zone(Player::You, Zone::Hand)
}
fn discard(k: i32) -> Action {
    Action::Move(choose(hand(), k), Move::Discard)
}
fn draw(p: Player, k: i32) -> Step {
    do_(Action::Draw(p, n(k)))
}
fn recover(p: Player, k: i32) -> Step {
    do_(Action::Recover(p, n(k)))
}
fn damage(p: Player, k: i32) -> Step {
    do_(Action::Damage(p, n(k)))
}
fn join(how: Join, a: Step, b: Step) -> Step {
    Step::Join(how, Box::new(a), Box::new(b))
}
fn fmt_cards(k: i32) -> String {
    format!("{k} card{}", if k == 1 { "" } else { "s" })
}
fn fmt_monsters(k: i32) -> String {
    format!("{k} monster{}", if k == 1 { "" } else { "s" })
}
fn limit(key: Key) -> Limit {
    Limit::Times(1, key, Period::Turn, Accounting::Use)
}
fn none_monsters() -> Pred {
    Pred::Compare(Num::Count(zone(Player::You, Zone::Monster)), Cmp::Eq, n(0))
}
fn make(family: u64, index: u64) -> Example {
    let a = (index % 4 + 1) as i32;
    let b = ((index / 4) % 3 + 1) as i32;
    let lp = 100 + ((index / 12) % 50) as i32 * 100;
    let life = lp + 2500;
    let mut face = Face::Spell;
    let mut kind = Kind::Card;
    let mut window = Window::Open;
    let mut origin = Origin::Standard;
    let mut condition = Pred::Always;
    let mut override_mode = None;
    let mut setup = vec![];
    let mut limits = vec![];
    let (text, body) = match family {
        0 => (format!("Draw {}.", fmt_cards(a)), draw(Player::You, a)),
        1 => (
            format!("Your opponent draws {}.", fmt_cards(a)),
            draw(Player::Opponent, a),
        ),
        2 => (format!("Gain {lp} LP."), recover(Player::You, lp)),
        3 => (
            format!("Inflict {lp} damage to your opponent."),
            damage(Player::Opponent, lp),
        ),
        4 => {
            setup.push(Setup::Pay(Cost::Move(choose(hand(), a), Move::Discard)));
            (
                format!("Discard {}; draw {}.", fmt_cards(a), fmt_cards(b)),
                draw(Player::You, b),
            )
        }
        5 => (
            format!("Draw {}, then discard {}.", fmt_cards(a), fmt_cards(b)),
            join(Join::Then, draw(Player::You, a), do_(discard(b))),
        ),
        6 => {
            setup.push(Setup::Pay(Cost::Life(n(lp))));
            (
                format!("Pay {lp} LP; draw {}.", fmt_cards(a)),
                draw(Player::You, a),
            )
        }
        7 => {
            condition = none_monsters();
            setup.push(Setup::Pay(Cost::Move(choose(hand(), a), Move::Discard)));
            limits.push(limit(Key::NameEffect));
            (format!("If you control no monsters: Discard {}; draw {}. You can only use this effect once per turn.",fmt_cards(a),fmt_cards(b)),draw(Player::You,b))
        }
        8 => {
            condition = Pred::Compare(Num::Life(Player::You), Cmp::Le, n(life));
            setup.push(Setup::Target(Slot(1), choose(field(), a)));
            limits.push(limit(Key::NameEffect));
            (format!("If your LP are {life} or less: Target {} your opponent controls; destroy {}. You can only use this effect once per turn.",fmt_monsters(a),if a==1{"it"}else{"them"}),do_(Action::Move(Pick::All(Cards::Bound(Slot(1))),Move::Destroy)))
        }
        9 => {
            setup.push(Setup::Target(Slot(1), choose(field(), a)));
            (
                format!(
                    "Target {} your opponent controls; banish {}.",
                    fmt_monsters(a),
                    if a == 1 { "it" } else { "them" }
                ),
                do_(Action::Move(
                    Pick::All(Cards::Bound(Slot(1))),
                    Move::BanishUp,
                )),
            )
        }
        10 => {
            setup.push(Setup::Pay(Cost::Life(n(lp))));
            setup.push(Setup::Target(Slot(1), choose(field(), a)));
            limits.push(limit(Key::NameEffect));
            (format!("Pay {lp} LP, then target {} your opponent controls; destroy {}, then draw {}. You can only use this effect once per turn.",fmt_monsters(a),if a==1{"it"}else{"them"},fmt_cards(b)),join(Join::Then,do_(Action::Move(Pick::All(Cards::Bound(Slot(1))),Move::Destroy)),draw(Player::You,b)))
        }
        11 => {
            setup.push(Setup::Target(Slot(1), choose(field(), a)));
            (
                format!(
                    "Target {} your opponent controls; {} {lp} ATK until the end of this turn.",
                    fmt_monsters(a),
                    if a == 1 { "it loses" } else { "they lose" }
                ),
                do_(Action::Modify(
                    Cards::Bound(Slot(1)),
                    Stat::Atk,
                    Change::Add,
                    n(-lp),
                    Duration::Until(Moment::ThisTurnEnd),
                )),
            )
        }
        12 => {
            face = Face::Monster;
            kind = Kind::Ignition;
            limits.push(limit(Key::Instance));
            setup.push(Setup::Pay(Cost::Move(choose(hand(), a), Move::Discard)));
            (
                format!(
                    "Once per turn: You can discard {}; draw {}.",
                    fmt_cards(a),
                    fmt_cards(b)
                ),
                draw(Player::You, b),
            )
        }
        13 => {
            face = Face::Monster;
            kind = Kind::Quick;
            limits.push(limit(Key::NameEffect));
            setup.push(Setup::Pay(Cost::Life(n(lp))));
            window = Window::Chain(Event::Activated);
            (format!("When a card or effect is activated (Quick Effect): You can pay {lp} LP; negate that activation. You can only use this effect once per turn."),do_(Action::Negate(EventRef::Current,Negation::Activation)))
        }
        14 => {
            face = Face::Monster;
            kind = Kind::Ignition;
            origin = Origin::In(Zone::Hand);
            condition = none_monsters();
            limits.push(limit(Key::NameEffect));
            setup.push(Setup::Pay(Cost::Move(choose(hand(), a), Move::Discard)));
            (format!("If you control no monsters: You can discard {}; Special Summon this card from your hand, then draw {}. You can only use this effect once per turn.",fmt_cards(a),fmt_cards(b)),join(Join::Then,do_(Action::Summon(Pick::All(Cards::Source),Player::You,Method::Special,Position::AnyFaceUp)),draw(Player::You,b)))
        }
        15 => {
            face = Face::Monster;
            kind = Kind::Trigger;
            window = Window::If(Event::Summoned(Method::Normal));
            condition = Pred::InEvent(Cards::Source);
            limits.push(limit(Key::NameEffect));
            (format!("If this card is Normal Summoned: You can draw {}. You can only use this effect once per turn.",fmt_cards(a)),draw(Player::You,a))
        }
        16 => {
            face = Face::Trap;
            window = Window::When(Event::Attack);
            setup.push(Setup::Target(Slot(1), choose(field(), a)));
            (
                format!(
                    "When an attack is declared: Target {} your opponent controls; destroy {}.",
                    fmt_monsters(a),
                    if a == 1 { "it" } else { "them" }
                ),
                do_(Action::Move(
                    Pick::All(Cards::Bound(Slot(1))),
                    Move::Destroy,
                )),
            )
        }
        17 => {
            condition = Pred::Compare(Num::Life(Player::You), Cmp::Ge, n(life));
            (format!("If you have at least {life} LP: Draw {}, also inflict {lp} damage to your opponent.",fmt_cards(a)),join(Join::Also,draw(Player::You,a),damage(Player::Opponent,lp)))
        }
        18 => {
            face = Face::Monster;
            kind = Kind::Ignition;
            setup.push(Setup::Pay(Cost::Detach(Cards::Source, n(a))));
            limits.push(limit(Key::NameEffect));
            (format!("You can detach {a} material{} from this card; draw {}. You can only use this effect once per turn.",if a==1{""}else{"s"},fmt_cards(b)),draw(Player::You,b))
        }
        19 => {
            setup.push(Setup::Target(Slot(1), choose(field(), a)));
            (format!("Target {} your opponent controls; negate {} effects until the end of this turn, then gain {lp} LP.",fmt_monsters(a),if a==1{"its"}else{"their"}),join(Join::Then,do_(Action::Apply(Policy::Negate(Cards::Bound(Slot(1))),Duration::Until(Moment::ThisTurnEnd))),recover(Player::You,lp)))
        }
        20 => {
            face = Face::Monster;
            kind = Kind::Ignition;
            limits.push(limit(Key::NameEffect));
            let choose = Step::Choose(
                Player::You,
                vec![
                    Block::Scope(Box::new(draw(Player::You, a))),
                    Block::Scope(Box::new(recover(Player::You, lp))),
                ],
            );
            (format!("You can choose 1 effect: Draw {}; or gain {lp} LP. You can only use this effect once per turn.",fmt_cards(a)),choose)
        }
        21 => {
            condition = none_monsters();
            setup.push(Setup::Pay(Cost::Life(n(lp))));
            limits.push(limit(Key::NameEffect));
            (format!("If you control no monsters: Pay {lp} LP; draw {}, and if you do, gain {life} LP. You can only use this effect once per turn.",fmt_cards(b)),join(Join::AndIf,draw(Player::You,b),recover(Player::You,life)))
        }
        22 => {
            setup.push(Setup::Target(Slot(1), choose(field(), a)));
            (format!("Target {} your opponent controls; destroy {}, then if your LP are {life} or less, draw {}.",fmt_monsters(a),if a==1{"it"}else{"them"},fmt_cards(b)),join(Join::Then,do_(Action::Move(Pick::All(Cards::Bound(Slot(1))),Move::Destroy)),Step::If(Pred::Compare(Num::Life(Player::You),Cmp::Le,n(life)),Block::Scope(Box::new(draw(Player::You,b))),Block::Scope(Box::new(Step::Pass)))))
        }
        23 => {
            face = Face::Monster;
            kind = Kind::Ignition;
            limits.push(limit(Key::Instance));
            (
                format!(
                    "Once per turn: You can draw {}, then gain {lp} LP.",
                    fmt_cards(a)
                ),
                join(Join::Then, draw(Player::You, a), recover(Player::You, lp)),
            )
        }
        24 => (
            format!("Inflict {lp} damage to your opponent for each monster they control."),
            do_(Action::Damage(
                Player::Opponent,
                Num::Math(Op::Mul, Box::new(n(lp)), Box::new(Num::Count(field()))),
            )),
        ),
        25 => {
            face = Face::Monster;
            override_mode = Some(Mode::Continuous);
            (
                format!("All monsters you control gain {lp} ATK."),
                do_(Action::Modify(
                    zone(Player::You, Zone::Monster),
                    Stat::Atk,
                    Change::Add,
                    n(lp),
                    Duration::WhileActive,
                )),
            )
        }
        26 => {
            setup.push(Setup::Pay(Cost::Life(n(lp))));
            limits.push(Limit::Times(
                1,
                Key::NameEffect,
                Period::Duel,
                Accounting::Use,
            ));
            (format!("Pay {lp} LP; at the end of this turn, draw {}. You can only use this effect once per Duel.",fmt_cards(a)),Step::Schedule(Moment::ThisTurnEnd,Block::Scope(Box::new(draw(Player::You,a)))))
        }
        27 => {
            setup.push(Setup::Target(Slot(1), choose(field(), a)));
            (format!("Target {} your opponent controls; take control of {} until the end of this turn.",fmt_monsters(a),if a==1{"it"}else{"them"}),do_(Action::Control(Cards::Bound(Slot(1)),Player::You,Duration::Until(Moment::ThisTurnEnd))))
        }
        28 => {
            limits.push(limit(Key::NameEffect));
            (format!("Randomly discard {} from your opponent's hand, then draw {}. You can only use this effect once per turn.",fmt_cards(a),fmt_cards(b)),join(Join::Then,do_(Action::Move(Pick::Random(zone(Player::Opponent,Zone::Hand),n(a)),Move::Discard)),draw(Player::You,b)))
        }
        29 => {
            face = Face::Monster;
            kind = Kind::Ignition;
            limits.push(limit(Key::NameEffect));
            let from = Cards::Filter(
                Box::new(zone(Player::You, Zone::Grave)),
                Box::new(Filter::Is(Tag::Monster)),
            );
            setup.push(Setup::Target(Slot(1), choose(from, a)));
            (format!("You can target {} in your GY; Special Summon {} in Defense Position. You can only use this effect once per turn.",fmt_monsters(a),if a==1{"it"}else{"them"}),do_(Action::Summon(Pick::All(Cards::Bound(Slot(1))),Player::You,Method::Special,Position::Defense)))
        }
        30 => {
            face = Face::Monster;
            kind = Kind::Ignition;
            limits.push(limit(Key::NameEffect));
            setup.push(Setup::Pay(Cost::Detach(Cards::Source, n(a))));
            (format!("You can detach {a} material{} from this card; your opponent cannot Special Summon monsters for the rest of this turn. You can only use this effect once per turn.",if a==1{""}else{"s"}),do_(Action::Apply(Policy::Forbid(Player::Opponent,Prohibition::SpecialSummon,Cards::Universe),Duration::Until(Moment::ThisTurnEnd))))
        }
        31 => {
            let level = Cards::Filter(
                Box::new(zone(Player::You, Zone::Deck)),
                Box::new(Filter::All(vec![
                    Filter::Is(Tag::Monster),
                    Filter::Stat(Snapshot::Current, Stat::Level, Cmp::Le, n(a)),
                ])),
            );
            (
                format!(
                    "Add {} of Level {a} or lower from your Deck to your hand.",
                    fmt_monsters(b)
                ),
                do_(Action::Move(choose(level, b), Move::ReturnHand)),
            )
        }
        32 => (
            format!(
                "Toss a coin. If heads, gain {lp} LP; if tails, your opponent gains {life} LP."
            ),
            join(
                Join::Then,
                Step::Coin(Slot(1), Player::You),
                Step::If(
                    Pred::Compare(Num::Bound(Slot(1)), Cmp::Eq, n(1)),
                    Block::Scope(Box::new(recover(Player::You, lp))),
                    Block::Scope(Box::new(recover(Player::Opponent, life))),
                ),
            ),
        ),
        33 => {
            face = Face::Trap;
            kind = Kind::Card;
            window = Window::When(Event::Attack);
            setup.push(Setup::Pay(Cost::Life(n(lp))));
            (
                format!(
                    "When an attack is declared: Pay {lp} LP; negate the attack, then draw {}.",
                    fmt_cards(a)
                ),
                join(
                    Join::Then,
                    do_(Action::Negate(EventRef::Current, Negation::Attack)),
                    draw(Player::You, a),
                ),
            )
        }
        _ => unreachable!("known synthetic family"),
    };
    let (typ, sub) = match face {
        Face::Spell => ("Spell Card", "Normal"),
        Face::Trap => ("Trap Card", "Normal"),
        _ => ("Effect Monster", "Monster"),
    };
    let mut effects = vec![Effect {
        id: EffectId(1),
        face,
        origin,
        damage: DamageWindow::Excluded,
        condition,
        mode: Mode::Activate(kind, window, Choice::Optional, Response::Normal, setup),
        limits,
        body,
    }];
    if let Some(mode) = override_mode {
        effects[0].mode = mode;
    }
    // Independent clauses are not flattened into one resolution; omit self-
    // referencing name text and use clearly separated synthetic effects.
    if family == 23 {
        effects.push(Effect {
            id: EffectId(2),
            face: Face::Monster,
            origin: Origin::Standard,
            damage: DamageWindow::Excluded,
            condition: Pred::InEvent(Cards::Source),
            mode: Mode::Activate(
                Kind::Trigger,
                Window::If(Event::Summoned(Method::Special)),
                Choice::Optional,
                Response::Normal,
                vec![],
            ),
            limits: vec![limit(Key::NameEffect)],
            body: damage(Player::Opponent, lp),
        });
    }
    let text = if family == 23 {
        format!("{text} If this card is Special Summoned: You can inflict {lp} damage to your opponent. You can only use the Special Summon effect once per turn.")
    } else {
        text
    };
    Example {
        text: input_context(typ, sub, &text),
        tree: Tree::new(CardId(BASE + family * 10_000 + index), effects),
    }
}
// Each primitive is constructed with its exact textual counterpart.
fn primitive(kind: u64, opponent: bool, value: i32) -> (String, Step) {
    let who = if opponent {
        Player::Opponent
    } else {
        Player::You
    };
    match kind {
        0 => (
            if opponent {
                format!("your opponent draws {}", fmt_cards(value))
            } else {
                format!("draw {}", fmt_cards(value))
            },
            draw(who, value),
        ),
        1 => (
            if opponent {
                format!("your opponent gains {value} LP")
            } else {
                format!("gain {value} LP")
            },
            recover(who, value),
        ),
        2 => (
            if opponent {
                format!("inflict {value} damage to your opponent")
            } else {
                format!("take {value} damage")
            },
            damage(who, value),
        ),
        _ => unreachable!(),
    }
}

const FAMILY_COUNT: u64 = 34 + 3 * 3 * 4 * 3;

fn composed(family: u64, index: u64) -> Example {
    let code = family - 34;
    let first = code % 3;
    let second = (code / 3) % 3;
    let players = (code / 9) % 4;
    let style = (code / 36) % 3;
    let a = (index % 5 + 1) as i32;
    let b = ((index / 5) % 5 + 1) as i32;
    let lp = 100 + ((index / 25) % 24) as i32 * 100;
    let (left, l) = primitive(first, players & 1 != 0, if first == 0 { a } else { lp });
    let (right, r) = primitive(
        second,
        players & 2 != 0,
        if second == 0 { b } else { lp + b * 100 },
    );
    let mut setup = vec![];
    let mut limits = vec![];
    let mut condition = Pred::Always;
    let text = match style {
        0 => format!("{left}, then {right}."),
        1 => {
            setup.push(Setup::Pay(Cost::Life(n(lp))));
            format!("Pay {lp} LP; {left}, then {right}.")
        }
        _ => {
            condition = none_monsters();
            limits.push(limit(Key::NameEffect));
            format!("If you control no monsters: {left}, then {right}. You can only use this effect once per turn.")
        }
    };
    let mut chars = text.chars();
    let text = match chars.next() {
        Some(c) => format!("{}{}", c.to_uppercase(), chars.as_str()),
        None => text,
    };
    Example {
        text: input_context("Spell Card", "Normal", &text),
        tree: Tree::new(
            CardId(BASE + family * 10_000 + index),
            vec![Effect {
                id: EffectId(1),
                face: Face::Spell,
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
                limits,
                body: join(Join::Then, l, r),
            }],
        ),
    }
}

pub struct Splits {
    pub train: Vec<Example>,
    pub validation: Vec<Example>,
    pub test: Vec<Example>,
}
pub fn generate(max_per_family: usize) -> Result<Splits, String> {
    if !(8..=600).contains(&max_per_family) {
        return Err("synthetic examples per family must be 8..=600".into());
    }
    // Split by unique normalized wording globally; duplicates never escape between splits.
    let mut result = Splits {
        train: vec![],
        validation: vec![],
        test: vec![],
    };
    let mut seen = BTreeSet::new();
    crate::duel_ai::monitor::stage("Generate synthetic families", Some(FAMILY_COUNT as usize));
    for family in 0..FAMILY_COUNT {
        let mut variants = Vec::new();
        for i in 0..600u64 {
            let e = if family < 34 {
                make(family, i)
            } else {
                composed(family, i)
            };
            if !seen.insert(e.text.clone()) {
                continue;
            }
            e.tree
                .encode()
                .map_err(|e| format!("synthetic family {family}: {e}"))?;
            // Stable assignment based on distinct variant ordinal, not card ID hash.
            variants.push(e);
            if variants.len() >= max_per_family {
                break;
            }
        }
        let len = variants.len();
        for (index, e) in variants.into_iter().enumerate() {
            let held = (len / 10).max(1).min(len / 2);
            if index >= len - held {
                result.test.push(e)
            } else if index >= len - 2 * held {
                result.validation.push(e)
            } else {
                result.train.push(e)
            }
        }
        crate::duel_ai::monitor::advance(family as usize + 1);
    }
    // All splits must have independent lessons.
    if result.train.is_empty() || result.validation.is_empty() || result.test.is_empty() {
        return Err("empty synthetic split".into());
    }
    Ok(result)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn all_families_valid() {
        let s = generate(60).unwrap();
        let mut texts = BTreeSet::new();
        for e in s.train.iter().chain(&s.validation).chain(&s.test) {
            assert!(texts.insert(&e.text));
            assert_eq!(Tree::decode(&e.tree.encode().unwrap()).unwrap(), e.tree);
        }
        assert!(s.train.len() > 100);
    }
}
