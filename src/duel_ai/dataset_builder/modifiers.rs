//! Continuous stat effects with constant values and statically known subjects.
//! Reject reset, condition, range and flag combinations outside this subset.
use super::{
    compiler::{flags, Properties},
    lua::Expr as E,
};
use crate::duel_effect::*;
fn tag(test: &str, name: &str) -> Result<Tag, String> {
    let race = match (test, name) {
        ("Card.IsAttribute", n) => {
            return Ok(Tag::Attribute(match n {
                "ATTRIBUTE_LIGHT" => Attribute::Light,
                "ATTRIBUTE_DARK" => Attribute::Dark,
                "ATTRIBUTE_EARTH" => Attribute::Earth,
                "ATTRIBUTE_WATER" => Attribute::Water,
                "ATTRIBUTE_FIRE" => Attribute::Fire,
                "ATTRIBUTE_WIND" => Attribute::Wind,
                "ATTRIBUTE_DIVINE" => Attribute::Divine,
                _ => return Err("unknown attribute".into()),
            }))
        }
        ("Card.IsRace", n) => match n {
            "RACE_WARRIOR" => Race::Warrior,
            "RACE_SPELLCASTER" => Race::Spellcaster,
            "RACE_FAIRY" => Race::Fairy,
            "RACE_FIEND" => Race::Fiend,
            "RACE_ZOMBIE" => Race::Zombie,
            "RACE_MACHINE" => Race::Machine,
            "RACE_AQUA" => Race::Aqua,
            "RACE_PYRO" => Race::Pyro,
            "RACE_ROCK" => Race::Rock,
            "RACE_WINDBEAST" => Race::WingedBeast,
            "RACE_PLANT" => Race::Plant,
            "RACE_INSECT" => Race::Insect,
            "RACE_THUNDER" => Race::Thunder,
            "RACE_DRAGON" => Race::Dragon,
            "RACE_BEAST" => Race::Beast,
            "RACE_BEASTWARRIOR" => Race::BeastWarrior,
            "RACE_DINOSAUR" => Race::Dinosaur,
            "RACE_FISH" => Race::Fish,
            "RACE_SEASERPENT" => Race::SeaSerpent,
            "RACE_REPTILE" => Race::Reptile,
            "RACE_PSYCHIC" => Race::Psychic,
            "RACE_WYRM" => Race::Wyrm,
            "RACE_CYBERSE" => Race::Cyberse,
            "RACE_ILLUSION" => Race::Illusion,
            _ => return Err("unknown race".into()),
        },
        _ => return Err("unsupported stat predicate".into()),
    };
    Ok(Tag::Race(race))
}
pub(super) fn mask(test: &str, e: &E) -> Result<Filter, String> {
    let mut tags = flags(e)?
        .iter()
        .map(|n| tag(test, n).map(Filter::Is))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(if tags.len() == 1 {
        tags.remove(0)
    } else {
        Filter::Any(tags)
    })
}
pub(super) fn lower(
    props: &Properties,
    face: Face,
    id: u16,
    field_spell: bool,
) -> Result<Effect, String> {
    let one = |k: &str| {
        props
            .get(k)
            .filter(|v| v.len() == 1)
            .and_then(|a| a.first())
    };
    let name = |k: &str| one(k).and_then(E::name);
    let stat = match name("SetCode").as_deref() {
        Some("EFFECT_UPDATE_ATTACK") => Stat::Atk,
        Some("EFFECT_UPDATE_DEFENSE") => Stat::Def,
        Some("EFFECT_UPDATE_LEVEL") => Stat::Level,
        _ => return Err("unsupported continuous effect code".into()),
    };
    let value = match one("SetValue") {
        Some(E::Atom(v)) => v.parse::<i32>().ok(),
        Some(E::Unary(op, x)) if op == "-" => x
            .name()
            .and_then(|n| n.parse::<i32>().ok())
            .and_then(i32::checked_neg),
        _ => None,
    }
    .ok_or("dynamic continuous value")?;
    let single = name("SetType").as_deref() == Some("EFFECT_TYPE_SINGLE");
    for k in props.keys() {
        match k.as_str() {
            "SetType" | "SetCode" | "SetRange" | "SetValue" => {}
            "SetProperty" if single => {}
            "SetTargetRange" | "SetTarget" if !single => {}
            _ => return Err(format!("unmodeled continuous setter {k}")),
        }
    }
    let origin = match (&face, name("SetRange").as_deref()) {
        (Face::Spell, Some("LOCATION_FZONE")) if field_spell && !single => {
            Origin::In(Zone::FieldSpell)
        }
        (Face::Monster, Some("LOCATION_MZONE")) => Origin::Standard,
        _ => return Err("unsupported continuous origin".into()),
    };
    let cards = if single {
        if name("SetProperty").as_deref() != Some("EFFECT_FLAG_SINGLE_RANGE") {
            return Err("missing single range".into());
        }
        Cards::Source
    } else {
        let [own, other] = props
            .get("SetTargetRange")
            .ok_or("missing stat target range")?
            .as_slice()
        else {
            return Err("stat range arity".into());
        };
        let mut zones = Vec::new();
        for (zone, p) in [(own, Player::You), (other, Player::Opponent)] {
            match zone.name().as_deref() {
                Some("LOCATION_MZONE") => zones.push(Cards::Zone(p, Zone::Monster)),
                Some("0") => {}
                _ => return Err("unsupported stat zone".into()),
            }
        }
        let pool = match zones.len() {
            1 => zones.remove(0),
            2 => Cards::Union(zones),
            _ => return Err("empty stat range".into()),
        };
        let mut filter = Filter::Is(Tag::FaceUp);
        if props.contains_key("SetTarget") {
            let Some((helper, [test, bits])) = one("SetTarget").and_then(E::call) else {
                return Err("dynamic continuous filter".into());
            };
            if helper != "aux.TargetBoolFunction" {
                return Err("unknown continuous helper".into());
            }
            filter = Filter::All(vec![
                filter,
                mask(&test.name().ok_or("dynamic stat filter")?, bits)?,
            ]);
        }
        Cards::Filter(Box::new(pool), Box::new(filter))
    };
    Ok(Effect {
        id: EffectId(id),
        face,
        origin,
        damage: DamageWindow::Standard,
        condition: Pred::Always,
        mode: Mode::Continuous,
        limits: vec![],
        body: Step::Do(Box::new(Action::Modify(
            cards,
            stat,
            Change::Add,
            Num::Const(value),
            Duration::WhileActive,
        ))),
    })
}
