//! Reusable card pools, filters and selection semantics.

use super::values::CompileResult;

use crate::duel_effect::{Cards, Filter, Num, Pick, Player, Tag, Zone};

use std::collections::BTreeSet;

pub(crate) fn zone(name: &str) -> CompileResult<Zone> {
    match name {
        "LOCATION_DECK" => Ok(Zone::Deck),
        "LOCATION_HAND" => Ok(Zone::Hand),
        "LOCATION_EXTRA" => Ok(Zone::Extra),
        "LOCATION_MZONE" => Ok(Zone::Monster),
        "LOCATION_SZONE" => Ok(Zone::Backrow),
        "LOCATION_ONFIELD" => Ok(Zone::Field),
        "LOCATION_GRAVE" => Ok(Zone::Grave),
        "LOCATION_REMOVED" => Ok(Zone::Banished),

        _ => Err(format!("unsupported location constant: {name}")),
    }
}

pub(crate) fn opposite(player: &Player) -> CompileResult<Player> {
    match player {
        Player::You => Ok(Player::Opponent),
        Player::Opponent => Ok(Player::You),

        _ => Err("dynamic opposing player unsupported".into()),
    }
}

pub(crate) fn union(mut groups: Vec<Cards>) -> CompileResult<Cards> {
    match groups.len() {
        0 => Err("empty card pool".into()),
        1 => Ok(groups.remove(0)),
        _ => Ok(Cards::Union(groups)),
    }
}

pub(crate) fn location_pool(
    relative: Player,
    own: &BTreeSet<String>,
    opposing: &BTreeSet<String>,
) -> CompileResult<Cards> {
    let opponent = opposite(&relative)?;

    let mut groups = Vec::new();

    for (player, names) in [(relative, own), (opponent, opposing)] {
        if names.contains("LOCATION_ONFIELD")
            && (names.contains("LOCATION_MZONE") || names.contains("LOCATION_SZONE"))
        {
            return Err("overlapping location masks".into());
        }

        for name in names {
            groups.push(Cards::Zone(player.clone(), zone(name)?));
        }
    }

    union(groups)
}

pub(crate) fn filter(pool: Cards, predicate: Filter) -> Cards {
    Cards::Filter(Box::new(pool), Box::new(predicate))
}

pub(crate) fn exclude(pool: Cards, excluded: Cards) -> Cards {
    Cards::Except(Box::new(pool), Box::new(excluded))
}

pub(crate) fn all_filters(mut filters: Vec<Filter>) -> CompileResult<Filter> {
    match filters.len() {
        0 => Err("empty conjunction".into()),
        1 => Ok(filters.remove(0)),
        _ => Ok(Filter::All(filters)),
    }
}

pub(crate) fn any_filters(mut filters: Vec<Filter>) -> CompileResult<Filter> {
    match filters.len() {
        0 => Err("empty disjunction".into()),
        1 => Ok(filters.remove(0)),
        _ => Ok(Filter::Any(filters)),
    }
}

pub(crate) fn builtin_filter(name: &str) -> CompileResult<Option<Filter>> {
    let result = match name {
        "aux.TRUE" => return Ok(None),

        "Card.IsMonster" => Filter::Is(Tag::Monster),

        "Card.IsSpell" => Filter::Is(Tag::Spell),

        "Card.IsTrap" => Filter::Is(Tag::Trap),

        "Card.IsFaceup" => Filter::Is(Tag::FaceUp),

        "Card.IsFacedown" => Filter::Is(Tag::FaceDown),

        "Card.IsSpellTrap" => Filter::Any(vec![Filter::Is(Tag::Spell), Filter::Is(Tag::Trap)]),

        _ => {
            return Err(format!("unsupported card filter: {name}"));
        }
    };

    Ok(Some(result))
}

pub(crate) fn matching_pool(
    relative: Player,
    own: &BTreeSet<String>,
    opposing: &BTreeSet<String>,
    predicate: Option<Filter>,
    excluded: Option<Cards>,
) -> CompileResult<Cards> {
    let mut pool = location_pool(relative, own, opposing)?;

    if let Some(excluded) = excluded {
        pool = exclude(pool, excluded);
    }

    if let Some(predicate) = predicate {
        pool = filter(pool, predicate);
    }

    Ok(pool)
}

pub(crate) fn choose(
    player: Player,
    pool: Cards,
    minimum: Num,
    maximum: Num,
) -> CompileResult<Pick> {
    match (&minimum, &maximum) {
        (Num::Const(min), Num::Const(max)) => {
            if *min < 0 || *max < *min {
                return Err("invalid selection quantity".into());
            }
        }

        _ => {
            return Err("dynamic selection bounds unsupported".into());
        }
    }

    Ok(Pick::Choose(player, pool, minimum, maximum))
}

pub(crate) fn exact(player: Player, pool: Cards, count: i32) -> CompileResult<Pick> {
    choose(player, pool, Num::Const(count), Num::Const(count))
}
