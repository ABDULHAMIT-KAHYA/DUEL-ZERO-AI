//! Typed semantics for supported gameplay API calls.
//!
//! Queries return symbolic values.
//! Mutating operations must be lowered into explicit actions.

use super::{
    constants::Constants,
    selectors,
    values::{CompileResult, Value},
};

use crate::duel_effect::{Action, Cards, Cmp, EventRef, Move, Negation, Num, Pick, Pred, Zone};

pub(crate) fn is_supported_api(name: &str) -> bool {
    matches!(
        name,
        "Effect.CreateEffect"
            | "Duel.GetLP"
            | "Duel.IsTurnPlayer"
            | "Duel.GetFieldGroup"
            | "Duel.GetFieldGroupCount"
            | "Duel.GetMatchingGroup"
            | "Duel.IsExistingMatchingCard"
            | "Duel.Draw"
            | "Duel.Damage"
            | "Duel.Recover"
            | "Duel.Destroy"
            | "Duel.Release"
            | "Duel.Remove"
            | "Duel.SendtoHand"
            | "Duel.SendtoGrave"
            | "Duel.ShuffleDeck"
            | "Duel.NegateAttack"
            | "Card.IsMonster"
            | "Card.IsSpell"
            | "Card.IsTrap"
            | "Card.IsFaceup"
            | "Card.IsFacedown"
            | "Card.IsSpellTrap"
            | "aux.TRUE"
    )
}

fn require_arity(name: &str, arguments: &[Value], expected: usize) -> CompileResult<()> {
    if arguments.len() != expected {
        return Err(format!(
            "{name}: expected {expected} arguments, found {}",
            arguments.len()
        ));
    }

    Ok(())
}

fn reason_effect(value: &Value) -> CompileResult<()> {
    if value.as_named()? != "REASON_EFFECT" {
        return Err("unsupported gameplay reason".into());
    }

    Ok(())
}

fn matching_group(arguments: &[Value]) -> CompileResult<Cards> {
    require_arity("Duel.GetMatchingGroup", arguments, 5)?;

    let predicate = match &arguments[0] {
        Value::Nil => None,

        Value::ApiFunction(name) => selectors::builtin_filter(name)?,

        Value::Filter(filter) => Some(filter.clone()),

        _ => {
            return Err("unsupported matching-group predicate".into());
        }
    };

    let player = arguments[1].as_player()?;
    let own = arguments[2].as_flags()?;
    let opposing = arguments[3].as_flags()?;

    let excluded = if arguments[4].is_nil() {
        None
    } else {
        Some(arguments[4].as_cards()?)
    };

    selectors::matching_pool(player, &own, &opposing, predicate, excluded)
}

pub(crate) fn evaluate_api(
    name: &str,
    arguments: &[Value],
    _constants: &Constants,
) -> CompileResult<Value> {
    match name {
        "Duel.GetLP" => {
            require_arity(name, arguments, 1)?;

            Ok(Value::Number(Num::Life(arguments[0].as_player()?)))
        }

        "Duel.IsTurnPlayer" => {
            require_arity(name, arguments, 1)?;

            Ok(Value::Predicate(Pred::IsTurn(arguments[0].as_player()?)))
        }

        "Duel.GetFieldGroup" | "Duel.GetFieldGroupCount" => {
            require_arity(name, arguments, 3)?;

            let pool = selectors::location_pool(
                arguments[0].as_player()?,
                &arguments[1].as_flags()?,
                &arguments[2].as_flags()?,
            )?;

            if name == "Duel.GetFieldGroupCount" {
                Ok(Value::Number(Num::Count(pool)))
            } else {
                Ok(Value::Cards(pool))
            }
        }

        "Duel.GetMatchingGroup" => Ok(Value::Cards(matching_group(arguments)?)),

        "Duel.IsExistingMatchingCard" => {
            require_arity(name, arguments, 6)?;

            let pool = matching_group(&[
                arguments[0].clone(),
                arguments[1].clone(),
                arguments[2].clone(),
                arguments[3].clone(),
                arguments[5].clone(),
            ])?;

            let minimum = arguments[4].as_number()?;

            Ok(Value::Predicate(Pred::Compare(
                Num::Count(pool),
                Cmp::Ge,
                minimum,
            )))
        }

        _ => Err(format!(
            "API requires action lowering or is unsupported: {name}"
        )),
    }
}

pub(crate) fn lower_action(name: &str, arguments: &[Value]) -> CompileResult<Action> {
    match name {
        "Duel.Draw" | "Duel.Damage" | "Duel.Recover" => {
            require_arity(name, arguments, 3)?;

            reason_effect(&arguments[2])?;

            let player = arguments[0].as_player()?;
            let amount = arguments[1].as_number()?;

            if matches!(&amount, Num::Const(n) if *n < 0) {
                return Err("negative gameplay amount".into());
            }

            Ok(match name {
                "Duel.Draw" => Action::Draw(player, amount),

                "Duel.Damage" => Action::Damage(player, amount),

                _ => Action::Recover(player, amount),
            })
        }

        "Duel.Destroy" | "Duel.Release" | "Duel.SendtoGrave" => {
            require_arity(name, arguments, 2)?;

            reason_effect(&arguments[1])?;

            let cards = arguments[0].as_cards()?;

            let movement = match name {
                "Duel.Destroy" => Move::Destroy,
                "Duel.Release" => Move::Tribute,
                _ => Move::SendGrave,
            };

            Ok(Action::Move(Pick::All(cards), movement))
        }

        "Duel.Remove" => {
            require_arity(name, arguments, 3)?;

            reason_effect(&arguments[2])?;

            let movement = match arguments[1].as_named()? {
                "POS_FACEUP" => Move::BanishUp,
                "POS_FACEDOWN" => Move::BanishDown,

                _ => {
                    return Err("unsupported banishment position".into());
                }
            };

            Ok(Action::Move(Pick::All(arguments[0].as_cards()?), movement))
        }

        "Duel.SendtoHand" => {
            require_arity(name, arguments, 3)?;

            reason_effect(&arguments[2])?;

            if !arguments[1].is_nil() {
                return Err("explicit hand recipient unsupported".into());
            }

            Ok(Action::Move(
                Pick::All(arguments[0].as_cards()?),
                Move::ReturnHand,
            ))
        }

        "Duel.ShuffleDeck" => {
            require_arity(name, arguments, 1)?;

            Ok(Action::Shuffle(arguments[0].as_player()?, Zone::Deck))
        }

        "Duel.NegateAttack" => {
            require_arity(name, arguments, 0)?;

            Ok(Action::Negate(EventRef::Current, Negation::Attack))
        }

        _ => Err(format!("unsupported gameplay action: {name}")),
    }
}
