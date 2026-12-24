//! Lower symbolic values into typed gameplay expressions.
//!
//! Provides constant-aware expression lowering,
//! runtime predicates and registered effect inspection.
//!
//! Unsupported semantics must be rejected explicitly.

use super::{
    callbacks::{Callback, Functions},
    constants::Constants,
    effects::EffectObject,
    values::{CompileResult, Constant, Value},
};

use crate::duel_effect::{Action, Block, Cards, Cmp, Filter, Num, Op, Player, Pred, Step};

use std::collections::BTreeSet;

// ---------------------------------------------------------
// Basic tree construction
// ---------------------------------------------------------

pub(crate) fn action(action: Action) -> Step {
    Step::Do(Box::new(action))
}

pub(crate) fn block(step: Step) -> Block {
    Block::Scope(Box::new(step))
}

// ---------------------------------------------------------
// Typed value conversion
// ---------------------------------------------------------

pub(crate) fn number(value: &Value) -> CompileResult<Num> {
    value.as_number()
}

pub(crate) fn resolved_number(value: &Value, constants: &Constants) -> CompileResult<Num> {
    match value {
        Value::Constant(Constant::Integer(_) | Constant::Named(_) | Constant::Flags(_)) => {
            let number = constants.numeric(value)?;

            let number = i32::try_from(number).map_err(|_| "gameplay number exceeds i32 range")?;

            Ok(Num::Const(number))
        }

        _ => value.as_number(),
    }
}

pub(crate) fn integer(value: &Value, constants: &Constants) -> CompileResult<i64> {
    constants.numeric(value)
}

pub(crate) fn player(value: &Value) -> CompileResult<Player> {
    value.as_player()
}

pub(crate) fn cards(value: &Value) -> CompileResult<Cards> {
    value.as_cards()
}

pub(crate) fn filter(value: &Value) -> CompileResult<Filter> {
    value.as_filter()
}

pub(crate) fn predicate(value: &Value) -> CompileResult<Pred> {
    value.as_predicate()
}

pub(crate) fn flags(
    value: &Value,
    constants: &Constants,
    family: &[&str],
) -> CompileResult<BTreeSet<String>> {
    constants.canonical_flags(value, family)
}

// ---------------------------------------------------------
// Comparisons
// ---------------------------------------------------------

fn comparison_operator(operator: &str) -> CompileResult<Cmp> {
    match operator {
        "==" => Ok(Cmp::Eq),
        "~=" => Ok(Cmp::Ne),
        "<" => Ok(Cmp::Lt),
        "<=" => Ok(Cmp::Le),
        ">" => Ok(Cmp::Gt),
        ">=" => Ok(Cmp::Ge),

        _ => Err(format!("unsupported comparison: {operator}")),
    }
}

pub(crate) fn comparison(operator: &str, left: &Value, right: &Value) -> CompileResult<Value> {
    Ok(Value::Predicate(Pred::Compare(
        left.as_number()?,
        comparison_operator(operator)?,
        right.as_number()?,
    )))
}

pub(crate) fn resolved_comparison(
    operator: &str,
    left: &Value,
    right: &Value,
    constants: &Constants,
) -> CompileResult<Value> {
    Ok(Value::Predicate(Pred::Compare(
        resolved_number(left, constants)?,
        comparison_operator(operator)?,
        resolved_number(right, constants)?,
    )))
}

// ---------------------------------------------------------
// Gameplay arithmetic
// ---------------------------------------------------------

fn arithmetic_operator(operator: &str) -> CompileResult<Op> {
    match operator {
        "+" => Ok(Op::Add),
        "-" => Ok(Op::Sub),
        "*" => Ok(Op::Mul),
        "//" => Ok(Op::FloorDiv),

        _ => Err(format!("unsupported gameplay arithmetic: {operator}")),
    }
}

fn arithmetic_numbers(operator: &str, left: Num, right: Num) -> CompileResult<Value> {
    let operation = arithmetic_operator(operator)?;

    if operator == "//" && !matches!(&right, Num::Const(n) if *n > 0) {
        return Err("unproven gameplay divisor".into());
    }

    // Fold known constants using checked arithmetic.

    if let (Num::Const(a), Num::Const(b)) = (&left, &right) {
        let result = match operator {
            "+" => a.checked_add(*b),
            "-" => a.checked_sub(*b),
            "*" => a.checked_mul(*b),
            "//" => a.checked_div_euclid(*b),

            _ => None,
        }
        .ok_or("gameplay arithmetic overflow")?;

        return Ok(Value::Number(Num::Const(result)));
    }

    Ok(Value::Number(Num::Math(
        operation,
        Box::new(left),
        Box::new(right),
    )))
}

pub(crate) fn arithmetic(operator: &str, left: &Value, right: &Value) -> CompileResult<Value> {
    arithmetic_numbers(operator, left.as_number()?, right.as_number()?)
}

pub(crate) fn resolved_arithmetic(
    operator: &str,
    left: &Value,
    right: &Value,
    constants: &Constants,
) -> CompileResult<Value> {
    arithmetic_numbers(
        operator,
        resolved_number(left, constants)?,
        resolved_number(right, constants)?,
    )
}

// ---------------------------------------------------------
// Logical predicates
// ---------------------------------------------------------

pub(crate) fn logical(operator: &str, left: &Value, right: &Value) -> CompileResult<Value> {
    let left = left.as_predicate()?;
    let right = right.as_predicate()?;

    let predicate = match operator {
        "and" => Pred::All(vec![left, right]),
        "or" => Pred::Any(vec![left, right]),

        _ => {
            return Err(format!("unsupported logical operator: {operator}"));
        }
    };

    Ok(Value::Predicate(predicate))
}

pub(crate) fn negate(value: &Value) -> CompileResult<Value> {
    Ok(Value::Predicate(Pred::Not(Box::new(value.as_predicate()?))))
}

pub(crate) fn all(values: &[Value]) -> CompileResult<Pred> {
    let predicates = values
        .iter()
        .map(Value::as_predicate)
        .collect::<CompileResult<Vec<_>>>()?;

    match predicates.len() {
        0 => Ok(Pred::Always),

        1 => Ok(predicates.into_iter().next().unwrap()),

        _ => Ok(Pred::All(predicates)),
    }
}

pub(crate) fn any(values: &[Value]) -> CompileResult<Pred> {
    let predicates = values
        .iter()
        .map(Value::as_predicate)
        .collect::<CompileResult<Vec<_>>>()?;

    match predicates.len() {
        0 => Ok(Pred::Not(Box::new(Pred::Always))),

        1 => Ok(predicates.into_iter().next().unwrap()),

        _ => Ok(Pred::Any(predicates)),
    }
}

// ---------------------------------------------------------
// Runtime expression lowering
// ---------------------------------------------------------

fn runtime_number(value: &Value) -> bool {
    matches!(value, Value::Number(_))
}

fn runtime_predicate(value: &Value) -> bool {
    matches!(value, Value::Predicate(_))
}

/// Lower already-evaluated, side-effect-free operands.
///
/// The caller must preserve Lua evaluation order and
/// short-circuit behavior before invoking this function.

pub(crate) fn binary_expression(
    operator: &str,
    left: Value,
    right: Value,
    constants: &Constants,
) -> CompileResult<Value> {
    if matches!(operator, "and" | "or") && (runtime_predicate(&left) || runtime_predicate(&right)) {
        return logical(operator, &left, &right);
    }

    if runtime_number(&left) || runtime_number(&right) {
        return match operator {
            "==" | "~=" | "<" | "<=" | ">" | ">=" => {
                resolved_comparison(operator, &left, &right, constants)
            }

            "+" | "-" | "*" | "//" => resolved_arithmetic(operator, &left, &right, constants),

            _ => Err(format!("unsupported runtime operator: {operator}")),
        };
    }

    super::constants::binary(operator, left, right, constants)
}

pub(crate) fn unary_expression(
    operator: &str,
    value: Value,
    constants: &Constants,
) -> CompileResult<Value> {
    match operator {
        "not" if runtime_predicate(&value) => negate(&value),

        "-" if runtime_number(&value) => arithmetic_numbers("-", Num::Const(0), value.as_number()?),

        _ => super::constants::unary(operator, value, constants),
    }
}

// ---------------------------------------------------------
// Conditional execution
// ---------------------------------------------------------

pub(crate) fn conditional(condition: Value, yes: Step, no: Option<Step>) -> CompileResult<Step> {
    let no = no.unwrap_or(Step::Pass);

    if let Some(truth) = condition.truthiness() {
        return Ok(if truth { yes } else { no });
    }

    Ok(Step::If(condition.as_predicate()?, block(yes), block(no)))
}

// ---------------------------------------------------------
// Gameplay actions
// ---------------------------------------------------------

pub(crate) fn gameplay_action(name: &str, arguments: &[Value]) -> CompileResult<Step> {
    Ok(action(super::gameplay::lower_action(name, arguments)?))
}

// ---------------------------------------------------------
// Registered effect inspection
// ---------------------------------------------------------

pub(crate) struct EffectProperties<'a> {
    object: &'a EffectObject,
    constants: &'a Constants,
    functions: &'a Functions,
}

impl<'a> EffectProperties<'a> {
    pub(crate) fn new(
        object: &'a EffectObject,
        constants: &'a Constants,
        functions: &'a Functions,
    ) -> CompileResult<Self> {
        if !object.registered {
            return Err("cannot lower unregistered effect".into());
        }

        object.require_single("SetType")?;

        Ok(Self {
            object,
            constants,
            functions,
        })
    }

    pub(crate) fn source(&self) -> CompileResult<Cards> {
        self.object.source.as_cards()
    }

    pub(crate) fn property(&self, name: &str) -> Option<&[Value]> {
        self.object.property(name)
    }

    pub(crate) fn require_property(&self, name: &str) -> CompileResult<&[Value]> {
        self.object.require_property(name)
    }

    pub(crate) fn has(&self, name: &str) -> bool {
        self.object.has_property(name)
    }

    pub(crate) fn number(&self, name: &str) -> CompileResult<Option<Num>> {
        self.object
            .single_property(name)?
            .map(|value| resolved_number(value, self.constants))
            .transpose()
    }

    pub(crate) fn integer(&self, name: &str) -> CompileResult<Option<i64>> {
        self.object
            .single_property(name)?
            .map(|value| self.constants.numeric(value))
            .transpose()
    }

    pub(crate) fn require_integer(&self, name: &str) -> CompileResult<i64> {
        self.integer(name)?
            .ok_or_else(|| format!("missing integer property: {name}"))
    }

    pub(crate) fn flags(&self, name: &str, family: &[&str]) -> CompileResult<BTreeSet<String>> {
        match self.object.single_property(name)? {
            None => Ok(BTreeSet::new()),

            Some(value) => self.constants.canonical_flags(value, family),
        }
    }

    pub(crate) fn require_flags(
        &self,
        name: &str,
        family: &[&str],
    ) -> CompileResult<BTreeSet<String>> {
        let value = self.object.require_single(name)?;

        self.constants.canonical_flags(value, family)
    }

    pub(crate) fn callback(&self, name: &str) -> CompileResult<Option<Callback>> {
        self.object.resolve_callback(name, self.functions)
    }

    pub(crate) fn require_callback(&self, name: &str) -> CompileResult<Callback> {
        self.callback(name)?
            .ok_or_else(|| format!("missing callback: {name}"))
    }

    pub(crate) fn require_supported(&self, supported: &[&str]) -> CompileResult<()> {
        self.object.require_supported_properties(supported)
    }
}

// ---------------------------------------------------------
// Inline tests
// ---------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    use crate::duel_effect::Player;

    #[test]
    fn resolves_named_gameplay_number() {
        let mut constants = Constants::new();

        constants.insert("AMOUNT", 500).unwrap();

        let result = resolved_number(&Value::named("AMOUNT"), &constants).unwrap();

        assert_eq!(result, Num::Const(500));
    }

    #[test]
    fn lowers_runtime_life_comparison() {
        let constants = Constants::new();

        let left = Value::Number(Num::Life(Player::You));

        let right = Value::integer(2000);

        let result = binary_expression(">=", left, right, &constants).unwrap();

        assert_eq!(
            result,
            Value::Predicate(Pred::Compare(
                Num::Life(Player::You),
                Cmp::Ge,
                Num::Const(2000),
            ))
        );
    }

    #[test]
    fn folds_checked_arithmetic() {
        let result = arithmetic("+", &Value::integer(500), &Value::integer(1000)).unwrap();

        assert_eq!(result, Value::Number(Num::Const(1500)));
    }

    #[test]
    fn rejects_unproven_divisor() {
        let result = arithmetic(
            "//",
            &Value::integer(1000),
            &Value::Number(Num::Life(Player::You)),
        );

        assert!(result.is_err());
    }

    #[test]
    fn rejects_number_overflow() {
        let constants = Constants::new();

        let result = resolved_number(&Value::integer(i64::MAX), &constants);

        assert!(result.is_err());
    }
}
