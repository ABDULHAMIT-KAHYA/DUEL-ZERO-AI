//! Typed symbolic values for the offline semantic compiler.
//!
//! Lua values are kept separate from gameplay values.
//! Unsupported conversions must return errors instead of
//! inventing values or silently discarding semantics.

use crate::duel_effect::{Cards, EffectRef, Filter, Num, Player, Pred};

use std::collections::BTreeSet;

pub(crate) type CompileResult<T> = Result<T, String>;

// ---------------------------------------------------------
// Object identities
// ---------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct EffectHandle(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct FunctionHandle(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct TableHandle(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct BindingHandle(pub u32);

// ---------------------------------------------------------
// Symbolic constants
// ---------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Constant {
    Integer(i64),
    Boolean(bool),
    String(String),
    Named(String),
    Flags(BTreeSet<String>),
}

// ---------------------------------------------------------
// Runtime parameters
// ---------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Parameter {
    Effect,
    Player,
    EventGroup,
    EventPlayer,
    EventValue,
    ReasonEffect,
    Reason,
    ReasonPlayer,
    Check,
    TargetCard,
}

impl Parameter {
    pub(crate) fn from_position(position: usize) -> Option<Self> {
        match position {
            0 => Some(Self::Effect),
            1 => Some(Self::Player),
            2 => Some(Self::EventGroup),
            3 => Some(Self::EventPlayer),
            4 => Some(Self::EventValue),
            5 => Some(Self::ReasonEffect),
            6 => Some(Self::Reason),
            7 => Some(Self::ReasonPlayer),
            8 => Some(Self::Check),
            9 => Some(Self::TargetCard),
            _ => None,
        }
    }

    pub(crate) fn canonical_name(self) -> &'static str {
        match self {
            Self::Effect => "e",
            Self::Player => "tp",
            Self::EventGroup => "eg",
            Self::EventPlayer => "ep",
            Self::EventValue => "ev",
            Self::ReasonEffect => "re",
            Self::Reason => "r",
            Self::ReasonPlayer => "rp",
            Self::Check => "chk",
            Self::TargetCard => "chkc",
        }
    }
}

// ---------------------------------------------------------
// Symbolic values
// ---------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Value {
    Nil,

    Constant(Constant),

    Parameter(Parameter),

    Namespace(String),

    ApiFunction(String),

    Effect(EffectHandle),

    Function(FunctionHandle),

    Table(TableHandle),

    Player(Player),

    Number(Num),

    Cards(Cards),

    Filter(Filter),

    Predicate(Pred),

    EffectReference(EffectRef),

    Multiple(Vec<Value>),
}

impl Value {
    // -----------------------------------------------------
    // Constructors
    // -----------------------------------------------------

    pub(crate) fn integer(value: i64) -> Self {
        Self::Constant(Constant::Integer(value))
    }

    pub(crate) fn boolean(value: bool) -> Self {
        Self::Constant(Constant::Boolean(value))
    }

    pub(crate) fn string(value: impl Into<String>) -> Self {
        Self::Constant(Constant::String(value.into()))
    }

    pub(crate) fn named(value: impl Into<String>) -> Self {
        Self::Constant(Constant::Named(value.into()))
    }

    pub(crate) fn flags(values: BTreeSet<String>) -> Self {
        Self::Constant(Constant::Flags(values))
    }

    // -----------------------------------------------------
    // Diagnostics
    // -----------------------------------------------------

    pub(crate) fn kind(&self) -> &'static str {
        match self {
            Self::Nil => "nil",

            Self::Constant(Constant::Integer(_)) => "integer",
            Self::Constant(Constant::Boolean(_)) => "boolean",
            Self::Constant(Constant::String(_)) => "string",
            Self::Constant(Constant::Named(_)) => "named constant",
            Self::Constant(Constant::Flags(_)) => "flags",

            Self::Parameter(_) => "runtime parameter",
            Self::Namespace(_) => "namespace",
            Self::ApiFunction(_) => "API function",
            Self::Effect(_) => "effect object",
            Self::Function(_) => "function",
            Self::Table(_) => "table",

            Self::Player(_) => "player",
            Self::Number(_) => "gameplay number",
            Self::Cards(_) => "card group",
            Self::Filter(_) => "card filter",
            Self::Predicate(_) => "predicate",
            Self::EffectReference(_) => "effect reference",

            Self::Multiple(_) => "multiple values",
        }
    }

    fn expected(&self, expected: &str) -> String {
        format!("expected {expected}, found {}", self.kind())
    }

    // -----------------------------------------------------
    // Constant extraction
    // -----------------------------------------------------

    pub(crate) fn as_integer(&self) -> CompileResult<i64> {
        match self {
            Self::Constant(Constant::Integer(value)) => Ok(*value),
            Self::Number(Num::Const(value)) => Ok(i64::from(*value)),
            _ => Err(self.expected("integer")),
        }
    }

    pub(crate) fn as_i32(&self) -> CompileResult<i32> {
        i32::try_from(self.as_integer()?).map_err(|_| "integer exceeds i32 range".into())
    }

    pub(crate) fn as_u16(&self) -> CompileResult<u16> {
        u16::try_from(self.as_integer()?).map_err(|_| "integer exceeds u16 range".into())
    }

    pub(crate) fn as_boolean(&self) -> CompileResult<bool> {
        match self {
            Self::Constant(Constant::Boolean(value)) => Ok(*value),
            _ => Err(self.expected("boolean")),
        }
    }

    pub(crate) fn as_string(&self) -> CompileResult<&str> {
        match self {
            Self::Constant(Constant::String(value)) => Ok(value),
            _ => Err(self.expected("string")),
        }
    }

    pub(crate) fn as_named(&self) -> CompileResult<&str> {
        match self {
            Self::Constant(Constant::Named(value)) => Ok(value),
            _ => Err(self.expected("named constant")),
        }
    }

    pub(crate) fn as_flags(&self) -> CompileResult<BTreeSet<String>> {
        match self {
            Self::Constant(Constant::Flags(values)) => Ok(values.clone()),

            Self::Constant(Constant::Named(value)) => Ok(BTreeSet::from([value.clone()])),

            Self::Constant(Constant::Integer(0)) => Ok(BTreeSet::new()),

            _ => Err(self.expected("symbolic flags")),
        }
    }

    // -----------------------------------------------------
    // Object extraction
    // -----------------------------------------------------

    pub(crate) fn as_effect(&self) -> CompileResult<EffectHandle> {
        match self {
            Self::Effect(handle) => Ok(*handle),
            _ => Err(self.expected("effect object")),
        }
    }

    pub(crate) fn as_function(&self) -> CompileResult<FunctionHandle> {
        match self {
            Self::Function(handle) => Ok(*handle),
            _ => Err(self.expected("function")),
        }
    }

    pub(crate) fn as_table(&self) -> CompileResult<TableHandle> {
        match self {
            Self::Table(handle) => Ok(*handle),
            _ => Err(self.expected("table")),
        }
    }

    // -----------------------------------------------------
    // Gameplay extraction
    // -----------------------------------------------------

    pub(crate) fn as_player(&self) -> CompileResult<Player> {
        match self {
            Self::Player(player) => Ok(player.clone()),

            Self::Parameter(Parameter::Player) => Ok(Player::You),

            _ => Err(self.expected("gameplay player")),
        }
    }

    pub(crate) fn as_number(&self) -> CompileResult<Num> {
        match self {
            Self::Number(number) => Ok(number.clone()),

            Self::Constant(Constant::Integer(value)) => {
                let number = i32::try_from(*value).map_err(|_| "gameplay number overflow")?;

                Ok(Num::Const(number))
            }

            _ => Err(self.expected("gameplay number")),
        }
    }

    pub(crate) fn as_cards(&self) -> CompileResult<Cards> {
        match self {
            Self::Cards(cards) => Ok(cards.clone()),
            _ => Err(self.expected("card group")),
        }
    }

    pub(crate) fn as_filter(&self) -> CompileResult<Filter> {
        match self {
            Self::Filter(filter) => Ok(filter.clone()),
            _ => Err(self.expected("card filter")),
        }
    }

    pub(crate) fn as_predicate(&self) -> CompileResult<Pred> {
        match self {
            Self::Predicate(predicate) => Ok(predicate.clone()),

            Self::Constant(Constant::Boolean(true)) => Ok(Pred::Always),

            Self::Constant(Constant::Boolean(false)) => Ok(Pred::Not(Box::new(Pred::Always))),

            _ => Err(self.expected("gameplay predicate")),
        }
    }

    pub(crate) fn as_effect_reference(&self) -> CompileResult<EffectRef> {
        match self {
            Self::EffectReference(reference) => Ok(reference.clone()),

            _ => Err(self.expected("gameplay effect reference")),
        }
    }

    // -----------------------------------------------------
    // Lua value semantics
    // -----------------------------------------------------

    pub(crate) fn is_nil(&self) -> bool {
        matches!(self, Self::Nil)
    }

    pub(crate) fn is_constant(&self) -> bool {
        matches!(self, Self::Nil | Self::Constant(_))
    }

    pub(crate) fn truthiness(&self) -> Option<bool> {
        match self {
            Self::Nil => Some(false),

            Self::Constant(Constant::Boolean(value)) => Some(*value),

            Self::Constant(_) => Some(true),

            Self::Effect(_)
            | Self::Function(_)
            | Self::Table(_)
            | Self::Namespace(_)
            | Self::ApiFunction(_) => Some(true),

            // Lua numbers are truthy, including zero.
            Self::Number(_) | Self::Player(_) => Some(true),

            // Runtime values may require further interpretation.
            Self::Parameter(_)
            | Self::Cards(_)
            | Self::Filter(_)
            | Self::Predicate(_)
            | Self::EffectReference(_)
            | Self::Multiple(_) => None,
        }
    }

    // A Lua expression used in a single-value context
    // contributes its first result, or nil.
    pub(crate) fn into_single(self) -> Self {
        match self {
            Self::Multiple(values) => values.into_iter().next().unwrap_or(Self::Nil),

            value => value,
        }
    }

    pub(crate) fn into_multiple(self) -> Vec<Self> {
        match self {
            Self::Multiple(values) => values,
            value => vec![value],
        }
    }
}

// ---------------------------------------------------------
// Lua assignment semantics
// ---------------------------------------------------------

/// Expand only the final expression in an expression list.
/// Earlier expressions contribute exactly one value.
pub(crate) fn expand_expression_list(expressions: Vec<Value>) -> Vec<Value> {
    let mut output = Vec::new();
    let mut expressions = expressions.into_iter().peekable();

    while let Some(value) = expressions.next() {
        if expressions.peek().is_none() {
            output.extend(value.into_multiple());
        } else {
            output.push(value.into_single());
        }
    }

    output
}

/// Lua fills missing assignment values with nil and
/// discards excess values.
pub(crate) fn assignment_values(expressions: Vec<Value>, count: usize) -> Vec<Value> {
    let mut values = expand_expression_list(expressions);

    values.truncate(count);
    values.resize(count, Value::Nil);

    values
}

// ---------------------------------------------------------
// Inline tests
// ---------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn integer_conversion() {
        assert_eq!(Value::integer(500).as_i32().unwrap(), 500);
        assert!(Value::integer(i64::MAX).as_i32().is_err());
        assert!(Value::integer(-1).as_u16().is_err());
    }

    #[test]
    fn lua_truthiness() {
        assert_eq!(Value::Nil.truthiness(), Some(false));

        assert_eq!(Value::boolean(false).truthiness(), Some(false));

        assert_eq!(Value::integer(0).truthiness(), Some(true));

        assert_eq!(Value::string("").truthiness(), Some(true));
    }

    #[test]
    fn multiple_assignment() {
        let values = assignment_values(
            vec![
                Value::Multiple(vec![Value::integer(1), Value::integer(2)]),
                Value::Multiple(vec![Value::integer(3), Value::integer(4)]),
            ],
            4,
        );

        assert_eq!(
            values,
            vec![
                Value::integer(1),
                Value::integer(3),
                Value::integer(4),
                Value::Nil,
            ]
        );
    }

    #[test]
    fn typed_conversion_rejects_wrong_values() {
        assert!(Value::Nil.as_player().is_err());

        assert!(Value::integer(0).as_player().is_err());

        assert!(Value::boolean(true).as_number().is_err());
    }

    #[test]
    fn object_identity_is_preserved() {
        let value = Value::Effect(EffectHandle(12));
        let alias = value.clone();

        assert_eq!(value.as_effect().unwrap(), alias.as_effect().unwrap());
    }

    #[test]
    fn callback_parameter_mapping() {
        assert_eq!(Parameter::from_position(1), Some(Parameter::Player));

        assert_eq!(Parameter::from_position(8), Some(Parameter::Check));

        assert_eq!(Parameter::from_position(10), None);
    }
}
