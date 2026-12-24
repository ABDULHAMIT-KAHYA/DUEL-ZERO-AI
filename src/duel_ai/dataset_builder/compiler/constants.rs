//! Constant evaluation for the symbolic Lua compiler.
//!
//! Unknown constants and unsupported arithmetic are rejected.
//! Named flags are combined only when their numeric values
//! or disjointness can be established.

use super::{
    symbols::Symbols,
    values::{CompileResult, Constant, Value},
};

use crate::duel_ai::dataset_builder::lua::Expr;

use std::collections::{BTreeMap, BTreeSet};

// ---------------------------------------------------------
// Limits
// ---------------------------------------------------------

const MAX_CONSTANTS: usize = 65_536;
const MAX_EXPRESSION_DEPTH: usize = 128;
const MAX_STRING_BYTES: usize = 65_536;

// ---------------------------------------------------------
// Constant registry
// ---------------------------------------------------------

#[derive(Clone, Debug, Default)]
pub(crate) struct Constants {
    values: BTreeMap<String, i64>,
    arrays: BTreeMap<String, Vec<i64>>,
}

impl Constants {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn len(&self) -> usize {
        self.values.len() + self.arrays.len()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.values.is_empty() && self.arrays.is_empty()
    }

    pub(crate) fn contains(&self, name: &str) -> bool {
        self.values.contains_key(name) || self.arrays.contains_key(name)
    }

    pub(crate) fn get(&self, name: &str) -> Option<i64> {
        self.values.get(name).copied()
    }

    pub(crate) fn insert(&mut self, name: impl Into<String>, value: i64) -> CompileResult<()> {
        let name = name.into();
        if self.arrays.contains_key(&name) {
            return Err(format!("constant type conflict: {name}"));
        }

        if !valid_constant_name(&name) {
            return Err(format!("invalid constant name: {name}"));
        }

        if let Some(previous) = self.values.get(&name) {
            if *previous == value {
                return Ok(());
            }

            return Err(format!("conflicting constant definition: {name}"));
        }

        if self.len() >= MAX_CONSTANTS {
            return Err("constant registry budget exceeded".into());
        }

        self.values.insert(name, value);

        Ok(())
    }

    pub(crate) fn get_array(&self, name: &str) -> Option<&[i64]> {
        self.arrays.get(name).map(Vec::as_slice)
    }

    pub(crate) fn arrays(&self) -> impl Iterator<Item = (&str, &[i64])> {
        self.arrays
            .iter()
            .map(|(name, values)| (name.as_str(), values.as_slice()))
    }

    pub(crate) fn insert_array(
        &mut self,
        name: impl Into<String>,
        values: Vec<i64>,
    ) -> CompileResult<()> {
        let name = name.into();
        if !valid_constant_name(&name) || self.values.contains_key(&name) {
            return Err(format!("invalid or conflicting array constant: {name}"));
        }
        if values.len() > 4096 {
            return Err("constant array budget exceeded".into());
        }
        if let Some(previous) = self.arrays.get(&name) {
            return if previous == &values {
                Ok(())
            } else {
                Err(format!("conflicting array constant: {name}"))
            };
        }
        if self.len() >= MAX_CONSTANTS {
            return Err("constant registry budget exceeded".into());
        }
        self.arrays.insert(name, values);
        Ok(())
    }

    pub(crate) fn resolve(&self, name: &str) -> CompileResult<Value> {
        if self.values.contains_key(name) {
            // Preserve the original semantic name.
            Ok(Value::named(name))
        } else {
            Err(format!("unknown constant: {name}"))
        }
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = (&str, i64)> {
        self.values
            .iter()
            .map(|(name, value)| (name.as_str(), *value))
    }

    // -----------------------------------------------------
    // Numeric conversion
    // -----------------------------------------------------

    pub(crate) fn numeric(&self, value: &Value) -> CompileResult<i64> {
        match value {
            Value::Constant(Constant::Named(name)) => self
                .get(name)
                .ok_or_else(|| format!("unresolved numeric constant: {name}")),

            Value::Constant(Constant::Flags(names)) => {
                let mut result = 0i64;

                for name in names {
                    let bits = self
                        .get(name)
                        .ok_or_else(|| format!("unresolved flag: {name}"))?;

                    result |= bits;
                }

                Ok(result)
            }

            _ => value.as_integer(),
        }
    }

    // -----------------------------------------------------
    // Flag validation
    // -----------------------------------------------------

    pub(crate) fn validate_flags(&self, names: &BTreeSet<String>) -> CompileResult<()> {
        for name in names {
            if !self.contains(name) {
                return Err(format!("unknown flag constant: {name}"));
            }
        }

        Ok(())
    }

    pub(crate) fn disjoint_flags(&self, names: &BTreeSet<String>) -> CompileResult<bool> {
        let mut accumulated = 0i64;

        for name in names {
            let value = self
                .get(name)
                .ok_or_else(|| format!("unknown flag: {name}"))?;

            if value == 0 || accumulated & value != 0 {
                return Ok(false);
            }

            accumulated |= value;
        }

        Ok(true)
    }

    pub(crate) fn combine_flags(
        &self,
        left: &Value,
        right: &Value,
        addition: bool,
    ) -> CompileResult<Value> {
        let left_names = left.as_flags()?;
        let right_names = right.as_flags()?;

        self.validate_flags(&left_names)?;
        self.validate_flags(&right_names)?;

        if addition && !left_names.is_disjoint(&right_names) {
            return Err("repeated additive flag".into());
        }

        let names = left_names
            .union(&right_names)
            .cloned()
            .collect::<BTreeSet<_>>();

        if addition && !self.disjoint_flags(&names)? {
            return Err("overlapping additive flags".into());
        }

        Ok(Value::flags(names))
    }
}

// ---------------------------------------------------------
// Constant names
// ---------------------------------------------------------

pub(crate) fn valid_constant_name(name: &str) -> bool {
    let mut bytes = name.bytes();

    let Some(first) = bytes.next() else {
        return false;
    };

    if !(first.is_ascii_alphabetic() || first == b'_') {
        return false;
    }

    bytes.all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
}

pub(crate) fn looks_like_constant(name: &str) -> bool {
    !name.is_empty()
        && name.contains('_')
        && name
            .bytes()
            .all(|byte| byte.is_ascii_uppercase() || byte.is_ascii_digit() || byte == b'_')
}

// ---------------------------------------------------------
// Integer literals
// ---------------------------------------------------------

pub(crate) fn parse_integer(text: &str) -> CompileResult<Option<i64>> {
    if let Some(hex) = text.strip_prefix("0x").or_else(|| text.strip_prefix("0X")) {
        if hex.is_empty() || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(format!("unsupported hexadecimal literal: {text}"));
        }

        // Lua hexadecimal integers can represent the full
        // unsigned bit pattern of a signed 64-bit integer.
        let value = u64::from_str_radix(hex, 16)
            .map_err(|_| format!("hexadecimal integer overflow: {text}"))?;

        return Ok(Some(value as i64));
    }

    let digits = text.strip_prefix('-').unwrap_or(text);

    if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) {
        let value = text
            .parse::<i64>()
            .map_err(|_| format!("decimal integer overflow: {text}"))?;

        return Ok(Some(value));
    }

    if text
        .as_bytes()
        .first()
        .is_some_and(|b| b.is_ascii_digit() || *b == b'.')
    {
        return Err(format!("unsupported numeric literal: {text}"));
    }

    Ok(None)
}

// ---------------------------------------------------------
// String literals
// ---------------------------------------------------------

fn parse_long_string(text: &str) -> CompileResult<Option<String>> {
    if !text.starts_with('[') {
        return Ok(None);
    }

    let bytes = text.as_bytes();

    let mut index = 1usize;

    while bytes.get(index) == Some(&b'=') {
        index += 1;
    }

    if bytes.get(index) != Some(&b'[') {
        return Ok(None);
    }

    let equals = index - 1;
    let suffix = format!("]{}]", "=".repeat(equals));

    let start = index + 1;

    if !text.ends_with(&suffix) || text.len() < start + suffix.len() {
        return Err("unterminated long string".into());
    }

    let end = text.len() - suffix.len();

    let mut value = text[start..end]
        .replace("\r\n", "\n")
        .replace("\n\r", "\n")
        .replace('\r', "\n");

    // Lua ignores the first newline immediately following
    // the opening long-string delimiter.
    if value.starts_with('\n') {
        value.remove(0);
    }

    if value.len() > MAX_STRING_BYTES {
        return Err("string literal budget exceeded".into());
    }

    Ok(Some(value))
}

pub(crate) fn parse_string(text: &str) -> CompileResult<Option<String>> {
    if text.starts_with('[') {
        return parse_long_string(text);
    }

    let Some(quote) = text.chars().next() else {
        return Ok(None);
    };

    if quote != '\'' && quote != '"' {
        return Ok(None);
    }

    if text.len() < 2 || !text.ends_with(quote) {
        return Err("unterminated string literal".into());
    }

    let content = &text[1..text.len() - 1];

    let mut chars = content.chars().peekable();
    let mut output = String::new();

    while let Some(ch) = chars.next() {
        if ch != '\\' {
            if ch == '\n' || ch == '\r' || ch == quote {
                return Err("invalid unescaped string character".into());
            }

            output.push(ch);
        } else {
            let escaped = chars.next().ok_or("unterminated string escape")?;

            match escaped {
                'a' => output.push('\x07'),
                'b' => output.push('\x08'),
                'f' => output.push('\x0c'),
                'n' => output.push('\n'),
                'r' => output.push('\r'),
                't' => output.push('\t'),
                'v' => output.push('\x0b'),

                '\\' => output.push('\\'),
                '\'' => output.push('\''),
                '"' => output.push('"'),

                '\n' => {
                    if chars.peek() == Some(&'\r') {
                        chars.next();
                    }

                    output.push('\n');
                }

                '\r' => {
                    if chars.peek() == Some(&'\n') {
                        chars.next();
                    }

                    output.push('\n');
                }

                'z' => {
                    while chars.peek().is_some_and(|c| c.is_ascii_whitespace()) {
                        chars.next();
                    }
                }

                'x' => {
                    let high = chars
                        .next()
                        .and_then(|c| c.to_digit(16))
                        .ok_or("invalid hexadecimal escape")?;

                    let low = chars
                        .next()
                        .and_then(|c| c.to_digit(16))
                        .ok_or("invalid hexadecimal escape")?;

                    let value = high * 16 + low;

                    // Value::String uses UTF-8. Arbitrary Lua
                    // byte strings require a separate value type.
                    if value > 127 {
                        return Err("non-ASCII byte escape unsupported".into());
                    }

                    output.push(value as u8 as char);
                }

                '0'..='9' => {
                    let mut value = escaped.to_digit(10).ok_or("invalid decimal escape")?;

                    for _ in 0..2 {
                        let Some(next) = chars.peek().and_then(|c| c.to_digit(10)) else {
                            break;
                        };

                        chars.next();

                        value = value * 10 + next;
                    }

                    if value > 127 {
                        return Err("non-ASCII byte escape unsupported".into());
                    }

                    output.push(value as u8 as char);
                }

                _ => {
                    return Err(format!("unsupported string escape: \\{escaped}"));
                }
            }
        }

        if output.len() > MAX_STRING_BYTES {
            return Err("string literal budget exceeded".into());
        }
    }

    Ok(Some(output))
}

// ---------------------------------------------------------
// Atom evaluation
// ---------------------------------------------------------

pub(crate) fn evaluate_atom(
    atom: &str,
    symbols: &Symbols,
    constants: &Constants,
) -> CompileResult<Value> {
    match atom {
        "nil" => return Ok(Value::Nil),
        "true" => return Ok(Value::boolean(true)),
        "false" => return Ok(Value::boolean(false)),

        _ => {}
    }

    if let Some(value) = parse_integer(atom)? {
        return Ok(Value::integer(value));
    }

    if let Some(value) = parse_string(atom)? {
        return Ok(Value::string(value));
    }

    // Local bindings take precedence over global constants.
    if symbols.contains(atom) {
        return symbols.get_cloned(atom);
    }

    if constants.contains(atom) {
        return constants.resolve(atom);
    }

    Err(format!("unresolved constant expression: {atom}"))
}

// ---------------------------------------------------------
// Integer arithmetic
// ---------------------------------------------------------

fn floor_div(left: i64, right: i64) -> CompileResult<i64> {
    let quotient = left
        .checked_div(right)
        .ok_or("integer division by zero or overflow")?;

    let remainder = left
        .checked_rem(right)
        .ok_or("integer remainder overflow")?;

    if remainder != 0 && (remainder < 0) != (right < 0) {
        quotient
            .checked_sub(1)
            .ok_or_else(|| "floor division overflow".into())
    } else {
        Ok(quotient)
    }
}

fn floor_mod(left: i64, right: i64) -> CompileResult<i64> {
    if right == 0 {
        return Err("modulo by zero".into());
    }

    if left == i64::MIN && right == -1 {
        return Ok(0);
    }

    let remainder = left
        .checked_rem(right)
        .ok_or("integer remainder overflow")?;

    if remainder != 0 && (remainder < 0) != (right < 0) {
        remainder
            .checked_add(right)
            .ok_or_else(|| "modulo overflow".into())
    } else {
        Ok(remainder)
    }
}

// ---------------------------------------------------------
// Lua bitwise shifts
// ---------------------------------------------------------

fn shift_left(value: i64, amount: i64) -> i64 {
    if amount >= 64 || amount <= -64 {
        return 0;
    }

    if amount < 0 {
        return shift_right(value, -amount);
    }

    ((value as u64) << amount as u32) as i64
}

fn shift_right(value: i64, amount: i64) -> i64 {
    if amount >= 64 || amount <= -64 {
        return 0;
    }

    if amount < 0 {
        return shift_left(value, -amount);
    }

    // Lua right shifts fill with zeros.
    ((value as u64) >> amount as u32) as i64
}

// ---------------------------------------------------------
// Unary operations
// ---------------------------------------------------------

pub(crate) fn unary(operator: &str, value: Value, constants: &Constants) -> CompileResult<Value> {
    match operator {
        "-" => {
            let number = constants.numeric(&value)?;

            let result = number.checked_neg().ok_or("integer negation overflow")?;

            Ok(Value::integer(result))
        }

        "~" => {
            let number = constants.numeric(&value)?;

            Ok(Value::integer(!number))
        }

        "not" => {
            let truth = value.truthiness().ok_or("unresolved symbolic truthiness")?;

            Ok(Value::boolean(!truth))
        }

        "#" => match value {
            Value::Constant(Constant::String(text)) => {
                let length = i64::try_from(text.len()).map_err(|_| "string length overflow")?;

                Ok(Value::integer(length))
            }

            _ => Err(format!("unsupported length operand: {}", value.kind())),
        },

        _ => Err(format!("unsupported unary operator: {operator}")),
    }
}

// ---------------------------------------------------------
// Equality
// ---------------------------------------------------------

fn is_numeric(value: &Value) -> bool {
    matches!(
        value,
        Value::Constant(Constant::Integer(_) | Constant::Named(_) | Constant::Flags(_))
    )
}

pub(crate) fn equal(left: &Value, right: &Value, constants: &Constants) -> CompileResult<bool> {
    if is_numeric(left) && is_numeric(right) {
        return Ok(constants.numeric(left)? == constants.numeric(right)?);
    }

    match (left, right) {
        (Value::Nil, Value::Nil) => Ok(true),

        (Value::Constant(Constant::Boolean(a)), Value::Constant(Constant::Boolean(b))) => {
            Ok(a == b)
        }

        (Value::Constant(Constant::String(a)), Value::Constant(Constant::String(b))) => Ok(a == b),

        (Value::Effect(a), Value::Effect(b)) => Ok(a == b),

        (Value::Function(a), Value::Function(b)) => Ok(a == b),

        (Value::Table(a), Value::Table(b)) => Ok(a == b),

        (Value::Namespace(a), Value::Namespace(b)) => Ok(a == b),

        (Value::ApiFunction(a), Value::ApiFunction(b)) => Ok(a == b),

        _ if known_lua_type(left) && known_lua_type(right) => Ok(false),

        _ => Err("unresolved symbolic equality".into()),
    }
}

fn known_lua_type(value: &Value) -> bool {
    matches!(
        value,
        Value::Nil
            | Value::Constant(_)
            | Value::Effect(_)
            | Value::Function(_)
            | Value::Table(_)
            | Value::Namespace(_)
            | Value::ApiFunction(_)
    )
}

// ---------------------------------------------------------
// Comparisons
// ---------------------------------------------------------

fn compare(
    operator: &str,
    left: &Value,
    right: &Value,
    constants: &Constants,
) -> CompileResult<Value> {
    if operator == "==" || operator == "~=" {
        let result = equal(left, right, constants)?;

        return Ok(Value::boolean(if operator == "==" {
            result
        } else {
            !result
        }));
    }

    let ordering = match (left, right) {
        (Value::Constant(Constant::String(a)), Value::Constant(Constant::String(b))) => {
            a.as_bytes().cmp(b.as_bytes())
        }

        _ => {
            let a = constants.numeric(left)?;
            let b = constants.numeric(right)?;

            a.cmp(&b)
        }
    };

    let result = match operator {
        "<" => ordering.is_lt(),
        "<=" => ordering.is_le(),
        ">" => ordering.is_gt(),
        ">=" => ordering.is_ge(),

        _ => {
            return Err(format!("unsupported comparison: {operator}"));
        }
    };

    Ok(Value::boolean(result))
}

// ---------------------------------------------------------
// String concatenation
// ---------------------------------------------------------

fn concat_operand(value: &Value, constants: &Constants) -> CompileResult<String> {
    match value {
        Value::Constant(Constant::String(text)) => Ok(text.clone()),

        _ if is_numeric(value) => Ok(constants.numeric(value)?.to_string()),

        _ => Err(format!(
            "unsupported concatenation operand: {}",
            value.kind()
        )),
    }
}

fn concatenate(left: &Value, right: &Value, constants: &Constants) -> CompileResult<Value> {
    let mut left = concat_operand(left, constants)?;
    let right = concat_operand(right, constants)?;

    let length = left
        .len()
        .checked_add(right.len())
        .ok_or("string length overflow")?;

    if length > MAX_STRING_BYTES {
        return Err("concatenation budget exceeded".into());
    }

    left.push_str(&right);

    Ok(Value::string(left))
}

// ---------------------------------------------------------
// Binary operations
// ---------------------------------------------------------

fn symbolic_flags(value: &Value) -> bool {
    matches!(
        value,
        Value::Constant(Constant::Named(_) | Constant::Flags(_))
    )
}

pub(crate) fn binary(
    operator: &str,
    left: Value,
    right: Value,
    constants: &Constants,
) -> CompileResult<Value> {
    match operator {
        "==" | "~=" | "<" | "<=" | ">" | ">=" => {
            return compare(operator, &left, &right, constants);
        }

        ".." => {
            return concatenate(&left, &right, constants);
        }

        "and" | "or" => {
            let truth = left.truthiness().ok_or("unresolved logical operand")?;

            return Ok(match operator {
                "and" if truth => right,
                "or" if !truth => right,
                _ => left,
            });
        }

        _ => {}
    }

    // Preserve names for bitwise OR when both operands
    // can be represented as symbolic flag sets.
    if operator == "|"
        && (symbolic_flags(&left) || symbolic_flags(&right))
        && left.as_flags().is_ok()
        && right.as_flags().is_ok()
    {
        return constants.combine_flags(&left, &right, false);
    }

    let a = constants.numeric(&left)?;
    let b = constants.numeric(&right)?;

    let result = match operator {
        "+" => a.checked_add(b).ok_or("integer addition overflow")?,

        "-" => a.checked_sub(b).ok_or("integer subtraction overflow")?,

        "*" => a.checked_mul(b).ok_or("integer multiplication overflow")?,

        "//" => floor_div(a, b)?,

        "%" => floor_mod(a, b)?,

        "|" => a | b,

        "&" => a & b,

        "~" => a ^ b,

        "<<" => shift_left(a, b),

        ">>" => shift_right(a, b),

        // Lua '/' and '^' produce floating-point results.
        // Do not replace them with integer operations.
        "/" | "^" => {
            return Err(format!("floating-point operator unsupported: {operator}"));
        }

        _ => {
            return Err(format!("unsupported binary operator: {operator}"));
        }
    };

    Ok(Value::integer(result))
}

// ---------------------------------------------------------
// Constant expression evaluator
// ---------------------------------------------------------

pub(crate) fn evaluate(
    expression: &Expr,
    symbols: &Symbols,
    constants: &Constants,
) -> CompileResult<Value> {
    evaluate_inner(expression, symbols, constants, 0)
}

fn evaluate_inner(
    expression: &Expr,
    symbols: &Symbols,
    constants: &Constants,
    depth: usize,
) -> CompileResult<Value> {
    if depth >= MAX_EXPRESSION_DEPTH {
        return Err("constant expression depth exceeded".into());
    }

    match expression {
        Expr::Atom(atom) => evaluate_atom(atom, symbols, constants),

        Expr::Unary(operator, operand) => {
            let value = evaluate_inner(operand, symbols, constants, depth + 1)?;

            unary(operator, value.into_single(), constants)
        }

        Expr::Binary(operator, left, right) => {
            let left = evaluate_inner(left, symbols, constants, depth + 1)?.into_single();

            // Preserve Lua short-circuit semantics.
            if operator == "and" || operator == "or" {
                let truth = left.truthiness().ok_or("unresolved logical condition")?;

                if (operator == "and" && !truth) || (operator == "or" && truth) {
                    return Ok(left);
                }
            }

            let right = evaluate_inner(right, symbols, constants, depth + 1)?.into_single();

            binary(operator, left, right, constants)
        }

        Expr::Field(_, _) => Err("field access requires symbolic interpreter".into()),

        Expr::Index(_, _) => Err("table access requires symbolic interpreter".into()),

        Expr::Call(_, _) | Expr::Method(_, _, _) => {
            Err("function call requires symbolic interpreter".into())
        }

        Expr::Table(_) => Err("table construction requires symbolic interpreter".into()),

        Expr::Function(_, _) => Err("closure requires symbolic interpreter".into()),
    }
}

// ---------------------------------------------------------
// Compound flag expressions
// ---------------------------------------------------------

/// Evaluate a flag expression while preserving its names.
///
/// Addition is accepted only when all participating flags
/// are known and their bit patterns are disjoint.

pub(crate) fn evaluate_flags(
    expression: &Expr,
    symbols: &Symbols,
    constants: &Constants,
) -> CompileResult<BTreeSet<String>> {
    fn walk(
        expression: &Expr,
        symbols: &Symbols,
        constants: &Constants,
        depth: usize,
    ) -> CompileResult<Value> {
        if depth >= MAX_EXPRESSION_DEPTH {
            return Err("flag expression depth exceeded".into());
        }

        match expression {
            Expr::Binary(operator, left, right) if operator == "|" || operator == "+" => {
                let left = walk(left, symbols, constants, depth + 1)?;

                let right = walk(right, symbols, constants, depth + 1)?;

                constants.combine_flags(&left, &right, operator == "+")
            }

            _ => {
                let value = evaluate(expression, symbols, constants)?;

                let flags = value.as_flags()?;

                constants.validate_flags(&flags)?;

                Ok(Value::flags(flags))
            }
        }
    }

    walk(expression, symbols, constants, 0)?.as_flags()
}

const MAX_CONSTANT_SOURCE_BYTES: usize = 2 * 1024 * 1024;

impl Constants {
    pub(crate) fn load_file(path: impl AsRef<std::path::Path>) -> CompileResult<Self> {
        let mut constants = Self::new();
        let mut loaded = BTreeSet::new();
        constants.load_source_file(path.as_ref(), &mut loaded, 0)?;
        if constants.is_empty() {
            return Err("constant registry is empty".into());
        }
        Ok(constants)
    }

    fn load_source_file(
        &mut self,
        path: &std::path::Path,
        loaded: &mut BTreeSet<std::path::PathBuf>,
        depth: usize,
    ) -> CompileResult<()> {
        if depth > 8 {
            return Err("constant dependency depth exceeded".into());
        }
        let canonical = std::fs::canonicalize(path)
            .map_err(|error| format!("cannot resolve {}: {error}", path.display()))?;
        if !loaded.insert(canonical.clone()) {
            return Ok(());
        }
        let metadata = std::fs::metadata(&canonical).map_err(|error| error.to_string())?;
        if metadata.len() > MAX_CONSTANT_SOURCE_BYTES as u64 {
            return Err("constant source budget exceeded".into());
        }
        let source = std::fs::read_to_string(&canonical)
            .map_err(|error| format!("cannot read {}: {error}", canonical.display()))?;
        let root = canonical
            .parent()
            .ok_or("constant source has no parent directory")?;
        self.read_definitions(&source, Some(root), loaded, depth)
            .map_err(|error| format!("{}: {error}", canonical.display()))
    }

    pub(crate) fn from_source(source: &str) -> CompileResult<Self> {
        let mut constants = Self::new();
        constants.read_definitions(source, None, &mut BTreeSet::new(), 0)?;
        if constants.is_empty() {
            return Err("constant registry is empty".into());
        }
        Ok(constants)
    }

    fn read_definitions(
        &mut self,
        source: &str,
        root: Option<&std::path::Path>,
        loaded: &mut BTreeSet<std::path::PathBuf>,
        depth: usize,
    ) -> CompileResult<()> {
        use crate::duel_ai::dataset_builder::lua::{self, Stmt};
        if source.len() > MAX_CONSTANT_SOURCE_BYTES {
            return Err("constant source budget exceeded".into());
        }
        let statements = lua::parse(source)?;
        let mut symbols = Symbols::new();
        for (index, statement) in statements.iter().enumerate() {
            match statement {
                Stmt::Assign(local, left, right) => {
                    if let ([Expr::Atom(name)], [Expr::Table(fields)]) =
                        (left.as_slice(), right.as_slice())
                    {
                        if *local || symbols.resolve_local(name).is_some() {
                            return Err("local constant arrays unsupported".into());
                        }
                        let mut values = Vec::with_capacity(fields.len());
                        for (key, expression) in fields {
                            if key.is_some() {
                                return Err("keyed constant arrays unsupported".into());
                            }
                            let value = evaluate(expression, &symbols, self)?;
                            values.push(self.numeric(&value)?);
                        }
                        self.insert_array(name.clone(), values)?;
                        continue;
                    }
                    if left.len() != right.len() {
                        return Err(format!(
                            "constant assignment arity at statement {}",
                            index + 1
                        ));
                    }
                    let mut pending = Vec::new();
                    for (target, expression) in left.iter().zip(right.iter()) {
                        let Expr::Atom(name) = target else {
                            return Err("unsupported constant assignment target".into());
                        };
                        if !valid_constant_name(name) {
                            return Err(format!("invalid constant identifier: {name}"));
                        }
                        let value = evaluate(expression, &symbols, self)
                            .map_err(|error| format!("constant {name}: {error}"))?;
                        pending.push((name.clone(), self.numeric(&value)?));
                    }
                    for (name, number) in pending {
                        if *local {
                            symbols.declare_local(name, Value::integer(number))?;
                        } else if symbols.resolve_local(&name).is_some() {
                            symbols.assign(&name, Value::integer(number))?;
                        } else {
                            self.insert(name, number)?;
                        }
                    }
                }
                Stmt::Call(expression) => {
                    let Expr::Call(function, arguments) = expression else {
                        return Err("unsupported constant source call".into());
                    };
                    if function.name().as_deref() != Some("Duel.LoadScript") {
                        return Err("unsupported constant source function".into());
                    }
                    let [Expr::Atom(argument)] = arguments.as_slice() else {
                        return Err("invalid constant dependency arguments".into());
                    };
                    let filename =
                        parse_string(argument)?.ok_or("dependency must be a string literal")?;
                    if !matches!(
                        filename.as_str(),
                        "card_counter_constants.lua" | "archetype_setcode_constants.lua"
                    ) {
                        return Err(format!("unsupported constant dependency: {filename}"));
                    }
                    let root = root.ok_or("constant dependencies require a source directory")?;
                    self.load_source_file(&root.join(filename), loaded, depth + 1)?;
                }
                _ => return Err(format!("unsupported constant statement {}", index + 1)),
            }
        }
        Ok(())
    }

    pub(crate) fn decode_mask(
        &self,
        mask: i64,
        family: &[&str],
    ) -> CompileResult<BTreeSet<String>> {
        let mut result = BTreeSet::new();
        let mut known = 0i64;
        for name in family {
            let bits = self
                .get(name)
                .ok_or_else(|| format!("unknown mask constant: {name}"))?;
            if (bits as u64).count_ones() != 1 {
                return Err(format!("mask family requires single-bit flags: {name}"));
            }
            if known & bits != 0 {
                return Err(format!("overlapping mask family: {name}"));
            }
            known |= bits;
            if mask & bits != 0 {
                result.insert((*name).to_string());
            }
        }
        let unknown = mask & !known;
        if unknown != 0 {
            return Err(format!("unknown mask bits: {:#x}", unknown as u64));
        }
        Ok(result)
    }

    pub(crate) fn canonical_flags(
        &self,
        value: &Value,
        family: &[&str],
    ) -> CompileResult<BTreeSet<String>> {
        self.decode_mask(self.numeric(value)?, family)
    }
}

// ---------------------------------------------------------
// Inline tests
// ---------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn integer_literals() {
        assert_eq!(parse_integer("500").unwrap(), Some(500));

        assert_eq!(parse_integer("0x100").unwrap(), Some(256));

        assert_eq!(parse_integer("0xffffffffffffffff").unwrap(), Some(-1));

        assert!(parse_integer("1.5").is_err());
    }

    #[test]
    fn checked_arithmetic() {
        let constants = Constants::new();

        let result = binary("+", Value::integer(500), Value::integer(300), &constants).unwrap();

        assert_eq!(result.as_integer().unwrap(), 800);

        assert!(binary("+", Value::integer(i64::MAX), Value::integer(1), &constants,).is_err());
    }

    #[test]
    fn lua_floor_arithmetic() {
        assert_eq!(floor_div(-5, 2).unwrap(), -3);
        assert_eq!(floor_mod(-5, 2).unwrap(), 1);

        assert_eq!(floor_div(5, -2).unwrap(), -3);
        assert_eq!(floor_mod(5, -2).unwrap(), -1);

        assert!(floor_div(1, 0).is_err());
    }

    #[test]
    fn logical_shifts() {
        assert_eq!(shift_left(1, 3), 8);
        assert_eq!(shift_right(8, 3), 1);

        assert_eq!(shift_left(8, -1), 4);
        assert_eq!(shift_right(4, -1), 8);

        assert_eq!(shift_right(-1, 1), i64::MAX);
        assert_eq!(shift_left(1, 64), 0);
    }

    #[test]
    fn compound_flags() {
        let mut constants = Constants::new();

        constants.insert("FLAG_A", 1).unwrap();
        constants.insert("FLAG_B", 2).unwrap();

        let combined = constants
            .combine_flags(&Value::named("FLAG_A"), &Value::named("FLAG_B"), true)
            .unwrap();

        assert_eq!(constants.numeric(&combined).unwrap(), 3);

        assert!(constants
            .combine_flags(&Value::named("FLAG_A"), &Value::named("FLAG_A"), true,)
            .is_err());
    }

    #[test]
    fn short_circuit_skips_unknown_expression() {
        let expression = Expr::Binary(
            "and".into(),
            Box::new(Expr::Atom("false".into())),
            Box::new(Expr::Atom("unknown".into())),
        );

        let result = evaluate(&expression, &Symbols::new(), &Constants::new()).unwrap();

        assert_eq!(result, Value::boolean(false));
    }

    #[test]
    fn local_binding_overrides_constant() {
        let mut constants = Constants::new();
        let mut symbols = Symbols::new();

        constants.insert("FLAG_A", 1).unwrap();

        symbols.declare_local("FLAG_A", Value::integer(20)).unwrap();

        let result = evaluate_atom("FLAG_A", &symbols, &constants).unwrap();

        assert_eq!(result.as_integer().unwrap(), 20);
    }

    #[test]
    fn string_literals() {
        assert_eq!(
            parse_string(r#""hello\nworld""#).unwrap(),
            Some("hello\nworld".into())
        );

        assert_eq!(parse_string("[=[\nhello]=]").unwrap(), Some("hello".into()));
    }

    #[test]
    fn unknown_constants_are_rejected() {
        assert!(evaluate_atom("UNKNOWN_FLAG", &Symbols::new(), &Constants::new(),).is_err());
    }
}

#[cfg(test)]
mod registry_tests {
    use super::*;
    #[test]
    fn load_constant_definitions() {
        let c = Constants::from_source(
            "FLAG_A=0x4\nFLAG_B=0x8\nFLAG_ALL=FLAG_A|FLAG_B\nFLAG_ALIAS=FLAG_ALL\nFLAG_SHIFT=1<<8",
        )
        .unwrap();
        assert_eq!(c.get("FLAG_ALIAS"), Some(12));
        assert_eq!(c.get("FLAG_SHIFT"), Some(256));
    }
    #[test]
    fn decode_compound_mask() {
        let c = Constants::from_source("FLAG_A=4\nFLAG_B=8").unwrap();
        assert_eq!(c.decode_mask(12, &["FLAG_A", "FLAG_B"]).unwrap().len(), 2);
    }
    #[test]
    fn reject_unknown_mask_bits() {
        let c = Constants::from_source("FLAG_A=4").unwrap();
        assert!(c.decode_mask(8, &["FLAG_A"]).is_err());
    }
    #[test]
    fn reject_unknown_constant_dependency() {
        assert!(Constants::from_source("Duel.LoadScript('unknown.lua')").is_err());
    }
    #[test]
    fn load_official_constant_registry() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("src/duel_data/CardScripts-master/constant.lua");
        let c = Constants::load_file(path).expect("official constant registry must load");
        for name in [
            "LOCATION_MZONE",
            "LOCATION_SZONE",
            "EFFECT_TYPE_ACTIVATE",
            "REASON_EFFECT",
        ] {
            assert!(c.get(name).is_some(), "missing {name}");
        }
        assert_eq!(
            c.get_array("CARDS_SANGA_KAZEJIN_SUIJIN"),
            Some(&[25955164, 62340868, 98434877][..])
        );
        assert_eq!(
            c.get_array("CARDS_SPIRIT_MESSAGE"),
            Some(&[31893528, 67287533, 94772232, 30170981][..])
        );
        println!("Loaded {} official constants and arrays", c.len());
    }
    #[test]
    fn constant_array_type_conflict() {
        let mut c = Constants::from_source("CARDS={1,2,3}").unwrap();
        assert_eq!(c.get_array("CARDS"), Some(&[1, 2, 3][..]));
        assert!(c.insert("CARDS", 1).is_err());
        assert!(c.resolve("CARDS").is_err());
    }
}
