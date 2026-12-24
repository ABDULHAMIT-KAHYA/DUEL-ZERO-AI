//! Source-grounded numerical references shared by training and inference.
//! Numerical values remain outside the neural vocabulary.
//!
//! Supports direct copying and signed numerical transformation.

pub const MAX_NUMERIC_REFS: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReferenceKind {
    Direct,
    Negated,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NumericReference {
    pub index: usize,
    pub kind: ReferenceKind,
}

pub fn reference_token(index: usize) -> String {
    format!("<num_{index}>")
}

pub fn negated_reference_token(index: usize) -> String {
    format!("<neg_num_{index}>")
}

/// Parse both direct and negated numerical references.
pub fn parse_reference(token: &str) -> Option<NumericReference> {
    let (suffix, kind) = if let Some(suffix) = token.strip_prefix("<num_") {
        (suffix, ReferenceKind::Direct)
    } else if let Some(suffix) = token.strip_prefix("<neg_num_") {
        (suffix, ReferenceKind::Negated)
    } else {
        return None;
    };

    let index = suffix.strip_suffix('>')?.parse::<usize>().ok()?;

    if index >= MAX_NUMERIC_REFS {
        return None;
    }

    let canonical = match kind {
        ReferenceKind::Direct => reference_token(index),
        ReferenceKind::Negated => negated_reference_token(index),
    };

    if canonical != token {
        return None;
    }

    Some(NumericReference { index, kind })
}

/// Return the source index of either reference operation.
pub fn reference_index(token: &str) -> Option<usize> {
    parse_reference(token).map(|reference| reference.index)
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NumericContext {
    values: Vec<i32>,
}

impl NumericContext {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.values.len()
    }

    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    pub fn values(&self) -> &[i32] {
        &self.values
    }

    pub fn value(&self, index: usize) -> Option<i32> {
        self.values.get(index).copied()
    }

    pub fn index_of(&self, value: i32) -> Option<usize> {
        self.values.iter().position(|&v| v == value)
    }

    pub fn contains(&self, index: usize) -> bool {
        index < self.values.len()
    }

    fn register(&mut self, value: i32) -> Option<usize> {
        if let Some(index) = self.index_of(value) {
            return Some(index);
        }

        if self.values.len() >= MAX_NUMERIC_REFS {
            return None;
        }

        let index = self.values.len();

        self.values.push(value);

        Some(index)
    }

    /// Prefer exact copying.
    ///
    /// If the requested value is not present directly,
    /// attempt to obtain it by negating a source value.
    pub fn token_for(&self, value: i32) -> Option<String> {
        if let Some(index) = self.index_of(value) {
            return Some(reference_token(index));
        }

        let opposite = value.checked_neg()?;

        self.index_of(opposite).map(negated_reference_token)
    }

    /// Check whether a reference is available and safe
    /// to resolve within the current source context.
    pub fn can_resolve(&self, token: &str) -> bool {
        self.resolve(token).is_ok()
    }

    /// Resolve direct or negated numerical references.
    ///
    /// Checked arithmetic prevents signed integer overflow.
    pub fn resolve(&self, token: &str) -> Result<i32, String> {
        let reference = parse_reference(token)
            .ok_or_else(|| format!("invalid numerical reference {token:?}"))?;

        let value = self
            .value(reference.index)
            .ok_or_else(|| format!("unavailable numerical reference {token:?}"))?;

        match reference.kind {
            ReferenceKind::Direct => Ok(value),

            ReferenceKind::Negated => value
                .checked_neg()
                .ok_or_else(|| format!("numerical reference overflow {token:?}")),
        }
    }

    /// Extract standalone decimal integers and replace them
    /// with direct source references.
    ///
    /// Repeated values share the same reference.
    /// Embedded identifiers such as "A123" remain unchanged.
    /// Unsupported or excessive values remain literal.
    ///
    /// Source values retain their original signs.
    /// Negated references are selected during target encoding
    /// and autoregressive generation.
    pub fn extract(text: &str) -> (String, Self) {
        let mut context = Self::new();

        let mut output = String::with_capacity(text.len());

        let chars: Vec<char> = text.chars().collect();

        let mut i = 0;

        while i < chars.len() {
            let c = chars[i];

            let left_boundary = i == 0 || (!chars[i - 1].is_alphanumeric() && chars[i - 1] != '_');

            let negative = c == '-' && i + 1 < chars.len() && chars[i + 1].is_ascii_digit();

            if left_boundary && (c.is_ascii_digit() || negative) {
                let start = i;

                let mut end = i + usize::from(negative);

                while end < chars.len() && chars[end].is_ascii_digit() {
                    end += 1;
                }

                let right_boundary =
                    end == chars.len() || (!chars[end].is_alphanumeric() && chars[end] != '_');

                // Do not interpret part of a decimal or
                // grouped number as an independent integer.
                let grouped_left = start >= 2
                    && matches!(chars[start - 1], '.' | ',')
                    && chars[start - 2].is_ascii_digit();

                let grouped_right = end + 1 < chars.len()
                    && matches!(chars[end], '.' | ',')
                    && chars[end + 1].is_ascii_digit();

                let literal: String = chars[start..end].iter().collect();

                if right_boundary && !grouped_left && !grouped_right {
                    if let Ok(value) = literal.parse::<i32>() {
                        if let Some(index) = context.register(value) {
                            output.push_str(&reference_token(index));

                            i = end;
                            continue;
                        }
                    }
                }

                output.push_str(&literal);

                i = end;
                continue;
            }

            output.push(c);

            i += 1;
        }

        (output, context)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_and_resolves_exact_values() {
        let (text, context) =
            NumericContext::extract("Pay 2300 LP; draw 2 cards, then gain 9876 LP.");

        assert_eq!(
            text,
            "Pay <num_0> LP; draw <num_1> cards, then gain <num_2> LP."
        );

        assert_eq!(context.values(), &[2300, 2, 9876]);

        assert_eq!(context.resolve("<num_0>").unwrap(), 2300);

        assert_eq!(context.resolve("<num_1>").unwrap(), 2);

        assert_eq!(context.resolve("<num_2>").unwrap(), 9876);
    }

    #[test]
    fn repeated_values_share_references() {
        let (text, context) = NumericContext::extract("Pay 800 LP; gain 800 LP.");

        assert_eq!(text, "Pay <num_0> LP; gain <num_0> LP.");

        assert_eq!(context.values(), &[800]);

        assert_eq!(context.token_for(800), Some("<num_0>".to_owned()));
    }

    #[test]
    fn preserves_identifiers_and_unsupported_numbers() {
        let (text, context) = NumericContext::extract("A123 123B 1.5 2,300 2147483648 -500");

        assert_eq!(text, "A123 123B 1.5 2,300 2147483648 <num_0>");

        assert_eq!(context.values(), &[-500]);
    }

    #[test]
    fn rejects_invalid_and_unavailable_references() {
        let (_, context) = NumericContext::extract("Draw 2 cards.");

        for token in [
            "<num_1>",
            "<num_32>",
            "<num_00>",
            "<num_x>",
            "<neg_num_1>",
            "<neg_num_32>",
            "<neg_num_00>",
            "<neg_num_x>",
            "100",
        ] {
            assert!(context.resolve(token).is_err());
            assert!(!context.can_resolve(token));
        }
    }

    #[test]
    fn reference_capacity_is_bounded() {
        let input = (0..MAX_NUMERIC_REFS + 1)
            .map(|n| n.to_string())
            .collect::<Vec<_>>()
            .join(" ");

        let (text, context) = NumericContext::extract(&input);

        assert_eq!(context.len(), MAX_NUMERIC_REFS);

        assert!(text.contains("<num_31>"));
        assert!(text.ends_with(" 32"));
        assert!(!text.contains("<num_32>"));
    }

    #[test]
    fn signed_copy_preserves_unseen_amounts() {
        for amount in [600, 1750, 9876, i32::MAX] {
            let text = format!("Target 3 monsters; they lose {amount} ATK.");

            let (normalized, context) = NumericContext::extract(&text);

            assert_eq!(
                normalized,
                "Target <num_0> monsters; they lose <num_1> ATK."
            );

            assert_eq!(context.token_for(-amount), Some("<neg_num_1>".to_owned()));

            assert_eq!(context.resolve("<neg_num_1>").unwrap(), -amount);

            assert_eq!(context.resolve("<num_1>").unwrap(), amount);
        }
    }

    #[test]
    fn direct_copy_takes_priority() {
        let (_, context) = NumericContext::extract("600 -600 0");

        assert_eq!(context.token_for(600), Some("<num_0>".to_owned()));

        assert_eq!(context.token_for(-600), Some("<num_1>".to_owned()));

        assert_eq!(context.token_for(0), Some("<num_2>".to_owned()));
    }

    #[test]
    fn negation_handles_negative_sources_and_overflow() {
        let (_, context) = NumericContext::extract("-600 -2147483648");

        assert_eq!(context.resolve("<neg_num_0>").unwrap(), 600);

        assert_eq!(context.token_for(600), Some("<neg_num_0>".to_owned()));

        assert_eq!(context.resolve("<num_1>").unwrap(), i32::MIN);

        assert!(context.resolve("<neg_num_1>").is_err());

        assert!(!context.can_resolve("<neg_num_1>"));
    }
}
