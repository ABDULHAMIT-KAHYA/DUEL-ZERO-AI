//! Final validation is deliberately stricter than the incremental syntax mask.
//! Numerical references are resolved before static semantic validation.

use super::{decoder::TreeTokenizer, numeric::NumericContext};

use crate::duel_effect::{CardId, Tree};

/// Verify that the generated tree belongs to the requested card.
fn validate_card(tree: Tree, expected_card: CardId) -> Result<Tree, String> {
    if tree.card != expected_card {
        return Err("generated card ID differs from requested ID".into());
    }

    Ok(tree)
}

/// Validate a canonical literal token sequence.
///
/// Preserves the original validation interface.
pub fn validate_output(
    codec: &TreeTokenizer,
    ids: &[u32],
    expected_card: CardId,
) -> Result<Tree, String> {
    let tree = codec.decode(ids)?;

    // Tree::decode already runs the AST's static checks.
    validate_card(tree, expected_card)
}

/// Validate a token sequence containing numerical references.
///
/// References must exist in the supplied source context.
/// The resolved tree must pass all existing static checks.
pub fn validate_output_with_context(
    codec: &TreeTokenizer,
    ids: &[u32],
    expected_card: CardId,
    context: &NumericContext,
) -> Result<Tree, String> {
    let tree = codec.decode_with_context(ids, context)?;

    validate_card(tree, expected_card)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_expected_card_identity() {
        let codec = TreeTokenizer::new().unwrap();

        let tree = Tree::new(CardId(123), vec![]);

        let ids = codec.encode(&tree).unwrap();

        assert!(validate_output(&codec, &ids, CardId(123)).is_ok());

        assert!(validate_output(&codec, &ids, CardId(456)).is_err());

        let (_, context) = NumericContext::extract("Draw 2 cards.");

        assert!(validate_output_with_context(&codec, &ids, CardId(123), &context,).is_ok());

        assert!(validate_output_with_context(&codec, &ids, CardId(456), &context,).is_err());
    }
}
