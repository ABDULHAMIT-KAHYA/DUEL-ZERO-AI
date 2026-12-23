//! Final validation is deliberately stricter than the incremental syntax mask.
use super::decoder::TreeTokenizer;
use crate::duel_effect::{CardId, Tree};

pub fn validate_output(
    codec: &TreeTokenizer,
    ids: &[u32],
    expected_card: CardId,
) -> Result<Tree, String> {
    let tree = codec.decode(ids)?;
    if tree.card != expected_card {
        return Err("generated card ID differs from requested ID".into());
    }
    // Tree::decode already runs the AST's static checks.
    Ok(tree)
}
