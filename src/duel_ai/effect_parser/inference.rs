//! Autoregressive generation with a schema-derived grammar mask.
//! A syntactically valid candidate may still fail static semantic checks.
use super::{
    bpe::BpeTokenizer, decoder::TreeTokenizer, model::Transformer, validator::validate_output,
    vocabulary::EOS_ID,
};
use crate::duel_effect::{CardId, Tree};

#[derive(Debug)]
pub struct Prediction {
    pub tree: Tree,
    pub token_ids: Vec<u32>,
}

/// Greedy generation. The card ID is supplied externally and forced as a prefix.
/// No access to labels or catalogue effects during prediction.
pub fn generate(
    model: &Transformer,
    input: &BpeTokenizer,
    output: &TreeTokenizer,
    card: CardId,
    text: &str,
    max_tokens: usize,
) -> Result<Prediction, String> {
    if text.trim().is_empty() {
        return Err("empty input description".into());
    }
    if input.vocab_size() != model.config().source_vocab
        || output.vocab_size() != model.config().target_vocab
    {
        return Err("model/tokenizer vocabulary mismatch".into());
    }
    let source = input.encode(text);
    let mut ids = output.card_prefix(card.0)?;
    let budget = max_tokens.min(model.config().max_target_len);
    if ids.len() >= budget {
        return Err("generation budget shorter than card prefix".into());
    }
    let mut cursor = output.cursor()?;
    for &id in &ids[1..] {
        cursor.advance(id)?;
    }
    while ids.len() < budget {
        let logits = model.logits(&source, &ids)?;
        let row = logits.row(logits.rows() - 1);
        let mut best = None;
        for id in cursor.allowed() {
            let score = row[id as usize];
            if score.is_finite() && best.is_none_or(|(_, v)| score > v) {
                best = Some((id, score));
            }
        }
        let Some((next, _)) = best else {
            return Err("no finite, grammatically allowed prediction".into());
        };
        cursor.advance(next)?;
        ids.push(next);
        if next == EOS_ID {
            let tree = validate_output(output, &ids, card)?;
            return Ok(Prediction {
                tree,
                token_ids: ids,
            });
        }
    }
    Err("no complete Effect Tree within generation budget".into())
}
