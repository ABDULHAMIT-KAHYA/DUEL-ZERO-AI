//! Autoregressive generation with a schema-derived grammar mask.
//! Numerical references are grounded in the input description.
//! A syntactically valid candidate may still fail static semantic checks.

use super::{
    bpe::BpeTokenizer, decoder::TreeTokenizer, model::Transformer,
    validator::validate_output_with_context, vocabulary::EOS_ID,
};

use crate::duel_effect::{CardId, Tree};

#[derive(Debug)]
pub struct Prediction {
    pub tree: Tree,
    pub token_ids: Vec<u32>,
}

/// Greedy generation with source-grounded numerical references.
///
/// The card ID is supplied externally and forced as a prefix.
/// Numerical values are extracted exclusively from the description.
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

    if card.0 == 0 {
        return Err("card ID must be nonzero".into());
    }

    if input.vocab_size() != model.config().source_vocab
        || output.vocab_size() != model.config().target_vocab
    {
        return Err("model/tokenizer vocabulary mismatch".into());
    }

    // Extract numerical values using the same preprocessing
    // employed during dataset encoding.
    let (source, context) = input.encode_with_context(text);

    let mut ids = output.card_prefix(card.0)?;

    let budget = max_tokens.min(model.config().max_target_len);

    if ids.len() >= budget {
        return Err("generation budget shorter than card prefix".into());
    }

    let mut cursor = output.cursor()?;

    // Advance the grammar through the externally supplied prefix.
    for &id in &ids[1..] {
        cursor.advance(id)?;
    }

    let session = model.inference_session(&source)?;

    while ids.len() < budget {
        let logits = session.last_logits(&ids)?;

        let row = logits.row(logits.rows() - 1);

        let mut best = None;

        // Apply both grammar constraints and numerical
        // reference availability constraints.
        for id in cursor.allowed_with_context(&context) {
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
            // Resolve numerical references before validating
            // the final typed Effect Tree.
            let tree = validate_output_with_context(output, &ids, card, &context)?;

            // Return canonical literal tokens so callers can
            // decode the prediction without numerical context.
            let token_ids = output.encode(&tree)?;

            return Ok(Prediction { tree, token_ids });
        }
    }

    Err("no complete Effect Tree within generation budget".into())
}

/// Local model generation uses a fixed catalogue placeholder.
///
/// The actual card ID is restored after numerical resolution
/// and static semantic validation.
pub fn generate_neutral(
    model: &Transformer,
    input: &BpeTokenizer,
    output: &TreeTokenizer,
    card: CardId,
    text: &str,
    max_tokens: usize,
) -> Result<Prediction, String> {
    if card.0 == 0 {
        return Err("card ID must be nonzero".into());
    }

    let mut prediction = generate(model, input, output, CardId(1), text, max_tokens)?;

    prediction.tree.card = card;

    // Restore the real catalogue ID and return a canonical,
    // independently decodable token sequence.
    prediction.token_ids = output.encode(&prediction.tree)?;

    Ok(prediction)
}
