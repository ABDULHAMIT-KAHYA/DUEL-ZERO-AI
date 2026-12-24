//! Deterministic character-based BPE with protected numerical references.

use super::{
    numeric::{reference_index, reference_token, NumericContext, MAX_NUMERIC_REFS},
    tokenizer::Tokenizer,
    vocabulary::{Vocabulary, BOS_ID, EOS_ID, PAD_ID, UNK_ID},
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap};

pub type Pair = (String, String);

pub const WORD_BOUNDARY: &str = "<word>";

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BpeState {
    pub tokens: Vec<String>,
    pub merges: Vec<Pair>,
}

#[derive(Clone, Debug)]
pub struct BpeTokenizer {
    vocabulary: Vocabulary,
    merges: Vec<Pair>,
    merge_ranks: HashMap<Pair, usize>,
}

impl Default for BpeTokenizer {
    fn default() -> Self {
        Self::new()
    }
}

/// Split text while preserving numerical references as atomic tokens.
fn pretokenize(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut remaining = text;

    while let Some(start) = remaining.find('<') {
        tokens.extend(Tokenizer::tokenize(&remaining[..start]));

        remaining = &remaining[start..];

        if let Some(end) = remaining.find('>') {
            let candidate = &remaining[..=end];

            if reference_index(candidate).is_some() {
                tokens.push(candidate.to_owned());
                remaining = &remaining[end + 1..];
                continue;
            }
        }

        tokens.push("<".to_owned());
        remaining = &remaining[1..];
    }

    tokens.extend(Tokenizer::tokenize(remaining));

    tokens
}

fn symbols(word: &str) -> Vec<String> {
    if reference_index(word).is_some() {
        return vec![word.to_owned()];
    }

    word.chars().map(|c| c.to_string()).collect()
}

fn merge_pair(input: &[String], pair: &Pair) -> Vec<String> {
    let mut out = Vec::new();
    let mut i = 0;

    while i < input.len() {
        if i + 1 < input.len() && input[i] == pair.0 && input[i + 1] == pair.1 {
            out.push(format!("{}{}", pair.0, pair.1));
            i += 2;
        } else {
            out.push(input[i].clone());
            i += 1;
        }
    }

    out
}

impl BpeTokenizer {
    pub fn new() -> Self {
        let mut vocabulary = Vocabulary::with_special_tokens();

        vocabulary.add_token(WORD_BOUNDARY);

        // Reserve stable IDs for every supported numerical reference,
        // including references not observed during training.
        for index in 0..MAX_NUMERIC_REFS {
            vocabulary.add_token(&reference_token(index));
        }

        Self {
            vocabulary,
            merges: vec![],
            merge_ranks: HashMap::new(),
        }
    }

    pub fn count_pairs(words: &BTreeMap<Vec<String>, usize>) -> BTreeMap<Pair, usize> {
        let mut pairs = BTreeMap::new();

        for (pieces, &frequency) in words {
            for window in pieces.windows(2) {
                *pairs
                    .entry((window[0].clone(), window[1].clone()))
                    .or_insert(0) += frequency;
            }
        }

        pairs
    }

    /// Fit from scratch using source-grounded numerical preprocessing.
    pub fn fit(&mut self, texts: &[&str], max_merges: usize, min_frequency: usize) {
        *self = Self::new();

        let mut alphabet: BTreeSet<String> = ('0'..='9').map(|c| c.to_string()).collect();

        let mut words = BTreeMap::new();

        for text in texts {
            let (normalized, _) = NumericContext::extract(text);

            for word in pretokenize(&normalized) {
                let pieces = symbols(&word);

                alphabet.extend(pieces.iter().cloned());

                *words.entry(pieces).or_insert(0) += 1;
            }
        }

        for token in alphabet {
            self.vocabulary.add_token(&token);
        }

        for rank in 0..max_merges {
            let counts = Self::count_pairs(&words);
            let mut best = None;

            for (pair, count) in counts {
                // Numerical references are protected.
                if reference_index(&pair.0).is_some() || reference_index(&pair.1).is_some() {
                    continue;
                }

                // Literal digits remain compositional.
                if pair.0.chars().any(|c| c.is_ascii_digit())
                    || pair.1.chars().any(|c| c.is_ascii_digit())
                {
                    continue;
                }

                if count >= min_frequency.max(1) && best.as_ref().is_none_or(|(_, n)| count > *n) {
                    best = Some((pair, count));
                }
            }

            let Some((pair, _)) = best else {
                break;
            };

            self.vocabulary.add_token(&format!("{}{}", pair.0, pair.1));

            self.merge_ranks.insert(pair.clone(), rank);

            let mut next = BTreeMap::new();

            for (word, freq) in words {
                *next.entry(merge_pair(&word, &pair)).or_insert(0) += freq;
            }

            self.merges.push(pair);
            words = next;
        }
    }

    /// Tokenize text that has already undergone numerical preprocessing.
    pub fn tokenize(&self, text: &str) -> Vec<String> {
        let mut out = Vec::new();

        for word in pretokenize(text) {
            out.push(WORD_BOUNDARY.to_owned());

            if reference_index(&word).is_some() {
                out.push(word);
                continue;
            }

            let mut pieces = symbols(&word);

            loop {
                let best = pieces
                    .windows(2)
                    .filter_map(|w| {
                        let pair = (w[0].clone(), w[1].clone());

                        self.merge_ranks.get(&pair).map(|&rank| (rank, pair))
                    })
                    .min_by_key(|(rank, _)| *rank);

                let Some((_, pair)) = best else {
                    break;
                };

                pieces = merge_pair(&pieces, &pair);
            }

            out.extend(pieces);
        }

        out
    }

    /// Encode preprocessed text without extracting numbers again.
    pub fn encode_preprocessed(&self, text: &str) -> Vec<u32> {
        let mut ids = vec![BOS_ID];

        ids.extend(
            self.tokenize(text)
                .iter()
                .map(|token| self.vocabulary.get_id(token).unwrap_or(UNK_ID)),
        );

        ids.push(EOS_ID);

        ids
    }

    /// Encode a raw description and return its numerical context.
    pub fn encode_with_context(&self, text: &str) -> (Vec<u32>, NumericContext) {
        let (normalized, context) = NumericContext::extract(text);

        let ids = self.encode_preprocessed(&normalized);

        (ids, context)
    }

    /// Encode a raw description.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.encode_with_context(text).0
    }

    /// Display individual subwords.
    pub fn decode_pieces(&self, ids: &[u32]) -> String {
        ids.iter()
            .filter(|&&id| !matches!(id, PAD_ID | BOS_ID | EOS_ID))
            .map(|&id| self.vocabulary.get_token(id).unwrap_or("<unk>"))
            .collect::<Vec<_>>()
            .join(" ")
    }

    pub fn vocab_size(&self) -> usize {
        self.vocabulary.len()
    }

    pub fn merges(&self) -> &[Pair] {
        &self.merges
    }

    pub fn state(&self) -> BpeState {
        BpeState {
            tokens: self.vocabulary.tokens().to_vec(),
            merges: self.merges.clone(),
        }
    }

    pub fn from_state(state: BpeState) -> Result<Self, String> {
        let vocabulary = Vocabulary::from_tokens(&state.tokens)?;

        if state.tokens.get(4).map(String::as_str) != Some(WORD_BOUNDARY) {
            return Err("missing BPE word boundary".into());
        }

        // Reject incompatible pre-numerical-copy checkpoints.
        for index in 0..MAX_NUMERIC_REFS {
            let expected = reference_token(index);

            if state.tokens.get(5 + index).map(String::as_str) != Some(expected.as_str()) {
                return Err("missing or misplaced numerical reference token".into());
            }
        }

        let mut created = BTreeSet::new();

        for token in &state.tokens[5..] {
            if token.chars().count() == 1 || reference_index(token).is_some() {
                created.insert(token.clone());
            }
        }

        let mut merge_ranks = HashMap::new();

        for (rank, pair) in state.merges.iter().enumerate() {
            let result = format!("{}{}", pair.0, pair.1);

            if reference_index(&pair.0).is_some()
                || reference_index(&pair.1).is_some()
                || pair.0.chars().any(|c| c.is_ascii_digit())
                || pair.1.chars().any(|c| c.is_ascii_digit())
            {
                return Err("BPE merge contains protected numerical symbol".into());
            }

            if !created.contains(&pair.0)
                || !created.contains(&pair.1)
                || vocabulary.get_id(&result).is_none()
                || merge_ranks.insert(pair.clone(), rank).is_some()
            {
                return Err("invalid or duplicate BPE merge".into());
            }

            created.insert(result);
        }

        if created.len() != state.tokens.len() - 5 {
            return Err("unreachable BPE token".into());
        }

        Ok(Self {
            vocabulary,
            merges: state.merges,
            merge_ranks,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weighted_counts_and_ties() {
        let mut b = BpeTokenizer::new();

        b.fit(&["cat cat cat cat cat car car car dog dog"], 1, 2);

        assert_eq!(b.merges(), &[("c".into(), "a".into())]);

        assert_eq!(
            b.tokenize("cat car"),
            [WORD_BOUNDARY, "ca", "t", WORD_BOUNDARY, "ca", "r"]
        );
    }

    #[test]
    fn numerical_references_are_atomic() {
        let mut b = BpeTokenizer::new();

        b.fit(&["Gain 1000 LP."], 100, 1);

        assert_eq!(b.tokenize("<num_0>"), [WORD_BOUNDARY, "<num_0>"]);

        assert_eq!(b.tokenize("<num_31>"), [WORD_BOUNDARY, "<num_31>"]);
    }

    #[test]
    fn unseen_amounts_share_source_encoding() {
        let mut b = BpeTokenizer::new();

        b.fit(&["Gain 1000 LP."], 100, 1);

        let (a, context_a) = b.encode_with_context("Gain 1000 LP.");

        let (b_ids, context_b) = b.encode_with_context("Gain 9876 LP.");

        assert_eq!(a, b_ids);

        assert!(!b_ids.contains(&UNK_ID));

        assert_eq!(context_a.values(), &[1000]);
        assert_eq!(context_b.values(), &[9876]);
    }

    #[test]
    fn repeated_values_and_multiple_references() {
        let mut b = BpeTokenizer::new();

        b.fit(&["Pay 800 LP; draw 2 cards, then gain 800 LP."], 100, 1);

        let (ids, context) = b.encode_with_context("Pay 2300 LP; draw 3 cards, then gain 2300 LP.");

        assert_eq!(context.values(), &[2300, 3]);

        let decoded = b.decode_pieces(&ids);

        assert_eq!(decoded.matches("<num_0>").count(), 2);
        assert_eq!(decoded.matches("<num_1>").count(), 1);
    }

    #[test]
    fn checkpoint_preserves_numerical_encoding() {
        let mut b = BpeTokenizer::new();

        b.fit(&["Gain 1000 LP."], 100, 1);

        let restored = BpeTokenizer::from_state(b.state()).unwrap();

        assert_eq!(
            b.encode_with_context("Gain 9876 LP."),
            restored.encode_with_context("Gain 9876 LP.")
        );

        assert_eq!(b.state().tokens, restored.state().tokens);
    }

    #[test]
    fn rejects_incompatible_checkpoint() {
        let b = BpeTokenizer::new();

        let mut state = b.state();

        state.tokens.remove(5);

        assert!(BpeTokenizer::from_state(state).is_err());
    }

    #[test]
    fn never_merge_across_words() {
        let mut b = BpeTokenizer::new();

        b.fit(&["a b a b"], 10, 1);

        assert!(b.merges().is_empty());

        assert_ne!(b.encode("a b"), b.encode("ab"));
    }
}
