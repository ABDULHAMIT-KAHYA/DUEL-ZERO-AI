//! Deterministic character-based BPE with pretokenization boundaries.
//! Whitespace is normalized by the baseline tokenizer. Unseen characters use UNK.
use super::{
    tokenizer::Tokenizer,
    vocabulary::{Vocabulary, BOS_ID, EOS_ID, PAD_ID, UNK_ID},
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap};

pub type Pair = (String, String);
/// A protected marker separates pretokenized words and punctuation.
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
fn symbols(word: &str) -> Vec<String> {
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
    /// Fit from scratch. Equal frequencies choose the lexicographically first pair.
    pub fn fit(&mut self, texts: &[&str], max_merges: usize, min_frequency: usize) {
        *self = Self::new();
        let mut alphabet = BTreeSet::new();
        let mut words = BTreeMap::new();
        for text in texts {
            for word in Tokenizer::tokenize(text) {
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
                if count >= min_frequency.max(1) && best.as_ref().is_none_or(|(_, n)| count > *n) {
                    best = Some((pair, count));
                }
            }
            let Some((pair, _)) = best else { break };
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
    pub fn tokenize(&self, text: &str) -> Vec<String> {
        let mut out = Vec::new();
        for word in Tokenizer::tokenize(text) {
            let mut pieces = symbols(&word);
            loop {
                let best = pieces
                    .windows(2)
                    .filter_map(|w| {
                        let p = (w[0].clone(), w[1].clone());
                        self.merge_ranks.get(&p).map(|&rank| (rank, p))
                    })
                    .min_by_key(|(rank, _)| *rank);
                let Some((_, p)) = best else { break };
                pieces = merge_pair(&pieces, &p);
            }
            out.push(WORD_BOUNDARY.to_owned());
            out.extend(pieces);
        }
        out
    }
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids = vec![BOS_ID];
        ids.extend(
            self.tokenize(text)
                .iter()
                .map(|t| self.vocabulary.get_id(t).unwrap_or(UNK_ID)),
        );
        ids.push(EOS_ID);
        ids
    }
    /// Display individual subwords. Original spaces are intentionally not recoverable.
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
        let mut created = BTreeSet::new();
        for t in &state.tokens[5..] {
            if t.chars().count() == 1 {
                created.insert(t.clone());
            }
        }
        let mut merge_ranks = HashMap::new();
        for (rank, pair) in state.merges.iter().enumerate() {
            let result = format!("{}{}", pair.0, pair.1);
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
    fn nonoverlapping_and_checkpoint() {
        let mut b = BpeTokenizer::new();
        b.fit(&["aaaa aaaa"], 2, 1);
        assert_eq!(b.tokenize("aaaa"), [WORD_BOUNDARY, "aaaa"]);
        let restored = BpeTokenizer::from_state(b.state()).unwrap();
        assert_eq!(b.encode("aaaa X"), restored.encode("aaaa X"));
        assert!(b.encode("X").contains(&UNK_ID));
    }
    #[test]
    fn never_merge_across_words() {
        let mut b = BpeTokenizer::new();
        b.fit(&["a b a b"], 10, 1);
        assert!(b.merges().is_empty());
        assert_ne!(b.encode("a b"), b.encode("ab"));
    }
}
