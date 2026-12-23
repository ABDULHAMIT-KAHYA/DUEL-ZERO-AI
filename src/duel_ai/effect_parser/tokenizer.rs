//! Baseline word-level tokenizer. Retained for comparison with BPE.
use super::vocabulary::{Vocabulary, BOS_ID, EOS_ID, PAD_ID, UNK_ID};

#[derive(Debug, Clone)]
pub struct Tokenizer {
    vocabulary: Vocabulary,
}
impl Default for Tokenizer {
    fn default() -> Self {
        Self::new()
    }
}
impl Tokenizer {
    pub fn new() -> Self {
        Self {
            vocabulary: Vocabulary::with_special_tokens(),
        }
    }
    pub fn tokenize(text: &str) -> Vec<String> {
        let mut tokens = Vec::new();
        let mut current = String::new();
        for c in text.chars() {
            if c.is_alphanumeric() {
                current.push(c);
            } else {
                if !current.is_empty() {
                    tokens.push(std::mem::take(&mut current));
                }
                if !c.is_whitespace() {
                    tokens.push(c.to_string());
                }
            }
        }
        if !current.is_empty() {
            tokens.push(current);
        }
        tokens
    }
    pub fn fit(&mut self, texts: &[&str]) {
        for text in texts {
            for token in Self::tokenize(text) {
                self.vocabulary.add_token(&token);
            }
        }
    }
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids = vec![BOS_ID];
        for token in Self::tokenize(text) {
            ids.push(self.vocabulary.get_id(&token).unwrap_or(UNK_ID));
        }
        ids.push(EOS_ID);
        ids
    }
    pub fn decode(&self, ids: &[u32]) -> String {
        ids.iter()
            .filter(|&&id| !matches!(id, PAD_ID | BOS_ID | EOS_ID))
            .map(|&id| self.vocabulary.get_token(id).unwrap_or("<unk>"))
            .collect::<Vec<_>>()
            .join(" ")
    }
    pub fn pad(&self, ids: &[u32], length: usize) -> Vec<u32> {
        let mut padded = ids.to_vec();
        if length > padded.len() {
            padded.resize(length, PAD_ID);
        }
        padded
    }
    pub fn vocab_size(&self) -> usize {
        self.vocabulary.len()
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn test_new() {
        assert_eq!(Tokenizer::new().vocab_size(), 4)
    }
    #[test]
    fn test_tokenize() {
        assert_eq!(
            Tokenizer::tokenize("Draw 2 cards."),
            ["Draw", "2", "cards", "."]
        )
    }
    #[test]
    fn test_punctuation() {
        assert_eq!(
            Tokenizer::tokenize("Discard 1 card; draw 2 cards."),
            ["Discard", "1", "card", ";", "draw", "2", "cards", "."]
        )
    }
    #[test]
    fn test_whitespace() {
        assert_eq!(
            Tokenizer::tokenize("Draw   2\tcards\n"),
            ["Draw", "2", "cards"]
        )
    }
    #[test]
    fn test_empty_text() {
        assert!(Tokenizer::tokenize("").is_empty())
    }
    #[test]
    fn test_fit() {
        let mut t = Tokenizer::new();
        t.fit(&["Draw 2 cards.", "Draw 2 cards."]);
        assert_eq!(t.vocab_size(), 8)
    }
    #[test]
    fn test_encode() {
        let mut t = Tokenizer::new();
        t.fit(&["Draw 2 cards."]);
        assert_eq!(t.encode("Draw 2 cards."), [BOS_ID, 4, 5, 6, 7, EOS_ID])
    }
    #[test]
    fn test_unknown_token() {
        assert_eq!(Tokenizer::new().encode("Banish"), [BOS_ID, UNK_ID, EOS_ID])
    }
    #[test]
    fn test_encode_does_not_modify_vocab() {
        let t = Tokenizer::new();
        t.encode("Unknown monster");
        assert_eq!(t.vocab_size(), 4)
    }
    #[test]
    fn test_decode() {
        let mut t = Tokenizer::new();
        t.fit(&["Draw 2 cards."]);
        assert_eq!(t.decode(&t.encode("Draw 2 cards.")), "Draw 2 cards .")
    }
    #[test]
    fn test_decode_special_tokens() {
        assert_eq!(
            Tokenizer::new().decode(&[BOS_ID, UNK_ID, EOS_ID, PAD_ID]),
            "<unk>"
        )
    }
    #[test]
    fn test_decode_invalid_id() {
        assert_eq!(Tokenizer::new().decode(&[u32::MAX]), "<unk>")
    }
    #[test]
    fn test_pad() {
        assert_eq!(Tokenizer::new().pad(&[1, 4, 2], 6), [1, 4, 2, 0, 0, 0])
    }
    #[test]
    fn test_pad_does_not_truncate() {
        assert_eq!(Tokenizer::new().pad(&[1, 4, 5, 2], 2), [1, 4, 5, 2])
    }
    #[test]
    fn test_encode_empty_text() {
        assert_eq!(Tokenizer::new().encode(""), [BOS_ID, EOS_ID])
    }
}
