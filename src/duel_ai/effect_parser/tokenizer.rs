use super::vocabulary::{Vocabulary, BOS_ID, EOS_ID, PAD_ID, UNK_ID};
pub struct Tokenizer {
    vocabulary: Vocabulary,
}
impl Tokenizer {
    pub fn new() -> Self {
        Self {
            vocabulary: Vocabulary::with_special_tokens(),
        }
    }

    pub fn tokenize(text: &str) -> Vec<String> {
        todo!()
    }

    pub fn fit(&mut self, texts: &[&str]) {
        todo!()
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        todo!()
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        todo!()
    }

    pub fn pad(&self, ids: &[u32], length: usize) -> Vec<u32> {
        todo!()
    }

    pub fn vocab_size(&self) -> usize {
        todo!()
    }
}
