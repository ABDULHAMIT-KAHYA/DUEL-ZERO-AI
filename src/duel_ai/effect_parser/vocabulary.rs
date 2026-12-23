use std::collections::HashMap;
pub const PAD_ID: u32 = 0;
pub const BOS_ID: u32 = 1;
pub const EOS_ID: u32 = 2;
pub const UNK_ID: u32 = 3;
#[derive(Debug, Clone)]
pub struct Vocabulary {
    token_to_id: HashMap<String, u32>,
    id_to_token: Vec<String>,
}

impl Default for Vocabulary {
    fn default() -> Self {
        Self::new()
    }
}

impl Vocabulary {
    pub fn tokens(&self) -> &[String] {
        &self.id_to_token
    }
    /// Restore IDs exactly as saved. Reject duplicates and misplaced reserved tokens.
    pub fn from_tokens(tokens: &[String]) -> Result<Self, String> {
        let mut out = Self::with_special_tokens();
        if tokens.len() < 4 || tokens[..4] != out.id_to_token[..] {
            return Err("invalid reserved vocabulary entries".into());
        }
        for token in &tokens[4..] {
            if out.get_id(token).is_some() {
                return Err(format!("duplicate vocabulary token {token:?}"));
            }
            out.add_token(token);
        }
        Ok(out)
    }

    pub fn new() -> Self {
        Self {
            token_to_id: HashMap::new(),
            id_to_token: Vec::new(),
        }
    }
    pub fn add_token(&mut self, token: &str) -> u32 {
        if let Some(&id) = self.token_to_id.get(token) {
            return id;
        }

        let id = u32::try_from(self.id_to_token.len()).expect("vocabulary exceeds u32 IDs");

        self.token_to_id.insert(token.to_string(), id);
        self.id_to_token.push(token.to_string());

        id
    }
    pub fn get_id(&self, token: &str) -> Option<u32> {
        self.token_to_id.get(token).copied()
    }
    pub fn get_token(&self, id: u32) -> Option<&str> {
        self.id_to_token.get(id as usize).map(String::as_str)
    }
    pub fn len(&self) -> usize {
        self.token_to_id.len()
    }

    pub fn is_empty(&self) -> bool {
        self.token_to_id.is_empty()
    }
    pub fn with_special_tokens() -> Self {
        let mut vocab = Self::new();

        vocab.add_token("<pad>");
        vocab.add_token("<bos>");
        vocab.add_token("<eos>");
        vocab.add_token("<unk>");

        vocab
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_new_vocabulary() {
        let vocab = Vocabulary::new();

        assert_eq!(vocab.len(), 0);
        assert!(vocab.is_empty());
    }

    #[test]
    fn test_add_token() {
        let mut vocab = Vocabulary::new();

        assert_eq!(vocab.add_token("Draw"), 0);
        assert_eq!(vocab.add_token("Destroy"), 1);
        assert_eq!(vocab.add_token("Monster"), 2);
        assert_eq!(vocab.len(), 3);
    }

    #[test]
    fn test_duplicate_token() {
        let mut vocab = Vocabulary::new();

        assert_eq!(vocab.add_token("Draw"), 0);
        assert_eq!(vocab.add_token("Draw"), 0);
        assert_eq!(vocab.len(), 1);
    }

    #[test]
    fn test_get_id() {
        let mut vocab = Vocabulary::new();

        vocab.add_token("Draw");
        vocab.add_token("Destroy");

        assert_eq!(vocab.get_id("Draw"), Some(0));
        assert_eq!(vocab.get_id("Destroy"), Some(1));
    }

    #[test]
    fn test_get_unknown_id() {
        let vocab = Vocabulary::new();

        assert_eq!(vocab.get_id("Unknown"), None);
    }

    #[test]
    fn test_get_token() {
        let mut vocab = Vocabulary::new();

        vocab.add_token("Draw");
        vocab.add_token("Destroy");

        assert_eq!(vocab.get_token(0), Some("Draw"));
        assert_eq!(vocab.get_token(1), Some("Destroy"));
    }

    #[test]
    fn test_get_invalid_token() {
        let mut vocab = Vocabulary::new();

        assert_eq!(vocab.get_token(0), None);

        vocab.add_token("Draw");

        assert_eq!(vocab.get_token(1), None);
        assert_eq!(vocab.get_token(u32::MAX), None);
    }

    #[test]
    fn test_len() {
        let mut vocab = Vocabulary::new();

        assert_eq!(vocab.len(), 0);

        vocab.add_token("Draw");
        assert_eq!(vocab.len(), 1);

        vocab.add_token("Destroy");
        assert_eq!(vocab.len(), 2);

        vocab.add_token("Draw");
        assert_eq!(vocab.len(), 2);
    }

    #[test]
    fn test_is_empty() {
        let mut vocab = Vocabulary::new();

        assert!(vocab.is_empty());

        vocab.add_token("Draw");

        assert!(!vocab.is_empty());
    }

    #[test]
    fn test_round_trip() {
        let mut vocab = Vocabulary::new();

        let tokens = ["Draw", "Destroy", "Monster", "Spell", "Trap"];

        for token in tokens {
            let id = vocab.add_token(token);

            assert_eq!(vocab.get_id(token), Some(id));
            assert_eq!(vocab.get_token(id), Some(token));
        }
    }

    #[test]
    fn test_case_sensitivity() {
        let mut vocab = Vocabulary::new();

        assert_ne!(vocab.add_token("Draw"), vocab.add_token("draw"));

        assert_eq!(vocab.len(), 2);
    }

    #[test]
    fn test_unicode_tokens() {
        let mut vocab = Vocabulary::new();

        let id = vocab.add_token("遊戯王");

        assert_eq!(vocab.get_id("遊戯王"), Some(id));
        assert_eq!(vocab.get_token(id), Some("遊戯王"));
    }

    #[test]
    fn test_large_vocabulary() {
        let mut vocab = Vocabulary::new();

        for i in 0..10_000u32 {
            let token = format!("token_{}", i);

            assert_eq!(vocab.add_token(&token), i);
        }

        assert_eq!(vocab.len(), 10_000);

        for i in 0..10_000u32 {
            let token = format!("token_{}", i);

            assert_eq!(vocab.get_id(&token), Some(i));
            assert_eq!(vocab.get_token(i), Some(token.as_str()));
        }
    }
    #[test]
    fn test_special_tokens() {
        let vocab = Vocabulary::with_special_tokens();

        assert_eq!(vocab.len(), 4);

        assert_eq!(vocab.get_id("<pad>"), Some(PAD_ID));
        assert_eq!(vocab.get_id("<bos>"), Some(BOS_ID));
        assert_eq!(vocab.get_id("<eos>"), Some(EOS_ID));
        assert_eq!(vocab.get_id("<unk>"), Some(UNK_ID));

        assert_eq!(vocab.get_token(PAD_ID), Some("<pad>"));
        assert_eq!(vocab.get_token(BOS_ID), Some("<bos>"));
        assert_eq!(vocab.get_token(EOS_ID), Some("<eos>"));
        assert_eq!(vocab.get_token(UNK_ID), Some("<unk>"));
    }

    #[test]
    fn test_add_after_special_tokens() {
        let mut vocab = Vocabulary::with_special_tokens();

        assert_eq!(vocab.add_token("Draw"), 4);
        assert_eq!(vocab.add_token("Destroy"), 5);
        assert_eq!(vocab.add_token("<pad>"), PAD_ID);
        assert_eq!(vocab.len(), 6);
    }
}
