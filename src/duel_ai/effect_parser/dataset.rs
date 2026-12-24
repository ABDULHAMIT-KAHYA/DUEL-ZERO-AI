//! Dataset loading, numerical encoding and minibatch preparation.

use super::{bpe::BpeTokenizer, decoder::TreeTokenizer, vocabulary::PAD_ID};

use crate::duel_effect::{CardId, Tree};
use serde::Deserialize;

use std::{collections::BTreeSet, fs, path::Path};

#[derive(Clone, Debug)]
pub struct Example {
    pub text: String,
    pub tree: Tree,
}

#[derive(Clone, Debug)]
pub struct EncodedExample {
    pub card: CardId,
    pub source: Vec<u32>,
    pub target: Vec<u32>,
}

#[derive(Clone, Debug)]
pub struct Dataset {
    pub examples: Vec<Example>,
}

#[derive(Clone, Debug)]
pub struct Batch {
    pub source: Vec<Vec<u32>>,
    pub target: Vec<Vec<u32>>,
    pub source_mask: Vec<Vec<bool>>,
    pub target_mask: Vec<Vec<bool>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Record {
    text: String,
    tree: serde_json::Value,
}

impl Dataset {
    pub fn new(examples: Vec<Example>) -> Result<Self, String> {
        if examples.is_empty() {
            return Err("empty dataset".into());
        }

        let mut seen = BTreeSet::new();

        for example in &examples {
            if example.text.trim().is_empty() {
                return Err(format!(
                    "empty description for card {}",
                    example.tree.card.0
                ));
            }

            if !seen.insert(example.tree.card.0) {
                return Err(format!("duplicate card {}", example.tree.card.0));
            }

            example
                .tree
                .encode()
                .map_err(|e| format!("invalid tree for card {}: {e}", example.tree.card.0))?;
        }

        Ok(Self { examples })
    }

    pub fn load_jsonl(path: &Path) -> Result<Self, String> {
        let content = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;

        let mut examples = Vec::new();

        for (index, line) in content.lines().enumerate() {
            if line.trim().is_empty() {
                continue;
            }

            let record: Record = serde_json::from_str(line)
                .map_err(|e| format!("{}:{}: {e}", path.display(), index + 1))?;

            let tree = Tree::decode(&record.tree.to_string())
                .map_err(|e| format!("{}:{}: {e}", path.display(), index + 1))?;

            examples.push(Example {
                text: record.text,
                tree,
            });
        }

        Self::new(examples)
    }

    pub fn load_fixtures(fixtures: &Path, cards: &Path) -> Result<Self, String> {
        let mut paths = Vec::new();

        for entry in fs::read_dir(fixtures).map_err(|e| e.to_string())? {
            let path = entry.map_err(|e| e.to_string())?.path();

            if path.extension().and_then(|s| s.to_str()) == Some("json") {
                paths.push(path);
            }
        }

        paths.sort();

        let mut examples = Vec::new();

        for path in paths {
            let json = fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;

            let tree = Tree::decode(&json).map_err(|e| format!("{}: {e}", path.display()))?;

            let card_path = cards.join(format!("{}.json", tree.card.0));

            let card_json = fs::read_to_string(&card_path)
                .map_err(|e| format!("{}: {e}", card_path.display()))?;

            let card: serde_json::Value = serde_json::from_str(&card_json)
                .map_err(|e| format!("{}: {e}", card_path.display()))?;

            if card["id"].as_u64() != Some(tree.card.0) {
                return Err(format!("card ID mismatch in {}", card_path.display()));
            }

            let text = card["desc"]
                .as_str()
                .ok_or_else(|| format!("missing description in {}", card_path.display()))?
                .to_owned();

            examples.push(Example { text, tree });
        }

        Self::new(examples)
    }

    pub fn split(&self, validation_count: usize, seed: u64) -> Result<(Self, Self), String> {
        if validation_count == 0 || validation_count >= self.examples.len() {
            return Err("training and validation must be nonempty".into());
        }

        let mut examples = self.examples.clone();

        examples.sort_by_key(|e| e.tree.card.0);

        let mut rng = super::tensor::Rng::new(seed);

        for i in (1..examples.len()).rev() {
            let j = rng.index(i + 1);
            examples.swap(i, j);
        }

        let validation = examples.split_off(examples.len() - validation_count);

        Ok((Self::new(examples)?, Self::new(validation)?))
    }

    /// BPE fitting uses the same numerical preprocessing
    /// that will be used during training and inference.
    pub fn fit_input(&self, max_merges: usize, min_frequency: usize) -> BpeTokenizer {
        let texts: Vec<&str> = self.examples.iter().map(|e| e.text.as_str()).collect();

        let mut tokenizer = BpeTokenizer::new();

        tokenizer.fit(&texts, max_merges, min_frequency);

        tokenizer
    }

    /// Shared encoding implementation.
    ///
    /// The numerical context is extracted exclusively from
    /// the input description, never from the expected tree.
    fn encode_inner(
        &self,
        input: &BpeTokenizer,
        output: &TreeTokenizer,
        max_source: usize,
        max_target: usize,
        neutral: bool,
    ) -> Result<Vec<EncodedExample>, String> {
        let mut encoded = Vec::with_capacity(self.examples.len());

        for example in &self.examples {
            let card = example.tree.card;

            // Source and target share one numerical context.
            let (source, context) = input.encode_with_context(&example.text);

            let mut target_tree = example.tree.clone();

            // Catalogue IDs are not learned by the local model.
            if neutral {
                target_tree.card = CardId(1);
            }

            let target = output
                .encode_with_context(&target_tree, &context)
                .map_err(|e| format!("target encoding failed for card {}: {e}", card.0))?;

            if source.len() > max_source {
                return Err(format!(
                    "card {} source length {} exceeds limit {}",
                    card.0,
                    source.len(),
                    max_source
                ));
            }

            if target.len() > max_target {
                return Err(format!(
                    "card {} target length {} exceeds limit {}",
                    card.0,
                    target.len(),
                    max_target
                ));
            }

            encoded.push(EncodedExample {
                card,
                source,
                target,
            });
        }

        Ok(encoded)
    }

    /// Encode using the fixed catalogue placeholder.
    pub fn encode_neutral(
        &self,
        input: &BpeTokenizer,
        output: &TreeTokenizer,
        max_source: usize,
        max_target: usize,
    ) -> Result<Vec<EncodedExample>, String> {
        self.encode_inner(input, output, max_source, max_target, true)
    }

    /// Encode while preserving original catalogue IDs.
    pub fn encode(
        &self,
        input: &BpeTokenizer,
        output: &TreeTokenizer,
        max_source: usize,
        max_target: usize,
    ) -> Result<Vec<EncodedExample>, String> {
        self.encode_inner(input, output, max_source, max_target, false)
    }
}

impl Batch {
    pub fn new(examples: &[EncodedExample]) -> Result<Self, String> {
        if examples.is_empty() {
            return Err("empty batch".into());
        }

        let max_source = examples.iter().map(|e| e.source.len()).max().unwrap();

        let max_target = examples.iter().map(|e| e.target.len()).max().unwrap();

        let mut source = Vec::with_capacity(examples.len());

        let mut target = Vec::with_capacity(examples.len());

        let mut source_mask = Vec::with_capacity(examples.len());

        let mut target_mask = Vec::with_capacity(examples.len());

        for example in examples {
            let mut s = example.source.clone();
            let mut t = example.target.clone();

            s.resize(max_source, PAD_ID);
            t.resize(max_target, PAD_ID);

            source_mask.push(s.iter().map(|&id| id != PAD_ID).collect());

            target_mask.push(t.iter().map(|&id| id != PAD_ID).collect());

            source.push(s);
            target.push(t);
        }

        Ok(Self {
            source,
            target,
            source_mask,
            target_mask,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neutral_targets_do_not_leak_catalogue_ids() {
        let dataset = Dataset::new(vec![
            Example {
                text: "Normal monster.".into(),
                tree: Tree::new(CardId(11), vec![]),
            },
            Example {
                text: "Another normal monster.".into(),
                tree: Tree::new(CardId(22), vec![]),
            },
        ])
        .unwrap();

        let input = dataset.fit_input(32, 1);
        let output = TreeTokenizer::new().unwrap();

        let encoded = dataset.encode_neutral(&input, &output, 512, 512).unwrap();

        assert_eq!(encoded[0].target, encoded[1].target);

        assert_eq!(encoded[0].card.0, 11);
        assert_eq!(encoded[1].card.0, 22);

        let tree = output.decode(&encoded[0].target).unwrap();

        assert_eq!(tree.card.0, 1);
    }

    #[test]
    fn numerical_encoding_preserves_tree_roundtrip() {
        let dataset = Dataset::new(vec![Example {
            text: "Normal monster 9876.".into(),
            tree: Tree::new(CardId(9876), vec![]),
        }])
        .unwrap();

        let input = dataset.fit_input(32, 1);
        let output = TreeTokenizer::new().unwrap();

        let encoded = dataset.encode(&input, &output, 512, 512).unwrap();

        let (source, context) = input.encode_with_context(&dataset.examples[0].text);

        assert_eq!(encoded[0].source, source);
        assert_eq!(context.values(), &[9876]);

        let decoded = output
            .decode_with_context(&encoded[0].target, &context)
            .unwrap();

        assert_eq!(decoded.card.0, 9876);

        assert_eq!(
            decoded.encode().unwrap(),
            dataset.examples[0].tree.encode().unwrap()
        );
    }
}
