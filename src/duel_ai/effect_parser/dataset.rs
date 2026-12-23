//! Paired examples, deterministic splitting, BPE fitting and minibatch preparation.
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

/// JSONL input has one object with text and tree per line.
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
        let mut ids = BTreeSet::new();
        for example in &examples {
            if example.text.trim().is_empty() {
                return Err("empty training description".into());
            }
            if !ids.insert(example.tree.card.0) {
                return Err("duplicate card ID; keep variants in the same split".into());
            }
            example.tree.encode().map_err(|e| e.to_string())?;
        }
        Ok(Self { examples })
    }
    pub fn load_jsonl(path: &Path) -> Result<Self, String> {
        let text = fs::read_to_string(path).map_err(|e| e.to_string())?;
        let mut examples = vec![];
        for (line_no, line) in text.lines().enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            let record: Record =
                serde_json::from_str(line).map_err(|e| format!("line {}: {e}", line_no + 1))?;
            let tree = Tree::decode(&record.tree.to_string())
                .map_err(|e| format!("line {}: {e}", line_no + 1))?;
            examples.push(Example {
                text: record.text,
                tree,
            });
        }
        Self::new(examples)
    }
    /// Explicit opt-in to the provisional fixture set. There is no automatic relabeling.
    pub fn load_fixtures(fixtures: &Path, cards: &Path) -> Result<Self, String> {
        let mut paths: Vec<_> = fs::read_dir(fixtures)
            .map_err(|e| e.to_string())?
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| e.to_string())?
            .into_iter()
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|e| e == "json"))
            .collect();
        paths.sort();
        let mut examples = vec![];
        for path in paths {
            let tree = Tree::decode(&fs::read_to_string(&path).map_err(|e| e.to_string())?)
                .map_err(|e| format!("{}: {e}", path.display()))?;
            let card: serde_json::Value = serde_json::from_str(
                &fs::read_to_string(cards.join(format!("{}.json", tree.card.0)))
                    .map_err(|e| e.to_string())?,
            )
            .map_err(|e| e.to_string())?;
            if card["id"].as_u64() != Some(tree.card.0) {
                return Err("catalogue ID mismatch".into());
            }
            let text = card["desc"]
                .as_str()
                .ok_or("missing description")?
                .to_owned();
            examples.push(Example { text, tree });
        }
        Self::new(examples)
    }
    pub fn split(&self, validation_count: usize, seed: u64) -> Result<(Self, Self), String> {
        if validation_count == 0 || validation_count >= self.examples.len() {
            return Err("split must leave both sets nonempty".into());
        }
        let mut records = self.examples.clone();
        records.sort_by_key(|e| e.tree.card.0);
        let mut rng = super::tensor::Rng::new(seed);
        for i in (1..records.len()).rev() {
            let j = rng.index(i + 1);
            records.swap(i, j);
        }
        let valid = records.split_off(records.len() - validation_count);
        Ok((Self::new(records)?, Self::new(valid)?))
    }
    pub fn fit_input(&self, max_merges: usize, min_freq: usize) -> BpeTokenizer {
        let texts: Vec<_> = self.examples.iter().map(|e| e.text.as_str()).collect();
        let mut b = BpeTokenizer::new();
        b.fit(&texts, max_merges, min_freq);
        b
    }
    pub fn encode(
        &self,
        input: &BpeTokenizer,
        output: &TreeTokenizer,
        max_source: usize,
        max_target: usize,
    ) -> Result<Vec<EncodedExample>, String> {
        self.examples
            .iter()
            .map(|e| {
                let source = input.encode(&e.text);
                let target = output.encode(&e.tree)?;
                if source.len() > max_source || target.len() > max_target {
                    return Err(format!(
                        "card {} exceeds sequence limits: source {}, target {}",
                        e.tree.card.0,
                        source.len(),
                        target.len()
                    ));
                }
                Ok(EncodedExample {
                    card: e.tree.card,
                    source,
                    target,
                })
            })
            .collect()
    }
}
impl Batch {
    pub fn new(examples: &[EncodedExample]) -> Result<Self, String> {
        if examples.is_empty() {
            return Err("empty batch".into());
        }
        let pad = |seq: Vec<&[u32]>| {
            let n = seq.iter().map(|s| s.len()).max().unwrap_or(0);
            let mut data = vec![];
            let mut masks = vec![];
            for s in seq {
                let mut mask = vec![true; s.len()];
                mask.resize(n, false);
                let mut row = s.to_vec();
                row.resize(n, PAD_ID);
                data.push(row);
                masks.push(mask);
            }
            (data, masks)
        };
        let (source, source_mask) = pad(examples.iter().map(|e| e.source.as_slice()).collect());
        let (target, target_mask) = pad(examples.iter().map(|e| e.target.as_slice()).collect());
        Ok(Self {
            source,
            target,
            source_mask,
            target_mask,
        })
    }
}
