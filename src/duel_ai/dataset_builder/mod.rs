//! Local dataset preparation.
//! All third-party scripts remain in the user's input directory.

pub mod analysis;
mod compiler;
pub mod lua;
mod modifiers;
pub mod quality;
pub mod script_loader;
pub mod semantic;
pub mod synthetic;

use crate::{
    duel_ai::{
        effect_parser::dataset::{Dataset, Example},
        extraction::{self, Card, Result, RuleResult, Status, Store},
        monitor,
    },
    duel_effect::VERSION,
};

use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{collections::BTreeSet, fs, path::Path};

#[derive(Debug, Serialize, Deserialize)]
pub struct Manifest {
    pub schema: u16,
    pub generator: u16,
    pub cards: usize,
    pub official_scripts: usize,
    pub matched: usize,
    pub syntax_parsed: usize,
    pub script_candidates: usize,
    pub script_text_agreement: usize,
    pub real_in_train: usize,
    pub reviewed_in_train: usize,
    pub train: usize,
    pub validation: usize,
    pub test: usize,
    pub per_family: usize,

    #[serde(default)]
    pub real_in_validation: usize,

    #[serde(default)]
    pub real_in_test: usize,

    #[serde(default)]
    pub reviewed_in_validation: usize,

    #[serde(default)]
    pub reviewed_in_test: usize,

    #[serde(default)]
    pub weak_labels: usize,

    #[serde(default)]
    pub duplicates: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Split {
    Train,
    Validation,
    Test,
}

fn context(c: &Card) -> String {
    let subtype = if c.card_type.contains("Monster") {
        "Monster"
    } else {
        c.metadata
            .get("race")
            .and_then(|v| v.as_str())
            .unwrap_or("Unknown")
    };

    synthetic::input_context(&c.card_type, subtype, &c.text)
}

pub fn card_context(c: &Card) -> String {
    context(c)
}

fn norm(s: &str) -> String {
    s.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

fn stable_hash(text: &str) -> u64 {
    let mut hash = 0xcbf29ce484222325u64;

    for byte in text.bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x100000001b3);
    }

    hash
}

fn split_for(text: &str) -> Split {
    let key = norm(text);
    let bucket = stable_hash(&key) % 100;

    match bucket {
        0..=79 => Split::Train,
        80..=89 => Split::Validation,
        _ => Split::Test,
    }
}

fn split_name(split: Split) -> &'static str {
    match split {
        Split::Train => "train",
        Split::Validation => "validation",
        Split::Test => "test",
    }
}

#[derive(Default)]
struct RealCounts {
    train: usize,
    validation: usize,
    test: usize,

    reviewed_train: usize,
    reviewed_validation: usize,
    reviewed_test: usize,

    weak: usize,
    duplicates: usize,
}

#[derive(Default)]
struct Seen {
    ids: BTreeSet<u64>,
    texts: BTreeSet<String>,
}

impl Seen {
    fn insert(&mut self, example: &Example) -> bool {
        let id = example.tree.card.0;
        let text = norm(&example.text);

        if self.ids.contains(&id) || self.texts.contains(&text) {
            return false;
        }

        self.ids.insert(id);
        self.texts.insert(text);

        true
    }
}

fn insert_real(
    splits: &mut synthetic::Splits,
    seen: &mut Seen,
    counts: &mut RealCounts,
    example: Example,
    reviewed: bool,
) -> Option<Split> {
    if !seen.insert(&example) {
        counts.duplicates += 1;
        return None;
    }

    let split = split_for(&example.text);

    if !reviewed {
        counts.weak += 1;
    }

    match split {
        Split::Train => {
            splits.train.push(example);
            counts.train += 1;

            if reviewed {
                counts.reviewed_train += 1;
            }
        }

        Split::Validation => {
            splits.validation.push(example);
            counts.validation += 1;

            if reviewed {
                counts.reviewed_validation += 1;
            }
        }

        Split::Test => {
            splits.test.push(example);
            counts.test += 1;

            if reviewed {
                counts.reviewed_test += 1;
            }
        }
    }

    Some(split)
}

fn write_set(path: &Path, examples: &[Example]) -> Result<()> {
    Dataset::new(examples.to_vec())?;

    extraction::write_jsonl(
        path,
        examples.iter().map(|e| {
            json!({
                "text": e.text,
                "tree": e.tree
            })
        }),
    )
}

fn check_splits(splits: &synthetic::Splits) -> Result<()> {
    let mut seen = Seen::default();

    for example in splits
        .train
        .iter()
        .chain(&splits.validation)
        .chain(&splits.test)
    {
        if !seen.insert(example) {
            return Err("ID or description leakage between datasets".into());
        }
    }

    Ok(())
}

fn create_output(out: &Path) -> Result<()> {
    let parent = out
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));

    fs::create_dir_all(parent)?;

    // Never silently overwrite an existing dataset.
    fs::create_dir(out)?;

    Ok(())
}

pub fn prepare(
    cards: &Path,
    scripts: &Path,
    out: &Path,
    per_family: usize,
    reviewed: Option<&Path>,
    include_agreed: bool,
) -> Result<Manifest> {
    prepare_inner(
        cards,
        scripts,
        out,
        per_family,
        reviewed,
        include_agreed,
        false,
    )
}
pub fn prepare_grouped(
    cards: &Path,
    scripts: &Path,
    out: &Path,
    per_family: usize,
    reviewed: Option<&Path>,
    include_agreed: bool,
) -> Result<Manifest> {
    prepare_inner(
        cards,
        scripts,
        out,
        per_family,
        reviewed,
        include_agreed,
        true,
    )
}
fn prepare_inner(
    cards: &Path,
    scripts: &Path,
    out: &Path,
    per_family: usize,
    reviewed: Option<&Path>,
    include_agreed: bool,
    grouped: bool,
) -> Result<Manifest> {
    if out.try_exists()? {
        return Err(format!("output already exists: {}", out.display()).into());
    }
    let db = extraction::load_cards(cards)?;
    let index = script_loader::index(scripts)?;

    let mut splits = synthetic::generate(per_family)?;

    if db.keys().any(|id| *id >= synthetic::BASE) {
        return Err("real ID overlaps reserved synthetic ID range".into());
    }

    check_splits(&splits)?;

    let mut seen = Seen::default();

    for example in splits
        .train
        .iter()
        .chain(&splits.validation)
        .chain(&splits.test)
    {
        seen.insert(example);
    }

    let mut counts = RealCounts::default();

    let mut records = Vec::new();
    let mut candidates = Vec::new();

    let mut matched = 0;
    let mut parsed = 0;
    let mut agreed = 0;

    let mut approved_ids = BTreeSet::new();
    let mut rejected_ids = BTreeSet::new();

    monitor::stage("Load reviewed Effect Trees", None);

    if let Some(dir) = reviewed {
        if dir.join("journal.jsonl").is_file() {
            let store = Store::open(dir)?;

            for entry in store.entries() {
                let current = db
                    .get(&entry.card.id)
                    .is_some_and(|card| entry.current(card));

                if current && entry.status == Status::Rejected {
                    rejected_ids.insert(entry.card.id);
                }
                if entry.status != Status::Approved || !current {
                    continue;
                }

                let tree = entry.checked_tree()?;

                approved_ids.insert(entry.card.id);

                let example = Example {
                    text: context(&entry.card),
                    tree,
                };

                if grouped {
                    let key = norm(&example.text);
                    for set in [&mut splits.train, &mut splits.validation, &mut splits.test] {
                        if let Some(i) = set.iter().position(|row| {
                            row.tree.card.0 >= synthetic::BASE && norm(&row.text) == key
                        }) {
                            let removed = set.remove(i);
                            seen.ids.remove(&removed.tree.card.0);
                            seen.texts.remove(&key);
                            counts.duplicates += 1;
                        }
                    }
                }
                insert_real(&mut splits, &mut seen, &mut counts, example, true);
            }
        }
    }

    monitor::stage("Parse and match card scripts", Some(db.len()));

    for (i, card) in db.values().enumerate() {
        monitor::advance(i);

        let Some(path) = index.get(&card.id) else {
            records.push(json!({
                "id": card.id,
                "status": "missing_script"
            }));

            continue;
        };

        matched += 1;

        let script = match fs::read_to_string(path) {
            Ok(script) => script,

            Err(error) => {
                records.push(json!({
                    "id": card.id,
                    "status": "read_error",
                    "reason": error.to_string()
                }));

                continue;
            }
        };

        let program = match lua::parse(&script) {
            Ok(program) => {
                parsed += 1;
                program
            }

            Err(error) => {
                records.push(json!({
                    "id": card.id,
                    "status": "syntax_unsupported",
                    "reason": error
                }));

                continue;
            }
        };

        let tree = match semantic::convert(card, &program) {
            Ok(tree) => tree,

            Err(error) => {
                records.push(json!({
                    "id": card.id,
                    "status": "semantic_unsupported",
                    "reason": error
                }));

                continue;
            }
        };

        if let Err(error) = tree.encode() {
            records.push(json!({
                "id": card.id,
                "status": "invalid_tree",
                "reason": error.to_string()
            }));

            continue;
        }

        let agrees = matches!(
            extraction::parse_rule(card),
            RuleResult::Candidate {
                tree: other,
                ..
            } if other == tree
        );

        if agrees {
            agreed += 1;
        }

        let approved = approved_ids.contains(&card.id);

        let mut assigned = None;

        // Script-derived labels remain weak labels.
        // Require independent rule agreement before
        // admitting them automatically.
        if include_agreed && agrees && !approved && !rejected_ids.contains(&card.id) {
            assigned = insert_real(
                &mut splits,
                &mut seen,
                &mut counts,
                Example {
                    text: context(card),
                    tree: tree.clone(),
                },
                false,
            );
        }

        let destination = assigned.map(split_name);

        let status = if rejected_ids.contains(&card.id) {
            "review_rejected"
        } else if approved {
            "reviewed_label_exists"
        } else if assigned.is_some() {
            "weak_label_admitted"
        } else if agrees {
            "agreement_not_admitted"
        } else {
            "pending_review"
        };

        candidates.push(json!({
            "card": card,
            "tree": tree,
            "source": path
                .file_name()
                .map(|s| s.to_string_lossy()),
            "text_agreement": agrees,
            "training_weak_label":
                assigned == Some(Split::Train),
            "dataset_split": destination,
            "status": status
        }));

        records.push(json!({
            "id": card.id,
            "status": "candidate",
            "text_agreement": agrees,
            "dataset_split": destination,
            "admission_status": status
        }));
    }

    monitor::advance(db.len());

    if grouped {
        quality::regroup(
            &mut splits,
            &db,
            &approved_ids,
            &mut counts,
            &mut candidates,
            &mut records,
            out,
        )?
    } else {
        check_splits(&splits)?;
        create_output(out)?;
    }

    monitor::stage("Write dataset files", Some(6));

    write_set(&out.join("train.jsonl"), &splits.train)?;

    monitor::advance(1);

    write_set(&out.join("validation.jsonl"), &splits.validation)?;

    monitor::advance(2);

    write_set(&out.join("test.jsonl"), &splits.test)?;

    monitor::advance(3);

    extraction::write_jsonl(&out.join("script_candidates.jsonl"), &candidates)?;

    monitor::advance(4);

    extraction::write_jsonl(&out.join("inventory.jsonl"), records)?;

    monitor::advance(5);

    let manifest = Manifest {
        schema: VERSION,
        generator: synthetic::SYNTHETIC_VERSION,

        cards: db.len(),
        official_scripts: index.len(),

        matched,
        syntax_parsed: parsed,

        script_candidates: candidates.len(),
        script_text_agreement: agreed,

        real_in_train: counts.train,
        real_in_validation: counts.validation,
        real_in_test: counts.test,

        reviewed_in_train: counts.reviewed_train,
        reviewed_in_validation: counts.reviewed_validation,
        reviewed_in_test: counts.reviewed_test,

        weak_labels: counts.weak,
        duplicates: counts.duplicates,

        train: splits.train.len(),
        validation: splits.validation.len(),
        test: splits.test.len(),

        per_family,
    };

    fs::write(
        out.join("manifest.json"),
        serde_json::to_vec_pretty(&{
            let mut value = json!(&manifest);
            value["compiler_version"] = json!(1);
            value["rules_version"] = json!(extraction::RULE_VERSION);
            value["split_policy"] = json!(if grouped { "group-v1" } else { "legacy" });
            value["include_agreed"] = json!(include_agreed);
            value
        })?,
    )?;

    monitor::advance(6);

    Ok(manifest)
}

/// Explicit synthetic-only preparation for offline tests.
pub fn prepare_synthetic(out: &Path, per_family: usize) -> Result<Manifest> {
    let splits = synthetic::generate(per_family)?;

    check_splits(&splits)?;
    create_output(out)?;

    monitor::stage("Write synthetic dataset files", Some(4));

    write_set(&out.join("train.jsonl"), &splits.train)?;

    monitor::advance(1);

    write_set(&out.join("validation.jsonl"), &splits.validation)?;

    monitor::advance(2);

    write_set(&out.join("test.jsonl"), &splits.test)?;

    monitor::advance(3);

    let manifest = Manifest {
        schema: VERSION,
        generator: synthetic::SYNTHETIC_VERSION,

        cards: 0,
        official_scripts: 0,

        matched: 0,
        syntax_parsed: 0,

        script_candidates: 0,
        script_text_agreement: 0,

        real_in_train: 0,
        real_in_validation: 0,
        real_in_test: 0,

        reviewed_in_train: 0,
        reviewed_in_validation: 0,
        reviewed_in_test: 0,

        weak_labels: 0,
        duplicates: 0,

        train: splits.train.len(),
        validation: splits.validation.len(),
        test: splits.test.len(),

        per_family,
    };

    fs::write(
        out.join("manifest.json"),
        serde_json::to_vec_pretty(&manifest)?,
    )?;

    monitor::advance(4);

    Ok(manifest)
}

pub fn load_sets(dir: &Path) -> Result<(Manifest, Dataset, Dataset, Dataset)> {
    monitor::stage("Load dataset splits", Some(4));

    let manifest: Manifest = serde_json::from_slice(&fs::read(dir.join("manifest.json"))?)?;

    if manifest.schema != VERSION || manifest.generator != synthetic::SYNTHETIC_VERSION {
        return Err("dataset version mismatch; prepare a new dataset".into());
    }

    let train = Dataset::load_jsonl(&dir.join("train.jsonl"))?;

    monitor::advance(1);

    let validation = Dataset::load_jsonl(&dir.join("validation.jsonl"))?;

    monitor::advance(2);

    let test = Dataset::load_jsonl(&dir.join("test.jsonl"))?;

    monitor::advance(3);

    let actual = (
        train.examples.len(),
        validation.examples.len(),
        test.examples.len(),
    );

    let expected = (manifest.train, manifest.validation, manifest.test);

    if actual != expected {
        return Err("dataset counts differ from manifest".into());
    }

    let mut seen = Seen::default();

    for example in train
        .examples
        .iter()
        .chain(&validation.examples)
        .chain(&test.examples)
    {
        if !seen.insert(example) {
            return Err("ID or description leakage between datasets".into());
        }
    }

    monitor::advance(4);

    Ok((manifest, train, validation, test))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_is_deterministic() {
        let text = "Draw 2 cards.";

        assert_eq!(split_for(text), split_for(text),);

        assert_eq!(split_for(text), split_for("  DRAW   2 CARDS. "),);
    }

    #[test]
    fn split_distribution() {
        let mut train = 0;
        let mut validation = 0;
        let mut test = 0;

        for i in 0..10_000 {
            let text = format!("Example card {i}");

            match split_for(&text) {
                Split::Train => train += 1,
                Split::Validation => validation += 1,
                Split::Test => test += 1,
            }
        }

        assert!((7500..8500).contains(&train));
        assert!((700..1300).contains(&validation));
        assert!((700..1300).contains(&test));

        assert_eq!(train + validation + test, 10_000,);
    }

    #[test]
    fn synthetic_splits_have_no_duplicates() {
        let splits = synthetic::generate(20).unwrap();

        assert!(check_splits(&splits).is_ok());
    }
}
