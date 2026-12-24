//! Full dataset evaluation and prediction diagnostics.
//! Exact tree equality is not proof of semantic equivalence.

use crate::duel_ai::{
    dataset_builder,
    effect_parser::{
        dataset::{Dataset, Example},
        inference::generate_neutral,
        training::Restored,
    },
    extraction::Result,
};

use serde::Serialize;
use serde_json::{json, Value};
use std::{fs, path::Path};

#[derive(Default, Debug, Serialize)]
pub struct Score {
    pub total: usize,
    pub statically_valid: usize,
    pub exact: usize,
    pub effect_count_correct: usize,
    pub activation_correct: usize,
    pub bodies_correct: usize,
    pub expected_effects: usize,
    pub error: usize,
}

impl Score {
    pub fn exact_accuracy(&self) -> f64 {
        percentage(self.exact, self.total)
    }

    pub fn structural_accuracy(&self) -> f64 {
        percentage(self.statically_valid, self.total)
    }

    pub fn activation_accuracy(&self) -> f64 {
        percentage(self.activation_correct, self.expected_effects)
    }

    pub fn body_accuracy(&self) -> f64 {
        percentage(self.bodies_correct, self.expected_effects)
    }

    fn merge(&mut self, other: &Score) {
        self.total += other.total;
        self.statically_valid += other.statically_valid;
        self.exact += other.exact;
        self.effect_count_correct += other.effect_count_correct;
        self.activation_correct += other.activation_correct;
        self.bodies_correct += other.bodies_correct;
        self.expected_effects += other.expected_effects;
        self.error += other.error;
    }
}

fn percentage(correct: usize, total: usize) -> f64 {
    if total == 0 {
        0.0
    } else {
        100.0 * correct as f64 / total as f64
    }
}

#[derive(Default, Debug, Serialize)]
pub struct EvaluationReport {
    pub overall: Score,
    pub synthetic: Score,
    pub real_cards: Score,
    pub failures: Vec<Value>,
}

fn evaluate_example(
    saved: &Restored,
    example: &Example,
    max_tokens: usize,
) -> (Score, Option<Value>) {
    let mut score = Score {
        total: 1,
        expected_effects: example.tree.effects.len(),
        ..Score::default()
    };

    let synthetic = example.tree.card.0 >= dataset_builder::synthetic::BASE;

    let category = if synthetic { "synthetic" } else { "real_card" };

    match generate_neutral(
        &saved.model,
        &saved.input,
        &saved.output,
        example.tree.card,
        &example.text,
        max_tokens,
    ) {
        Ok(prediction) => {
            score.statically_valid = 1;

            let exact = prediction.tree == example.tree;

            if exact {
                score.exact = 1;
            }

            if prediction.tree.effects.len() == example.tree.effects.len() {
                score.effect_count_correct = 1;
            }

            for (predicted, expected) in prediction.tree.effects.iter().zip(&example.tree.effects) {
                if predicted.face == expected.face
                    && predicted.origin == expected.origin
                    && predicted.damage == expected.damage
                    && predicted.condition == expected.condition
                    && predicted.mode == expected.mode
                    && predicted.limits == expected.limits
                {
                    score.activation_correct += 1;
                }

                if predicted.body == expected.body {
                    score.bodies_correct += 1;
                }
            }

            let failure = if exact {
                None
            } else {
                Some(json!({
                    "card_id": example.tree.card.0,
                    "category": category,
                    "text": example.text,
                    "status": "tree_mismatch",
                    "expected": example.tree,
                    "predicted": prediction.tree,
                    "effect_count_correct":
                        score.effect_count_correct == 1,
                    "activation_correct":
                        score.activation_correct,
                    "bodies_correct":
                        score.bodies_correct,
                    "expected_effects":
                        score.expected_effects
                }))
            };

            (score, failure)
        }

        Err(error) => {
            score.error = 1;

            let failure = json!({
                "card_id": example.tree.card.0,
                "category": category,
                "text": example.text,
                "status": "generation_error",
                "error": error.to_string(),
                "expected": example.tree,
                "predicted": null
            });

            (score, Some(failure))
        }
    }
}

pub fn evaluate_detailed(
    saved: &Restored,
    dataset: &Dataset,
    limit: usize,
    max_tokens: usize,
) -> EvaluationReport {
    let count = limit.min(dataset.examples.len());

    let mut report = EvaluationReport::default();

    if count == 0 {
        return report;
    }

    for i in 0..count {
        // Evenly spaced sampling when a limit is supplied.
        // Full sequential evaluation otherwise.
        let index = i * dataset.examples.len() / count;
        let example = &dataset.examples[index];

        let (score, failure) = evaluate_example(saved, example, max_tokens);

        report.overall.merge(&score);

        if example.tree.card.0 >= dataset_builder::synthetic::BASE {
            report.synthetic.merge(&score);
        } else {
            report.real_cards.merge(&score);
        }

        if let Some(failure) = failure {
            report.failures.push(failure);
        }

        let completed = i + 1;

        if completed % 10 == 0 || completed == count {
            println!(
                "Evaluated {}/{} | Exact: {:.2}% | Valid: {:.2}%",
                completed,
                count,
                report.overall.exact_accuracy(),
                report.overall.structural_accuracy(),
            );
        }
    }

    report
}

/// Preserve the original public evaluation interface.
pub fn evaluate(saved: &Restored, dataset: &Dataset, limit: usize, max_tokens: usize) -> Score {
    evaluate_detailed(saved, dataset, limit, max_tokens).overall
}

fn print_score(name: &str, score: &Score) {
    println!();
    println!("========================================");
    println!("{name}");
    println!("========================================");

    if score.total == 0 {
        println!("No examples available.");
        return;
    }

    println!("Examples: {}", score.total);

    println!(
        "Exact tree accuracy: {:.2}% ({}/{})",
        score.exact_accuracy(),
        score.exact,
        score.total,
    );

    println!(
        "Structural validity: {:.2}% ({}/{})",
        score.structural_accuracy(),
        score.statically_valid,
        score.total,
    );

    println!(
        "Effect count accuracy: {:.2}%",
        percentage(score.effect_count_correct, score.total,),
    );

    println!("Activation accuracy: {:.2}%", score.activation_accuracy(),);

    println!("Effect body accuracy: {:.2}%", score.body_accuracy(),);

    println!("Generation errors: {}", score.error);
}

pub fn run(
    dataset: &Path,
    model: &Path,
    split: &str,
    limit: usize,
    max_tokens: usize,
) -> Result<()> {
    if limit == 0 || max_tokens == 0 {
        return Err("evaluation limit and token budget must be positive".into());
    }

    if model.is_dir() {
        super::trainer::assert_dataset(dataset, model)?;
    }

    let (_, _, valid, test) = dataset_builder::load_sets(dataset)?;

    let data = match split {
        "validation" => valid,
        "test" => test,

        _ => {
            return Err("split must be validation or test".into());
        }
    };

    let saved = super::trainer::open_model(model)?;

    let full_count = data.examples.len().min(limit);

    if full_count == 0 {
        return Err("evaluation dataset is empty".into());
    }

    println!();
    println!("DuelZero dataset evaluation");
    println!("Split: {split}");
    println!("Examples: {full_count}");
    println!("Maximum output tokens: {max_tokens}");
    println!();

    let report = evaluate_detailed(&saved, &data, full_count, max_tokens);

    print_score("OVERALL RESULTS", &report.overall);

    print_score("SYNTHETIC RESULTS", &report.synthetic);

    print_score("REAL-CARD DATASET RESULTS", &report.real_cards);

    if report.real_cards.total > 0 {
        println!("Real-card dataset labels may include weak labels.");

        println!(
            "These results are not independently verified \
             real-card accuracy."
        );
    }

    let output_dir = if model.is_dir() {
        model
    } else {
        model
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."))
    };

    let report_path = output_dir.join(format!("evaluation-{split}.json"));

    let failures_path = output_dir.join(format!("failures-{split}.json"));

    let summary = json!({
        "split": split,
        "evaluated_examples": report.overall.total,
        "overall": &report.overall,
        "synthetic": &report.synthetic,
        "real_cards": &report.real_cards,
        "failed_predictions": report.failures.len(),
        "exact_accuracy": report.overall.exact_accuracy(),
        "synthetic_exact_accuracy":
            report.synthetic.exact_accuracy(),
        "real_card_exact_accuracy":
            if report.real_cards.total > 0 {
                Some(report.real_cards.exact_accuracy())
            } else {
                None
            }
    });

    fs::write(&report_path, serde_json::to_vec_pretty(&summary)?)?;

    fs::write(&failures_path, serde_json::to_vec_pretty(&report.failures)?)?;

    println!();
    println!("Failed predictions: {}", report.failures.len());

    println!("Evaluation report: {}", report_path.display(),);

    println!("Failure details: {}", failures_path.display(),);

    Ok(())
}

/// Evaluate independently approved real cards excluded
/// from training descriptions and IDs.
pub fn real(
    dataset: &Path,
    model: &Path,
    review: &Path,
    cards: &Path,
    limit: usize,
    max_tokens: usize,
) -> Result<()> {
    use crate::duel_ai::{
        dataset_builder::card_context,
        extraction::{load_cards, Status, Store},
    };

    use std::collections::BTreeSet;

    if limit == 0 || max_tokens == 0 {
        return Err("evaluation limits must be positive".into());
    }

    if !review.join("journal.jsonl").is_file() {
        return Err("no reviewed journal; real-card accuracy \
             cannot be measured yet"
            .into());
    }

    if model.is_dir() {
        super::trainer::assert_dataset(dataset, model)?;
    }

    // Exclude training and validation examples.
    // Validation may influence model selection.
    let (_, train, validation, _) = dataset_builder::load_sets(dataset)?;
    let saved = super::trainer::open_model(model)?;
    let excluded_inputs: BTreeSet<_> = train
        .examples
        .iter()
        .chain(&validation.examples)
        .map(|e| saved.input.encode(&e.text))
        .collect();

    let normalized = |text: &str| {
        text.split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .to_lowercase()
    };

    let ids: BTreeSet<_> = train
        .examples
        .iter()
        .chain(&validation.examples)
        .map(|e| e.tree.card.0)
        .collect();

    let texts: BTreeSet<_> = train
        .examples
        .iter()
        .chain(&validation.examples)
        .map(|e| normalized(&e.text))
        .collect();

    let db = load_cards(cards)?;

    let excluded_names: BTreeSet<_> = ids
        .iter()
        .filter_map(|id| db.get(id))
        .map(|card| normalized(&card.name))
        .collect();

    let store = Store::open(review)?;

    let mut examples = Vec::new();
    let mut names = BTreeSet::new();
    let mut seen = BTreeSet::new();

    for entry in store.entries() {
        if entry.status != Status::Approved
            || ids.contains(&entry.card.id)
            || !db
                .get(&entry.card.id)
                .is_some_and(|card| entry.current(card))
        {
            continue;
        }

        let text = card_context(&entry.card);
        let key = normalized(&text);
        let name = normalized(&entry.card.name);

        if texts.contains(&key)
            || excluded_inputs.contains(&saved.input.encode(&text))
            || excluded_names.contains(&name)
            || seen.contains(&key)
            || names.contains(&name)
        {
            continue;
        }

        seen.insert(key);
        names.insert(name);

        examples.push(Example {
            text,
            tree: entry.checked_tree()?,
        });
    }

    if examples.is_empty() {
        return Err("no current approved real cards outside \
             training and validation sets"
            .into());
    }

    let data = Dataset::new(examples)?;

    let report = evaluate_detailed(&saved, &data, limit, max_tokens);

    print_score("INDEPENDENTLY REVIEWED REAL CARDS", &report.overall);

    println!("Equivalent alternative trees may score as incorrect.");

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn score_accuracy() {
        let score = Score {
            total: 100,
            exact: 83,
            statically_valid: 95,
            expected_effects: 100,
            activation_correct: 90,
            bodies_correct: 87,
            ..Score::default()
        };

        assert_eq!(score.exact_accuracy(), 83.0);
        assert_eq!(score.structural_accuracy(), 95.0);
        assert_eq!(score.activation_accuracy(), 90.0);
        assert_eq!(score.body_accuracy(), 87.0);
    }

    #[test]
    fn empty_score_is_safe() {
        let score = Score::default();

        assert_eq!(score.exact_accuracy(), 0.0);
        assert_eq!(score.structural_accuracy(), 0.0);
    }

    #[test]
    fn scores_merge_correctly() {
        let mut a = Score {
            total: 10,
            exact: 8,
            ..Score::default()
        };

        let b = Score {
            total: 20,
            exact: 15,
            ..Score::default()
        };

        a.merge(&b);

        assert_eq!(a.total, 30);
        assert_eq!(a.exact, 23);
    }
}
