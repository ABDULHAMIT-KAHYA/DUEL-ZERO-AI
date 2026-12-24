//! Entire local CLI, from dataset preparation to training and extraction.
//! Run cargo run --release -- help for the documented commands.
mod batch;
mod config;
pub mod evaluation;
mod trainer;
use crate::{
    duel_ai::{
        dataset_builder,
        effect_parser::inference::generate_neutral,
        extraction::{self, Result},
        monitor,
    },
    duel_effect::CardId,
};
use std::path::{Path, PathBuf};
const CARDS: &str = "src/duel_data/card_data_json";
const DATA: &str = "src/duel_ai/local_data/dataset-v1";
const MODEL: &str = "src/duel_ai/local_data/model-v1";
const OUTPUT: &str = "src/duel_ai/local_data/predictions-v1";
fn arg<'a>(a: &'a [String], i: usize, default: &'a str) -> &'a str {
    a.get(i).map(String::as_str).unwrap_or(default)
}
fn number<T: std::str::FromStr>(a: &[String], i: usize, default: T) -> Result<T>
where
    T::Err: std::error::Error + 'static,
{
    Ok(a.get(i).map(|s| s.parse()).transpose()?.unwrap_or(default))
}
fn cardscripts() -> PathBuf {
    [
        "datasets/CardScripts-master",
        "src/datasets/CardScripts-master",
        "src/duel_data/CardScripts-master",
        "src/CardScripts-master",
        "CardScripts-master",
        "datasets/CardScripts",
        "src/duel_ai/datasets/CardScripts-master",
    ]
    .into_iter()
    .map(PathBuf::from)
    .find(|p| p.join("official").is_dir())
    .unwrap_or_else(|| PathBuf::from("datasets/CardScripts-master"))
}
fn help() {
    println!(
        r#"DuelZero local Rust AI (CPU/WGPU matrix computation, no external model)
Commands (cargo run --release -- COMMAND):
  analyze [CARDS_DIR or -] [CARDSCRIPTS_DIR] [NEW_REPORT_DIR]
  audit-data [DATASET_DIR]
  prepare-grouped [CARDS_DIR] [CARDSCRIPTS_DIR] [NEW_DATASET_DIR] [EXAMPLES_PER_FAMILY] [--include-weak]
  prepare [CARDS_DIR] [CARDSCRIPTS_DIR] [NEW_DATASET_DIR] [EXAMPLES_PER_FAMILY]
  prepare-synthetic [NEW_DATASET_DIR] [EXAMPLES_PER_FAMILY]
  train [ADDITIONAL_EPOCHS=5] [PRESET=compact] [auto|cpu|gpu|wgpu] [DATASET_DIR] [RUN_DIR] [BATCH=8]
  evaluate [LIMIT=all] [DATASET_DIR] [RUN_DIR] [validation|test] [MAX_TOKENS=512]
  evaluate-real [LIMIT=24] [DATASET_DIR] [RUN_DIR] [REVIEW_DIR=extraction-state] [CARDS_DIR]
  parse CARD_ID "description" [RUN_DIR] [CARD_TYPE="Spell Card"] [SUBTYPE=Normal]
  extract [LIMIT=100] [RUN_DIR] [OUTPUT_DIR] [CARDS_DIR] [MAX_TOKENS=512]
  help
Default train automatically prepares a dataset from local cards and official scripts.
Data, models and predictions live under src/duel_ai/local_data.
Synthetic labels plus nonduplicate script/text agreements are research labels,
not independently verified real-card correctness. Extraction writes pending
candidates, not approved trees. Re-running train resumes from the latest epoch.
The default model is experimental; full-catalogue inference can take a long time."#
    )
}
pub fn run(a: &[String]) -> Result<()> {
    match arg(a, 0, "help") {
        "help" | "--help" => help(),
        "audit-data" => dataset_builder::quality::inspect(Path::new(arg(a, 1, DATA)))?,
        "prepare-grouped" => {
            let script = cardscripts();
            if a.len() > 6 || a.get(5).is_some_and(|s| s != "--include-weak") {
                return Err("expected --include-weak or no option".into());
            }
            let m = dataset_builder::prepare_grouped(
                Path::new(arg(a, 1, CARDS)),
                Path::new(arg(a, 2, script.to_str().ok_or("invalid path")?)),
                Path::new(arg(a, 3, "src/duel_ai/local_data/dataset-grouped-v1")),
                number(a, 4, 24usize)?,
                Some(Path::new("extraction-state")),
                a.len() == 6,
            )?;
            println!("{}", serde_json::to_string_pretty(&m)?);
        }
        "analyze" => {
            let root = cardscripts();
            dataset_builder::analysis::run(
                Path::new(arg(a, 1, CARDS)),
                Path::new(arg(a, 2, root.to_str().ok_or("invalid path")?)),
                Path::new(arg(a, 3, "src/duel_ai/local_data/analysis-v1")),
            )?;
        }
        "prepare" => {
            let monitor = monitor::Session::start();
            let script = cardscripts();
            let d = arg(a, 2, script.to_str().ok_or("invalid path")?);
            let m = dataset_builder::prepare(
                Path::new(arg(a, 1, CARDS)),
                Path::new(d),
                Path::new(arg(a, 3, DATA)),
                number(a, 4, 24usize)?,
                Some(Path::new("extraction-state")),
                true,
            )?;
            println!("{}", serde_json::to_string_pretty(&m)?);
            monitor.complete();
        }
        "prepare-synthetic" => {
            let monitor = monitor::Session::start();
            let m = dataset_builder::prepare_synthetic(
                Path::new(arg(a, 1, DATA)),
                number(a, 2, 24usize)?,
            )?;
            println!("{}", serde_json::to_string_pretty(&m)?);
            monitor.complete();
        }
        "train" => {
            use crate::duel_ai::backend::device::DevicePreference;
            let preference = match a.get(3).map(String::as_str) {
                Some("auto" | "cpu" | "gpu" | "wgpu" | "cuda") => {
                    a[3].parse::<DevicePreference>()?
                }
                _ => DevicePreference::Auto,
            };
            let explicit = matches!(
                a.get(3).map(String::as_str),
                Some("auto" | "cpu" | "gpu" | "wgpu" | "cuda")
            );
            let offset = usize::from(explicit);
            let monitor = monitor::Session::start();
            let data = Path::new(arg(a, 3 + offset, DATA));
            if !data.exists() {
                if data != Path::new(DATA) {
                    return Err("custom dataset missing; run prepare first".into());
                }
                let m = dataset_builder::prepare(
                    Path::new(CARDS),
                    &cardscripts(),
                    data,
                    24,
                    Some(Path::new("extraction-state")),
                    true,
                )?;
                let _ = m;
            }
            trainer::train(
                data,
                Path::new(arg(a, 4 + offset, MODEL)),
                number(a, 1, 5u64)?,
                arg(a, 2, "compact"),
                number(a, 5 + offset, 8usize)?,
                preference,
            )?;
            monitor.complete();
        }
        "evaluate" => evaluation::run(
            Path::new(arg(a, 2, DATA)),
            Path::new(arg(a, 3, MODEL)),
            arg(a, 4, "validation"),
            number(a, 1, usize::MAX)?,
            number(a, 5, 512usize)?,
        )?,
        "evaluate-real" => evaluation::real(
            Path::new(arg(a, 2, DATA)),
            Path::new(arg(a, 3, MODEL)),
            Path::new(arg(a, 4, "extraction-state")),
            Path::new(arg(a, 5, CARDS)),
            number(a, 1, 24usize)?,
            512,
        )?,
        "parse" => {
            let id = number(a, 1, 0u64)?;
            if id == 0 {
                return Err("provide nonzero card ID".into());
            }
            let description = a.get(2).ok_or("provide card description")?;
            let s = trainer::open_model(Path::new(arg(a, 3, MODEL)))?;
            let context = dataset_builder::synthetic::input_context(
                arg(a, 4, "Spell Card"),
                arg(a, 5, "Normal"),
                description,
            );
            let p = generate_neutral(&s.model, &s.input, &s.output, CardId(id), &context, 512)?;
            println!("{}", serde_json::to_string_pretty(&p.tree)?);
            println!("Structurally valid candidate; semantic correctness is not verified.");
        }
        "extract" => batch::run(
            Path::new(arg(a, 4, CARDS)),
            Path::new(arg(a, 2, MODEL)),
            Path::new(arg(a, 3, OUTPUT)),
            number(a, 1, 100usize)?,
            number(a, 5, 512usize)?,
        )?,
        "count" => println!(
            "Loaded {} cards",
            extraction::load_cards(Path::new(arg(a, 1, CARDS)))?.len()
        ),
        _ => return Err("unknown command; run help".into()),
    }
    Ok(())
}
