//! Read-only census. Risk bundles are prioritization hints, never label approvals.
mod features;
use super::{
    extraction::{self, Result, RuleResult},
    lua, script_loader, semantic,
};
use serde::Serialize;
use serde_json::json;
use std::{
    collections::BTreeMap,
    fs,
    io::{BufWriter, Write},
    path::Path,
};
#[derive(Default, Serialize)]
struct Frequency {
    scripts: usize,
    occurrences: usize,
    examples: Vec<u64>,
}
fn save(out: &Path, name: &str, val: impl Serialize) -> Result<()> {
    fs::write(out.join(name), serde_json::to_vec_pretty(&val)?)?;
    Ok(())
}
pub fn run(cards: &Path, scripts: &Path, out: &Path) -> Result<()> {
    if out.try_exists()? {
        return Err("analysis output exists; choose a fresh directory".into());
    }
    let index = script_loader::index(scripts)?;
    let db = if cards == Path::new("-") {
        None
    } else {
        Some(extraction::load_cards(cards)?)
    };
    super::create_output(out)?;
    let mut lines = BufWriter::new(fs::File::create(out.join("features.jsonl"))?);
    let mut issues = BufWriter::new(fs::File::create(out.join("unsupported.jsonl"))?);
    let mut counts = BTreeMap::<String, Frequency>::new();
    let mut bundles = BTreeMap::<Vec<String>, Vec<u64>>::new();
    let (mut parsed, mut matched, mut candidates, mut agreed, mut text_only, mut rejected) =
        (0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
    for (i, (&id, path)) in index.iter().enumerate() {
        let card = db.as_ref().and_then(|d| d.get(&id));
        matched += usize::from(card.is_some());
        let ast = match fs::read_to_string(path)
            .map_err(|e| format!("read: {e}"))
            .and_then(|s| lua::parse(&s))
        {
            Ok(v) => v,
            Err(reason) => {
                let row = json!({"id":id,"status":"input_error","reason":reason});
                writeln!(lines, "{row}")?;
                writeln!(issues, "{row}")?;
                continue;
            }
        };
        parsed += 1;
        let f = features::Features::scan(&ast);
        for (k, n) in &f.counts {
            let stat = counts.entry(k.clone()).or_default();
            stat.scripts += 1;
            stat.occurrences += n;
            if stat.examples.len() < 5 {
                stat.examples.push(id)
            }
        }
        let mut reason = None;
        let mut agreement = false;
        let status = if let Some(c) = card {
            let text = extraction::parse_rule(c);
            match semantic::convert(c, &ast) {
                Ok(tree) => {
                    candidates += 1;
                    agreement = matches!(text,RuleResult::Candidate{tree:t,..} if t==tree);
                    agreed += usize::from(agreement);
                    "candidate"
                }
                Err(e) => {
                    rejected += 1;
                    text_only += usize::from(
                        matches!(text,RuleResult::Candidate{tree,..} if !tree.effects.is_empty()),
                    );
                    let mut keys: Vec<_> = f.risks.iter().cloned().collect();
                    keys.push(format!("first:{e}"));
                    bundles.entry(keys).or_default().push(id);
                    reason = Some(e);
                    "unsupported"
                }
            }
        } else {
            "unmatched"
        };
        let row = json!({"id":id,"status":status,"text_agreement":agreement,"first_failure":reason,"features":f});
        writeln!(lines, "{row}")?;
        if reason.is_some() {
            writeln!(
                issues,
                "{}",
                json!({"id":id,"first_failure":reason,"risks":f.risks})
            )?
        }
        if (i + 1) % 1000 == 0 {
            println!("Analyzed {}/{}", i + 1, index.len())
        }
    }
    lines.flush()?;
    issues.flush()?;
    for (name, kinds) in [
        ("api_usage", &["api", "method"][..]),
        (
            "effect_types",
            &[
                "SetType",
                "SetCode",
                "SetProperty",
                "SetRange",
                "event",
                "setter",
            ][..],
        ),
        (
            "helpers",
            &["helper", "procedure", "constant", "lifecycle"][..],
        ),
        (
            "callbacks",
            &["callback", "function", "callback_binding"][..],
        ),
    ] {
        let group: BTreeMap<_, _> = counts
            .iter()
            .filter(|(k, _)| {
                k.split_once('/')
                    .is_some_and(|(prefix, _)| kinds.contains(&prefix))
            })
            .collect();
        save(out, &format!("{name}.json"), group)?;
    }
    let mut groups: Vec<_> = bundles.into_iter().collect();
    groups.sort_by_key(|(_, ids)| std::cmp::Reverse(ids.len()));
    save(
        out,
        "dependencies.json",
        groups
            .iter()
            .map(|(k, ids)| json!({"features":k,"ids":ids}))
            .collect::<Vec<_>>(),
    )?;
    save(out,"priorities.json",groups.iter().map(|(k,ids)|json!({"observed_bundle":k,"scripts_to_inspect":ids.len(),"sample":&ids[..ids.len().min(5)]})).collect::<Vec<_>>())?;
    let missing: Vec<_> = db
        .iter()
        .flat_map(|d| d.keys())
        .filter(|id| !index.contains_key(id))
        .collect();
    save(out, "missing_scripts.json", &missing)?;
    let summary = json!({"version":1,"scripts":index.len(),"parsed":parsed,"input_errors":index.len()-parsed,"cards":db.as_ref().map(|d|d.len()),"missing_scripts":missing.len(),"matched":matched,"candidates":candidates,"agreement":agreed,"semantic_rejections":rejected,"text_only_nonempty_on_rejections":text_only,"note":"Static mentions include unreachable code. Bundles are inspection counts, not predicted conversions. Unknown helper behavior is not inferred."});
    save(out, "summary.json", &summary)?;
    println!("{summary}");
    Ok(())
}
