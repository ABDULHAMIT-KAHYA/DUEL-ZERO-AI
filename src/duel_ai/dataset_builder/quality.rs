//! Deterministic connected-component splits and read-only leakage measurements.
//! Retain the v1 JSONL ABI. The sidecar is indexed by original card ID.
use super::*;
use crate::duel_ai::effect_parser::numeric::NumericContext;
use serde_json::Value;
use std::collections::BTreeMap;
fn source(e: &Example) -> String {
    norm(&NumericContext::extract(&e.text).0)
}
fn family(id: u64) -> Option<u64> {
    id.checked_sub(synthetic::BASE).map(|v| v / 10_000)
}
fn shape(e: &Example) -> String {
    fn mask(v: &mut Value) {
        match v {
            Value::Array(a) => a.iter_mut().for_each(mask),
            Value::Object(map) => {
                for (k, v) in map {
                    if k == "const" && v.is_number() {
                        *v = Value::Null
                    } else {
                        mask(v)
                    }
                }
            }
            _ => (),
        }
    }
    let mut v = json!(&e.tree.effects);
    mask(&mut v);
    v.to_string()
}
fn root(parent: &mut [usize], mut i: usize) -> usize {
    while parent[i] != i {
        parent[i] = parent[parent[i]];
        i = parent[i]
    }
    i
}
fn groups(rows: &[Example], db: &extraction::CardsDb) -> Vec<usize> {
    let mut parent: Vec<_> = (0..rows.len()).collect();
    let mut owners = BTreeMap::new();
    for (i, e) in rows.iter().enumerate() {
        let id = e.tree.card.0;
        let mut keys = vec![format!("text:{}", source(e)), format!("tree:{}", shape(e))];
        if let Some(f) = family(id) {
            keys.push(format!("family:{f}"))
        }
        if let Some(card) = db.get(&id) {
            keys.push(format!("name:{}", norm(&card.name)))
        }
        for key in keys {
            if let Some(j) = owners.insert(key, i) {
                let a = root(&mut parent, i);
                let b = root(&mut parent, j);
                parent[a.max(b)] = a.min(b);
            }
        }
    }
    (0..rows.len()).map(|i| root(&mut parent, i)).collect()
}
fn audit(train: &[Example], valid: &[Example], test: &[Example]) -> Value {
    let tokenizer = Dataset {
        examples: train.to_vec(),
    }
    .fit_input(768, 2);
    let mut token_sets = BTreeMap::new();
    let mut shapes = BTreeMap::new();
    let mut families = BTreeMap::new();
    let mut sources = BTreeMap::new();
    let mut overlaps = [0usize; 3];
    let mut unknown = [0usize; 3];
    for (i, rows) in [train, valid, test].into_iter().enumerate() {
        let bit = 1u8 << i;
        for e in rows {
            let ids = tokenizer.encode(&e.text);
            if ids.contains(&crate::duel_ai::effect_parser::vocabulary::UNK_ID) {
                unknown[i] += 1
            }
            let used = token_sets.entry(ids).or_insert(0u8);
            if i > 0 && *used & 1 != 0 {
                overlaps[i] += 1
            }
            *used |= bit;
            *shapes.entry(shape(e)).or_insert(0u8) |= bit;
            *sources.entry(source(e)).or_insert(0u8) |= bit;
            if let Some(f) = family(e.tree.card.0) {
                *families.entry(f).or_insert(0u8) |= bit
            }
        }
    }
    let shared = |v: Vec<&u8>| v.into_iter().filter(|m| m.count_ones() > 1).count();
    json!({"version":1,"bpe_merges_budget":768,"min_frequency":2,"unique_encoded_sources":token_sets.len(),
 "shared_encoded_sources":shared(token_sets.values().collect()),"shared_tree_shapes":shared(shapes.values().collect()),
 "shared_numeric_templates":shared(sources.values().collect()),"shared_synthetic_families":shared(families.values().collect()),
 "validation_rows_seen_in_train":overlaps[1],"test_rows_seen_in_train":overlaps[2],"rows_with_unknowns_train_valid_test":unknown})
}
pub fn inspect(dir: &Path) -> Result<()> {
    let (_, a, b, c) = load_sets(dir)?;
    println!(
        "{}",
        serde_json::to_string_pretty(&audit(&a.examples, &b.examples, &c.examples))?
    );
    Ok(())
}

pub(super) fn regroup(
    s: &mut synthetic::Splits,
    db: &extraction::CardsDb,
    approved: &BTreeSet<u64>,
    counts: &mut RealCounts,
    candidates: &mut [Value],
    records: &mut [Value],
    out: &Path,
) -> Result<()> {
    let mut rows: Vec<_> = s
        .train
        .drain(..)
        .chain(s.validation.drain(..))
        .chain(s.test.drain(..))
        .collect();
    rows.sort_by_key(|e| e.tree.card.0);
    let roots = groups(&rows, db);
    let ids: Vec<_> = rows.iter().map(|e| e.tree.card.0).collect();
    let mut dest = BTreeMap::new();
    let mut provenance = Vec::new();
    *counts = RealCounts {
        duplicates: counts.duplicates,
        ..Default::default()
    };
    for (e, r) in rows.into_iter().zip(roots) {
        let id = e.tree.card.0;
        let group = ids[r];
        let split = split_for(&format!("group-v1:{group}"));
        let quality = if family(id).is_some() {
            "synthetic"
        } else {
            let reviewed = approved.contains(&id);
            if !reviewed {
                counts.weak += 1
            }
            match split {
                Split::Train => {
                    counts.train += 1;
                    counts.reviewed_train += usize::from(reviewed)
                }
                Split::Validation => {
                    counts.validation += 1;
                    counts.reviewed_validation += usize::from(reviewed)
                }
                Split::Test => {
                    counts.test += 1;
                    counts.reviewed_test += usize::from(reviewed)
                }
            }
            if reviewed {
                "human_reviewed"
            } else {
                "weak_agreement"
            }
        };
        dest.insert(id, split);
        provenance.push(json!({"id":id,"quality":quality,"group":group,"split":split_name(split),"synthetic_family":family(id)}));
        match split {
            Split::Train => s.train.push(e),
            Split::Validation => s.validation.push(e),
            Split::Test => s.test.push(e),
        }
    }
    for row in candidates.iter_mut().chain(records.iter_mut()) {
        if row["dataset_split"].is_null() {
            continue;
        }
        let id = row["id"]
            .as_u64()
            .or_else(|| row["card"]["id"].as_u64())
            .ok_or("missing admitted ID")?;
        let split = *dest.get(&id).ok_or("lost admitted example")?;
        row["dataset_split"] = json!(split_name(split));
        if row.get("training_weak_label").is_some() {
            row["training_weak_label"] = json!(split == Split::Train)
        }
    }
    if s.train.is_empty() || s.validation.is_empty() || s.test.is_empty() {
        return Err("too few independent components to partition".into());
    }
    let report = audit(&s.train, &s.validation, &s.test);
    for name in [
        "shared_encoded_sources",
        "shared_tree_shapes",
        "shared_numeric_templates",
        "shared_synthetic_families",
    ] {
        if report[name] != 0 {
            return Err(format!("group split failed {name}: {report}").into());
        }
    }
    check_splits(s)?;
    create_output(out)?;
    extraction::write_jsonl(&out.join("provenance.jsonl"), provenance)?;
    fs::write(
        out.join("quality.json"),
        serde_json::to_vec_pretty(&report)?,
    )?;
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn variations_stay_together() {
        let s = synthetic::generate(8).unwrap();
        let rows: Vec<_> = s
            .train
            .into_iter()
            .chain(s.validation)
            .chain(s.test)
            .collect();
        let roots = groups(&rows, &Default::default());
        let mut seen = BTreeMap::new();
        for (e, g) in rows.iter().zip(roots) {
            let f = family(e.tree.card.0).unwrap();
            assert_eq!(*seen.entry(f).or_insert(g), g)
        }
        assert!(seen.len() > 20);
    }
}
