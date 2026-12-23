use super::{CardsDb, Entry, Result, Status, Store};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{
    collections::BTreeMap,
    fs::{self, File, OpenOptions},
    io::{BufWriter, Write},
    path::Path,
};

#[derive(Debug, Default, Serialize, Deserialize)]
pub struct Counts {
    pub approved: usize,
    pub pending: usize,
    pub unsupported: usize,
    pub rejected: usize,
    pub stale_or_missing: usize,
}
pub fn counts(store: &Store, db: &CardsDb) -> Counts {
    let mut c = Counts::default();
    for card in db.values() {
        match store
            .get(card.id)
            .filter(|e| e.current(card))
            .map(|e| &e.status)
        {
            Some(Status::Approved) => c.approved += 1,
            Some(Status::Pending) => c.pending += 1,
            Some(Status::Unsupported) => c.unsupported += 1,
            Some(Status::Rejected) => c.rejected += 1,
            None => c.stale_or_missing += 1,
        }
    }
    c
}
pub fn write_jsonl<T: Serialize>(path: &Path, items: impl IntoIterator<Item = T>) -> Result<()> {
    let mut writer = BufWriter::new(OpenOptions::new().create_new(true).write(true).open(path)?);
    for item in items {
        serde_json::to_writer(&mut writer, &item)?;
        writer.write_all(b"\n")?;
    }
    writer.flush()?;
    writer.get_ref().sync_all()?;
    Ok(())
}
pub fn review_queue(store: &Store, db: &CardsDb) -> Vec<Entry> {
    store
        .entries()
        .filter(|e| {
            e.status != Status::Approved && db.get(&e.card.id).is_some_and(|c| e.current(c))
        })
        .cloned()
        .collect()
}
// Group identical normalized text OR name, transitively. This does not guarantee
// separation of archetypes or near-duplicate paraphrases.
fn root(parents: &mut [usize], mut i: usize) -> usize {
    while parents[i] != i {
        parents[i] = parents[parents[i]];
        i = parents[i];
    }
    i
}
fn normalized(s: &str) -> String {
    s.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}
fn hash(seed: u64, text: &str) -> u64 {
    text.bytes().fold(0xcbf29ce484222325u64 ^ seed, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
    })
}
#[derive(Debug, Serialize, Deserialize)]
pub struct Manifest {
    pub schema_version: u16,
    pub seed: u64,
    pub train: usize,
    pub validation: usize,
    pub test: usize,
    pub catalogue_counts: Counts,
}
pub fn export(store: &Store, db: &CardsDb, dir: &Path, seed: u64) -> Result<Manifest> {
    let approved: Vec<_> = store
        .entries()
        .filter(|e| {
            e.status == Status::Approved && db.get(&e.card.id).is_some_and(|c| e.current(c))
        })
        .collect();
    let mut parents: Vec<_> = (0..approved.len()).collect();
    let mut names = BTreeMap::new();
    let mut texts = BTreeMap::new();
    for (i, e) in approved.iter().enumerate() {
        for other in [
            names.insert(normalized(&e.card.name), i),
            texts.insert(normalized(&e.card.text), i),
        ]
        .into_iter()
        .flatten()
        {
            let a = root(&mut parents, i);
            let b = root(&mut parents, other);
            parents[a.max(b)] = a.min(b);
        }
    }
    let mut sets: [Vec<ValueRecord>; 3] = Default::default();
    let mut trace = Vec::new();
    for (i, e) in approved.iter().enumerate() {
        let representative = approved[root(&mut parents, i)].card.id;
        let bucket = hash(seed, &representative.to_string()) % 100;
        let split = if bucket < 80 {
            0
        } else if bucket < 90 {
            1
        } else {
            2
        };
        let tree = e.checked_tree()?;
        sets[split].push(ValueRecord {
            text: e.card.text.clone(),
            tree: serde_json::from_str(&tree.encode()?)?,
        });
        trace.push(json!({"card":e.card.id,"revision":e.revision,"reviewer":e.reviewer,"source":e.source,"split":(["train","validation","test"][split])}));
    }
    let manifest = Manifest {
        schema_version: crate::duel_effect::VERSION,
        seed,
        train: sets[0].len(),
        validation: sets[1].len(),
        test: sets[2].len(),
        catalogue_counts: counts(store, db),
    };
    // New directory only; manifest is the completion marker. An interrupted export
    // is not a usable dataset until the manifest exists.
    fs::create_dir(dir)?;
    for (name, records) in ["train.jsonl", "validation.jsonl", "test.jsonl"]
        .into_iter()
        .zip(sets)
    {
        write_jsonl(&dir.join(name), records)?;
    }
    write_jsonl(&dir.join("provenance.jsonl"), trace)?;
    let mut file = File::create(dir.join("manifest.json"))?;
    serde_json::to_writer_pretty(&mut file, &manifest)?;
    file.sync_all()?;
    Ok(manifest)
}
#[derive(Serialize)]
struct ValueRecord {
    text: String,
    tree: serde_json::Value,
}
