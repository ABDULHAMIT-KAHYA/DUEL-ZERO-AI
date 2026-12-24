//! Resumable model candidate generation. Nothing here marks a prediction approved.
use crate::{
    duel_ai::{
        dataset_builder::card_context,
        effect_parser::inference::generate_neutral,
        extraction::{load_cards, Result},
    },
    duel_effect::CardId,
};
use serde_json::{json, Value};
use std::{fs, io::Read, path::Path};
struct Lock(std::path::PathBuf);
impl Drop for Lock {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}
fn digest(path: &Path) -> Result<u64> {
    let mut f = fs::File::open(path)?;
    let mut b = [0; 32768];
    let mut h = 0xcbf29ce484222325u64;
    loop {
        let n = f.read(&mut b)?;
        if n == 0 {
            break;
        }
        for x in &b[..n] {
            h = (h ^ u64::from(*x)).wrapping_mul(0x100000001b3)
        }
    }
    Ok(h)
}
pub fn run(cards: &Path, model: &Path, out: &Path, limit: usize, budget: usize) -> Result<()> {
    if limit == 0 || budget == 0 {
        return Err("limit and budget must be positive".into());
    }
    let checkpoint = if model.is_dir() {
        super::trainer::latest(model)?
    } else {
        model.to_path_buf()
    };
    let fingerprint = digest(&checkpoint)?;
    let saved = super::trainer::open_model(&checkpoint)?;
    let db = load_cards(cards)?;
    fs::create_dir_all(out)?;
    let lock = out.join("writer.lock");
    fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&lock)
        .map_err(|e| {
            format!("output writer lock: {e}; remove stale lock only when no process is running")
        })?;
    let _lock = Lock(lock);
    let manifest = out.join("model.json");
    let value =
        json!({"fingerprint":fingerprint,"schema":crate::duel_effect::VERSION,"max_tokens":budget});
    if manifest.exists() {
        if serde_json::from_slice::<Value>(&fs::read(&manifest)?)? != value {
            return Err("output directory belongs to a different model or budget".into());
        }
    } else {
        fs::write(&manifest, serde_json::to_vec_pretty(&value)?)?;
    }
    let mut count = 0;
    let mut valid = 0;
    let mut failed = 0;
    for c in db.values() {
        let dest = out.join(format!("{}.json", c.id));
        if dest.exists() {
            let old: Value = serde_json::from_slice(&fs::read(&dest)?)?;
            if old["card"] == serde_json::to_value(c)? {
                continue;
            }
            return Err(format!("card {} changed; use a fresh output directory", c.id).into());
        }
        if count >= limit {
            break;
        }
        let item = match generate_neutral(
            &saved.model,
            &saved.input,
            &saved.output,
            CardId(c.id),
            &card_context(c),
            budget,
        ) {
            Ok(p) => {
                valid += 1;
                json!({"card":c,"status":"pending_review","tree":p.tree})
            }
            Err(e) => {
                failed += 1;
                json!({"card":c,"status":"generation_failed","reason":e})
            }
        };
        let tmp = out.join(format!(".{}-{}.partial", c.id, std::process::id()));
        use std::io::Write;
        let mut f = fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&tmp)?;
        f.write_all(&serde_json::to_vec(&item)?)?;
        f.sync_all()?;
        drop(f);
        if dest.exists() {
            return Err("concurrent output writer detected".into());
        }
        fs::rename(tmp, dest)?;
        count += 1;
        if count % 10 == 0 {
            println!("New {count} | candidate {valid} | failed {failed}")
        }
    }
    println!("Completed {count} new cards ({valid} pending review, {failed} failed); no automatic semantic approvals.");
    Ok(())
}
