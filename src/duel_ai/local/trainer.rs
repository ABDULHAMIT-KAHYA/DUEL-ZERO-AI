//! Local Rust training with deterministic epochs and dataset-bound checkpoints.
use super::config;
use crate::duel_ai::backend::{
    benchmark::select_training_backend, device::DevicePreference, scheduler::Scheduler,
};
use crate::duel_ai::effect_parser::tensor::with_shared_scheduler;
use crate::duel_ai::{
    dataset_builder,
    effect_parser::{
        decoder::TreeTokenizer,
        model::Transformer,
        training::{
            load_checkpoint, mean_loss_with_progress, save_checkpoint, train_epoch_with_progress,
            Adam, Restored,
        },
    },
    extraction::Result,
    monitor,
};
use serde::{Deserialize, Serialize};
use std::rc::Rc;
use std::{
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
};
#[derive(Debug, Serialize, Deserialize, PartialEq, Eq)]
struct Run {
    format: u16,
    fingerprint: u64,
    preset: String,
    batch: usize,
    seed: u64,
}
/// Stable integrity fingerprint (not a cryptographic signature). Covers every split.
pub fn fingerprint(dir: &Path) -> Result<u64> {
    let mut h = 0xcbf29ce484222325u64;
    for n in [
        "manifest.json",
        "train.jsonl",
        "validation.jsonl",
        "test.jsonl",
    ] {
        for b in n.bytes() {
            h = (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
        }
        let mut f = fs::File::open(dir.join(n))?;
        let mut buf = [0; 32768];
        loop {
            let count = f.read(&mut buf)?;
            if count == 0 {
                break;
            }
            for b in &buf[..count] {
                h = (h ^ u64::from(*b)).wrapping_mul(0x100000001b3)
            }
        }
    }
    Ok(h)
}
struct Lock(PathBuf);
impl Drop for Lock {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}
fn lock(dir: &Path) -> Result<Lock> {
    fs::create_dir_all(dir)?;
    let p = dir.join("writer.lock");
    fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&p)
        .map_err(|e| {
            format!(
                "{}: {e}; remove stale lock only when training is stopped",
                p.display()
            )
        })?;
    Ok(Lock(p))
}
pub fn latest(dir: &Path) -> Result<PathBuf> {
    let mut found = Vec::new();
    for ent in fs::read_dir(dir)? {
        let p = ent?.path();
        if let Some(epoch) = p
            .file_name()
            .and_then(|s| s.to_str())
            .and_then(|s| s.strip_prefix("epoch-"))
            .and_then(|s| s.strip_suffix(".json"))
            .and_then(|s| s.parse::<u64>().ok())
        {
            found.push((epoch, p))
        }
    }
    found.sort_by_key(|x| x.0);
    found
        .pop()
        .map(|x| x.1)
        .ok_or("no completed checkpoint".into())
}
pub fn open_model(path: &Path) -> Result<Restored> {
    let (dir, checkpoint) = if path.is_dir() {
        (path, latest(path)?)
    } else {
        (
            path.parent().ok_or("checkpoint needs a run directory")?,
            path.to_path_buf(),
        )
    };
    let meta: Run = serde_json::from_slice(&fs::read(dir.join("run.json"))?)?;
    if meta.format != 2 {
        return Err("not a compatible neutral-ID local model run".into());
    }
    Ok(load_checkpoint(&checkpoint)?)
}
pub fn assert_dataset(dir: &Path, run: &Path) -> Result<()> {
    let meta: Run = serde_json::from_slice(&fs::read(run.join("run.json"))?)?;
    if meta.format != 2 || meta.fingerprint != fingerprint(dir)? {
        return Err("checkpoint was trained with a different dataset".into());
    }
    Ok(())
}
pub fn train(
    dataset: &Path,
    run: &Path,
    epochs: u64,
    preset: &str,
    batch: usize,
    preference: DevicePreference,
) -> Result<()> {
    if epochs == 0 || batch == 0 {
        return Err("epochs and batch must be positive".into());
    }
    let (_, train, valid, _) = dataset_builder::load_sets(dataset)?;
    let _lock = lock(run)?;
    monitor::stage("Fingerprint dataset", None);
    let meta = Run {
        format: 2,
        fingerprint: fingerprint(dataset)?,
        preset: preset.into(),
        batch,
        seed: 42,
    };
    let meta_path = run.join("run.json");
    monitor::stage("Restore or initialize model", None);
    let mut saved = if meta_path.exists() {
        let old: Run = serde_json::from_slice(&fs::read(&meta_path)?)?;
        if old != meta {
            return Err("dataset, preset or batch changed; choose a new run directory".into());
        }
        match latest(run) {
            Ok(p) => Some(load_checkpoint(&p)?),
            Err(_) => None,
        }
    } else {
        if latest(run).is_ok() {
            return Err("checkpoint exists without run metadata".into());
        }
        let mut f = fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&meta_path)?;
        f.write_all(&serde_json::to_vec_pretty(&meta)?)?;
        f.sync_all()?;
        None
    };
    if saved.is_none() {
        monitor::stage("Fit input tokenizer", None);
        let input = train.fit_input(768, 2);
        let output = TreeTokenizer::new()?;
        let c = config::model(preset, input.vocab_size(), output.vocab_size())?;
        let model = Transformer::new(c, meta.seed)?;
        let optimizer = Adam::new(&model, 0.001, 1.0)?;
        saved = Some(Restored {
            input,
            output,
            model,
            optimizer,
            completed_epochs: 0,
        });
    }
    let mut s = saved.ok_or("model construction failed")?;
    monitor::stage("Encode training and validation sets", Some(2));
    let c = s.model.config();
    let training = train.encode_neutral(&s.input, &s.output, c.max_source_len, c.max_target_len)?;
    monitor::advance(1);
    let validation =
        valid.encode_neutral(&s.input, &s.output, c.max_source_len, c.max_target_len)?;
    monitor::advance(2);
    monitor::stage("Benchmark / initialize backend", None);
    let (scheduler, selection) = if preference == DevicePreference::Auto {
        select_training_backend(&s.model, &s.optimizer, &training, batch)?
    } else {
        (
            Rc::new(Scheduler::new(preference)?),
            String::from("explicit selection"),
        )
    };
    let device = format!(
        "{} | {} | {}",
        scheduler.kind(),
        scheduler.name(),
        selection
    );
    with_shared_scheduler(scheduler, || {
        monitor::begin_training(
            epochs,
            s.completed_epochs,
            s.optimizer.steps(),
            s.optimizer.learning_rate,
        );
        monitor::model_info(format!(
        "{device} | Rust Transformer | parameters {} | train {} | validation {} | completed epochs {}",
        s.model.parameter_count(),
        training.len(),
        validation.len(),
        s.completed_epochs
    ));
        monitor::stage("Initial validation", Some(validation.len()));
        let _ = mean_loss_with_progress(&s.model, &validation, report_validation)?;
        for _ in 0..epochs {
            let ep = s.completed_epochs.checked_add(1).ok_or("epoch overflow")?;
            monitor::begin_epoch(ep, training.len().div_ceil(batch));
            let stats = train_epoch_with_progress(
                &mut s.model,
                &mut s.optimizer,
                &training,
                batch,
                meta.seed.wrapping_add(ep),
                |p| {
                    monitor::batch_finished(
                        p.completed_batches,
                        p.epoch_tokens,
                        p.optimizer_steps,
                        p.batch_loss,
                        p.mean_loss,
                    )
                },
            )?;
            monitor::stage("Validation", Some(validation.len()));
            let val = mean_loss_with_progress(&s.model, &validation, report_validation)?;
            monitor::stage("Save checkpoint", Some(1));
            let path = run.join(format!("epoch-{ep:06}.json"));
            let tmp = run.join(format!(".epoch-{ep:06}-{}.partial", std::process::id()));
            if path.exists() {
                return Err("checkpoint already exists".into());
            }
            save_checkpoint(&tmp, &s.input, &s.output, &s.model, &s.optimizer, ep)?;
            fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open(&tmp)?
                .sync_all()?;
            fs::rename(tmp, &path)?;
            s.completed_epochs = ep;
            monitor::epoch_saved();
            monitor::checkpoint(ep, stats.mean_loss, val, path.display().to_string());
        }
        Ok(())
    })
}

fn report_validation(done: usize, loss: Option<f32>) {
    if let Some(loss) = loss {
        monitor::validation(done, loss);
    } else {
        monitor::advance(done);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn resume_uses_same_corpus_and_rejects_changed_data() {
        let root =
            std::env::temp_dir().join(format!("duelzero-local-train-{}", std::process::id()));
        if root.exists() {
            panic!("test directory already exists: {}", root.display())
        }
        fs::create_dir(&root).unwrap();
        struct Cleanup(PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }
        let _cleanup = Cleanup(root.clone());
        let data = root.join("dataset");
        dataset_builder::prepare_synthetic(&data, 8).unwrap();
        let hash = fingerprint(&data).unwrap();
        assert_eq!(hash, fingerprint(&data).unwrap());
        let run = root.join("run");
        // Metadata verification without running expensive training in unit tests.
        fs::create_dir(&run).unwrap();
        let meta = Run {
            format: 2,
            fingerprint: hash,
            preset: "tiny".into(),
            batch: 8,
            seed: 42,
        };
        fs::write(run.join("run.json"), serde_json::to_vec(&meta).unwrap()).unwrap();
        assert!(assert_dataset(&data, &run).is_ok());
        let mut log = fs::OpenOptions::new()
            .append(true)
            .open(data.join("train.jsonl"))
            .unwrap();
        log.write_all(b"\n").unwrap();
        assert!(assert_dataset(&data, &run).is_err());
    }
}
