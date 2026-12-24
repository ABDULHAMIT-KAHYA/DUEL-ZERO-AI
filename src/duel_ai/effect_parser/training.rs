//! CPU / GPU training with teacher forcing, minibatch gradient accumulation, Adam and checkpoints.
use super::{
    bpe::{BpeState, BpeTokenizer},
    dataset::EncodedExample,
    decoder::TreeTokenizer,
    model::{ModelState, Transformer},
    tensor::{gpu_active, Matrix, Rng},
    vocabulary::PAD_ID,
};
use crate::duel_effect::{Tree, VERSION};
use serde::{Deserialize, Serialize};
use std::{
    fs::{File, OpenOptions},
    io::{BufReader, BufWriter, Write},
    path::Path,
};
/// Format 2 introduces source-grounded numerical references.
const CHECKPOINT_FORMAT: u16 = 3;
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Adam {
    pub learning_rate: f32,
    pub clip_norm: f32,
    step: u64,
    first: Vec<Matrix>,
    second: Vec<Matrix>,
}
impl Adam {
    pub fn new(model: &Transformer, learning_rate: f32, clip_norm: f32) -> Result<Self, String> {
        if !learning_rate.is_finite()
            || learning_rate <= 0.
            || !clip_norm.is_finite()
            || clip_norm <= 0.
        {
            return Err("invalid Adam settings".into());
        }
        let zero: Vec<_> = model
            .parameters()
            .iter()
            .map(|p| Matrix::zeros(p.value.rows(), p.value.cols()))
            .collect();
        Ok(Self {
            learning_rate,
            clip_norm,
            step: 0,
            first: zero.clone(),
            second: zero,
        })
    }
    fn validate(&self, model: &Transformer) -> Result<(), String> {
        if !self.learning_rate.is_finite()
            || self.learning_rate <= 0.
            || !self.clip_norm.is_finite()
            || self.clip_norm <= 0.
            || self.first.len() != model.parameters().len()
            || self.second.len() != model.parameters().len()
        {
            return Err("invalid Adam checkpoint".into());
        }
        for (i, p) in model.parameters().iter().enumerate() {
            if self.first[i].shape() != p.value.shape()
                || self.second[i].shape() != p.value.shape()
                || !self.first[i].valid()
                || !self.second[i].valid()
                || self.second[i].values().iter().any(|&x| x < 0.)
            {
                return Err(format!("invalid Adam moments at parameter {i}"));
            }
        }
        Ok(())
    }
    pub fn steps(&self) -> u64 {
        self.step
    }
    pub fn update(&mut self, model: &mut Transformer, gradients: &[Matrix]) -> Result<(), String> {
        self.validate(model)?;
        Matrix::materialize_many(&gradients.iter().collect::<Vec<_>>());
        if gradients.len() != model.parameters().len()
            || gradients
                .iter()
                .zip(model.parameters())
                .any(|(g, p)| g.shape() != p.value.shape() || !g.valid())
        {
            return Err("invalid parameter gradients".into());
        }
        let norm = gradients
            .iter()
            .flat_map(|g| g.values())
            .map(|&g| (g as f64).powi(2))
            .sum::<f64>()
            .sqrt();
        let scale = (self.clip_norm as f64 / norm.max(self.clip_norm as f64)) as f32;
        let step = self.step.checked_add(1).ok_or("Adam step overflow")?;
        let beta1 = 0.9_f32;
        let beta2 = 0.999_f32;
        let bias1 = 1. - beta1.powf(step as f32);
        let bias2 = 1. - beta2.powf(step as f32);
        // Stage the update, so a non-finite value never commits a partial step.
        let mut first = self.first.clone();
        let mut second = self.second.clone();
        let mut values: Vec<_> = model.parameters().iter().map(|p| p.value.clone()).collect();
        if gpu_active() {
            for i in 0..values.len() {
                let (rows, cols) = values[i].shape();
                let len = rows.checked_mul(cols).ok_or("Adam dimensions overflow")?;
                let packed = Matrix::gpu_op(
                    20,
                    &[&values[i], &first[i], &second[i], &gradients[i]],
                    1,
                    3 * len,
                    len,
                    [
                        scale.to_bits(),
                        self.learning_rate.to_bits(),
                        bias1.to_bits(),
                        bias2.to_bits(),
                    ],
                )
                .unwrap();
                values[i] = packed.slice_cols(0, len).reshape_matrix(rows, cols);
                first[i] = packed.slice_cols(len, len).reshape_matrix(rows, cols);
                second[i] = packed.slice_cols(2 * len, len).reshape_matrix(rows, cols);
            }
            let read: Vec<_> = values.iter().chain(&first).chain(&second).collect();
            Matrix::materialize_many(&read);
            if read.iter().any(|m| !m.valid())
                || second.iter().any(|m| m.values().iter().any(|&v| v < 0.))
            {
                return Err("non-finite Adam update".into());
            }
        } else {
            for i in 0..values.len() {
                let weights = values[i].values_mut();
                let first = first[i].values_mut();
                let second = second[i].values_mut();
                for (j, &grad) in gradients[i].values().iter().enumerate() {
                    let g = grad * scale;
                    let m = beta1 * first[j] + (1. - beta1) * g;
                    let v = beta2 * second[j] + (1. - beta2) * g * g;
                    let weight =
                        weights[j] - self.learning_rate * (m / bias1) / ((v / bias2).sqrt() + 1e-8);
                    if !weight.is_finite() || !m.is_finite() || !v.is_finite() {
                        return Err("non-finite Adam update".into());
                    }
                    first[j] = m;
                    second[j] = v;
                    weights[j] = weight;
                }
            }
        }
        for (p, value) in model.parameters_mut().iter_mut().zip(values) {
            p.value = value;
        }
        self.first = first;
        self.second = second;
        self.step = step;
        Ok(())
    }
}
#[derive(Clone, Copy, Debug)]
pub struct EpochStats {
    pub mean_loss: f32,
    pub tokens: usize,
    pub updates: usize,
}
fn labels(e: &EncodedExample) -> usize {
    e.target.iter().skip(1).filter(|&&id| id != PAD_ID).count()
}
pub fn mean_loss(model: &Transformer, examples: &[EncodedExample]) -> Result<f32, String> {
    mean_loss_with_progress(model, examples, |_, _| {})
}

/// Same evaluation math; reports completed examples and token-weighted running loss.
pub fn mean_loss_with_progress(
    model: &Transformer,
    examples: &[EncodedExample],
    mut progress: impl FnMut(usize, Option<f32>),
) -> Result<f32, String> {
    if examples.is_empty() {
        return Err("empty evaluation set".into());
    }
    let mut sum = 0.;
    let mut tokens = 0;
    if gpu_active() {
        for (chunk_index, chunk) in examples.chunks(8).enumerate() {
            let losses = chunk
                .iter()
                .map(|e| model.loss_matrix(&e.source, &e.target))
                .collect::<Result<Vec<_>, _>>()?;
            Matrix::materialize_many(&losses.iter().collect::<Vec<_>>());
            for (index, (e, loss)) in chunk.iter().zip(losses).enumerate() {
                let value = loss[(0, 0)];
                if !value.is_finite() {
                    return Err("non-finite loss".into());
                }
                let n = labels(e);
                sum += value as f64 * n as f64;
                tokens += n;
                progress(
                    chunk_index * 8 + index + 1,
                    (tokens > 0).then(|| (sum / tokens as f64) as f32),
                );
            }
        }
    } else {
        for (index, e) in examples.iter().enumerate() {
            let n = labels(e);
            sum += model.loss(&e.source, &e.target)? as f64 * n as f64;
            tokens += n;
            progress(
                index + 1,
                (tokens > 0).then(|| (sum / tokens as f64) as f32),
            );
        }
    }
    if tokens == 0 {
        return Err("no target labels".into());
    }
    Ok((sum / tokens as f64) as f32)
}

/// Each example contributes the sum of its per-token gradients.
/// Padded storage is optional. Gradients from independent samples are accumulated
/// before the same minibatch update, which avoids a large padded attention matrix.
pub fn train_epoch(
    model: &mut Transformer,
    adam: &mut Adam,
    data: &[EncodedExample],
    batch_size: usize,
    seed: u64,
) -> Result<EpochStats, String> {
    train_epoch_with_progress(model, adam, data, batch_size, seed, |_| {})
}

/// Emitted only after a successful optimizer update.
#[derive(Clone, Copy, Debug)]
pub struct BatchProgress {
    pub completed_batches: usize,
    pub epoch_tokens: usize,
    pub optimizer_steps: u64,
    pub batch_loss: f32,
    pub mean_loss: f32,
}

pub fn train_epoch_with_progress(
    model: &mut Transformer,
    adam: &mut Adam,
    data: &[EncodedExample],
    batch_size: usize,
    seed: u64,
    mut progress: impl FnMut(BatchProgress),
) -> Result<EpochStats, String> {
    if data.is_empty() || batch_size == 0 {
        return Err("empty training set or batch size".into());
    }
    let mut order: Vec<_> = (0..data.len()).collect();
    let mut rng = Rng::new(seed);
    for i in (1..order.len()).rev() {
        let j = rng.index(i + 1);
        order.swap(i, j);
    }
    let mut sum = 0.;
    let mut tokens = 0;
    let mut updates = 0;
    for batch in order.chunks(batch_size) {
        let mut gradient: Vec<_> = model
            .parameters()
            .iter()
            .map(|p| Matrix::zeros(p.value.rows(), p.value.cols()))
            .collect();
        let mut n_batch = 0;
        let mut batch_sum = 0.0_f64;
        let mut pending_losses = Vec::new();
        for &index in batch {
            let e = &data[index];
            let n = labels(e);
            let grads = if gpu_active() {
                let (loss, grads) = model.loss_gradient_matrices(&e.source, &e.target)?;
                pending_losses.push((loss, n));
                grads
            } else {
                let (loss, grads) = model.loss_and_gradients(&e.source, &e.target)?;
                sum += loss as f64 * n as f64;
                batch_sum += loss as f64 * n as f64;
                grads
            };
            tokens += n;
            n_batch += n;
            for (total, g) in gradient.iter_mut().zip(grads) {
                total.add_inplace(&g.scale(n as f32));
            }
        }
        if n_batch == 0 {
            return Err("no labels in batch".into());
        }
        for g in &mut gradient {
            *g = g.scale(1. / n_batch as f32);
        }
        if !pending_losses.is_empty() {
            let read: Vec<_> = pending_losses
                .iter()
                .map(|(m, _)| m)
                .chain(gradient.iter())
                .collect();
            Matrix::materialize_many(&read);
            for (loss, n) in pending_losses {
                let loss = loss[(0, 0)];
                if !loss.is_finite() {
                    return Err("non-finite loss".into());
                }
                sum += loss as f64 * n as f64;
                batch_sum += loss as f64 * n as f64;
            }
        }
        adam.update(model, &gradient)?;
        updates += 1;
        progress(BatchProgress {
            completed_batches: updates,
            epoch_tokens: tokens,
            optimizer_steps: adam.steps(),
            batch_loss: (batch_sum / n_batch as f64) as f32,
            mean_loss: (sum / tokens as f64) as f32,
        });
    }
    Ok(EpochStats {
        mean_loss: (sum / tokens as f64) as f32,
        tokens,
        updates,
    })
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Checkpoint {
    format: u16,
    tree_version: u16,
    schema: serde_json::Value,
    output_tokens: Vec<String>,
    input: BpeState,
    model: ModelState,
    optimizer: Adam,
    completed_epochs: u64,
}
pub struct Restored {
    pub input: BpeTokenizer,
    pub output: TreeTokenizer,
    pub model: Transformer,
    pub optimizer: Adam,
    pub completed_epochs: u64,
}
fn check_dimensions(
    input: &BpeTokenizer,
    output: &TreeTokenizer,
    model: &Transformer,
) -> Result<(), String> {
    if model.config().source_vocab != input.vocab_size()
        || model.config().target_vocab != output.vocab_size()
    {
        return Err("model/tokenizer vocabulary dimensions disagree".into());
    }
    Ok(())
}
/// Creates a new checkpoint. Existing files are never overwritten.
pub fn save_checkpoint(
    path: &Path,
    input: &BpeTokenizer,
    output: &TreeTokenizer,
    model: &Transformer,
    adam: &Adam,
    completed_epochs: u64,
) -> Result<(), String> {
    check_dimensions(input, output, model)?;
    adam.validate(model)?;
    let payload = Checkpoint {
        format: CHECKPOINT_FORMAT,
        tree_version: VERSION,
        schema: Tree::schema().as_value().clone(),
        output_tokens: output.tokens().to_vec(),
        input: input.state(),
        model: model.state(),
        optimizer: adam.clone(),
        completed_epochs,
    };
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| e.to_string())?;
    let mut writer = BufWriter::new(file);
    serde_json::to_writer(&mut writer, &payload).map_err(|e| e.to_string())?;
    writer.flush().map_err(|e| e.to_string())
}
pub fn load_checkpoint(path: &Path) -> Result<Restored, String> {
    let file = File::open(path).map_err(|e| e.to_string())?;
    if file.metadata().map_err(|e| e.to_string())?.len() > 512 * 1024 * 1024 {
        return Err("checkpoint exceeds 512 MiB".into());
    }
    let payload: Checkpoint =
        serde_json::from_reader(BufReader::new(file)).map_err(|e| e.to_string())?;
    let output = TreeTokenizer::new()?;
    if payload.format != CHECKPOINT_FORMAT
        || payload.tree_version != VERSION
        || payload.schema != *Tree::schema().as_value()
        || payload.output_tokens != output.tokens()
    {
        return Err(
            "checkpoint is incompatible with the current effect grammar or output IDs".into(),
        );
    }
    let input = BpeTokenizer::from_state(payload.input)?;
    let model = Transformer::from_state(payload.model)?;
    check_dimensions(&input, &output, &model)?;
    payload.optimizer.validate(&model)?;
    Ok(Restored {
        input,
        output,
        model,
        optimizer: payload.optimizer,
        completed_epochs: payload.completed_epochs,
    })
}

#[cfg(test)]
mod progress_tests {
    use super::*;
    use crate::{
        duel_ai::effect_parser::{
            model::Config,
            vocabulary::{BOS_ID, EOS_ID},
        },
        duel_effect::CardId,
    };

    #[test]
    fn callbacks_observe_updates_without_changing_training_or_evaluation() {
        let samples = [
            EncodedExample {
                card: CardId(1),
                source: vec![BOS_ID, 4, EOS_ID],
                target: vec![BOS_ID, 5, EOS_ID, PAD_ID],
            },
            EncodedExample {
                card: CardId(2),
                source: vec![BOS_ID, 5, EOS_ID],
                target: vec![BOS_ID, 6, 7, EOS_ID],
            },
        ];
        let mut a = Transformer::new(Config::tiny(16, 20), 42).unwrap();
        let mut b = Transformer::new(Config::tiny(16, 20), 42).unwrap();
        let mut adam_a = Adam::new(&a, 0.001, 1.0).unwrap();
        let mut adam_b = Adam::new(&b, 0.001, 1.0).unwrap();
        let baseline = train_epoch(&mut a, &mut adam_a, &samples, 1, 9).unwrap();
        let mut events = Vec::new();
        let observed =
            train_epoch_with_progress(&mut b, &mut adam_b, &samples, 1, 9, |p| events.push(p))
                .unwrap();
        assert_eq!(events.len(), 2);
        assert_eq!(events[0].optimizer_steps, 1);
        assert_eq!(events[1].optimizer_steps, 2);
        assert_eq!(events[1].epoch_tokens, 5);
        assert_eq!(events[1].mean_loss, observed.mean_loss);
        assert_eq!(baseline.mean_loss, observed.mean_loss);
        assert_eq!(
            serde_json::to_vec(&a.state()).unwrap(),
            serde_json::to_vec(&b.state()).unwrap()
        );
        assert_eq!(
            serde_json::to_vec(&adam_a).unwrap(),
            serde_json::to_vec(&adam_b).unwrap()
        );
        let mut validation = Vec::new();
        let loss =
            mean_loss_with_progress(&b, &samples, |done, loss| validation.push((done, loss)))
                .unwrap();
        assert_eq!(validation.len(), 2);
        assert_eq!(validation[1], (2, Some(loss)));
        assert_eq!(loss, mean_loss(&a, &samples).unwrap());
    }
}
