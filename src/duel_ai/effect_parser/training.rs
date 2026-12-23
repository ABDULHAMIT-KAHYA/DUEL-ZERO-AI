//! CPU training with teacher forcing, minibatch gradient accumulation, Adam and checkpoints.
use super::{
    bpe::{BpeState, BpeTokenizer},
    dataset::EncodedExample,
    decoder::TreeTokenizer,
    model::{ModelState, Transformer},
    tensor::{Matrix, Rng},
    vocabulary::PAD_ID,
};
use crate::duel_effect::{Tree, VERSION};
use serde::{Deserialize, Serialize};
use std::{
    fs::{File, OpenOptions},
    io::{BufReader, BufWriter, Write},
    path::Path,
};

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
        for i in 0..values.len() {
            for j in 0..values[i].values().len() {
                let g = gradients[i].values()[j] * scale;
                let m = beta1 * first[i].values()[j] + (1. - beta1) * g;
                let v = beta2 * second[i].values()[j] + (1. - beta2) * g * g;
                let weight = values[i].values()[j]
                    - self.learning_rate * (m / bias1) / ((v / bias2).sqrt() + 1e-8);
                if !weight.is_finite() || !m.is_finite() || !v.is_finite() {
                    return Err("non-finite Adam update".into());
                }
                first[i].values_mut()[j] = m;
                second[i].values_mut()[j] = v;
                values[i].values_mut()[j] = weight;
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
    if examples.is_empty() {
        return Err("empty evaluation set".into());
    }
    let mut sum = 0.;
    let mut tokens = 0;
    for e in examples {
        let n = labels(e);
        sum += model.loss(&e.source, &e.target)? as f64 * n as f64;
        tokens += n;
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
        for &index in batch {
            let e = &data[index];
            let n = labels(e);
            let (loss, grads) = model.loss_and_gradients(&e.source, &e.target)?;
            sum += loss as f64 * n as f64;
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
        adam.update(model, &gradient)?;
        updates += 1;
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
        format: 1,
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
    if payload.format != 1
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
