//! Trainable encoder-decoder Transformer. CPU f32 reference implementation.
//! Each encoder and decoder block has its own parameters. Post-norm residuals,
//! sinusoidal positions, ReLU feed-forward layers and no dropout.
use super::{
    attention::MultiHead,
    autograd::{Tape, Var},
    embedding::Embedding,
    layers::{Builder, FeedForward, LayerNorm, Linear, Parameter},
    tensor::Matrix,
    vocabulary::{BOS_ID, PAD_ID},
};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub source_vocab: usize,
    pub target_vocab: usize,
    pub d_model: usize,
    pub heads: usize,
    pub d_ff: usize,
    pub encoder_layers: usize,
    pub decoder_layers: usize,
    pub max_source_len: usize,
    pub max_target_len: usize,
}
impl Config {
    pub fn tiny(source_vocab: usize, target_vocab: usize) -> Self {
        Self {
            source_vocab,
            target_vocab,
            d_model: 16,
            heads: 2,
            d_ff: 32,
            encoder_layers: 1,
            decoder_layers: 1,
            max_source_len: 512,
            max_target_len: 2048,
        }
    }
    pub fn validate(&self) -> Result<(), String> {
        if self.source_vocab < 4
            || self.target_vocab < 4
            || self.source_vocab > 100_000
            || self.target_vocab > 100_000
            || self.d_model == 0
            || self.d_model > 1024
            || self.heads == 0
            || self.d_model % self.heads != 0
            || self.d_ff == 0
            || self.d_ff > 4096
            || !(1..=12).contains(&self.encoder_layers)
            || !(1..=12).contains(&self.decoder_layers)
            || !(2..=4096).contains(&self.max_source_len)
            || !(2..=4096).contains(&self.max_target_len)
        {
            return Err("invalid model dimensions or sequence limits".into());
        }
        let d = self.d_model as u64;
        let ff = self.d_ff as u64;
        let enc = 4 * d * d + 2 * d * ff + 9 * d + ff;
        let dec = 8 * d * d + 2 * d * ff + 15 * d + ff;
        let estimate = (self.source_vocab as u64 + 2 * self.target_vocab as u64) * d
            + self.target_vocab as u64
            + enc * self.encoder_layers as u64
            + dec * self.decoder_layers as u64;
        if estimate > 10_000_000 {
            return Err("reference model exceeds 10M parameters".into());
        }
        Ok(())
    }
}
#[derive(Clone, Debug)]
struct Encoder {
    attention: MultiHead,
    norm1: LayerNorm,
    ff: FeedForward,
    norm2: LayerNorm,
}
impl Encoder {
    fn new(b: &mut Builder, name: &str, c: &Config) -> Self {
        let d = c.d_model;
        Self {
            attention: MultiHead::new(b, &format!("{name}.self"), d, c.heads),
            norm1: LayerNorm::new(b, &format!("{name}.norm1"), d),
            ff: FeedForward::new(b, &format!("{name}.ff"), d, c.d_ff),
            norm2: LayerNorm::new(b, &format!("{name}.norm2"), d),
        }
    }
    fn forward(&self, t: &mut Tape, x: Var, mask: &[bool]) -> Var {
        let a = self.attention.forward(t, x, x, mask, false);
        let residual = t.add(x, a);
        let x = self.norm1.forward(t, residual);
        let f = self.ff.forward(t, x);
        let residual = t.add(x, f);
        self.norm2.forward(t, residual)
    }
}
#[derive(Clone, Debug)]
struct Decoder {
    attention: MultiHead,
    cross: MultiHead,
    norm1: LayerNorm,
    norm2: LayerNorm,
    norm3: LayerNorm,
    ff: FeedForward,
}
impl Decoder {
    fn new(b: &mut Builder, name: &str, c: &Config) -> Self {
        let d = c.d_model;
        Self {
            attention: MultiHead::new(b, &format!("{name}.self"), d, c.heads),
            cross: MultiHead::new(b, &format!("{name}.cross"), d, c.heads),
            norm1: LayerNorm::new(b, &format!("{name}.norm1"), d),
            norm2: LayerNorm::new(b, &format!("{name}.norm2"), d),
            norm3: LayerNorm::new(b, &format!("{name}.norm3"), d),
            ff: FeedForward::new(b, &format!("{name}.ff"), d, c.d_ff),
        }
    }
    fn forward(
        &self,
        t: &mut Tape,
        x: Var,
        memory: Var,
        source_mask: &[bool],
        target_mask: &[bool],
    ) -> Var {
        let a = self.attention.forward(t, x, x, target_mask, true);
        let residual = t.add(x, a);
        let x = self.norm1.forward(t, residual);
        let a = self.cross.forward(t, x, memory, source_mask, false);
        let residual = t.add(x, a);
        let x = self.norm2.forward(t, residual);
        let f = self.ff.forward(t, x);
        let residual = t.add(x, f);
        self.norm3.forward(t, residual)
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelState {
    pub config: Config,
    pub parameters: Vec<Parameter>,
}
#[derive(Clone, Debug)]
pub struct Transformer {
    config: Config,
    parameters: Vec<Parameter>,
    source_embed: Embedding,
    target_embed: Embedding,
    encoders: Vec<Encoder>,
    decoders: Vec<Decoder>,
    projection: Linear,
}
impl Transformer {
    pub fn new(config: Config, seed: u64) -> Result<Self, String> {
        config.validate()?;
        let mut b = Builder::new(seed);
        let source_embed =
            Embedding::new(&mut b, "source_embed", config.source_vocab, config.d_model);
        let target_embed =
            Embedding::new(&mut b, "target_embed", config.target_vocab, config.d_model);
        let encoders = (0..config.encoder_layers)
            .map(|i| Encoder::new(&mut b, &format!("encoder.{i}"), &config))
            .collect();
        let decoders = (0..config.decoder_layers)
            .map(|i| Decoder::new(&mut b, &format!("decoder.{i}"), &config))
            .collect();
        let projection = Linear::new(&mut b, "projection", config.d_model, config.target_vocab);
        Ok(Self {
            config,
            parameters: b.weights,
            source_embed,
            target_embed,
            encoders,
            decoders,
            projection,
        })
    }
    pub fn config(&self) -> &Config {
        &self.config
    }
    pub fn parameters(&self) -> &[Parameter] {
        &self.parameters
    }
    pub(crate) fn parameters_mut(&mut self) -> &mut [Parameter] {
        &mut self.parameters
    }
    pub fn parameter_count(&self) -> usize {
        self.parameters.iter().map(|p| p.value.values().len()).sum()
    }
    pub fn state(&self) -> ModelState {
        ModelState {
            config: self.config.clone(),
            parameters: self.parameters.clone(),
        }
    }
    pub fn from_state(state: ModelState) -> Result<Self, String> {
        let mut m = Self::new(state.config, 1)?;
        if m.parameters.len() != state.parameters.len() {
            return Err("checkpoint parameter count mismatch".into());
        }
        for (expected, stored) in m.parameters.iter().zip(&state.parameters) {
            if expected.name != stored.name
                || expected.value.shape() != stored.value.shape()
                || !stored.value.valid()
            {
                return Err(format!("checkpoint parameter mismatch: {}", expected.name));
            }
        }
        m.parameters = state.parameters;
        Ok(m)
    }
    fn check_ids(ids: &[u32], vocab: usize, limit: usize) -> Result<(), String> {
        if ids.is_empty()
            || ids.len() > limit
            || ids[0] != BOS_ID
            || ids.iter().any(|&id| id as usize >= vocab)
        {
            return Err("invalid token sequence, vocabulary ID, or sequence limit".into());
        }
        Ok(())
    }
    /// The logits at decoder position i predict target token i+1.
    pub fn forward(&self, source: &[u32], prefix: &[u32]) -> Result<(Tape, Var), String> {
        Self::check_ids(source, self.config.source_vocab, self.config.max_source_len)?;
        Self::check_ids(prefix, self.config.target_vocab, self.config.max_target_len)?;
        let source_mask: Vec<_> = source.iter().map(|&id| id != PAD_ID).collect();
        let target_mask: Vec<_> = prefix.iter().map(|&id| id != PAD_ID).collect();
        let mut t = Tape::default();
        for p in &self.parameters {
            t.leaf(p.value.clone());
        }
        let mut memory = self.source_embed.forward(&mut t, source);
        for layer in &self.encoders {
            memory = layer.forward(&mut t, memory, &source_mask);
        }
        let mut hidden = self.target_embed.forward(&mut t, prefix);
        for layer in &self.decoders {
            hidden = layer.forward(&mut t, hidden, memory, &source_mask, &target_mask);
        }
        let logits = self.projection.forward(&mut t, hidden);
        Ok((t, logits))
    }
    pub fn logits(&self, source: &[u32], prefix: &[u32]) -> Result<Matrix, String> {
        let (t, logits) = self.forward(source, prefix)?;
        Ok(t.value(logits).clone())
    }
    /// Cache the encoder memory once per generated card. Decoder prefixes remain
    /// causal and are recomputed, but only the last hidden row is projected.
    pub fn inference_session(&self, source: &[u32]) -> Result<InferenceSession<'_>, String> {
        Self::check_ids(source, self.config.source_vocab, self.config.max_source_len)?;
        let mask: Vec<_> = source.iter().map(|&id| id != PAD_ID).collect();
        let mut tape = Tape::default();
        for p in &self.parameters {
            tape.leaf(p.value.clone());
        }
        let mut memory = self.source_embed.forward(&mut tape, source);
        for layer in &self.encoders {
            memory = layer.forward(&mut tape, memory, &mask);
        }
        Ok(InferenceSession {
            model: self,
            memory: tape.value(memory).clone(),
            source_mask: mask,
        })
    }
    pub fn loss(&self, source: &[u32], target: &[u32]) -> Result<f32, String> {
        let value = self.loss_matrix(source, target)?[(0, 0)];
        if !value.is_finite() {
            return Err("non-finite loss".into());
        }
        Ok(value)
    }
    pub(crate) fn loss_matrix(&self, source: &[u32], target: &[u32]) -> Result<Matrix, String> {
        let (t, loss) = self.loss_tape(source, target)?;
        Ok(t.value(loss).clone())
    }
    fn loss_tape(&self, source: &[u32], target: &[u32]) -> Result<(Tape, Var), String> {
        if target.len() < 2
            || target.len() > self.config.max_target_len
            || target
                .iter()
                .any(|&id| id as usize >= self.config.target_vocab)
            || target[1..].iter().all(|&id| id == PAD_ID)
        {
            return Err("invalid teacher-forcing target".into());
        }
        let (mut t, logits) = self.forward(source, &target[..target.len() - 1])?;
        let loss = t.cross_entropy(logits, &target[1..], PAD_ID);
        Ok((t, loss))
    }
    pub fn loss_and_gradients(
        &self,
        source: &[u32],
        target: &[u32],
    ) -> Result<(f32, Vec<Matrix>), String> {
        let (loss, out) = self.loss_gradient_matrices(source, target)?;
        let mut read = vec![&loss];
        read.extend(out.iter());
        Matrix::materialize_many(&read);
        let value = loss[(0, 0)];
        if !value.is_finite() {
            return Err("non-finite loss".into());
        }
        if !out.iter().all(Matrix::valid) {
            return Err("non-finite gradient".into());
        }
        Ok((value, out))
    }
    /// Internal training path: defer host synchronization until the batch boundary.
    pub(crate) fn loss_gradient_matrices(
        &self,
        source: &[u32],
        target: &[u32],
    ) -> Result<(Matrix, Vec<Matrix>), String> {
        let (t, loss) = self.loss_tape(source, target)?;
        let value = t.value(loss).clone();
        let grads = t.backward(loss);
        let out: Vec<_> = self
            .parameters
            .iter()
            .enumerate()
            .map(|(i, p)| {
                grads[i]
                    .clone()
                    .unwrap_or_else(|| Matrix::zeros(p.value.rows(), p.value.cols()))
            })
            .collect();
        Ok((value, out))
    }
}

/// Immutable source cache tied to one model reference, so updates cannot occur
/// while it is in use. This deliberately does not implement a decoder KV cache.
pub struct InferenceSession<'a> {
    model: &'a Transformer,
    memory: Matrix,
    source_mask: Vec<bool>,
}
impl InferenceSession<'_> {
    pub fn last_logits(&self, prefix: &[u32]) -> Result<Matrix, String> {
        let m = self.model;
        Transformer::check_ids(prefix, m.config.target_vocab, m.config.max_target_len)?;
        let target_mask: Vec<_> = prefix.iter().map(|&id| id != PAD_ID).collect();
        let mut t = Tape::default();
        for p in &m.parameters {
            t.leaf(p.value.clone());
        }
        let memory = t.leaf(self.memory.clone());
        let mut hidden = m.target_embed.forward(&mut t, prefix);
        for layer in &m.decoders {
            hidden = layer.forward(&mut t, hidden, memory, &self.source_mask, &target_mask);
        }
        let h = t.value(hidden);
        let last = Matrix::from_fn(1, h.cols(), |_, j| h[(h.rows() - 1, j)]);
        let last = t.leaf(last);
        let logits = m.projection.forward(&mut t, last);
        Ok(t.value(logits).clone())
    }
}
#[cfg(test)]
mod inference_tests {
    use super::*;
    #[test]
    fn cached_source_matches_reference_output() {
        let mut c = Config::tiny(32, 40);
        c.encoder_layers = 2;
        c.decoder_layers = 2;
        let model = Transformer::new(c, 42).unwrap();
        let source = [BOS_ID, 5, 6, 2];
        let prefix = [BOS_ID, 7, 8, 9];
        let logits = model.logits(&source, &prefix).unwrap();
        let session = model.inference_session(&source).unwrap();
        let last = session.last_logits(&prefix).unwrap();
        assert_eq!(logits.row(logits.rows() - 1), last.row(0));
    }
}
