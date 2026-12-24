//! Training and preparation observations, never part of model/checkpoint state.
use std::time::Instant;

#[derive(Clone, Debug)]
pub(crate) struct Metrics {
    pub model_info: String,
    pub history: Vec<(u64, f32, f32)>,
    pub checkpoint: String,
    pub phase: &'static str,
    pub done: u64,
    pub total: Option<u64>,
    pub started: Instant,
    pub phase_started: Instant,
    pub epochs: Option<u64>,
    pub saved: u64,
    pub absolute_epoch: u64,
    pub batch: u64,
    pub batches: u64,
    pub session_tokens: u64,
    pub epoch_tokens: u64,
    pub steps: u64,
    pub learning_rate: Option<f32>,
    pub batch_loss: Option<f32>,
    pub train_loss: Option<f32>,
    pub validation_loss: Option<f32>,
    pub epoch_started: Option<Instant>,
}

impl Metrics {
    pub fn new() -> Self {
        let now = Instant::now();
        Self {
            model_info: String::new(),
            history: Vec::new(),
            checkpoint: String::new(),
            phase: "Starting",
            done: 0,
            total: None,
            started: now,
            phase_started: now,
            epochs: None,
            saved: 0,
            absolute_epoch: 0,
            batch: 0,
            batches: 0,
            session_tokens: 0,
            epoch_tokens: 0,
            steps: 0,
            learning_rate: None,
            batch_loss: None,
            train_loss: None,
            validation_loss: None,
            epoch_started: None,
        }
    }

    pub fn stage(&mut self, phase: &'static str, total: Option<u64>) {
        self.phase = phase;
        self.done = 0;
        self.total = total;
        self.phase_started = Instant::now();
    }

    pub fn begin_epoch(&mut self, absolute_epoch: u64, batches: u64) {
        self.absolute_epoch = absolute_epoch;
        self.batch = 0;
        self.batches = batches;
        self.epoch_tokens = 0;
        self.batch_loss = None;
        self.train_loss = None;
        self.validation_loss = None;
        self.epoch_started = Some(Instant::now());
        self.stage("Training batches", Some(batches));
    }

    pub fn batch_finished(
        &mut self,
        batch: u64,
        tokens: u64,
        steps: u64,
        batch_loss: f32,
        mean_loss: f32,
    ) {
        self.session_tokens = self
            .session_tokens
            .saturating_add(tokens.saturating_sub(self.epoch_tokens));
        self.epoch_tokens = tokens;
        self.batch = batch;
        self.done = batch;
        self.steps = steps;
        self.batch_loss = Some(batch_loss);
        self.train_loss = Some(mean_loss);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn resume_and_token_counts_are_distinct() {
        let mut m = Metrics::new();
        m.epochs = Some(2);
        m.begin_epoch(7, 2);
        m.batch_finished(1, 20, 61, 2.0, 2.0);
        m.batch_finished(2, 35, 62, 1.0, 1.5);
        m.saved += 1;
        m.begin_epoch(8, 2);
        m.batch_finished(1, 17, 63, 1.0, 1.0);
        assert_eq!(
            (m.saved, m.absolute_epoch, m.session_tokens, m.steps),
            (1, 8, 52, 63)
        );
    }
}
