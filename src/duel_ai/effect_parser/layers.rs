//! Trainable linear layers, normalization and feed-forward block.
use super::{
    autograd::{Tape, Var},
    tensor::{Matrix, Rng},
};
use serde::{Deserialize, Serialize};
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Parameter {
    pub name: String,
    pub value: Matrix,
}
pub(crate) struct Builder {
    pub weights: Vec<Parameter>,
    rng: Rng,
}
impl Builder {
    pub fn new(seed: u64) -> Self {
        Self {
            weights: vec![],
            rng: Rng::new(seed),
        }
    }
    pub fn add(&mut self, name: String, value: Matrix) -> Var {
        let id = self.weights.len();
        self.weights.push(Parameter { name, value });
        id
    }
    pub fn random(&mut self, name: String, r: usize, c: usize) -> Var {
        let value = self.rng.xavier(r, c);
        self.add(name, value)
    }
    pub fn zeros(&mut self, name: String, r: usize, c: usize) -> Var {
        self.add(name, Matrix::zeros(r, c))
    }
    pub fn ones(&mut self, name: String, r: usize, c: usize) -> Var {
        self.add(name, Matrix::from_fn(r, c, |_, _| 1.))
    }
}
#[derive(Clone, Debug)]
pub(crate) struct Linear {
    weight: Var,
    bias: Var,
}
impl Linear {
    pub fn new(b: &mut Builder, name: &str, input: usize, output: usize) -> Self {
        Self {
            weight: b.random(format!("{name}.weight"), input, output),
            bias: b.zeros(format!("{name}.bias"), 1, output),
        }
    }
    pub fn forward(&self, t: &mut Tape, x: Var) -> Var {
        let y = t.matmul(x, self.weight);
        t.row_add(y, self.bias)
    }
}
#[derive(Clone, Debug)]
pub(crate) struct LayerNorm {
    gamma: Var,
    beta: Var,
}
impl LayerNorm {
    pub fn new(b: &mut Builder, name: &str, d: usize) -> Self {
        Self {
            gamma: b.ones(format!("{name}.gamma"), 1, d),
            beta: b.zeros(format!("{name}.beta"), 1, d),
        }
    }
    pub fn forward(&self, t: &mut Tape, x: Var) -> Var {
        let normalized = t.normalize(x, 1e-5);
        let scaled = t.row_mul(normalized, self.gamma);
        t.row_add(scaled, self.beta)
    }
}
#[derive(Clone, Debug)]
pub(crate) struct FeedForward {
    first: Linear,
    second: Linear,
}
impl FeedForward {
    pub fn new(b: &mut Builder, name: &str, d: usize, width: usize) -> Self {
        Self {
            first: Linear::new(b, &format!("{name}.in"), d, width),
            second: Linear::new(b, &format!("{name}.out"), width, d),
        }
    }
    pub fn forward(&self, t: &mut Tape, x: Var) -> Var {
        let hidden = self.first.forward(t, x);
        let activated = t.relu(hidden);
        self.second.forward(t, activated)
    }
}
