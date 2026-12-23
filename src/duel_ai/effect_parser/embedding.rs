//! Trainable token embeddings and fixed sinusoidal positional encodings.
use super::{
    autograd::{Tape, Var},
    layers::Builder,
    tensor::Matrix,
};

pub fn positions(len: usize, dimension: usize) -> Matrix {
    Matrix::from_fn(len, dimension, |position, column| {
        let frequency = 10000_f32.powf(-2. * (column / 2) as f32 / dimension as f32);
        let angle = position as f32 * frequency;
        if column % 2 == 0 {
            angle.sin()
        } else {
            angle.cos()
        }
    })
}

#[derive(Clone, Debug)]
pub(crate) struct Embedding {
    table: Var,
    dimension: usize,
}
impl Embedding {
    pub fn new(b: &mut Builder, name: &str, vocab: usize, dimension: usize) -> Self {
        Self {
            table: b.random(format!("{name}.table"), vocab, dimension),
            dimension,
        }
    }
    pub fn forward(&self, t: &mut Tape, ids: &[u32]) -> Var {
        let token = t.gather(self.table, ids);
        let scaled = t.scale(token, (self.dimension as f32).sqrt());
        let pos = t.leaf(positions(ids.len(), self.dimension));
        t.add(scaled, pos)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn positional_values() {
        let p = positions(2, 4);
        assert_eq!(p.row(0), [0., 1., 0., 1.]);
        assert!((p[(1, 0)] - 1f32.sin()).abs() < 1e-6);
    }
}
