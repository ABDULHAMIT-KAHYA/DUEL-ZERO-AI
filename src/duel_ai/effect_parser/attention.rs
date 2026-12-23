//! Multi-head scaled dot-product attention with causal and padding masks.
use super::{
    autograd::{Tape, Var},
    layers::{Builder, Linear},
    tensor::Matrix,
};

pub fn attention_mask(query_len: usize, key_valid: &[bool], causal: bool) -> Vec<bool> {
    (0..query_len)
        .flat_map(|i| {
            key_valid
                .iter()
                .enumerate()
                .map(move |(j, &valid)| valid && (!causal || j <= i))
        })
        .collect()
}

pub fn scaled_attention(t: &mut Tape, q: Var, k: Var, v: Var, mask: &[bool]) -> Var {
    let width = t.value(q).cols();
    assert_eq!(t.value(k).cols(), width);
    let kt = t.transpose(k);
    let scores = t.matmul(q, kt);
    let scaled = t.scale(scores, 1. / (width as f32).sqrt());
    let probabilities = t.softmax(scaled, Some(mask));
    t.matmul(probabilities, v)
}
#[derive(Clone, Debug)]
pub(crate) struct MultiHead {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    heads: usize,
    width: usize,
}
impl MultiHead {
    pub fn new(b: &mut Builder, name: &str, d: usize, heads: usize) -> Self {
        assert!(heads > 0 && d % heads == 0);
        Self {
            q: Linear::new(b, &format!("{name}.q"), d, d),
            k: Linear::new(b, &format!("{name}.k"), d, d),
            v: Linear::new(b, &format!("{name}.v"), d, d),
            o: Linear::new(b, &format!("{name}.o"), d, d),
            heads,
            width: d / heads,
        }
    }
    pub fn forward(
        &self,
        t: &mut Tape,
        query: Var,
        memory: Var,
        key_valid: &[bool],
        causal: bool,
    ) -> Var {
        let q = self.q.forward(t, query);
        let k = self.k.forward(t, memory);
        let v = self.v.forward(t, memory);
        let mask = attention_mask(t.value(q).rows(), key_valid, causal);
        assert_eq!(t.value(k).rows(), key_valid.len());
        let mut outputs = vec![];
        for head in 0..self.heads {
            let offset = head * self.width;
            let qh = t.slice(q, offset, self.width);
            let kh = t.slice(k, offset, self.width);
            let vh = t.slice(v, offset, self.width);
            outputs.push(scaled_attention(t, qh, kh, vh, &mask));
        }
        let joined = t.concat(&outputs);
        self.o.forward(t, joined)
    }
}
/// Standalone forward function for studying attention on small matrices.
pub fn attention_values(q: Matrix, k: Matrix, v: Matrix, mask: &[bool]) -> Matrix {
    let mut t = Tape::default();
    let q = t.leaf(q);
    let k = t.leaf(k);
    let v = t.leaf(v);
    let out = scaled_attention(&mut t, q, k, v, mask);
    t.value(out).clone()
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn causal_mask_hides_future() {
        let q = Matrix::new(2, 1, vec![0., 0.]).unwrap();
        let k = q.clone();
        let v = Matrix::new(2, 1, vec![2., 10.]).unwrap();
        let result = attention_values(q, k, v, &attention_mask(2, &[true, true], true));
        assert_eq!(result.values(), [2., 6.]);
        assert_eq!(
            attention_mask(2, &[true, false], false),
            [true, false, true, false]
        );
    }
}
