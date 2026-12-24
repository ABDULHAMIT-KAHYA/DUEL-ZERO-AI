//! Reverse-mode differentiation over complete matrices. One tape per example.
//! Fan-out gradients accumulate. Parameters are updated only after the tape is discarded.
use super::tensor::Matrix;
pub type Var = usize;

#[derive(Debug)]
enum Op {
    Leaf,
    Add(Var, Var),
    Matmul(Var, Var),
    Transpose(Var),
    Scale(Var, f32),
    RowAdd(Var, Var),
    RowMul(Var, Var),
    Relu(Var),
    Normalize(Var, f32),
    Softmax(Var),
    Gather(Var, Vec<u32>),
    Slice(Var, usize),
    Concat(Vec<Var>),
    CrossEntropy(Var, Vec<u32>, u32),
}
#[derive(Debug)]
struct Node {
    value: Matrix,
    op: Op,
}
#[derive(Default, Debug)]
pub struct Tape {
    nodes: Vec<Node>,
}
fn normalize(x: &Matrix, eps: f32) -> (Matrix, Vec<f32>) {
    let mut out = Matrix::zeros(x.rows(), x.cols());
    let mut inverse = vec![];
    for i in 0..x.rows() {
        let mean = x.row(i).iter().sum::<f32>() / x.cols() as f32;
        let variance = x.row(i).iter().map(|v| (v - mean).powi(2)).sum::<f32>() / x.cols() as f32;
        let inv = 1. / (variance + eps).sqrt();
        inverse.push(inv);
        for j in 0..x.cols() {
            out[(i, j)] = (x[(i, j)] - mean) * inv;
        }
    }
    (out, inverse)
}
fn accumulate(grads: &mut [Option<Matrix>], id: Var, gradient: Matrix) {
    if let Some(g) = &mut grads[id] {
        g.add_inplace(&gradient);
    } else {
        grads[id] = Some(gradient);
    }
}
impl Tape {
    fn push(&mut self, value: Matrix, op: Op) -> Var {
        let id = self.nodes.len();
        self.nodes.push(Node { value, op });
        id
    }
    pub fn leaf(&mut self, value: Matrix) -> Var {
        self.push(value, Op::Leaf)
    }
    pub fn value(&self, id: Var) -> &Matrix {
        &self.nodes[id].value
    }
    pub fn add(&mut self, a: Var, b: Var) -> Var {
        self.push(self.value(a).add(self.value(b)), Op::Add(a, b))
    }
    pub fn matmul(&mut self, a: Var, b: Var) -> Var {
        self.push(self.value(a).matmul(self.value(b)), Op::Matmul(a, b))
    }
    pub fn transpose(&mut self, a: Var) -> Var {
        self.push(self.value(a).transpose(), Op::Transpose(a))
    }
    pub fn scale(&mut self, a: Var, s: f32) -> Var {
        self.push(self.value(a).scale(s), Op::Scale(a, s))
    }
    pub fn row_add(&mut self, a: Var, b: Var) -> Var {
        self.push(self.value(a).row_add(self.value(b)), Op::RowAdd(a, b))
    }
    pub fn row_mul(&mut self, a: Var, b: Var) -> Var {
        self.push(self.value(a).row_mul(self.value(b)), Op::RowMul(a, b))
    }
    pub fn relu(&mut self, a: Var) -> Var {
        let x = self.value(a);
        self.push(
            Matrix::gpu_op(7, &[x], x.rows(), x.cols(), 0, [0; 4])
                .unwrap_or_else(|| x.map(|v| v.max(0.))),
            Op::Relu(a),
        )
    }
    pub fn normalize(&mut self, a: Var, eps: f32) -> Var {
        assert!(eps > 0.);
        let x = self.value(a);
        self.push(
            Matrix::gpu_op(10, &[x], x.rows(), x.cols(), 0, [eps.to_bits(), 0, 0, 0])
                .unwrap_or_else(|| normalize(x, eps).0),
            Op::Normalize(a, eps),
        )
    }
    pub fn softmax(&mut self, a: Var, mask: Option<&[bool]>) -> Var {
        self.push(self.value(a).softmax_rows(mask), Op::Softmax(a))
    }
    pub fn gather(&mut self, a: Var, indices: &[u32]) -> Var {
        let m = self.value(a);
        assert!(indices.iter().all(|&i| (i as usize) < m.rows()));
        let out = Matrix::gpu_ids(14, m, indices, indices.len(), m.cols(), 0, [0; 4], false)
            .unwrap_or_else(|| {
                Matrix::from_fn(indices.len(), m.cols(), |i, j| m[(indices[i] as usize, j)])
            });
        self.push(out, Op::Gather(a, indices.to_vec()))
    }
    pub fn slice(&mut self, a: Var, start: usize, width: usize) -> Var {
        self.push(self.value(a).slice_cols(start, width), Op::Slice(a, start))
    }
    pub fn concat(&mut self, parts: &[Var]) -> Var {
        let m: Vec<_> = parts.iter().map(|&id| self.value(id)).collect();
        self.push(Matrix::concat_cols(&m), Op::Concat(parts.to_vec()))
    }
    /// Numerically stable mean negative log-likelihood, ignoring PAD labels.
    pub fn cross_entropy(&mut self, logits: Var, labels: &[u32], pad: u32) -> Var {
        let m = self.value(logits);
        assert_eq!(m.rows(), labels.len());
        assert!(labels.iter().all(|&i| i == pad || (i as usize) < m.cols()));
        assert!(labels.iter().any(|&i| i != pad), "all labels masked");
        if let Some(out) =
            Matrix::gpu_ids(16, m, labels, m.rows(), m.cols(), 0, [pad, 0, 0, 0], true)
        {
            return self.push(out, Op::CrossEntropy(logits, labels.to_vec(), pad));
        }
        let mut sum = 0.;
        let mut count = 0;
        for (i, &label) in labels.iter().enumerate() {
            if label == pad {
                continue;
            }
            let max = m.row(i).iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let log_sum = m.row(i).iter().map(|x| (*x - max).exp()).sum::<f32>().ln();
            sum += log_sum + max - m[(i, label as usize)];
            count += 1;
        }
        assert!(count > 0, "all labels masked");
        self.push(
            Matrix::from_fn(1, 1, |_, _| sum / count as f32),
            Op::CrossEntropy(logits, labels.to_vec(), pad),
        )
    }
    /// Seed a scalar with 1 and propagate through all reachable parents.
    pub fn backward(&self, loss: Var) -> Vec<Option<Matrix>> {
        assert_eq!(self.value(loss).shape(), (1, 1));
        let mut grads = vec![None; self.nodes.len()];
        grads[loss] = Some(Matrix::from_fn(1, 1, |_, _| 1.));
        for id in (0..=loss).rev() {
            let Some(g) = grads[id].clone() else { continue };
            let y = self.value(id);
            match &self.nodes[id].op {
                Op::Leaf => {}
                Op::Add(a, b) => {
                    accumulate(&mut grads, *a, g.clone());
                    accumulate(&mut grads, *b, g);
                }
                Op::Matmul(a, b) => {
                    accumulate(&mut grads, *a, g.matmul(&self.value(*b).transpose()));
                    accumulate(&mut grads, *b, self.value(*a).transpose().matmul(&g));
                }
                Op::Transpose(a) => accumulate(&mut grads, *a, g.transpose()),
                Op::Scale(a, s) => accumulate(&mut grads, *a, g.scale(*s)),
                Op::RowAdd(a, b) => {
                    accumulate(&mut grads, *b, g.sum_rows());
                    accumulate(&mut grads, *a, g);
                }
                Op::RowMul(a, b) => {
                    let x = self.value(*a);
                    let scale = self.value(*b);
                    accumulate(&mut grads, *a, g.row_mul(scale));
                    let product = Matrix::gpu_op(9, &[&g, x], x.rows(), x.cols(), 0, [0; 4])
                        .unwrap_or_else(|| {
                            Matrix::from_fn(x.rows(), x.cols(), |i, j| g[(i, j)] * x[(i, j)])
                        });
                    accumulate(&mut grads, *b, product.sum_rows());
                }
                Op::Relu(a) => {
                    let x = self.value(*a);
                    if let Some(dx) = Matrix::gpu_op(8, &[x, &g], x.rows(), x.cols(), 0, [0; 4]) {
                        accumulate(&mut grads, *a, dx);
                        continue;
                    }
                    accumulate(
                        &mut grads,
                        *a,
                        Matrix::from_fn(x.rows(), x.cols(), |i, j| {
                            if x[(i, j)] > 0. {
                                g[(i, j)]
                            } else {
                                0.
                            }
                        }),
                    );
                }
                Op::Normalize(a, eps) => {
                    let x = self.value(*a);
                    if let Some(dx) = Matrix::gpu_op(
                        12,
                        &[x, &g, y],
                        x.rows(),
                        x.cols(),
                        0,
                        [eps.to_bits(), 0, 0, 0],
                    ) {
                        accumulate(&mut grads, *a, dx);
                        continue;
                    }
                    let (_, inverse) = normalize(x, *eps);
                    let mut dx = Matrix::zeros(x.rows(), x.cols());
                    for i in 0..x.rows() {
                        let mean = g.row(i).iter().sum::<f32>() / x.cols() as f32;
                        let dot = g
                            .row(i)
                            .iter()
                            .zip(y.row(i))
                            .map(|(a, b)| a * b)
                            .sum::<f32>()
                            / x.cols() as f32;
                        for j in 0..x.cols() {
                            dx[(i, j)] = inverse[i] * (g[(i, j)] - mean - y[(i, j)] * dot);
                        }
                    }
                    accumulate(&mut grads, *a, dx);
                }
                Op::Softmax(a) => {
                    if let Some(dx) = Matrix::gpu_op(13, &[y, &g], y.rows(), y.cols(), 0, [0; 4]) {
                        accumulate(&mut grads, *a, dx);
                        continue;
                    }
                    let mut dx = Matrix::zeros(y.rows(), y.cols());
                    for i in 0..y.rows() {
                        let dot = g
                            .row(i)
                            .iter()
                            .zip(y.row(i))
                            .map(|(a, b)| a * b)
                            .sum::<f32>();
                        for j in 0..y.cols() {
                            dx[(i, j)] = y[(i, j)] * (g[(i, j)] - dot);
                        }
                    }
                    accumulate(&mut grads, *a, dx);
                }
                Op::Gather(a, ids) => {
                    let x = self.value(*a);
                    if let Some(dx) =
                        Matrix::gpu_ids(15, &g, ids, x.rows(), x.cols(), ids.len(), [0; 4], false)
                    {
                        accumulate(&mut grads, *a, dx);
                        continue;
                    }
                    let mut dx = Matrix::zeros(x.rows(), x.cols());
                    for (i, &index) in ids.iter().enumerate() {
                        for j in 0..x.cols() {
                            dx[(index as usize, j)] += g[(i, j)];
                        }
                    }
                    accumulate(&mut grads, *a, dx);
                }
                Op::Slice(a, start) => {
                    let x = self.value(*a);
                    if let Some(dx) = Matrix::gpu_op(
                        18,
                        &[&g],
                        x.rows(),
                        x.cols(),
                        g.cols(),
                        [*start as u32, 0, 0, 0],
                    ) {
                        accumulate(&mut grads, *a, dx);
                        continue;
                    }
                    let mut dx = Matrix::zeros(x.rows(), x.cols());
                    for i in 0..g.rows() {
                        for j in 0..g.cols() {
                            dx[(i, start + j)] = g[(i, j)];
                        }
                    }
                    accumulate(&mut grads, *a, dx);
                }
                Op::Concat(parts) => {
                    let mut start = 0;
                    for &part in parts {
                        let width = self.value(part).cols();
                        accumulate(&mut grads, part, g.slice_cols(start, width));
                        start += width;
                    }
                }
                Op::CrossEntropy(a, labels, pad) => {
                    let x = self.value(*a);
                    let count = labels.iter().filter(|&&x| x != *pad).count() as f32;
                    if let Some(dx) = Matrix::gpu_ids(
                        17,
                        x,
                        labels,
                        x.rows(),
                        x.cols(),
                        0,
                        [*pad, (g[(0, 0)] / count).to_bits(), 0, 0],
                        false,
                    ) {
                        accumulate(&mut grads, *a, dx);
                        continue;
                    }
                    let mut dx = x.softmax_rows(None);
                    let count = labels.iter().filter(|&&x| x != *pad).count() as f32;
                    for (i, &label) in labels.iter().enumerate() {
                        if label == *pad {
                            for j in 0..dx.cols() {
                                dx[(i, j)] = 0.;
                            }
                        } else {
                            dx[(i, label as usize)] -= 1.;
                        }
                    }
                    accumulate(&mut grads, *a, dx.scale(g[(0, 0)] / count));
                }
            }
        }
        grads
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn duplicate_parent_and_gather() {
        let mut t = Tape::default();
        let p = t.leaf(Matrix::new(2, 1, vec![1., 2.]).unwrap());
        let gathered = t.gather(p, &[1, 1]);
        let trans = t.transpose(gathered);
        let squared = t.matmul(trans, gathered);
        let loss = t.add(squared, squared);
        let grads = t.backward(loss);
        assert_eq!(grads[p].as_ref().unwrap().values(), [0., 16.]);
    }
    #[test]
    fn finite_difference() {
        fn f(values: Vec<f32>) -> (f32, Vec<f32>) {
            let mut t = Tape::default();
            let x = t.leaf(Matrix::new(2, 3, values).unwrap());
            let n = t.normalize(x, 1e-5);
            let p = t.softmax(n, None);
            let loss = t.cross_entropy(p, &[0, 2], 99);
            let g = t.backward(loss);
            (
                t.value(loss)[(0, 0)],
                g[x].as_ref().unwrap().values().to_vec(),
            )
        }
        let v = vec![0.2, 0.7, -0.3, 0.1, -0.4, 0.9];
        let (_, g) = f(v.clone());
        let eps = 0.001;
        for i in 0..v.len() {
            let mut plus = v.clone();
            plus[i] += eps;
            let mut minus = v.clone();
            minus[i] -= eps;
            let numerical = (f(plus).0 - f(minus).0) / (2. * eps);
            assert!(
                (numerical - g[i]).abs() < 0.001,
                "{i}: analytical {} numerical {numerical}",
                g[i]
            );
        }
    }
}
