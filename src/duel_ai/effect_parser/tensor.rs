//! Row-major f32 matrices. The prototype works with rank-2 tensors;
//! variable length batches are lists of matrices (no external tensor engine).
use crate::duel_ai::backend::resident::{Context, Resident};
use crate::duel_ai::backend::scheduler::Scheduler;
use serde::{Deserialize, Serialize};
use std::ops::{Index, IndexMut};
use std::{
    cell::RefCell,
    rc::Rc,
    sync::{Arc, Mutex, OnceLock},
};

thread_local! {
    static ACTIVE_SCHEDULER: RefCell<Option<Rc<Scheduler>>> = const { RefCell::new(None) };
}

pub fn with_scheduler<T>(scheduler: Scheduler, work: impl FnOnce() -> T) -> T {
    with_shared_scheduler(Rc::new(scheduler), work)
}
pub(crate) fn with_shared_scheduler<T>(scheduler: Rc<Scheduler>, work: impl FnOnce() -> T) -> T {
    struct Restore(Option<Rc<Scheduler>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            ACTIVE_SCHEDULER.with(|slot| {
                slot.replace(self.0.take());
            });
        }
    }
    let previous = ACTIVE_SCHEDULER.with(|slot| slot.replace(Some(scheduler)));
    let _restore = Restore(previous);
    work()
}

fn scheduled_matmul(
    a: &[f32],
    b: &[f32],
    m: usize,
    k: usize,
    n: usize,
) -> Option<Result<Vec<f32>, String>> {
    ACTIVE_SCHEDULER.with(|slot| {
        let scheduler = slot.borrow().clone();
        scheduler.map(|s| s.matmul(a, b, m, k, n))
    })
}

// Host values are materialized only at explicit read boundaries. Clones share
// immutable storage; writes detach, invalidating the device copy.
#[derive(Clone)]
pub struct Matrix {
    rows: usize,
    cols: usize,
    data: Arc<OnceLock<Vec<f32>>>,
    device: Arc<Mutex<Option<Resident>>>,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct MatrixWire {
    rows: usize,
    cols: usize,
    data: Vec<f32>,
}
impl Serialize for Matrix {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let mut out = s.serialize_struct("Matrix", 3)?;
        out.serialize_field("rows", &self.rows)?;
        out.serialize_field("cols", &self.cols)?;
        out.serialize_field("data", self.values())?;
        out.end()
    }
}
impl<'de> Deserialize<'de> for Matrix {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let x = MatrixWire::deserialize(d)?;
        Self::new(x.rows, x.cols, x.data).map_err(serde::de::Error::custom)
    }
}
impl std::fmt::Debug for Matrix {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Matrix")
            .field("rows", &self.rows)
            .field("cols", &self.cols)
            .field("data", &self.values())
            .finish()
    }
}
impl PartialEq for Matrix {
    fn eq(&self, b: &Self) -> bool {
        self.shape() == b.shape() && self.values() == b.values()
    }
}
pub(crate) fn gpu_active() -> bool {
    active_context().is_some()
}
fn active_context() -> Option<Arc<Context>> {
    ACTIVE_SCHEDULER.with(|slot| slot.borrow().as_ref().and_then(|s| s.context()))
}
impl Matrix {
    fn host(rows: usize, cols: usize, data: Vec<f32>) -> Self {
        Self {
            rows,
            cols,
            data: Arc::new(OnceLock::from(data)),
            device: Arc::new(Mutex::new(None)),
        }
    }
    fn resident(rows: usize, cols: usize, data: Resident) -> Self {
        Self {
            rows,
            cols,
            data: Arc::new(OnceLock::new()),
            device: Arc::new(Mutex::new(Some(data))),
        }
    }
    fn upload(&self, ctx: &Arc<Context>) -> Resident {
        if let Some(x) = self
            .device
            .lock()
            .unwrap()
            .as_ref()
            .filter(|x| Arc::ptr_eq(&x.context, ctx))
        {
            return x.clone();
        }
        let x = ctx.upload(self.values());
        *self.device.lock().unwrap() = Some(x.clone());
        x
    }
    pub(crate) fn reshape_matrix(mut self, rows: usize, cols: usize) -> Self {
        assert_eq!(self.rows * self.cols, rows * cols);
        self.rows = rows;
        self.cols = cols;
        self
    }
    pub(crate) fn gpu_op(
        op: u32,
        inputs: &[&Self],
        rows: usize,
        cols: usize,
        k: usize,
        extra: [u32; 4],
    ) -> Option<Self> {
        let ctx = active_context()?;
        let buffers: Vec<_> = inputs.iter().map(|x| x.upload(&ctx)).collect();
        let len = rows.checked_mul(cols).expect("matrix dimensions overflow");
        Some(Self::resident(
            rows,
            cols,
            ctx.dispatch(op, &buffers, rows, cols, k, extra, len),
        ))
    }
    pub(crate) fn gpu_ids(
        op: u32,
        input: &Self,
        ids: &[u32],
        rows: usize,
        cols: usize,
        k: usize,
        extra: [u32; 4],
        scalar: bool,
    ) -> Option<Self> {
        let ctx = active_context()?;
        let a = input.upload(&ctx);
        let b = ctx.upload_ids(ids);
        let len = if scalar {
            1
        } else {
            rows.checked_mul(cols).expect("matrix dimensions overflow")
        };
        let out = ctx.dispatch(op, &[a, b], rows, cols, k, extra, len);
        Some(Self::resident(
            if scalar { 1 } else { rows },
            if scalar { 1 } else { cols },
            out,
        ))
    }
    /// One submission and map wait for the requested host snapshots.
    pub(crate) fn materialize_many(matrices: &[&Self]) {
        // Group by context, without holding a cache lock while reading.
        type ReadGroup<'a> = (Arc<Context>, Vec<(&'a Matrix, Resident)>);
        let mut groups: Vec<ReadGroup<'_>> = Vec::new();
        for &m in matrices {
            if m.data.get().is_some() {
                continue;
            }
            let x = m
                .device
                .lock()
                .unwrap()
                .as_ref()
                .expect("missing GPU value")
                .clone();
            if let Some((_, items)) = groups.iter_mut().find(|(c, _)| Arc::ptr_eq(c, &x.context)) {
                items.push((m, x));
            } else {
                groups.push((x.context.clone(), vec![(m, x)]));
            }
        }
        for (ctx, items) in groups {
            let buffers: Vec<_> = items.iter().map(|(_, x)| x.clone()).collect();
            for ((m, _), v) in items.into_iter().zip(ctx.read_many(&buffers)) {
                let _ = m.data.set(v);
            }
        }
    }
    pub fn new(rows: usize, cols: usize, data: Vec<f32>) -> Result<Self, String> {
        if rows == 0 || cols == 0 || rows.checked_mul(cols) != Some(data.len()) {
            return Err("invalid matrix dimensions".into());
        }
        if data.iter().any(|x| !x.is_finite()) {
            return Err("non-finite matrix".into());
        }
        Ok(Self::host(rows, cols, data))
    }
    pub fn zeros(rows: usize, cols: usize) -> Self {
        assert!(rows > 0 && cols > 0);
        Self::host(
            rows,
            cols,
            vec![0.; rows.checked_mul(cols).expect("matrix dimensions overflow")],
        )
    }
    pub fn from_fn(rows: usize, cols: usize, mut f: impl FnMut(usize, usize) -> f32) -> Self {
        assert!(rows > 0 && cols > 0);
        let mut data =
            Vec::with_capacity(rows.checked_mul(cols).expect("matrix dimensions overflow"));
        for i in 0..rows {
            for j in 0..cols {
                data.push(f(i, j));
            }
        }
        Self::host(rows, cols, data)
    }
    pub fn rows(&self) -> usize {
        self.rows
    }
    pub fn cols(&self) -> usize {
        self.cols
    }
    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }
    pub fn values(&self) -> &[f32] {
        self.data.get_or_init(|| {
            let x = self
                .device
                .lock()
                .unwrap()
                .as_ref()
                .expect("missing GPU value")
                .clone();
            x.context.read_many(&[x.clone()]).remove(0)
        })
    }
    pub fn values_mut(&mut self) -> &mut [f32] {
        let _ = self.values();
        if self.device.lock().unwrap().is_some() {
            self.device = Arc::new(Mutex::new(None));
        }
        Arc::make_mut(&mut self.data).get_mut().unwrap()
    }
    pub fn valid(&self) -> bool {
        self.rows > 0
            && self.cols > 0
            && self.rows.checked_mul(self.cols) == Some(self.values().len())
            && self.values().iter().all(|x| x.is_finite())
    }
    pub fn row(&self, i: usize) -> &[f32] {
        assert!(i < self.rows);
        &self.values()[i * self.cols..(i + 1) * self.cols]
    }
    pub fn map(&self, mut f: impl FnMut(f32) -> f32) -> Self {
        Self::host(
            self.rows,
            self.cols,
            self.values().iter().copied().map(&mut f).collect(),
        )
    }
    pub fn scale(&self, s: f32) -> Self {
        Self::gpu_op(1, &[self], self.rows, self.cols, 0, [s.to_bits(), 0, 0, 0])
            .unwrap_or_else(|| self.map(|x| x * s))
    }
    pub fn add_inplace(&mut self, b: &Self) {
        assert_eq!(self.shape(), b.shape());
        if let Some(x) = Self::gpu_op(0, &[self, b], self.rows, self.cols, 0, [0; 4]) {
            *self = x;
            return;
        }
        for (x, y) in self.values_mut().iter_mut().zip(b.values()) {
            *x += *y;
        }
    }
    pub fn add(&self, b: &Self) -> Self {
        let mut a = self.clone();
        a.add_inplace(b);
        a
    }
    pub fn transpose(&self) -> Self {
        Self::gpu_op(2, &[self], self.cols, self.rows, 0, [0; 4])
            .unwrap_or_else(|| Self::from_fn(self.cols, self.rows, |i, j| self[(j, i)]))
    }
    pub fn matmul(&self, b: &Self) -> Self {
        assert_eq!(self.cols, b.rows);
        if let Some(x) = Self::gpu_op(99, &[self, b], self.rows, b.cols, self.cols, [0; 4]) {
            return x;
        }
        if let Some(result) =
            scheduled_matmul(self.values(), b.values(), self.rows, self.cols, b.cols)
        {
            return Self::host(self.rows, b.cols, result.expect("Matrix backend failed"));
        }
        let mut out = Self::zeros(self.rows, b.cols);
        for i in 0..self.rows {
            let dest = &mut out.values_mut()[i * b.cols..(i + 1) * b.cols];
            for k in 0..self.cols {
                let v = self[(i, k)];
                for (x, y) in dest.iter_mut().zip(b.row(k)) {
                    *x += v * y;
                }
            }
        }
        out
    }
    pub fn row_add(&self, b: &Self) -> Self {
        assert_eq!(b.shape(), (1, self.cols));
        Self::gpu_op(3, &[self, b], self.rows, self.cols, 0, [0; 4])
            .unwrap_or_else(|| Self::from_fn(self.rows, self.cols, |i, j| self[(i, j)] + b[(0, j)]))
    }
    pub fn row_mul(&self, b: &Self) -> Self {
        assert_eq!(b.shape(), (1, self.cols));
        Self::gpu_op(4, &[self, b], self.rows, self.cols, 0, [0; 4])
            .unwrap_or_else(|| Self::from_fn(self.rows, self.cols, |i, j| self[(i, j)] * b[(0, j)]))
    }
    pub fn sum_rows(&self) -> Self {
        if let Some(x) = Self::gpu_op(5, &[self], 1, self.cols, self.rows, [0; 4]) {
            return x;
        }
        let mut out = Self::zeros(1, self.cols);
        for i in 0..self.rows {
            for j in 0..self.cols {
                out[(0, j)] += self[(i, j)];
            }
        }
        out
    }
    pub fn slice_cols(&self, start: usize, width: usize) -> Self {
        assert!(start.checked_add(width).is_some_and(|end| end <= self.cols));
        Self::gpu_op(
            6,
            &[self],
            self.rows,
            width,
            self.cols,
            [start as u32, 0, 0, 0],
        )
        .unwrap_or_else(|| Self::from_fn(self.rows, width, |i, j| self[(i, start + j)]))
    }
    pub fn concat_cols(parts: &[&Self]) -> Self {
        assert!(!parts.is_empty());
        let rows = parts[0].rows;
        assert!(parts.iter().all(|p| p.rows == rows));
        if gpu_active() {
            let mut out = parts[0].clone();
            for &part in &parts[1..] {
                out = Self::gpu_op(
                    19,
                    &[&out, part],
                    rows,
                    out.cols + part.cols,
                    out.cols,
                    [0; 4],
                )
                .unwrap();
            }
            return out;
        }
        let cols = parts.iter().map(|p| p.cols).sum();
        let mut out = Self::zeros(rows, cols);
        for i in 0..rows {
            let mut start = i * cols;
            for p in parts {
                out.values_mut()[start..start + p.cols].copy_from_slice(p.row(i));
                start += p.cols;
            }
        }
        out
    }
    pub fn softmax_rows(&self, mask: Option<&[bool]>) -> Self {
        if let Some(mask) = mask {
            assert_eq!(mask.len(), self.rows * self.cols);
        }
        if let Some(mask) = mask {
            let ids: Vec<_> = mask.iter().map(|&v| u32::from(v)).collect();
            if let Some(x) =
                Self::gpu_ids(11, self, &ids, self.rows, self.cols, 0, [1, 0, 0, 0], false)
            {
                return x;
            }
        } else if let Some(x) = Self::gpu_op(11, &[self], self.rows, self.cols, 0, [0; 4]) {
            return x;
        }
        let mut out = Self::zeros(self.rows, self.cols);
        for i in 0..self.rows {
            let is_valid = |j| mask.is_none_or(|m| m[i * self.cols + j]);
            let max = (0..self.cols)
                .filter(|&j| is_valid(j))
                .map(|j| self[(i, j)])
                .fold(f32::NEG_INFINITY, f32::max);
            if max == f32::NEG_INFINITY {
                continue;
            }
            let mut total = 0.;
            for j in 0..self.cols {
                if is_valid(j) {
                    let v = (self[(i, j)] - max).exp();
                    out[(i, j)] = v;
                    total += v;
                }
            }
            for j in 0..self.cols {
                out[(i, j)] /= total;
            }
        }
        out
    }
}
impl Index<(usize, usize)> for Matrix {
    type Output = f32;
    fn index(&self, (i, j): (usize, usize)) -> &f32 {
        assert!(i < self.rows && j < self.cols);
        &self.values()[i * self.cols + j]
    }
}
impl IndexMut<(usize, usize)> for Matrix {
    fn index_mut(&mut self, (i, j): (usize, usize)) -> &mut f32 {
        assert!(i < self.rows && j < self.cols);
        {
            let index = i * self.cols + j;
            &mut self.values_mut()[index]
        }
    }
}

/// Small reproducible PRNG for initialization and shuffling, not cryptography.
#[derive(Clone, Debug)]
pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(if seed == 0 { 0x9e3779b97f4a7c15 } else { seed })
    }
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(2685821657736338717)
    }
    pub fn uniform(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / (1u32 << 24) as f32
    }
    pub fn index(&mut self, len: usize) -> usize {
        assert!(len > 0);
        (self.next_u64() % (len as u64)) as usize
    }
    pub fn xavier(&mut self, rows: usize, cols: usize) -> Matrix {
        let limit = (6. / (rows + cols) as f32).sqrt();
        Matrix::from_fn(rows, cols, |_, _| (self.uniform() * 2. - 1.) * limit)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn product_and_transpose() {
        let a = Matrix::new(2, 3, vec![1., 2., 3., 4., 5., 6.]).unwrap();
        let b = Matrix::new(3, 2, vec![1., 0., 0., 1., 1., 1.]).unwrap();
        assert_eq!(a.matmul(&b).values(), [4., 5., 10., 11.]);
        assert_eq!(a.transpose().transpose(), a);
    }
    #[test]
    fn stable_masked_softmax() {
        let a = Matrix::new(2, 2, vec![1000., 1000., -500., 1.]).unwrap();
        assert_eq!(
            a.softmax_rows(Some(&[true, false, false, false])).values(),
            [1., 0., 0., 0.]
        );
        assert_eq!(a.softmax_rows(None).row(0), [0.5, 0.5]);
    }
}

/// General contiguous rank-N tensor. The Transformer uses the specialized
/// Matrix path for speed, while this type provides shape operations and
/// broadcasted batch products for future extensions.
#[derive(Clone, Debug, PartialEq)]
pub struct Tensor {
    shape: Vec<usize>,
    data: Vec<f32>,
}
fn numel(shape: &[usize]) -> Result<usize, String> {
    if shape.contains(&0) || shape.len() > 32 {
        return Err("invalid tensor dimensions".into());
    }
    shape.iter().try_fold(1usize, |n, &x| {
        n.checked_mul(x)
            .ok_or("tensor dimensions overflow".to_owned())
    })
}
fn strides(shape: &[usize]) -> Vec<usize> {
    let mut out = vec![1; shape.len()];
    for i in (1..shape.len()).rev() {
        out[i - 1] = out[i] * shape[i];
    }
    out
}
fn broadcast_shape(a: &[usize], b: &[usize]) -> Result<Vec<usize>, String> {
    let rank = a.len().max(b.len());
    let mut result = Vec::with_capacity(rank);
    for i in 0..rank {
        let x = a.len().checked_sub(i + 1).map_or(1, |j| a[j]);
        let y = b.len().checked_sub(i + 1).map_or(1, |j| b[j]);
        if x != y && x != 1 && y != 1 {
            return Err("incompatible broadcast shapes".into());
        }
        result.push(x.max(y));
    }
    result.reverse();
    numel(&result)?;
    Ok(result)
}
/// Translate a linear index in a broadcast result into the corresponding
/// linear index in an operand. Shapes are aligned from the trailing axes.
fn broadcast_offset(
    index: usize,
    result: &[usize],
    result_stride: &[usize],
    operand: &[usize],
    operand_stride: &[usize],
) -> usize {
    let shift = result.len() - operand.len();
    operand
        .iter()
        .enumerate()
        .map(|(i, &dim)| {
            if dim == 1 {
                0
            } else {
                ((index / result_stride[i + shift]) % result[i + shift]) * operand_stride[i]
            }
        })
        .sum()
}
impl Tensor {
    pub fn new(shape: Vec<usize>, data: Vec<f32>) -> Result<Self, String> {
        if numel(&shape)? != data.len() || data.iter().any(|x| !x.is_finite()) {
            return Err("tensor data length or value is invalid".into());
        }
        Ok(Self { shape, data })
    }
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }
    pub fn values(&self) -> &[f32] {
        &self.data
    }
    /// Empty shape is a scalar and therefore requires exactly one value.
    pub fn reshape(mut self, shape: Vec<usize>) -> Result<Self, String> {
        if numel(&shape)? != self.data.len() {
            return Err("reshape changes element count".into());
        }
        self.shape = shape;
        Ok(self)
    }
    pub fn get(&self, coordinates: &[usize]) -> Option<f32> {
        if coordinates.len() != self.shape.len()
            || coordinates.iter().zip(&self.shape).any(|(&i, &d)| i >= d)
        {
            return None;
        }
        let offset: usize = coordinates
            .iter()
            .zip(strides(&self.shape))
            .map(|(&i, s)| i * s)
            .sum();
        self.data.get(offset).copied()
    }
    /// New axis i refers to old axis permutation[i].
    pub fn permute(&self, permutation: &[usize]) -> Result<Self, String> {
        let mut sorted = permutation.to_vec();
        sorted.sort_unstable();
        if sorted != (0..self.shape.len()).collect::<Vec<_>>() {
            return Err("invalid axis permutation".into());
        }
        let shape: Vec<_> = permutation.iter().map(|&i| self.shape[i]).collect();
        let out_stride = strides(&shape);
        let old_stride = strides(&self.shape);
        let mut values = Vec::with_capacity(self.data.len());
        for index in 0..self.data.len() {
            let old: usize = permutation
                .iter()
                .enumerate()
                .map(|(i, &axis)| (index / out_stride[i] % shape[i]) * old_stride[axis])
                .sum();
            values.push(self.data[old]);
        }
        Self::new(shape, values)
    }
    pub fn zip_broadcast(
        &self,
        other: &Self,
        mut op: impl FnMut(f32, f32) -> f32,
    ) -> Result<Self, String> {
        let shape = broadcast_shape(&self.shape, &other.shape)?;
        let result_stride = strides(&shape);
        let a_stride = strides(&self.shape);
        let b_stride = strides(&other.shape);
        let size = numel(&shape)?;
        let data = (0..size)
            .map(|i| {
                let a = broadcast_offset(i, &shape, &result_stride, &self.shape, &a_stride);
                let b = broadcast_offset(i, &shape, &result_stride, &other.shape, &b_stride);
                op(self.data[a], other.data[b])
            })
            .collect();
        Self::new(shape, data)
    }
    pub fn add(&self, other: &Self) -> Result<Self, String> {
        self.zip_broadcast(other, |a, b| a + b)
    }
    pub fn multiply(&self, other: &Self) -> Result<Self, String> {
        self.zip_broadcast(other, |a, b| a * b)
    }
    /// [..., M, K] × [..., K, N] -> [..., M, N].
    /// Leading batch dimensions broadcast. Both inputs must have rank >= 2.
    pub fn matmul(&self, other: &Self) -> Result<Self, String> {
        let a_rank = self.shape.len();
        let b_rank = other.shape.len();
        if a_rank < 2 || b_rank < 2 {
            return Err("matmul requires rank >= 2".into());
        }
        let (m, k, n) = (
            self.shape[a_rank - 2],
            self.shape[a_rank - 1],
            other.shape[b_rank - 1],
        );
        if k != other.shape[b_rank - 2] {
            return Err("matmul inner dimensions differ".into());
        }
        let a_batch = &self.shape[..a_rank - 2];
        let b_batch = &other.shape[..b_rank - 2];
        let batch = broadcast_shape(a_batch, b_batch)?;
        let mut shape = batch.clone();
        shape.extend([m, n]);
        let mut data = vec![0.; numel(&shape)?];
        let bs = strides(&batch);
        let as_ = strides(a_batch);
        let bss = strides(b_batch);
        for i in 0..numel(&batch)? {
            let a = broadcast_offset(i, &batch, &bs, a_batch, &as_) * m * k;
            let b = broadcast_offset(i, &batch, &bs, b_batch, &bss) * k * n;
            let c = i * m * n;
            if let Some(result) =
                scheduled_matmul(&self.data[a..a + m * k], &other.data[b..b + k * n], m, k, n)
            {
                let values = result?;
                if values.len() != m * n {
                    return Err("invalid backend output length".into());
                }
                data[c..c + m * n].copy_from_slice(&values);
                continue;
            }
            for row in 0..m {
                for inner in 0..k {
                    for col in 0..n {
                        data[c + row * n + col] +=
                            self.data[a + row * k + inner] * other.data[b + inner * n + col];
                    }
                }
            }
        }
        Self::new(shape, data)
    }
}
#[cfg(test)]
mod tensor_tests {
    use super::*;
    #[test]
    fn reshape_permute_and_broadcast() {
        let a = Tensor::new(vec![2, 1, 3], vec![1., 2., 3., 4., 5., 6.]).unwrap();
        let b = Tensor::new(vec![2, 1], vec![10., 20.]).unwrap();
        let sum = a.add(&b).unwrap();
        assert_eq!(sum.shape(), [2, 2, 3]);
        assert_eq!(sum.get(&[1, 1, 2]), Some(26.));
        assert_eq!(sum.get(&[0, 0, 3]), None);
        let transposed = sum.permute(&[2, 0, 1]).unwrap();
        assert_eq!(transposed.shape(), [3, 2, 2]);
        assert_eq!(transposed.get(&[2, 1, 1]), Some(26.));
        assert_eq!(transposed.reshape(vec![12]).unwrap().values().len(), 12);
        assert!(a.add(&Tensor::new(vec![4], vec![0.; 4]).unwrap()).is_err());
    }
    #[test]
    fn batched_matmul_and_scalar_broadcast() {
        let a = Tensor::new(vec![2, 1, 2], vec![1., 2., 3., 4.]).unwrap();
        let b = Tensor::new(vec![2, 1], vec![2., 3.]).unwrap();
        let c = a.matmul(&b).unwrap();
        assert_eq!(c.shape(), [2, 1, 1]);
        assert_eq!(c.values(), [8., 18.]);
        let scalar = Tensor::new(vec![], vec![2.]).unwrap();
        assert_eq!(scalar.multiply(&c).unwrap().values(), [16., 36.]);
    }
}

#[cfg(test)]
mod backend_tests {
    use super::*;
    use crate::duel_ai::backend::device::DevicePreference;

    #[test]
    fn scoped_cpu_matches_original() {
        let a = Matrix::new(2, 3, vec![1., 2., 3., 4., 5., 6.]).unwrap();
        let b = Matrix::new(3, 2, vec![1., 0., 0., 1., 1., 1.]).unwrap();
        let expected = a.matmul(&b);
        let scheduler = Scheduler::new(DevicePreference::Cpu).unwrap();
        with_scheduler(scheduler, || assert_eq!(a.matmul(&b), expected));
        assert!(ACTIVE_SCHEDULER.with(|slot| slot.borrow().is_none()));
    }
}
