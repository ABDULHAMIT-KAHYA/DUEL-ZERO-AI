use super::activation::{softmax_backward, softmax_rows};

use super::super::scheduler::Scheduler;
use super::matmul::transpose;

pub struct AttentionOutput {
    pub output: Vec<f32>,
    pub weights: Vec<f32>,
}

pub struct AttentionGradients {
    pub query: Vec<f32>,
    pub key: Vec<f32>,
    pub value: Vec<f32>,
}

pub fn scaled_dot_product_attention(
    scheduler: &Scheduler,
    query: &[f32],
    key: &[f32],
    value: &[f32],
    query_len: usize,
    key_len: usize,
    dimension: usize,
    causal: bool,
) -> Result<AttentionOutput, String> {
    if dimension == 0 || key_len == 0 {
        return Err("Invalid attention dimensions".into());
    }

    if causal && query_len != key_len {
        return Err("Causal attention requires equal sequence lengths".into());
    }

    if query_len.checked_mul(dimension) != Some(query.len())
        || key_len.checked_mul(dimension) != Some(key.len())
        || key_len.checked_mul(dimension) != Some(value.len())
    {
        return Err("Invalid Q/K/V dimensions".into());
    }

    let key_t = transpose(key, key_len, dimension)?;

    let mut scores = scheduler.matmul(query, &key_t, query_len, dimension, key_len)?;

    let scale = 1.0 / (dimension as f32).sqrt();

    for score in &mut scores {
        *score *= scale;
    }

    if causal {
        for row in 0..query_len {
            for col in (row + 1)..key_len {
                scores[row * key_len + col] = f32::NEG_INFINITY;
            }
        }
    }

    let weights = softmax_rows(&scores, query_len, key_len);

    let output = scheduler.matmul(&weights, value, query_len, key_len, dimension)?;

    Ok(AttentionOutput { output, weights })
}

pub fn attention_backward(
    scheduler: &Scheduler,
    query: &[f32],
    key: &[f32],
    value: &[f32],
    weights: &[f32],
    grad_output: &[f32],
    query_len: usize,
    key_len: usize,
    dimension: usize,
) -> Result<AttentionGradients, String> {
    if dimension == 0 || key_len == 0 {
        return Err("Invalid attention dimensions".into());
    }

    if query_len.checked_mul(dimension) != Some(query.len())
        || key_len.checked_mul(dimension) != Some(key.len())
        || key_len.checked_mul(dimension) != Some(value.len())
        || query_len.checked_mul(key_len) != Some(weights.len())
        || query_len.checked_mul(dimension) != Some(grad_output.len())
    {
        return Err("Invalid attention gradient dimensions".into());
    }

    let weights_t = transpose(weights, query_len, key_len)?;

    let value_t = transpose(value, key_len, dimension)?;

    // dV = P^T * dO
    let grad_value = scheduler.matmul(&weights_t, grad_output, key_len, query_len, dimension)?;

    // dP = dO * V^T
    let grad_weights = scheduler.matmul(grad_output, &value_t, query_len, dimension, key_len)?;

    let scale = 1.0 / (dimension as f32).sqrt();

    let mut grad_scores = vec![0.0; weights.len()];

    for row in 0..query_len {
        let start = row * key_len;
        let end = start + key_len;

        let row_gradient = softmax_backward(&weights[start..end], &grad_weights[start..end]);

        for (dst, src) in grad_scores[start..end].iter_mut().zip(row_gradient.iter()) {
            *dst = src * scale;
        }
    }

    // dQ = dS * K
    let grad_query = scheduler.matmul(&grad_scores, key, query_len, key_len, dimension)?;

    let grad_scores_t = transpose(&grad_scores, query_len, key_len)?;

    // dK = dS^T * Q
    let grad_key = scheduler.matmul(&grad_scores_t, query, key_len, query_len, dimension)?;

    Ok(AttentionGradients {
        query: grad_query,
        key: grad_key,
        value: grad_value,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::duel_ai::backend::device::DevicePreference;

    #[test]
    fn causal_attention() {
        let scheduler = Scheduler::new(DevicePreference::Cpu).unwrap();

        let result = scaled_dot_product_attention(
            &scheduler,
            &[1.0, 0.0, 0.0, 1.0],
            &[1.0, 0.0, 0.0, 1.0],
            &[2.0, 3.0, 4.0, 5.0],
            2,
            2,
            2,
            true,
        )
        .unwrap();

        assert_eq!(result.weights[1], 0.0);

        assert!((result.output[0] - 2.0).abs() < 1e-5);
        assert!((result.output[1] - 3.0).abs() < 1e-5);
    }
}
