use rayon::prelude::*;

pub fn relu(input: &[f32]) -> Vec<f32> {
    input.par_iter().map(|&x| x.max(0.0)).collect()
}

pub fn relu_backward(input: &[f32], gradient: &[f32]) -> Vec<f32> {
    assert_eq!(input.len(), gradient.len());

    input
        .par_iter()
        .zip(gradient.par_iter())
        .map(|(&x, &g)| if x > 0.0 { g } else { 0.0 })
        .collect()
}

pub fn sigmoid(input: &[f32]) -> Vec<f32> {
    input
        .par_iter()
        .map(|&x| {
            if x >= 0.0 {
                1.0 / (1.0 + (-x).exp())
            } else {
                let e = x.exp();
                e / (1.0 + e)
            }
        })
        .collect()
}

pub fn sigmoid_backward(output: &[f32], gradient: &[f32]) -> Vec<f32> {
    assert_eq!(output.len(), gradient.len());

    output
        .par_iter()
        .zip(gradient.par_iter())
        .map(|(&y, &g)| g * y * (1.0 - y))
        .collect()
}

pub fn gelu(input: &[f32]) -> Vec<f32> {
    const C: f32 = 0.7978845608;
    const K: f32 = 0.044715;

    input
        .par_iter()
        .map(|&x| {
            let t = C * (x + K * x.powi(3));

            0.5 * x * (1.0 + t.tanh())
        })
        .collect()
}

pub fn gelu_backward(input: &[f32], gradient: &[f32]) -> Vec<f32> {
    assert_eq!(input.len(), gradient.len());

    const C: f32 = 0.7978845608;
    const K: f32 = 0.044715;

    input
        .par_iter()
        .zip(gradient.par_iter())
        .map(|(&x, &g)| {
            let u = C * (x + K * x.powi(3));
            let t = u.tanh();

            let du = C * (1.0 + 3.0 * K * x * x);

            let derivative = 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * du;

            g * derivative
        })
        .collect()
}

pub fn softmax(input: &[f32]) -> Vec<f32> {
    if input.is_empty() {
        return Vec::new();
    }

    let positive_infinities = input.iter().filter(|&&x| x == f32::INFINITY).count();

    if input.iter().any(|x| x.is_nan()) {
        return vec![f32::NAN; input.len()];
    }

    if positive_infinities > 0 {
        return input
            .iter()
            .map(|&x| {
                if x == f32::INFINITY {
                    1.0 / positive_infinities as f32
                } else {
                    0.0
                }
            })
            .collect();
    }

    let max = input.iter().copied().fold(f32::NEG_INFINITY, f32::max);

    // Fully masked attention row.
    if max == f32::NEG_INFINITY {
        return vec![0.0; input.len()];
    }

    let mut output: Vec<f32> = input.iter().map(|&x| (x - max).exp()).collect();

    let sum: f32 = output.iter().sum();

    for value in &mut output {
        *value /= sum;
    }

    output
}

pub fn softmax_rows(input: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    assert_eq!(rows.checked_mul(cols), Some(input.len()));

    if cols == 0 {
        return Vec::new();
    }

    let mut output = vec![0.0; input.len()];

    output
        .par_chunks_mut(cols)
        .zip(input.par_chunks(cols))
        .for_each(|(dst, src)| {
            dst.copy_from_slice(&softmax(src));
        });

    output
}

pub fn softmax_backward(probabilities: &[f32], gradient: &[f32]) -> Vec<f32> {
    assert_eq!(probabilities.len(), gradient.len());

    let dot: f32 = probabilities
        .iter()
        .zip(gradient.iter())
        .map(|(&p, &g)| p * g)
        .sum();

    probabilities
        .iter()
        .zip(gradient.iter())
        .map(|(&p, &g)| p * (g - dot))
        .collect()
}
