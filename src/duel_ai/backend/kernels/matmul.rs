use super::super::scheduler::Scheduler;

pub fn matmul(
    scheduler: &Scheduler,
    a: &[f32],
    b: &[f32],
    m: usize,
    k: usize,
    n: usize,
) -> Result<Vec<f32>, String> {
    scheduler.matmul(a, b, m, k, n)
}

pub fn transpose(input: &[f32], rows: usize, cols: usize) -> Result<Vec<f32>, String> {
    if rows.checked_mul(cols) != Some(input.len()) {
        return Err("Invalid matrix dimensions".into());
    }

    let mut output = vec![0.0; input.len()];

    for row in 0..rows {
        for col in 0..cols {
            output[col * rows + row] = input[row * cols + col];
        }
    }

    Ok(output)
}

pub fn matmul_backward(
    scheduler: &Scheduler,
    a: &[f32],
    b: &[f32],
    grad_output: &[f32],
    m: usize,
    k: usize,
    n: usize,
) -> Result<(Vec<f32>, Vec<f32>), String> {
    if m.checked_mul(k) != Some(a.len())
        || k.checked_mul(n) != Some(b.len())
        || m.checked_mul(n) != Some(grad_output.len())
    {
        return Err("Invalid gradient dimensions".into());
    }

    let a_t = transpose(a, m, k)?;
    let b_t = transpose(b, k, n)?;

    // dA = dC * B^T
    let grad_a = scheduler.matmul(grad_output, &b_t, m, n, k)?;

    // dB = A^T * dC
    let grad_b = scheduler.matmul(&a_t, grad_output, k, m, n)?;

    Ok((grad_a, grad_b))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::duel_ai::backend::device::DevicePreference;

    #[test]
    fn matrix_gradients() {
        let scheduler = Scheduler::new(DevicePreference::Cpu).unwrap();

        let (da, db) = matmul_backward(
            &scheduler,
            &[1.0, 2.0, 3.0, 4.0],
            &[5.0, 6.0, 7.0, 8.0],
            &[1.0, 1.0, 1.0, 1.0],
            2,
            2,
            2,
        )
        .unwrap();

        assert_eq!(da, vec![11.0, 15.0, 11.0, 15.0]);
        assert_eq!(db, vec![4.0, 4.0, 6.0, 6.0]);
    }
}
