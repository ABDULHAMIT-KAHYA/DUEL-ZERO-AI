use rayon::prelude::*;

#[derive(Debug, Default)]
pub struct CpuBackend;

impl CpuBackend {
    pub fn new() -> Self {
        Self
    }

    pub fn threads(&self) -> usize {
        rayon::current_num_threads()
    }

    pub fn matmul(&self, a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
        assert_eq!(a.len(), m.checked_mul(k).unwrap());
        assert_eq!(b.len(), k.checked_mul(n).unwrap());

        let mut output = vec![0.0; m.checked_mul(n).unwrap()];

        if m == 0 || k == 0 || n == 0 {
            return output;
        }

        let row_product = |(row, result): (usize, &mut [f32])| {
            for p in 0..k {
                let value = a[row * k + p];
                for (dst, &src) in result.iter_mut().zip(&b[p * n..(p + 1) * n]) {
                    *dst += value * src;
                }
            }
        };
        // Thread dispatch has a cost; compact attention heads are often tiny.
        if m.saturating_mul(k).saturating_mul(n) >= 1_000_000 && m >= 8 {
            output.par_chunks_mut(n).enumerate().for_each(row_product);
        } else {
            output.chunks_mut(n).enumerate().for_each(row_product);
        }

        output
    }

    pub fn add(&self, a: &[f32], b: &[f32]) -> Vec<f32> {
        assert_eq!(a.len(), b.len());

        a.par_iter()
            .zip(b.par_iter())
            .map(|(&x, &y)| x + y)
            .collect()
    }

    pub fn multiply(&self, a: &[f32], b: &[f32]) -> Vec<f32> {
        assert_eq!(a.len(), b.len());

        a.par_iter()
            .zip(b.par_iter())
            .map(|(&x, &y)| x * y)
            .collect()
    }

    pub fn scale(&self, a: &[f32], scalar: f32) -> Vec<f32> {
        a.par_iter().map(|&x| x * scalar).collect()
    }

    pub fn relu(&self, a: &[f32]) -> Vec<f32> {
        a.par_iter().map(|&x| x.max(0.0)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_threads_available() {
        let cpu = CpuBackend::new();

        assert!(cpu.threads() > 0);
        println!("Rayon threads: {}", cpu.threads());
    }

    #[test]
    fn matrix_multiplication() {
        let cpu = CpuBackend::new();

        let a = vec![1.0, 2.0, 3.0, 4.0];
        let b = vec![5.0, 6.0, 7.0, 8.0];

        assert_eq!(cpu.matmul(&a, &b, 2, 2, 2), vec![19.0, 22.0, 43.0, 50.0]);
    }

    #[test]
    fn rectangular_matrix() {
        let cpu = CpuBackend::new();

        let a = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let b = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];

        assert_eq!(cpu.matmul(&a, &b, 2, 3, 2), vec![22.0, 28.0, 49.0, 64.0]);
    }

    #[test]
    fn vector_addition() {
        let cpu = CpuBackend::new();

        assert_eq!(cpu.add(&[1.0, 2.0], &[3.0, 4.0]), vec![4.0, 6.0]);
    }

    #[test]
    fn vector_multiplication() {
        let cpu = CpuBackend::new();

        assert_eq!(cpu.multiply(&[2.0, 3.0], &[4.0, 5.0]), vec![8.0, 15.0]);
    }

    #[test]
    fn vector_scaling() {
        let cpu = CpuBackend::new();

        assert_eq!(cpu.scale(&[1.0, 2.0], 3.0), vec![3.0, 6.0]);
    }

    #[test]
    fn relu_activation() {
        let cpu = CpuBackend::new();

        assert_eq!(cpu.relu(&[-2.0, 0.0, 3.0]), vec![0.0, 0.0, 3.0]);
    }
}
