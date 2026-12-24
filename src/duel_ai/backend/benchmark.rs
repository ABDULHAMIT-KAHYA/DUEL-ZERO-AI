use std::time::{Duration, Instant};

use super::{cpu::CpuBackend, wgpu::WgpuBackend};

#[derive(Debug, Clone)]
pub struct BenchmarkResult {
    pub device: String,
    pub matrix_size: usize,
    pub duration: Duration,
    pub gflops: f64,
}

impl BenchmarkResult {
    pub fn print(&self) {
        println!(
            "{:<40} | {:>8.2} ms | {:>8.2} GFLOPS",
            self.device,
            self.duration.as_secs_f64() * 1000.0,
            self.gflops
        );
    }
}

fn calculate_gflops(size: usize, duration: Duration) -> f64 {
    let operations = 2.0 * (size as f64).powi(3);

    operations / duration.as_secs_f64().max(f64::EPSILON) / 1_000_000_000.0
}

pub fn run_benchmark(size: usize) -> Result<Vec<BenchmarkResult>, String> {
    if size == 0 {
        return Err("Matrix size must be positive".into());
    }

    let elements = size.checked_mul(size).ok_or("Matrix size overflow")?;

    let a: Vec<f32> = (0..elements).map(|i| (i % 97) as f32 / 97.0).collect();

    let b: Vec<f32> = (0..elements).map(|i| (i % 89) as f32 / 89.0).collect();

    let mut results = Vec::new();

    let cpu = CpuBackend::new();

    // Warm up CPU.
    let _ = cpu.matmul(&a, &b, size, size, size);

    let mut cpu_duration = Duration::MAX;
    let mut expected = Vec::new();

    for _ in 0..3 {
        let start = Instant::now();

        expected = cpu.matmul(&a, &b, size, size, size);

        cpu_duration = cpu_duration.min(start.elapsed());
    }

    results.push(BenchmarkResult {
        device: format!("CPU ({} threads)", cpu.threads()),
        matrix_size: size,
        duration: cpu_duration,
        gflops: calculate_gflops(size, cpu_duration),
    });

    if let Ok(gpu) = WgpuBackend::new() {
        // Warm up GPU.
        gpu.matmul(&a, &b, size, size, size)?;

        let mut gpu_duration = Duration::MAX;

        for _ in 0..3 {
            let start = Instant::now();

            let actual = gpu.matmul(&a, &b, size, size, size)?;

            gpu_duration = gpu_duration.min(start.elapsed());

            if actual.len() != expected.len() {
                return Err("GPU output shape mismatch".into());
            }

            for (&x, &y) in actual.iter().zip(&expected) {
                let tolerance = 0.001 * y.abs().max(1.0);

                if !x.is_finite() || (x - y).abs() > tolerance {
                    return Err("GPU and CPU results do not match".into());
                }
            }
        }

        results.push(BenchmarkResult {
            device: gpu.name.clone(),
            matrix_size: size,
            duration: gpu_duration,
            gflops: calculate_gflops(size, gpu_duration),
        });
    }

    results.sort_by_key(|result| result.duration);

    Ok(results)
}

pub fn print_benchmark(size: usize) -> Result<(), String> {
    println!("\n========== DUELZERO BENCHMARK ==========");
    println!("Matrix size: {size} x {size}\n");

    let results = run_benchmark(size)?;

    for result in &results {
        result.print();
    }

    if let Some(best) = results.first() {
        println!("\nFastest device: {}", best.device);
    }

    println!("========================================\n");

    Ok(())
}

/// Benchmark real forward/backward/Adam work on independent model copies.
/// Sampling a small subset limits startup cost. The original model and optimizer
/// are never updated, and selected device is retained for the actual run.
pub(crate) fn select_training_backend(
    model: &crate::duel_ai::effect_parser::model::Transformer,
    optimizer: &crate::duel_ai::effect_parser::training::Adam,
    training: &[crate::duel_ai::effect_parser::dataset::EncodedExample],
    batch: usize,
) -> Result<(std::rc::Rc<super::scheduler::Scheduler>, String), String> {
    use super::{device::DevicePreference, scheduler::Scheduler};
    use crate::duel_ai::effect_parser::{tensor::with_shared_scheduler, training::train_epoch};
    use std::rc::Rc;
    if training.is_empty() {
        return Err("empty benchmark dataset".into());
    }
    let cpu = Rc::new(Scheduler::new(DevicePreference::Cpu)?);
    let gpu = match Scheduler::new(DevicePreference::Gpu) {
        Ok(gpu) => Rc::new(gpu),
        Err(_) => return Ok((cpu, "AUTO: GPU unavailable".into())),
    };
    // Choose short/median/long samples by total sequence length.
    let mut order: Vec<_> = (0..training.len()).collect();
    order.sort_by_key(|&i| training[i].source.len() + training[i].target.len());
    let n = batch.min(3).min(order.len()).max(1);
    let samples: Vec<_> = (0..n)
        .map(|i| training[order[(i + 1) * order.len() / (n + 1)]].clone())
        .collect();
    let measure = |scheduler: Rc<Scheduler>| -> Result<(Duration, f32), String> {
        with_shared_scheduler(scheduler, || {
            let mut model = model.clone();
            let mut adam = optimizer.clone();
            // Warm up with identical data and initial optimizer state per device.
            train_epoch(&mut model, &mut adam, &samples, batch, 13)?;
            let start = Instant::now();
            let stats = train_epoch(&mut model, &mut adam, &samples, batch, 13)?;
            Ok((start.elapsed(), stats.mean_loss))
        })
    };
    let (cpu_time, cpu_loss) = measure(cpu.clone())?;
    let measured = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| measure(gpu.clone())));
    let (gpu_time, gpu_loss) = match measured {
        Ok(Ok(v)) => v,
        _ => return Ok((cpu, "AUTO: GPU benchmark failed".into())),
    };
    if !gpu_loss.is_finite() || (gpu_loss - cpu_loss).abs() > 0.02 * cpu_loss.abs().max(1.0) {
        return Ok((cpu, "AUTO: GPU benchmark numerical mismatch".into()));
    }
    let note = format!(
        "AUTO sample: CPU {:.1}ms / GPU {:.1}ms",
        cpu_time.as_secs_f64() * 1000.,
        gpu_time.as_secs_f64() * 1000.
    );
    Ok((if gpu_time < cpu_time { gpu } else { cpu }, note))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "Run explicitly for hardware benchmarking"]
    fn benchmark_hardware() {
        print_benchmark(512).unwrap();
    }

    #[test]
    fn auto_selection_preserves_model_and_optimizer() {
        use crate::duel_ai::effect_parser::{
            dataset::EncodedExample,
            model::{Config, Transformer},
            training::Adam,
        };
        use crate::duel_effect::CardId;
        let model = Transformer::new(Config::tiny(12, 15), 5).unwrap();
        let adam = Adam::new(&model, 0.001, 1.0).unwrap();
        let before = serde_json::to_value(model.state()).unwrap();
        let example = EncodedExample {
            card: CardId(1),
            source: vec![1, 4, 2],
            target: vec![1, 5, 2],
        };
        let (backend, reason) = select_training_backend(&model, &adam, &[example], 1).unwrap();
        eprintln!("AUTO selected {}: {reason}", backend.name());
        assert_eq!(before, serde_json::to_value(model.state()).unwrap());
        assert_eq!(adam.steps(), 0);
    }
}
