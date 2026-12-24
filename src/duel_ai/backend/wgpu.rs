use super::resident::Context;
use std::sync::Arc;

pub struct WgpuBackend {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub name: String,
    pub(crate) context: Arc<Context>,
}
impl WgpuBackend {
    pub fn new() -> Result<Self, String> {
        pollster::block_on(Self::initialize())
    }
    async fn initialize() -> Result<Self, String> {
        let instance = wgpu::Instance::default();

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
            .ok_or("No compatible GPU adapter found")?;

        let info = adapter.get_info();

        if matches!(
            info.device_type,
            wgpu::DeviceType::Cpu | wgpu::DeviceType::Other
        ) {
            return Err("No hardware GPU available".into());
        }

        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("DuelZero GPU"),
                    required_features: wgpu::Features::empty(),
                    required_limits: wgpu::Limits::default(),
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            )
            .await
            .map_err(|error| error.to_string())?;

        let context = Context::new(device.clone(), queue.clone())?;
        Ok(Self {
            device,
            queue,
            name: info.name,
            context,
        })
    }
    pub fn matmul(
        &self,
        a: &[f32],
        b: &[f32],
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<Vec<f32>, String> {
        if m.checked_mul(k) != Some(a.len()) || k.checked_mul(n) != Some(b.len()) {
            return Err("Invalid matrix dimensions".into());
        }
        let len = m.checked_mul(n).ok_or("Matrix size overflow")?;
        if m == 0 || k == 0 || n == 0 {
            return Ok(vec![0.; len]);
        }
        let limit = self.device.limits();
        let max = limit
            .max_buffer_size
            .min(limit.max_storage_buffer_binding_size as u64)
            / 4;
        if [a.len(), b.len(), len].iter().any(|&v| v as u64 > max)
            || m.div_ceil(16) > limit.max_compute_workgroups_per_dimension as usize
            || n.div_ceil(16) > limit.max_compute_workgroups_per_dimension as usize
        {
            return Err("GPU limits exceeded".into());
        }
        let a = self.context.upload(a);
        let b = self.context.upload(b);
        let out = self.context.dispatch(99, &[a, b], m, n, k, [0; 4], len);
        Ok(self.context.read_many(&[out]).remove(0))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::duel_ai::backend::cpu::CpuBackend;

    #[test]
    fn gpu_matrix_multiplication() {
        let gpu = match WgpuBackend::new() {
            Ok(gpu) => gpu,
            Err(error) => {
                println!("GPU test skipped: {error}");
                return;
            }
        };

        println!("Computing on GPU: {}", gpu.name);

        let result = gpu
            .matmul(&[1.0, 2.0, 3.0, 4.0], &[5.0, 6.0, 7.0, 8.0], 2, 2, 2)
            .unwrap();

        assert_eq!(result, vec![19.0, 22.0, 43.0, 50.0]);
    }

    #[test]
    fn gpu_matches_cpu() {
        let gpu = match WgpuBackend::new() {
            Ok(gpu) => gpu,
            Err(error) => {
                println!("GPU test skipped: {error}");
                return;
            }
        };

        let cpu = CpuBackend::new();

        let m = 64;
        let k = 48;
        let n = 32;

        let a: Vec<f32> = (0..m * k).map(|i| (i % 17) as f32 / 17.0).collect();

        let b: Vec<f32> = (0..k * n).map(|i| (i % 13) as f32 / 13.0).collect();

        let expected = cpu.matmul(&a, &b, m, k, n);
        let actual = gpu.matmul(&a, &b, m, k, n).unwrap();

        assert_eq!(actual.len(), expected.len());

        for (x, y) in actual.iter().zip(expected.iter()) {
            assert!((x - y).abs() < 0.001, "GPU: {x}, CPU: {y}");
        }

        println!("GPU and CPU results match: {}", gpu.name);
    }
    #[test]
    fn gpu_transformer_backward_and_adam_match_cpu() {
        use crate::duel_ai::backend::{device::DevicePreference, scheduler::Scheduler};
        use crate::duel_ai::effect_parser::{
            model::{Config, Transformer},
            tensor::with_scheduler,
            training::Adam,
        };
        let gpu = match Scheduler::new(DevicePreference::Gpu) {
            Ok(gpu) => gpu,
            Err(error) => {
                eprintln!("Full GPU model parity skipped: {error}");
                return;
            }
        };
        let initial = Transformer::new(Config::tiny(12, 15), 42).unwrap();
        let source = [1, 4, 6, 2, 0];
        let target = [1, 5, 7, 7, 2, 0];
        let run = |scheduler| {
            with_scheduler(scheduler, || {
                let mut model = initial.clone();
                let mut adam = Adam::new(&model, 0.001, 1.0).unwrap();
                let (loss, grads) = model.loss_and_gradients(&source, &target).unwrap();
                adam.update(&mut model, &grads).unwrap();
                (
                    loss,
                    grads,
                    model.state(),
                    serde_json::to_value(adam).unwrap(),
                )
            })
        };
        let (cpu_loss, cpu_grads, cpu_state, _) =
            run(Scheduler::new(DevicePreference::Cpu).unwrap());
        let (gpu_loss, gpu_grads, gpu_state, gpu_adam) = run(gpu);
        assert!((cpu_loss - gpu_loss).abs() < 0.001);
        for (a, b) in cpu_grads.iter().zip(&gpu_grads) {
            for (&x, &y) in a.values().iter().zip(b.values()) {
                assert!(
                    (x - y).abs() < 0.002 * x.abs().max(1.0),
                    "gradient CPU={x} GPU={y}"
                );
            }
        }
        let actual = Transformer::from_state(gpu_state).unwrap();
        let expected = Transformer::from_state(cpu_state).unwrap();
        for (a, b) in expected.parameters().iter().zip(actual.parameters()) {
            for (&x, &y) in a.value.values().iter().zip(b.value.values()) {
                assert!((x - y).abs() < 0.0021, "Adam CPU={x} GPU={y}");
            }
        }
        let restored: Adam = serde_json::from_value(gpu_adam).unwrap();
        assert_eq!(restored.steps(), 1);
    }
}
