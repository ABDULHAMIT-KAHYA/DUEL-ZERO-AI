use super::{
    cpu::CpuBackend,
    device::{BackendKind, DevicePreference},
    wgpu::WgpuBackend,
};

pub enum ComputeBackend {
    Cpu(CpuBackend),
    Wgpu(WgpuBackend),
}

pub struct Scheduler {
    backend: ComputeBackend,
    preference: DevicePreference,
}

impl Scheduler {
    pub fn new(preference: DevicePreference) -> Result<Self, String> {
        let backend = match preference {
            DevicePreference::Cpu => ComputeBackend::Cpu(CpuBackend::new()),

            DevicePreference::Auto => match WgpuBackend::new() {
                Ok(gpu) => ComputeBackend::Wgpu(gpu),
                Err(error) => {
                    println!("[AUTO] GPU unavailable: {error}");

                    ComputeBackend::Cpu(CpuBackend::new())
                }
            },

            DevicePreference::Gpu | DevicePreference::Wgpu => {
                ComputeBackend::Wgpu(WgpuBackend::new()?)
            }

            DevicePreference::Cuda => {
                return Err("Native CUDA computation is not implemented. \
                     Use GPU or AUTO for NVIDIA acceleration."
                    .into());
            }
        };

        Ok(Self {
            backend,
            preference,
        })
    }

    pub(crate) fn context(&self) -> Option<std::sync::Arc<super::resident::Context>> {
        match &self.backend {
            ComputeBackend::Wgpu(gpu) => Some(gpu.context.clone()),
            _ => None,
        }
    }
    pub fn kind(&self) -> BackendKind {
        match &self.backend {
            ComputeBackend::Cpu(_) => BackendKind::Cpu,
            ComputeBackend::Wgpu(_) => BackendKind::Wgpu,
        }
    }

    pub fn name(&self) -> &str {
        match &self.backend {
            ComputeBackend::Cpu(_) => "Multithreaded CPU",
            ComputeBackend::Wgpu(gpu) => &gpu.name,
        }
    }

    pub fn is_gpu(&self) -> bool {
        self.kind() != BackendKind::Cpu
    }

    pub fn matmul(
        &self,
        a: &[f32],
        b: &[f32],
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<Vec<f32>, String> {
        if m.checked_mul(k) != Some(a.len())
            || k.checked_mul(n) != Some(b.len())
            || m.checked_mul(n).is_none()
        {
            return Err("Invalid matrix dimensions".into());
        }

        match &self.backend {
            ComputeBackend::Cpu(cpu) => Ok(cpu.matmul(a, b, m, k, n)),

            ComputeBackend::Wgpu(gpu) => match gpu.matmul(a, b, m, k, n) {
                Ok(result) => Ok(result),

                Err(error) if self.preference == DevicePreference::Auto => {
                    eprintln!("[AUTO] Falling back to CPU: {error}");

                    Ok(CpuBackend::new().matmul(a, b, m, k, n))
                }

                Err(error) => Err(error),
            },
        }
    }

    pub fn print_info(&self) {
        println!("Execution backend: {}", self.kind());
        println!("Compute device: {}", self.name());
        println!("Device preference: {:?}", self.preference);
    }
}
