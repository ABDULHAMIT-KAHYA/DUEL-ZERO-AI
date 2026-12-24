use std::fmt;
use std::str::FromStr;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DevicePreference {
    #[default]
    Auto,
    Cpu,
    Gpu,
    Cuda,
    Wgpu,
}

impl FromStr for DevicePreference {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "cpu" => Ok(Self::Cpu),
            "gpu" => Ok(Self::Gpu),
            "cuda" => Ok(Self::Cuda),
            "wgpu" => Ok(Self::Wgpu),
            _ => Err(format!("Unsupported device: {value}")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendKind {
    Cpu,
    Cuda,
    Wgpu,
}

impl fmt::Display for BackendKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cpu => write!(f, "CPU"),
            Self::Cuda => write!(f, "CUDA"),
            Self::Wgpu => write!(f, "WGPU"),
        }
    }
}

#[derive(Debug, Clone)]
pub struct ComputeDevice {
    pub index: usize,
    pub name: String,
    pub backend: BackendKind,
    pub memory_bytes: Option<u64>,
    pub logical_cores: Option<usize>,
}

impl ComputeDevice {
    pub fn is_gpu(&self) -> bool {
        matches!(self.backend, BackendKind::Cuda | BackendKind::Wgpu)
    }

    pub fn is_cpu(&self) -> bool {
        self.backend == BackendKind::Cpu
    }

    pub fn memory_gib(&self) -> Option<f64> {
        self.memory_bytes
            .map(|bytes| bytes as f64 / 1_073_741_824.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_is_auto() {
        assert_eq!(DevicePreference::default(), DevicePreference::Auto);
    }

    #[test]
    fn parse_devices() {
        assert_eq!(
            "GPU".parse::<DevicePreference>().unwrap(),
            DevicePreference::Gpu
        );

        assert_eq!(
            "cuda".parse::<DevicePreference>().unwrap(),
            DevicePreference::Cuda
        );

        assert!("invalid".parse::<DevicePreference>().is_err());
    }

    #[test]
    fn gpu_device_detection() {
        let device = ComputeDevice {
            index: 0,
            name: "RTX 4070".into(),
            backend: BackendKind::Cuda,
            memory_bytes: Some(12 * 1024 * 1024 * 1024),
            logical_cores: None,
        };

        assert!(device.is_gpu());
        assert!(!device.is_cpu());
        assert_eq!(device.memory_gib(), Some(12.0));
    }
}
