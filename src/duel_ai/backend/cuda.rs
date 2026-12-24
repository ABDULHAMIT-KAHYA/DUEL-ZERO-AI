use std::process::Command;

#[derive(Debug, Clone)]
pub struct CudaDevice {
    pub index: usize,
    pub name: String,
    pub total_memory: u64,
    pub free_memory: u64,
}

pub fn detect_cuda_devices() -> Vec<CudaDevice> {
    let output = Command::new("nvidia-smi")
        .args([
            "--query-gpu=index,name,memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ])
        .output();

    let Ok(output) = output else {
        return Vec::new();
    };

    if !output.status.success() {
        return Vec::new();
    }

    String::from_utf8_lossy(&output.stdout)
        .lines()
        .filter_map(|line| {
            let fields: Vec<&str> = line.split(',').map(str::trim).collect();

            if fields.len() != 4 {
                return None;
            }

            Some(CudaDevice {
                index: fields[0].parse().ok()?,
                name: fields[1].to_string(),
                total_memory: fields[2].parse::<u64>().ok()?.checked_mul(1024 * 1024)?,
                free_memory: fields[3].parse::<u64>().ok()?.checked_mul(1024 * 1024)?,
            })
        })
        .collect()
}

pub fn nvidia_available() -> bool {
    !detect_cuda_devices().is_empty()
}

pub fn best_nvidia_device() -> Option<CudaDevice> {
    detect_cuda_devices()
        .into_iter()
        .max_by_key(|device| device.free_memory)
}

pub fn print_cuda_devices() {
    for device in detect_cuda_devices() {
        println!(
            "[NVIDIA] {} | {:.2} GiB / {:.2} GiB free",
            device.name,
            device.free_memory as f64 / 1073741824.0,
            device.total_memory as f64 / 1073741824.0,
        );
    }
}
