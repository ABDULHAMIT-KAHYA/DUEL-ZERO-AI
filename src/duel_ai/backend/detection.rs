use super::device::{BackendKind, ComputeDevice};
use sysinfo::System;

pub fn detect_cpu() -> ComputeDevice {
    let mut system = System::new_all();
    system.refresh_all();

    let name = system
        .cpus()
        .first()
        .map(|cpu| cpu.brand().to_string())
        .filter(|name| !name.is_empty())
        .unwrap_or_else(|| "Unknown CPU".to_string());

    ComputeDevice {
        index: 0,
        name,
        backend: BackendKind::Cpu,
        memory_bytes: Some(system.total_memory()),
        logical_cores: Some(system.cpus().len()),
    }
}

pub fn detect_gpus() -> Vec<ComputeDevice> {
    let instance = wgpu::Instance::default();

    instance
        .enumerate_adapters(wgpu::Backends::all())
        .into_iter()
        .enumerate()
        .filter_map(|(index, adapter)| {
            let info = adapter.get_info();

            if !matches!(
                info.device_type,
                wgpu::DeviceType::DiscreteGpu
                    | wgpu::DeviceType::IntegratedGpu
                    | wgpu::DeviceType::VirtualGpu
            ) {
                return None;
            }

            Some(ComputeDevice {
                index,
                name: info.name,
                backend: BackendKind::Wgpu,
                memory_bytes: None,
                logical_cores: None,
            })
        })
        .collect()
}

pub fn detect_devices() -> Vec<ComputeDevice> {
    let mut devices = vec![detect_cpu()];

    devices.extend(detect_gpus());

    devices
}

pub fn print_devices() {
    let devices = detect_devices();

    println!("\n========== COMPUTE DEVICES ==========");

    for device in &devices {
        println!("\nDevice: {}", device.name);
        println!("Backend: {}", device.backend);
        println!("Index: {}", device.index);

        if let Some(cores) = device.logical_cores {
            println!("Logical cores: {}", cores);
        }

        if let Some(memory) = device.memory_gib() {
            println!("Memory: {:.2} GiB", memory);
        } else {
            println!("Memory: Unknown");
        }
    }

    println!("\nTotal devices: {}", devices.len());
    println!("=====================================\n");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_is_available() {
        let cpu = detect_cpu();

        assert!(cpu.is_cpu());
        assert!(!cpu.name.is_empty());
        assert!(cpu.logical_cores.unwrap_or(0) > 0);
        assert!(cpu.memory_bytes.unwrap_or(0) > 0);
    }

    #[test]
    fn discover_hardware() {
        let devices = detect_devices();

        assert!(!devices.is_empty());
        assert!(devices.iter().any(|d| d.is_cpu()));

        for device in devices {
            println!("{:#?}", device);
        }
    }

    #[test]
    fn display_hardware() {
        print_devices();
    }
}
