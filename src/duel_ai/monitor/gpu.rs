//! Optional device-wide NVIDIA telemetry. The Transformer remains CPU-only.
use std::{
    process::{Command, Stdio},
    thread,
    time::{Duration, Instant},
};

#[derive(Clone, Debug)]
pub(crate) struct Gpu {
    pub name: String,
    pub utilization: Option<f32>,
    pub used_mib: Option<u64>,
    pub total_mib: Option<u64>,
}

fn parse(output: &str) -> Vec<Gpu> {
    output
        .lines()
        .filter_map(|line| {
            let mut parts = line.rsplitn(4, ',').map(str::trim);
            let total = parts.next()?.parse().ok();
            let used = parts.next()?.parse().ok();
            let utilization = parts.next()?.parse().ok();
            let name = parts.next()?.to_owned();
            if name.is_empty() {
                return None;
            }
            Some(Gpu {
                name,
                utilization,
                used_mib: used,
                total_mib: total,
            })
        })
        .collect()
}

// A failed or slow external command must never stall training indefinitely.
pub(crate) fn sample() -> Vec<Gpu> {
    let mut command = Command::new("nvidia-smi");
    command
        .args([
            "--query-gpu=name,utilization.gpu,memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x08000000); // CREATE_NO_WINDOW
    }
    let Ok(mut child) = command.spawn() else {
        return Vec::new();
    };
    let deadline = Instant::now() + Duration::from_millis(800);
    loop {
        match child.try_wait() {
            Ok(Some(status)) if status.success() => {
                return child
                    .wait_with_output()
                    .ok()
                    .map(|o| parse(&String::from_utf8_lossy(&o.stdout)))
                    .unwrap_or_default();
            }
            Ok(Some(_)) => return Vec::new(),
            Ok(None) if Instant::now() < deadline => thread::sleep(Duration::from_millis(20)),
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return Vec::new();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn missing_values_are_not_zero() {
        let result = parse("GPU A, 25, 1024, 8192\nGPU B, [N/A], [N/A], 4096");
        assert_eq!(result.len(), 2);
        assert_eq!(result[0].utilization, Some(25.0));
        assert_eq!(result[1].utilization, None);
    }
}
