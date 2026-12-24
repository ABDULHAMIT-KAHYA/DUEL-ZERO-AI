//! CPU percentages sampled over the system refresh interval.
use sysinfo::{Process, System};

#[derive(Clone, Copy, Default)]
pub(crate) struct Cpu {
    pub system_percent: Option<f32>,
    pub process_percent: Option<f32>,
}
impl Cpu {
    pub fn sample(system: &System, process: Option<&Process>, ready: bool) -> Self {
        if !ready || system.cpus().is_empty() {
            return Self::default();
        }
        Self {
            system_percent: Some(system.global_cpu_usage()),
            // sysinfo process usage is 100% per fully occupied logical CPU.
            process_percent: process.map(|p| p.cpu_usage() / system.cpus().len() as f32),
        }
    }
}
