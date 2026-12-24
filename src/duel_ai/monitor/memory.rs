//! Physical memory, in bytes; process memory is resident memory (not virtual size).
use sysinfo::{Process, System};
#[derive(Clone, Copy, Default)]
pub(crate) struct Memory {
    pub used: Option<u64>,
    pub total: Option<u64>,
    pub resident: Option<u64>,
}
impl Memory {
    pub fn sample(system: &System, process: Option<&Process>) -> Self {
        let total = system.total_memory();
        Self {
            used: (total != 0).then(|| system.used_memory()),
            total: (total != 0).then_some(total),
            resident: process.map(Process::memory),
        }
    }
}
