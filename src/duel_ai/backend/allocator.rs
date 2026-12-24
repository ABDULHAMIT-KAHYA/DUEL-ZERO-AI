#[derive(Debug, Clone)]
pub struct MemoryAllocator {
    total_bytes: u64,
    budget_bytes: u64,
    allocated_bytes: u64,
}

impl MemoryAllocator {
    pub fn new(available_bytes: u64, utilization: f64) -> Self {
        let utilization = if utilization.is_finite() {
            utilization.clamp(0.0, 1.0)
        } else {
            0.75
        };

        Self {
            total_bytes: available_bytes,
            budget_bytes: (available_bytes as f64 * utilization) as u64,
            allocated_bytes: 0,
        }
    }

    pub fn reserve(&mut self, bytes: u64) -> Result<(), String> {
        if bytes > self.available() {
            return Err(format!(
                "Insufficient memory budget: requested {} bytes, \
                 available {} bytes",
                bytes,
                self.available()
            ));
        }

        self.allocated_bytes += bytes;

        Ok(())
    }

    pub fn release(&mut self, bytes: u64) {
        self.allocated_bytes = self.allocated_bytes.saturating_sub(bytes);
    }

    pub fn reset(&mut self) {
        self.allocated_bytes = 0;
    }

    pub fn total(&self) -> u64 {
        self.total_bytes
    }

    pub fn budget(&self) -> u64 {
        self.budget_bytes
    }

    pub fn allocated(&self) -> u64 {
        self.allocated_bytes
    }

    pub fn available(&self) -> u64 {
        self.budget_bytes.saturating_sub(self.allocated_bytes)
    }

    pub fn utilization(&self) -> f64 {
        if self.budget_bytes == 0 {
            return 0.0;
        }

        self.allocated_bytes as f64 / self.budget_bytes as f64
    }

    pub fn recommended_batch_size(
        &self,
        bytes_per_sample: u64,
        maximum_batch_size: usize,
    ) -> usize {
        if bytes_per_sample == 0 {
            return maximum_batch_size;
        }

        let supported = self.available() / bytes_per_sample;

        supported.min(maximum_batch_size as u64) as usize
    }
}

pub fn tensor_bytes(dimensions: &[usize]) -> Result<u64, String> {
    dimensions
        .iter()
        .try_fold(4u64, |bytes, &dimension| {
            bytes.checked_mul(dimension as u64)
        })
        .ok_or_else(|| "Tensor size overflow".into())
}
