//! OS-reported process I/O counters, not application-specific file sizes.
use std::time::Instant;
use sysinfo::Process;

#[derive(Clone, Copy, Default)]
pub(crate) struct Io {
    pub read: Option<u64>,
    pub written: Option<u64>,
    pub read_rate: Option<f64>,
    pub write_rate: Option<f64>,
}
#[derive(Default)]
pub(crate) struct Sampler {
    previous: Option<(Instant, u64, u64)>,
}
impl Sampler {
    pub fn sample(&mut self, process: Option<&Process>) -> Io {
        let Some(process) = process else {
            self.previous = None;
            return Io::default();
        };
        let usage = process.disk_usage();
        let now = Instant::now();
        let (read, written) = (usage.total_read_bytes, usage.total_written_bytes);
        let mut sample = Io {
            read: Some(read),
            written: Some(written),
            ..Io::default()
        };
        if let Some((time, old_read, old_written)) = self.previous {
            let seconds = now.duration_since(time).as_secs_f64();
            if seconds > 0.0 {
                sample.read_rate = read.checked_sub(old_read).map(|n| n as f64 / seconds);
                sample.write_rate = written.checked_sub(old_written).map(|n| n as f64 / seconds);
            }
        }
        self.previous = Some((now, read, written));
        sample
    }
}
