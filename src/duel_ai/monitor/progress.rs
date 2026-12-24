//! Pure formatting helpers for terminal progress and elapsed-time estimates.
use std::time::Duration;

pub(crate) fn bar(done: u64, total: Option<u64>, width: usize) -> String {
    match total {
        Some(n) if n > 0 => {
            let fraction = (done.min(n) as f64) / n as f64;
            let filled = (fraction * width as f64).floor() as usize;
            format!(
                "[{}{}] {done}/{n} {:>5.1}%",
                "#".repeat(filled),
                "-".repeat(width - filled),
                fraction * 100.0
            )
        }
        _ => format!("[{}] {done}", ".".repeat(width)),
    }
}

pub(crate) fn duration(d: Duration) -> String {
    let seconds = d.as_secs();
    format!(
        "{:02}:{:02}:{:02}",
        seconds / 3600,
        seconds / 60 % 60,
        seconds % 60
    )
}

pub(crate) fn eta(done: u64, total: Option<u64>, elapsed: Duration) -> String {
    let Some(total) = total else {
        return "--".into();
    };
    if total == 0 {
        return "--".into();
    }
    if done >= total {
        return duration(Duration::ZERO);
    }
    if done == 0 {
        return "--".into();
    }
    Duration::try_from_secs_f64(elapsed.as_secs_f64() * (total - done) as f64 / done as f64)
        .map(duration)
        .unwrap_or_else(|_| "--".into())
}

pub(crate) fn bytes(value: Option<u64>) -> String {
    value
        .map(|n| format!("{n} B"))
        .unwrap_or_else(|| "N/A".into())
}

pub(crate) fn mib(value: Option<u64>) -> String {
    value
        .map(|n| format!("{:.1} MiB", n as f64 / 1_048_576.0))
        .unwrap_or_else(|| "N/A".into())
}

pub(crate) fn rate(value: Option<f64>) -> String {
    value
        .map(|n| format!("{:.2} MiB/s", n / 1_048_576.0))
        .unwrap_or_else(|| "N/A".into())
}

pub(crate) fn percent(value: Option<f32>) -> String {
    value
        .map(|n| format!("{n:.1}%"))
        .unwrap_or_else(|| "N/A".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn empty_and_complete_progress() {
        assert_eq!(eta(0, Some(10), Duration::from_secs(5)), "--");
        assert_eq!(eta(5, Some(10), Duration::from_secs(5)), "00:00:05");
        assert_eq!(eta(10, Some(10), Duration::from_secs(5)), "00:00:00");
        assert!(bar(100, Some(10), 10).contains("100.0%"));
    }
}
