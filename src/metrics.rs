use serde::Serialize;
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Debug, Default)]
pub struct Metrics {
    pub in_flight_jobs: AtomicU64,
    pub total_jobs: AtomicU64,
    pub total_ebml_stitch_jobs: AtomicU64,
    pub total_fallback_jobs: AtomicU64,
    pub total_failed_jobs: AtomicU64,
    pub total_chunks_processed: AtomicU64,
    pub total_bytes_written: AtomicU64,
    pub total_elapsed_ms: AtomicU64,
}

#[derive(Debug, Serialize)]
pub struct MetricsSnapshot {
    pub in_flight_jobs: u64,
    pub total_jobs: u64,
    pub total_ebml_stitch_jobs: u64,
    pub total_fallback_jobs: u64,
    pub total_failed_jobs: u64,
    pub total_chunks_processed: u64,
    pub total_bytes_written: u64,
    pub avg_elapsed_ms: u64,
}

impl Metrics {
    pub fn snapshot(&self) -> MetricsSnapshot {
        let total = self.total_jobs.load(Ordering::Relaxed);
        let elapsed = self.total_elapsed_ms.load(Ordering::Relaxed);
        MetricsSnapshot {
            in_flight_jobs: self.in_flight_jobs.load(Ordering::Relaxed),
            total_jobs: total,
            total_ebml_stitch_jobs: self.total_ebml_stitch_jobs.load(Ordering::Relaxed),
            total_fallback_jobs: self.total_fallback_jobs.load(Ordering::Relaxed),
            total_failed_jobs: self.total_failed_jobs.load(Ordering::Relaxed),
            total_chunks_processed: self.total_chunks_processed.load(Ordering::Relaxed),
            total_bytes_written: self.total_bytes_written.load(Ordering::Relaxed),
            avg_elapsed_ms: elapsed.checked_div(total).unwrap_or(0),
        }
    }
}
