//! Monotonic host-side buckets for one pipeline-registration request (Cycle 48).
//!
//! Boot #127 measured 9,614 pipeline requests taking 144.9 s on the host while
//! `MTLCreatePipelineState` accounted for only 11.5 s. The remainder was
//! unattributed, so this module adds one accumulator per step of the request
//! path and prints a single summary when the daemon flushes its archive:
//!
//! ```text
//! victory-metal-host: pipeline_timing count=9614 buckets=[request=144867/356/9614; ...]
//! ```
//!
//! Each bucket reports total milliseconds, the slowest single call and the call
//! count. Nothing is logged per call: the atomics are relaxed and the summary is
//! emitted once, so a boot log keeps its shape. This is measurement only; it
//! never changes what the host does with a pipeline.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// One step of the registration path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bucket {
    /// The whole kind 4 request, from payload receipt to the reply bytes.
    Request,
    /// Reading the stage/root-signature/metallib files from the share dir.
    Read,
    /// Host-side DXIL translation through the persistent converter pool.
    Translate,
    /// Building the content key for a translation job (DXIL + stage + entry).
    TranslateKey,
    /// Reading a translation from the in-process disk cache (metallib + sidecar).
    TranslateCache,
    /// Sending one job to a converter worker and reading its reply.
    TranslateWorker,
    /// `-[MTLDevice newLibraryWithData:error:]` for one stage.
    Library,
    /// `-[MTLLibrary newFunctionWithName:]` plus its type check.
    Function,
    /// Archive lookup probe attachment (`setBinaryArchives:` + miss probe).
    ArchiveCheck,
    /// Archive snapshot copy and add at shutdown.
    ArchiveRecord,
    /// Waiting for the per-key compile shard mutex.
    ShardWait,
    /// Waiting for the device state mutex.
    StateLock,
    /// `MTLCreatePipelineState...` inside the persistent binary archive.
    Pso,
    /// Waiting for the serialized Metal compiler mutex.
    CompileWait,
    /// Writing the kind 129 reply.
    Reply,
}

const BUCKETS: usize = 15;

const NAMES: [&str; BUCKETS] = [
    "request",
    "read",
    "translate",
    "translate_key",
    "translate_cache",
    "translate_worker",
    "library",
    "function",
    "archive_check",
    "archive_record",
    "shard_wait",
    "state_lock",
    "pso",
    "compile_wait",
    "reply",
];

static TOTAL_US: [AtomicU64; BUCKETS] = [const { AtomicU64::new(0) }; BUCKETS];
static MAX_US: [AtomicU64; BUCKETS] = [const { AtomicU64::new(0) }; BUCKETS];
static COUNT: [AtomicU64; BUCKETS] = [const { AtomicU64::new(0) }; BUCKETS];

fn index(bucket: Bucket) -> usize {
    bucket as usize
}

/// Adds one observation to `bucket`.
pub fn record(bucket: Bucket, elapsed: Duration) {
    let index = index(bucket);
    let us: u64 = elapsed.as_micros().try_into().unwrap_or(u64::MAX);
    TOTAL_US[index].fetch_add(us, Ordering::Relaxed);
    MAX_US[index].fetch_max(us, Ordering::Relaxed);
    COUNT[index].fetch_add(1, Ordering::Relaxed);
}

/// Times a scope and records it against `bucket` when dropped.
pub struct Scope {
    bucket: Bucket,
    start: Instant,
}

impl Scope {
    /// Starts timing `bucket`.
    pub fn new(bucket: Bucket) -> Self {
        Self {
            bucket,
            start: Instant::now(),
        }
    }
}

impl Drop for Scope {
    fn drop(&mut self) {
        record(self.bucket, self.start.elapsed());
    }
}

/// The one-line summary the daemon prints at shutdown.
pub fn report() -> String {
    let mut out = String::from("pipeline_timing");
    out.push_str(&format!(
        " count={}",
        COUNT[index(Bucket::Request)].load(Ordering::Relaxed)
    ));
    out.push_str(" buckets=[");
    for (slot, name) in NAMES.iter().enumerate() {
        if slot > 0 {
            out.push_str("; ");
        }
        out.push_str(&format!(
            "{name}={}/{}/{}",
            TOTAL_US[slot].load(Ordering::Relaxed) / 1_000,
            MAX_US[slot].load(Ordering::Relaxed) / 1_000,
            COUNT[slot].load(Ordering::Relaxed),
        ));
    }
    out.push(']');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn records_total_max_and_count() {
        record(Bucket::Library, Duration::from_micros(1_500));
        record(Bucket::Library, Duration::from_micros(500));
        let slot = index(Bucket::Library);
        assert_eq!(NAMES[slot], "library");
        assert!(TOTAL_US[slot].load(Ordering::Relaxed) >= 2_000);
        assert!(MAX_US[slot].load(Ordering::Relaxed) >= 1_500);
        assert!(COUNT[slot].load(Ordering::Relaxed) >= 2);
        assert!(report().contains("pipeline_timing"));
        assert!(report().contains("library="));
    }
}
