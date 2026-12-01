//! Guest-side prewarm accounting (Cycle 48).
//!
//! `victory_gpu::pipeline` queues every created pipeline for a bounded pool of
//! prewarm workers. Cycle 48 first measured that a worker used to stop while
//! any thread was inside a first bind (`wait_for_first_binds`), so a loading
//! frame that binds continuously left the queue undrained and every
//! registration landed on the bind path. Boot #127 could see that this happened
//! (337 lazy registrations in one frame) but not how much of the queue the
//! pause starved, so these counters separate the two paths over a whole boot and
//! add the per-frame picture to the existing first-bind burst line.
//!
//! A worker now waits only while binds are active and the bounded allowance
//! (`PREWARM_ALLOWANCE` in `pipeline`) is taken; a registration that proceeds
//! under that allowance is counted in `prewarm_allowance_used`. Every value is a
//! relaxed atomic; nothing is logged per registration, and the summary is a
//! field list appended to the frame telemetry line.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

static QUEUED: AtomicU64 = AtomicU64::new(0);
static STARTED: AtomicU64 = AtomicU64::new(0);
static COMPLETED: AtomicU64 = AtomicU64::new(0);
static ALLOWANCE_USED: AtomicU64 = AtomicU64::new(0);
static PAUSE_EVENTS: AtomicU64 = AtomicU64::new(0);
static PAUSE_US: AtomicU64 = AtomicU64::new(0);
static PAUSE_MAX_US: AtomicU64 = AtomicU64::new(0);
static LAZY_OWNED: AtomicU64 = AtomicU64::new(0);
static LAZY_WAITED: AtomicU64 = AtomicU64::new(0);
static LAZY_OWNED_US: AtomicU64 = AtomicU64::new(0);
static FRAME_LAZY_MAX: AtomicU64 = AtomicU64::new(0);
static OVERFLOW: AtomicU64 = AtomicU64::new(0);
static EVICTED: AtomicU64 = AtomicU64::new(0);

fn add(counter: &AtomicU64) {
    counter.fetch_add(1, Ordering::Relaxed);
}

fn add_us(counter: &AtomicU64, elapsed: Duration) {
    let us: u64 = elapsed.as_micros().try_into().unwrap_or(u64::MAX);
    counter.fetch_add(us, Ordering::Relaxed);
}

/// A pipeline was handed to the prewarm queue.
pub fn note_queued() {
    add(&QUEUED);
}

/// A pipeline was not queued because the queue was at its bound; its first
/// bind translates it (Cycle 59).
pub fn note_overflow() {
    add(&OVERFLOW);
}

/// A heavy pipeline arrived at the bound and displaced the oldest queued
/// light job, whose first bind now translates it (Cycle 59).
pub fn note_evicted() {
    add(&EVICTED);
}

/// A prewarm worker took the job off the queue.
pub fn note_started() {
    add(&STARTED);
}

/// A prewarm worker finished (registered or refused) the job.
pub fn note_completed() {
    add(&COMPLETED);
}

/// A prewarm worker began registering while at least one first bind was active,
/// i.e. it took a place of the bounded allowance instead of waiting for the
/// binds to leave.
pub fn note_allowance_used() {
    add(&ALLOWANCE_USED);
}

/// A prewarm worker spent `elapsed` paused because a first bind was active and
/// the allowance was taken. With no bind active the queue never pauses.
pub fn note_pause(elapsed: Duration) {
    add(&PAUSE_EVENTS);
    add_us(&PAUSE_US, elapsed);
    let us: u64 = elapsed.as_micros().try_into().unwrap_or(u64::MAX);
    PAUSE_MAX_US.fetch_max(us, Ordering::Relaxed);
}

/// A bind-path registration took the lock itself (no prewarm worker owned it)
/// and spent `elapsed` doing the host round trip.
pub fn note_lazy_owned(elapsed: Duration) {
    add(&LAZY_OWNED);
    add_us(&LAZY_OWNED_US, elapsed);
}

/// A bind-path registration found a prewarm worker already inside the
/// registration and waited for it.
pub fn note_lazy_waited() {
    add(&LAZY_WAITED);
}

/// Records the largest number of lazy registrations seen inside one frame.
pub fn note_frame_lazy(count: u64) {
    FRAME_LAZY_MAX.fetch_max(count, Ordering::Relaxed);
}

/// The session totals as `key=value` fields for the frame telemetry line.
pub fn fields() -> String {
    format!(
        "prewarm_queued={} prewarm_started={} prewarm_completed={} prewarm_allowance_used={} prewarm_paused={} prewarm_paused_ms={} prewarm_pause_max_ms={} lazy_first_binds={} lazy_waited={} lazy_first_bind_ms={} lazy_frame_max={} prewarm_overflow={} prewarm_evicted={}",
        QUEUED.load(Ordering::Relaxed),
        STARTED.load(Ordering::Relaxed),
        COMPLETED.load(Ordering::Relaxed),
        ALLOWANCE_USED.load(Ordering::Relaxed),
        PAUSE_EVENTS.load(Ordering::Relaxed),
        PAUSE_US.load(Ordering::Relaxed) / 1_000,
        PAUSE_MAX_US.load(Ordering::Relaxed) / 1_000,
        LAZY_OWNED.load(Ordering::Relaxed),
        LAZY_WAITED.load(Ordering::Relaxed),
        LAZY_OWNED_US.load(Ordering::Relaxed) / 1_000,
        FRAME_LAZY_MAX.load(Ordering::Relaxed),
        OVERFLOW.load(Ordering::Relaxed),
        EVICTED.load(Ordering::Relaxed),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_queued_and_pauses() {
        let queued = QUEUED.load(Ordering::Relaxed);
        note_queued();
        assert_eq!(QUEUED.load(Ordering::Relaxed), queued + 1);
        let events = PAUSE_EVENTS.load(Ordering::Relaxed);
        note_pause(Duration::from_millis(3));
        assert_eq!(PAUSE_EVENTS.load(Ordering::Relaxed), events + 1);
        assert!(PAUSE_MAX_US.load(Ordering::Relaxed) >= 3_000);
        assert!(fields().contains("prewarm_queued="));
        assert!(fields().contains("lazy_first_binds="));
    }

    #[test]
    fn counts_allowance_used() {
        let used = ALLOWANCE_USED.load(Ordering::Relaxed);
        note_allowance_used();
        assert_eq!(ALLOWANCE_USED.load(Ordering::Relaxed), used + 1);
        assert!(fields().contains("prewarm_allowance_used="));
    }

    #[test]
    fn counts_overflow_and_eviction_as_the_last_fields() {
        let before = OVERFLOW.load(Ordering::Relaxed);
        note_overflow();
        assert_eq!(OVERFLOW.load(Ordering::Relaxed), before + 1);
        let evicted = EVICTED.load(Ordering::Relaxed);
        note_evicted();
        assert_eq!(EVICTED.load(Ordering::Relaxed), evicted + 1);
        let line = fields();
        // Appended last, in this order, so earlier field parsers keep their
        // positions.
        let expected = format!("prewarm_evicted={}", evicted + 1);
        let mut fields = line.split(' ');
        assert_eq!(fields.next_back(), Some(expected.as_str()));
        assert!(
            fields
                .next_back()
                .is_some_and(|field| field.starts_with("prewarm_overflow=")),
            "{line}"
        );
    }
}
