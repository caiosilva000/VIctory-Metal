//! Live census of host pipeline registrations (Cycle 58).
//!
//! Boots #189/#190 registered 14,499 pipelines but created 13,366 Metal
//! pipeline states: 1,133 registrations were the *same raw content key* and
//! were served by the existing registry entry. The census answers the next
//! question with counters instead of a fixture: how much of the remaining
//! compile traffic is the *same Metal-visible content* arriving under a
//! different raw key?
//!
//! Two identities are counted for every registration:
//!
//! * the **raw key** ([`crate::macos::registry::PipelineKey`]) the guest uses
//!   as its handle identity, and
//! * the **canonical key** the registry uses as its *compile* identity: the
//!   stage, the sorted `(function role, BLAKE3 of the function's metallib,
//!   entry)` set and the decoded [`PipelineState`] re-encoded canonically.
//!   Compute state bytes are excluded because `MTLComputePipelineDescriptor`
//!   never reads them.
//!
//! This module only counts. It never changes a key, a refusal or a compile.
//! The one-line summary is printed next to `pipeline_timing` when the host
//! flushes:
//!
//! ```text
//! victory-metal-host: pipeline_census registrations=14499 raw_distinct=... \
//!     canonical_distinct=... duplicate_fraction=... ...
//! ```

use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

/// How one registration was resolved by the registry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// A new Metal pipeline state was created.
    Created,
    /// The exact raw content key was already registered.
    ReusedByKey,
    /// A different raw key resolves to the same canonical (Metal-visible)
    /// content, so the already-compiled object was reused.
    CanonicalReuse,
}

#[derive(Default)]
struct Seen {
    raw: HashSet<[u8; 32]>,
    canonical: HashSet<[u8; 32]>,
}

static SEEN: OnceLock<Mutex<Seen>> = OnceLock::new();

static REGISTRATIONS: AtomicU64 = AtomicU64::new(0);
static STAGE_COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static CREATED: AtomicU64 = AtomicU64::new(0);
static REUSED_BY_KEY: AtomicU64 = AtomicU64::new(0);
static CANONICAL_REUSE: AtomicU64 = AtomicU64::new(0);
/// Compute registrations whose only raw difference is state bytes the Metal
/// compute descriptor ignores (the PSO itself is the same object).
static COMPUTE_STATE_ONLY: AtomicU64 = AtomicU64::new(0);

fn seen() -> &'static Mutex<Seen> {
    SEEN.get_or_init(|| Mutex::new(Seen::default()))
}

fn stage_slot(stage_code: u8) -> usize {
    usize::from(stage_code.min(2))
}

/// Records one pipeline registration.
///
/// `raw` is the raw content-key digest the guest identity is built from and
/// `canonical` is the compile-identity digest. `stage_code` is
/// `PipelineStage::code()`; the census does not depend on the registry type so
/// it stays available on every target.
pub fn note(
    stage_code: u8,
    raw: [u8; 32],
    canonical: [u8; 32],
    outcome: Outcome,
    compute_state_only: bool,
) {
    REGISTRATIONS.fetch_add(1, Ordering::Relaxed);
    STAGE_COUNTS[stage_slot(stage_code)].fetch_add(1, Ordering::Relaxed);
    match outcome {
        Outcome::Created => {
            CREATED.fetch_add(1, Ordering::Relaxed);
        }
        Outcome::ReusedByKey => {
            REUSED_BY_KEY.fetch_add(1, Ordering::Relaxed);
        }
        Outcome::CanonicalReuse => {
            CANONICAL_REUSE.fetch_add(1, Ordering::Relaxed);
            if compute_state_only {
                COMPUTE_STATE_ONLY.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
    let mut guard = seen().lock().unwrap_or_else(|poison| poison.into_inner());
    guard.raw.insert(raw);
    guard.canonical.insert(canonical);
}

/// The one-line summary printed when the host flushes.
pub fn report() -> String {
    let (raw_distinct, canonical_distinct) = {
        let guard = seen().lock().unwrap_or_else(|poison| poison.into_inner());
        (guard.raw.len(), guard.canonical.len())
    };
    let registrations = REGISTRATIONS.load(Ordering::Relaxed);
    let duplicate_fraction = if raw_distinct == 0 {
        0.0
    } else {
        raw_distinct.saturating_sub(canonical_distinct) as f64 / raw_distinct as f64
    };
    format!(
        "pipeline_census registrations={registrations} raw_distinct={raw_distinct} \
         canonical_distinct={canonical_distinct} duplicate_fraction={duplicate_fraction:.6} \
         reused_by_key={} canonical_reuse={} compute_state_only={} created={} \
         stages=[graphics={};mesh={};compute={}]",
        REUSED_BY_KEY.load(Ordering::Relaxed),
        CANONICAL_REUSE.load(Ordering::Relaxed),
        COMPUTE_STATE_ONLY.load(Ordering::Relaxed),
        CREATED.load(Ordering::Relaxed),
        STAGE_COUNTS[0].load(Ordering::Relaxed),
        STAGE_COUNTS[1].load(Ordering::Relaxed),
        STAGE_COUNTS[2].load(Ordering::Relaxed),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_report_names_every_counted_identity() {
        let before = REGISTRATIONS.load(Ordering::Relaxed);
        note(2, [1; 32], [10; 32], Outcome::Created, false);
        note(2, [1; 32], [10; 32], Outcome::ReusedByKey, false);
        note(2, [2; 32], [10; 32], Outcome::CanonicalReuse, true);
        let after = REGISTRATIONS.load(Ordering::Relaxed);
        assert_eq!(after - before, 3);
        let line = report();
        assert!(line.starts_with("pipeline_census registrations="));
        assert!(line.contains("canonical_distinct="));
        assert!(line.contains("duplicate_fraction="));
        assert!(line.contains("compute_state_only="));
        assert!(line.contains("stages=[graphics="));
    }
}
