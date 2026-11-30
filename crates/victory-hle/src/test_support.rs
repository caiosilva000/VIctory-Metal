//! Helpers shared by the crate's tests.

use std::sync::{Mutex, MutexGuard};

/// The one lock that orders tests which read or mutate process-wide state.
static SERIAL: Mutex<()> = Mutex::new(());

/// Serializes tests that read process-wide state (the share registry and its
/// page table, the lane counters, the installed resolver), so each test
/// observes a world it owns. A panic poisons the lock, but the data is `()`,
/// so the next test takes it anyway.
pub(crate) fn serial() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|error| error.into_inner())
}
