//! A bounded, content-keyed cache of resolved descriptor tables (Cycle 47).
//!
//! Boot #123l measured the fault frame (2,366) with Cycle 47's per-thread
//! buckets: thread 5 spent 10,701 ms binding 1,831 graphics descriptor tables,
//! and 7,271 ms of that (`descresolve`) was [`bindings::descriptor_table_typed`]
//! resolving every entry through the guest range seam - `resolve` names the
//! share window, then `retain` pins it. Thread 4 spent 6,367 ms over 1,415
//! binds and thread 3 3,537 ms over 1,355 (ADR-188). The same tables are
//! re-bound constantly, so each of those resolves re-derives an answer this
//! process already has.
//!
//! This module caches the result of [`bindings::descriptor_table_typed`] per
//! *(handle, set, base register, kind, active heap set, resolved entry
//! content)*. A hit performs no seam call at all: the entry keeps the pins its
//! first resolution took, and every list that binds the cached table takes a
//! reference (a lease) on them instead of resolving again.
//!
//! # Why the key is the content, not the handle
//!
//! A title may rewrite a descriptor in place and re-bind the same handle; the
//! handle alone would then name a table that has had two different contents
//! (ADR-064: a table's meaning is the descriptors actually in it). The key
//! therefore carries every resolved entry (guest address and length for a
//! buffer, the registered handle for a texture or sampler), the table kind, its
//! set and base register, and the handle itself. The active heap set is part of
//! the key because the same handle belongs to a different heap after
//! `SetDescriptorHeaps`, and a resolution of the old heap's bytes must not
//! outlive that change.
//!
//! # Lifetime
//!
//! The pins belong to the cache entry, not to a list. The share provider's
//! `retain` can only pin a range the same thread has just resolved, so a list
//! cannot re-pin a cached range without a fresh `resolve` - exactly the work
//! this cache removes. Each bind that records a cached table instead records a
//! lease: a [`LEASE_TAG`]-tagged id in the list's retained pins, released by
//! the queue after the completion that ran the list (`crate::list`'s
//! `take_retained`). An entry with a live lease is never evicted, so an eviction
//! can only retire pins no list names; when the last lease goes the entry
//! becomes evictable and its pins retire then.
//!
//! # Bounds
//!
//! [`MAX_CACHE_ENTRIES`], [`MAX_CACHE_BYTES`] and [`MAX_PINNED_RANGES`] bound
//! the cache by construction: eviction is oldest-serial-first and only over
//! entries no list leases, so the cache never grows with frame count. A table
//! that cannot be admitted is bound with the fresh pins the resolver just
//! returned, exactly as before this module existed. The cache is an
//! optimization, never a correctness dependency: it changes neither the wire
//! output nor a refusal, and a failed bind still retires what it resolved.

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, LazyLock, Mutex};

use victory_metal::wire_v3::{
    DescriptorHeapRefV3, DescriptorHeapsV3, DescriptorKind, DescriptorTableEntryV3,
    DescriptorTableV3,
};

use super::bindings::{self, DescriptorEntry, GuestRangeResolver, ResolveError};

/// Most tables one cache holds.
pub const MAX_CACHE_ENTRIES: usize = 2_048;

/// Most bytes of keys and tables one cache holds.
///
/// A 32-entry table costs a couple of kilobytes at most, so the entry cap is
/// the tighter one for ordinary tables; this cap bounds a title that binds many
/// wide tables instead.
pub const MAX_CACHE_BYTES: usize = 2 * 1024 * 1024;

/// Most guest ranges one cache may hold pinned.
///
/// A cached entry keeps its pins alive while it lives, so this is the bound on
/// descriptor backing the cache keeps mapped, independent of the table count.
pub const MAX_PINNED_RANGES: usize = 4_096;

/// The bit that tells a lease id from a resolver pin token.
///
/// The share provider issues pin tokens sequentially from zero, so its token
/// space never reaches the top bit; the list's retained-pin vector carries both
/// kinds, and `take_retained` splits them back apart.
pub const LEASE_TAG: u64 = 1 << 63;

/// The retained-pin word that names lease `serial`.
fn lease_token(serial: u64) -> u64 {
    LEASE_TAG | serial
}

/// The lease a retained-pin word names, if it names one.
fn lease_serial(token: u64) -> Option<u64> {
    (token & LEASE_TAG != 0).then_some(token & !LEASE_TAG)
}

/// One resolved entry's content, as the cache keys it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum EntryKey {
    /// A guest buffer range: the address and the byte length the table read.
    Buffer { address: u64, len: u64 },
    /// A registered texture handle.
    Texture(u64),
    /// A registered sampler handle.
    Sampler(u64),
}

impl EntryKey {
    fn of(entry: &DescriptorEntry) -> Self {
        match entry {
            DescriptorEntry::Buffer(binding) => Self::Buffer {
                address: binding.address,
                len: binding.len,
            },
            DescriptorEntry::Texture(handle) => Self::Texture(*handle),
            DescriptorEntry::Sampler(handle) => Self::Sampler(*handle),
        }
    }
}

/// The kind byte of a key: [`DescriptorKind`] does not hash, and the cache's
/// key must.
fn kind_code(kind: DescriptorKind) -> u8 {
    match kind {
        DescriptorKind::Cbv => 0,
        DescriptorKind::Srv => 1,
        DescriptorKind::Uav => 2,
        DescriptorKind::Sampler => 3,
    }
}

/// One active heap's identity, as the cache keys it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct HeapRefKey {
    allocation_id: u64,
    generation: u32,
    offset: u64,
    gpu_base: u64,
    stride: u32,
    count: u32,
    active: bool,
}

impl From<DescriptorHeapRefV3> for HeapRefKey {
    fn from(heap: DescriptorHeapRefV3) -> Self {
        Self {
            allocation_id: heap.allocation_id,
            generation: heap.generation,
            offset: heap.offset,
            gpu_base: heap.gpu_base,
            stride: heap.stride,
            count: heap.count,
            active: heap.active,
        }
    }
}

/// The heap set a table was enumerated from (`None`: the list bound none).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
struct HeapKey {
    views: Option<HeapRefKey>,
    samplers: Option<HeapRefKey>,
}

impl HeapKey {
    fn of(heaps: Option<DescriptorHeapsV3>) -> Self {
        match heaps {
            Some(heaps) => Self {
                views: heaps.cbv_srv_uav.map(HeapRefKey::from),
                samplers: heaps.sampler.map(HeapRefKey::from),
            },
            None => Self::default(),
        }
    }
}

/// One cached table's identity: everything that decides its wire entries.
#[derive(Clone, Debug, PartialEq, Eq)]
struct TableKey {
    handle: u64,
    set: u16,
    base_register: u16,
    kind: u8,
    heaps: HeapKey,
    entries: Vec<EntryKey>,
}

impl TableKey {
    fn new(
        handle: u64,
        set: u16,
        base_register: u16,
        kind: DescriptorKind,
        entries: &[DescriptorEntry],
        heaps: Option<DescriptorHeapsV3>,
    ) -> Self {
        Self {
            handle,
            set,
            base_register,
            kind: kind_code(kind),
            heaps: HeapKey::of(heaps),
            entries: entries.iter().map(EntryKey::of).collect(),
        }
    }

    /// A cheap first filter before the full content comparison.
    ///
    /// A collision only costs the full `==`, never a wrong hit: the entry's
    /// whole key is compared before it is used.
    fn fingerprint(&self) -> u64 {
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        self.handle.hash(&mut hasher);
        self.set.hash(&mut hasher);
        self.base_register.hash(&mut hasher);
        self.kind.hash(&mut hasher);
        self.heaps.hash(&mut hasher);
        for entry in &self.entries {
            entry.hash(&mut hasher);
        }
        hasher.finish()
    }
}

/// The pins one cached table holds, retired when the pins are dropped.
///
/// The resolver is kept so retirement needs no caller: an evicted entry or a
/// process shutdown retires exactly what its own resolution retained.
struct PinSet {
    resolver: Arc<dyn GuestRangeResolver>,
    tokens: Vec<u64>,
}

impl Drop for PinSet {
    fn drop(&mut self) {
        bindings::retire_all(&*self.resolver, &self.tokens);
    }
}

/// One cached table and the pins its resolution holds.
struct Entry {
    fingerprint: u64,
    key: TableKey,
    table: DescriptorTableV3,
    /// The pins this table's resolution took. Held for their `Drop`, which
    /// retires them when the entry is evicted; nothing reads the tokens
    /// afterwards, because a cached table is never re-resolved.
    #[allow(dead_code)]
    pins: PinSet,
    /// When the entry was inserted; the eviction order. Also the lease id.
    serial: u64,
    bytes: usize,
    pinned: usize,
}

impl Entry {
    fn bytes(key: &TableKey, table: &DescriptorTableV3) -> usize {
        std::mem::size_of::<Self>()
            + key.entries.len() * std::mem::size_of::<EntryKey>()
            + table.bindings.capacity() * std::mem::size_of::<DescriptorTableEntryV3>()
    }
}

/// What one bind's pins are.
///
/// A shared pin names the cache it is leased from, so releasing it never
/// depends on a process-wide lookup: a test's own cache and the process-wide
/// one release their own leases.
#[derive(Clone)]
pub enum TablePins<'a> {
    /// The table was not admitted: the caller owns one resolver pin per range
    /// and must retire them if it does not record the table.
    Fresh {
        resolver: Arc<dyn GuestRangeResolver>,
        tokens: Vec<u64>,
    },
    /// The table is cached: the caller leases the entry's pins and must release
    /// the lease if it does not record the table. A hit performs no seam call.
    Shared { cache: &'a TableCache, lease: u64 },
}

impl TablePins<'_> {
    /// Releases what a bind that does not record the table holds.
    pub fn release(self) {
        match self {
            Self::Fresh { resolver, tokens } => bindings::retire_all(&*resolver, &tokens),
            Self::Shared { cache, lease } => cache.release(lease),
        }
    }

    /// The words the list keeps until the queue retires it.
    ///
    /// A fresh bind keeps its resolver tokens (exactly the pre-cache contract);
    /// a lease keeps its tagged id.
    pub fn into_retained(self) -> Vec<u64> {
        match self {
            Self::Fresh { tokens, .. } => tokens,
            Self::Shared { lease, .. } => vec![lease_token(lease)],
        }
    }
}

/// One bind: the table to record and the pins that keep its ranges alive.
pub struct TableBinding<'a> {
    table: DescriptorTableV3,
    pins: TablePins<'a>,
}

impl<'a> TableBinding<'a> {
    /// The Wire v3 table to record.
    pub fn table(&self) -> &DescriptorTableV3 {
        &self.table
    }

    /// The pins this bind holds.
    pub fn pins(&self) -> &TablePins<'a> {
        &self.pins
    }

    /// Splits the table from its pins.
    pub fn into_parts(self) -> (DescriptorTableV3, TablePins<'a>) {
        (self.table, self.pins)
    }

    /// Releases the pins of a bind that will not be recorded.
    pub fn release(self) {
        self.pins.release();
    }
}

/// One cache's counters, for tests and the bounded log line.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheStats {
    /// Binds served from a cached entry.
    pub hits: u64,
    /// Binds that resolved through the seam.
    pub misses: u64,
    /// Tables admitted (a miss that was then cached).
    pub admitted: u64,
    /// Misses the bounds refused to admit; the bind took the fresh pins.
    pub not_admitted: u64,
    /// Entries evicted to make room.
    pub evictions: u64,
    /// Tables currently cached.
    pub entries: usize,
    /// Bytes of keys and tables currently cached.
    pub bytes: usize,
    /// Guest ranges currently pinned by cached entries.
    pub pinned: usize,
    /// Live leases (lists that name a cached entry).
    pub leases: usize,
}

/// The cache's mutable state, behind one lock.
struct Inner {
    entries: Vec<Entry>,
    /// Leases per entry serial: how many lists still name that entry.
    leases: HashMap<u64, usize>,
    next_serial: u64,
    bytes: usize,
    pinned: usize,
    /// The counters; its size fields are filled by [`TableCache::stats`].
    stats: CacheStats,
}

impl Inner {
    fn find(&self, fingerprint: u64, key: &TableKey) -> Option<usize> {
        self.entries
            .iter()
            .position(|entry| entry.fingerprint == fingerprint && entry.key == *key)
    }

    /// Leases a cached entry and returns its wire table.
    fn lease(&mut self, index: usize) -> (u64, DescriptorTableV3) {
        let entry = &self.entries[index];
        let serial = entry.serial;
        let table = entry.table.clone();
        *self.leases.entry(serial).or_insert(0) += 1;
        self.stats.hits += 1;
        (serial, table)
    }

    /// Drops one lease; the entry becomes evictable when its last lease goes.
    fn release(&mut self, lease: u64) {
        let Some(count) = self.leases.get_mut(&lease) else {
            // A second release names nothing: never unpin another list's lease.
            return;
        };
        *count -= 1;
        if *count == 0 {
            self.leases.remove(&lease);
        }
    }

    /// Removes the oldest entries no list leases until `pinned`/`bytes` fit.
    ///
    /// Returns `None` when the bounds cannot be met, and the caller then binds
    /// without caching. The removed entries are returned (not dropped) so the
    /// retirement their pins trigger happens outside the lock.
    fn make_room(&mut self, limits: Limits, pinned: usize, bytes: usize) -> Option<Vec<Entry>> {
        let mut evicted = Vec::new();
        loop {
            let over_entries = self.entries.len() + 1 > limits.entries;
            let over_bytes = self.bytes + bytes > limits.bytes;
            let over_pinned = self.pinned + pinned > limits.pinned;
            if !over_entries && !over_bytes && !over_pinned {
                return Some(evicted);
            }
            let mut victim: Option<(usize, u64)> = None;
            for (index, entry) in self.entries.iter().enumerate() {
                if self.leases.contains_key(&entry.serial) {
                    continue;
                }
                // Deterministic: the oldest evictable entry goes first.
                if victim.is_none_or(|(_, serial)| entry.serial < serial) {
                    victim = Some((index, entry.serial));
                }
            }
            let Some((index, _)) = victim else {
                return None;
            };
            let entry = self.entries.remove(index);
            self.bytes -= entry.bytes;
            self.pinned -= entry.pinned;
            self.stats.evictions += 1;
            evicted.push(entry);
        }
    }
}

/// The three bounds one cache enforces.
#[derive(Clone, Copy, Debug)]
struct Limits {
    entries: usize,
    bytes: usize,
    pinned: usize,
}

/// A bounded cache of resolved descriptor tables.
pub struct TableCache {
    inner: Mutex<Inner>,
    limits: Limits,
}

impl TableCache {
    /// An empty cache with the process-wide bounds.
    pub fn new() -> Self {
        Self::with_limits(MAX_CACHE_ENTRIES, MAX_CACHE_BYTES, MAX_PINNED_RANGES)
    }

    /// An empty cache with explicit bounds (tests tighten them).
    fn with_limits(entries: usize, bytes: usize, pinned: usize) -> Self {
        Self {
            inner: Mutex::new(Inner {
                entries: Vec::new(),
                leases: HashMap::new(),
                next_serial: 1,
                bytes: 0,
                pinned: 0,
                stats: CacheStats::default(),
            }),
            limits: Limits {
                entries,
                bytes,
                pinned,
            },
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Resolves one descriptor table, reusing a cached resolution whose key
    /// matches exactly.
    ///
    /// A hit performs no `resolve`/`retain`: the returned binding leases the
    /// cached entry's pins. A miss resolves through
    /// [`bindings::descriptor_table_typed`] (which keeps its own refusals and
    /// rolls back a failed bind's pins) and admits the result when the bounds
    /// allow it; otherwise the caller gets the fresh pins, exactly as before.
    #[allow(clippy::too_many_arguments)]
    pub fn bind(
        &self,
        resolver: &Arc<dyn GuestRangeResolver>,
        handle: u64,
        set: u16,
        base_register: u16,
        kind: DescriptorKind,
        entries: &[DescriptorEntry],
        heaps: Option<DescriptorHeapsV3>,
    ) -> Result<TableBinding<'_>, ResolveError> {
        let key = TableKey::new(handle, set, base_register, kind, entries, heaps);
        let fingerprint = key.fingerprint();
        // A hit is decided under the lock; the lease is taken there so an
        // eviction cannot race between the lookup and the lease.
        {
            let mut inner = self.lock();
            if let Some(index) = inner.find(fingerprint, &key) {
                let (lease, table) = inner.lease(index);
                if inner.stats.hits.is_power_of_two() {
                    tracing::info!(
                        hits = inner.stats.hits,
                        misses = inner.stats.misses,
                        admitted = inner.stats.admitted,
                        not_admitted = inner.stats.not_admitted,
                        entries = inner.entries.len(),
                        bytes = inner.bytes,
                        pinned = inner.pinned,
                        leases = inner.leases.len(),
                        "descriptor table cache"
                    );
                }
                return Ok(TableBinding {
                    table,
                    pins: TablePins::Shared { cache: self, lease },
                });
            }
            inner.stats.misses += 1;
            if inner.stats.misses % 4096 == 0 {
                // A run whose tables are mostly distinct resolves every bind,
                // so the miss side is worth one bounded line as well.
                tracing::info!(
                    hits = inner.stats.hits,
                    misses = inner.stats.misses,
                    admitted = inner.stats.admitted,
                    not_admitted = inner.stats.not_admitted,
                    entries = inner.entries.len(),
                    bytes = inner.bytes,
                    pinned = inner.pinned,
                    "descriptor table cache"
                );
            }
        }
        // The seam is slow (7,271 ms over 1,697 tables on the measured frame),
        // so it never runs under this lock: another thread's hit cannot wait on
        // this thread's resolve.
        let resolved = bindings::descriptor_table_typed(
            resolver.as_ref(),
            handle,
            set,
            base_register,
            kind,
            entries,
        )?;
        let pinned = resolved.tokens.len();
        let bytes = Entry::bytes(&key, &resolved.entry);
        let mut inner = self.lock();
        if inner.find(fingerprint, &key).is_some() {
            // Another thread admitted the same table while this one resolved:
            // bind uncached rather than hold a second set of pins for it.
            drop(inner);
            return Ok(TableBinding {
                table: resolved.entry,
                pins: TablePins::Fresh {
                    resolver: Arc::clone(resolver),
                    tokens: resolved.tokens,
                },
            });
        }
        // A single table wider than a whole cache bound is never admitted, so
        // it cannot empty the cache only to be refused.
        let fits = bytes <= self.limits.bytes && pinned <= self.limits.pinned;
        let room = if fits {
            inner.make_room(self.limits, pinned, bytes)
        } else {
            None
        };
        let Some(evicted) = room else {
            inner.stats.not_admitted += 1;
            drop(inner);
            return Ok(TableBinding {
                table: resolved.entry,
                pins: TablePins::Fresh {
                    resolver: Arc::clone(resolver),
                    tokens: resolved.tokens,
                },
            });
        };
        let serial = inner.next_serial;
        inner.next_serial += 1;
        inner.entries.push(Entry {
            fingerprint,
            key,
            table: resolved.entry.clone(),
            pins: PinSet {
                resolver: Arc::clone(resolver),
                tokens: resolved.tokens,
            },
            serial,
            bytes,
            pinned,
        });
        inner.bytes += bytes;
        inner.pinned += pinned;
        inner.leases.insert(serial, 1);
        inner.stats.admitted += 1;
        drop(inner);
        // Evicted pins retire only now, outside the lock.
        drop(evicted);
        Ok(TableBinding {
            table: resolved.entry,
            pins: TablePins::Shared {
                cache: self,
                lease: serial,
            },
        })
    }

    /// Releases one lease (idempotent for an id that names nothing).
    pub fn release(&self, lease: u64) {
        self.lock().release(lease);
    }

    /// Splits a list's retained pins into resolver pins and released leases.
    ///
    /// The queue retires what this returns; the leases are released here, after
    /// the completion that ran the list, so an evicted entry's pins go exactly
    /// when its last list is done with them.
    pub fn split_retained(&self, tokens: Vec<u64>) -> Vec<u64> {
        let mut pins = Vec::with_capacity(tokens.len());
        for token in tokens {
            match lease_serial(token) {
                Some(lease) => self.release(lease),
                None => pins.push(token),
            }
        }
        pins
    }

    /// The cache's counters, with the current sizes filled in.
    pub fn stats(&self) -> CacheStats {
        let inner = self.lock();
        CacheStats {
            entries: inner.entries.len(),
            bytes: inner.bytes,
            pinned: inner.pinned,
            leases: inner.leases.len(),
            ..inner.stats
        }
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.lock().entries.len()
    }
}

impl Default for TableCache {
    fn default() -> Self {
        Self::new()
    }
}

/// The process-wide cache every root table bind consults.
pub fn global() -> &'static TableCache {
    static CACHE: LazyLock<TableCache> = LazyLock::new(TableCache::new);
    &CACHE
}

/// Resolves one descriptor table through [`global`].
///
/// This is the bind path's entry point; the arguments are the ones the table
/// encoder takes plus the heap set the table was enumerated from.
#[allow(clippy::too_many_arguments)]
pub fn bind_table(
    resolver: &Arc<dyn GuestRangeResolver>,
    handle: u64,
    set: u16,
    base_register: u16,
    kind: DescriptorKind,
    entries: &[DescriptorEntry],
    heaps: Option<DescriptorHeapsV3>,
) -> Result<TableBinding<'static>, ResolveError> {
    global().bind(resolver, handle, set, base_register, kind, entries, heaps)
}

/// Releases the leases in a list's retained-pin vector and returns the resolver
/// pins the queue must retire.
pub fn split_retained(tokens: Vec<u64>) -> Vec<u64> {
    global().split_retained(tokens)
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

    use super::*;
    use crate::native_metal::bindings::{GuestBinding, GuestRange, PAGE};

    /// The base of the synthetic share window the tests resolve into.
    const BASE: u64 = 0x1_0000_0000;
    /// A second base, for the changed-active-heap-set test.
    const OTHER_BASE: u64 = 0x2_0000_0000;
    /// One table handle.
    const HANDLE: u64 = 0x1000;
    /// A second table handle.
    const OTHER_HANDLE: u64 = 0x2000;

    /// A resolver over one synthetic share allocation that counts the seam
    /// calls this cache must remove.
    struct CountingResolver {
        allocation_id: u64,
        pages: u64,
        /// A guest address this resolver refuses, if any.
        refused: u64,
        resolves: AtomicUsize,
        retains: AtomicUsize,
        retires: AtomicUsize,
        tokens: AtomicU64,
        live: Mutex<Vec<u64>>,
    }

    impl CountingResolver {
        fn new() -> Self {
            Self {
                allocation_id: 7,
                pages: 64,
                refused: 0,
                resolves: AtomicUsize::new(0),
                retains: AtomicUsize::new(0),
                retires: AtomicUsize::new(0),
                tokens: AtomicU64::new(1),
                live: Mutex::new(Vec::new()),
            }
        }

        fn refusing(address: u64) -> Self {
            Self {
                refused: address,
                ..Self::new()
            }
        }

        /// `(resolves, retains, retires)`.
        fn calls(&self) -> (usize, usize, usize) {
            (
                self.resolves.load(Ordering::Relaxed),
                self.retains.load(Ordering::Relaxed),
                self.retires.load(Ordering::Relaxed),
            )
        }

        fn live_pins(&self) -> usize {
            self.live.lock().unwrap_or_else(|e| e.into_inner()).len()
        }
    }

    impl GuestRangeResolver for CountingResolver {
        fn resolve(&self, guest_address: u64, len: u64) -> Result<GuestRange, ResolveError> {
            self.resolves.fetch_add(1, Ordering::Relaxed);
            if guest_address == 0 || len == 0 {
                return Err(ResolveError::Invalid("zero address or length"));
            }
            if guest_address == self.refused {
                return Err(ResolveError::Unmapped {
                    address: guest_address,
                    len,
                });
            }
            if guest_address < BASE {
                return Err(ResolveError::Unmapped {
                    address: guest_address,
                    len,
                });
            }
            let first = (guest_address - BASE) / PAGE;
            let last = (guest_address - BASE + len - 1) / PAGE;
            if last >= self.pages {
                return Err(ResolveError::Unmapped {
                    address: guest_address,
                    len,
                });
            }
            Ok(GuestRange {
                allocation_id: self.allocation_id,
                generation: 1,
                byte_offset: first * PAGE,
                size: (last - first + 1) * PAGE,
            })
        }

        fn retain(&self, _range: &GuestRange) -> Result<u64, ResolveError> {
            self.retains.fetch_add(1, Ordering::Relaxed);
            let token = self.tokens.fetch_add(1, Ordering::Relaxed);
            self.live
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(token);
            Ok(token)
        }

        fn retire(&self, token: u64) -> Result<(), ResolveError> {
            self.retires.fetch_add(1, Ordering::Relaxed);
            let mut live = self.live.lock().unwrap_or_else(|e| e.into_inner());
            match live.iter().position(|known| *known == token) {
                Some(index) => {
                    live.remove(index);
                    Ok(())
                }
                None => Err(ResolveError::Retire("the pin is not live")),
            }
        }
    }

    /// One counting resolver, as both the concrete handle (for its counters)
    /// and the seam handle the cache takes. Both name the same allocation.
    struct Fake {
        resolver: Arc<CountingResolver>,
        seam: Arc<dyn GuestRangeResolver>,
    }

    impl Fake {
        fn new() -> Self {
            Self::from(CountingResolver::new())
        }

        fn refusing(address: u64) -> Self {
            Self::from(CountingResolver::refusing(address))
        }

        fn from(resolver: CountingResolver) -> Self {
            let resolver = Arc::new(resolver);
            let seam: Arc<dyn GuestRangeResolver> = resolver.clone();
            Self { resolver, seam }
        }
    }

    fn buffer(page: u64) -> DescriptorEntry {
        DescriptorEntry::Buffer(GuestBinding {
            address: BASE + page * PAGE,
            len: 64,
        })
    }

    fn texture(handle: u64) -> DescriptorEntry {
        DescriptorEntry::Texture(handle)
    }

    fn heaps(gpu_base: u64) -> Option<DescriptorHeapsV3> {
        Some(DescriptorHeapsV3 {
            cbv_srv_uav: Some(DescriptorHeapRefV3 {
                allocation_id: 9,
                generation: 1,
                offset: 0,
                gpu_base,
                stride: 32,
                count: 256,
                active: true,
            }),
            sampler: None,
        })
    }

    #[test]
    fn an_identical_rebind_performs_no_seam_call() {
        let cache = TableCache::new();
        let fake = Fake::new();
        let entries = [buffer(0), buffer(1)];

        let (first, first_pins) = cache
            .bind(
                &fake.seam,
                HANDLE,
                1,
                1,
                DescriptorKind::Srv,
                &entries,
                heaps(BASE),
            )
            .expect("the first bind resolves")
            .into_parts();
        assert_eq!(
            fake.resolver.calls(),
            (2, 2, 0),
            "one resolve and pin per entry"
        );

        let (second, second_pins) = cache
            .bind(
                &fake.seam,
                HANDLE,
                1,
                1,
                DescriptorKind::Srv,
                &entries,
                heaps(BASE),
            )
            .expect("the second bind is a hit")
            .into_parts();
        assert_eq!(
            fake.resolver.calls(),
            (2, 2, 0),
            "a hit resolves and pins nothing"
        );
        assert_eq!(first, second, "the cached table is the same wire table");
        assert!(matches!(second_pins, TablePins::Shared { .. }));
        assert_eq!(cache.stats().hits, 1);

        first_pins.release();
        second_pins.release();
        assert_eq!(
            fake.resolver.calls(),
            (2, 2, 0),
            "releasing leases never retires the cache's own pins"
        );
    }

    #[test]
    fn a_changed_descriptor_re_resolves_once() {
        let cache = TableCache::new();
        let fake = Fake::new();
        let original = [texture(0x3000)];
        let changed = [buffer(2)];

        cache
            .bind(
                &fake.seam,
                HANDLE,
                2,
                2,
                DescriptorKind::Srv,
                &original,
                heaps(BASE),
            )
            .expect("the first bind resolves");
        assert_eq!(
            fake.resolver.calls().0,
            0,
            "a texture entry needs no buffer resolve"
        );

        let (table, pins) = cache
            .bind(
                &fake.seam,
                HANDLE,
                2,
                2,
                DescriptorKind::Srv,
                &changed,
                heaps(BASE),
            )
            .expect("a changed entry is a miss")
            .into_parts();
        assert_eq!(
            fake.resolver.calls().0,
            1,
            "exactly one resolve for the new entry"
        );
        assert_eq!(table.bindings.len(), 1);
        pins.release();

        // The unchanged bind is a hit again.
        let (_, pins) = cache
            .bind(
                &fake.seam,
                HANDLE,
                2,
                2,
                DescriptorKind::Srv,
                &changed,
                heaps(BASE),
            )
            .expect("the changed table is cached")
            .into_parts();
        assert_eq!(fake.resolver.calls().0, 1);
        pins.release();
    }

    #[test]
    fn a_changed_active_heap_set_invalidates() {
        let cache = TableCache::new();
        let fake = Fake::new();
        let entries = [buffer(0)];

        let mut pins = Vec::new();
        let (_, first) = cache
            .bind(
                &fake.seam,
                HANDLE,
                3,
                3,
                DescriptorKind::Srv,
                &entries,
                heaps(BASE),
            )
            .expect("the first bind resolves")
            .into_parts();
        pins.push(first);
        let (_, second) = cache
            .bind(
                &fake.seam,
                HANDLE,
                3,
                3,
                DescriptorKind::Srv,
                &entries,
                heaps(BASE),
            )
            .expect("the same heap set is a hit")
            .into_parts();
        pins.push(second);
        assert_eq!(fake.resolver.calls().0, 1);

        let (_, other) = cache
            .bind(
                &fake.seam,
                HANDLE,
                3,
                3,
                DescriptorKind::Srv,
                &entries,
                heaps(OTHER_BASE),
            )
            .expect("a different active heap set re-resolves")
            .into_parts();
        pins.push(other);
        assert_eq!(
            fake.resolver.calls().0,
            2,
            "the heap set is part of the key"
        );
        let (_, other) = cache
            .bind(
                &fake.seam,
                HANDLE,
                3,
                3,
                DescriptorKind::Srv,
                &entries,
                heaps(OTHER_BASE),
            )
            .expect("the new heap set is now cached")
            .into_parts();
        pins.push(other);
        assert_eq!(fake.resolver.calls().0, 2);

        // No heap at all is its own identity, distinct from either bound set.
        let (_, none) = cache
            .bind(
                &fake.seam,
                HANDLE,
                3,
                3,
                DescriptorKind::Srv,
                &entries,
                None,
            )
            .expect("an unbound heap set re-resolves")
            .into_parts();
        pins.push(none);
        assert_eq!(fake.resolver.calls().0, 3);

        for pins in pins {
            pins.release();
        }
    }

    #[test]
    fn a_reset_and_re_recorded_list_rebinds_from_the_cache() {
        let cache = TableCache::new();
        let fake = Fake::new();
        let entries = [buffer(0), buffer(1)];

        let (_, pins) = cache
            .bind(
                &fake.seam,
                HANDLE,
                4,
                4,
                DescriptorKind::Srv,
                &entries,
                heaps(BASE),
            )
            .expect("the first record resolves")
            .into_parts();
        // The queue retires the list's retained pins at the completion.
        assert!(cache.split_retained(pins.into_retained()).is_empty());
        assert_eq!(fake.resolver.calls(), (2, 2, 0));

        // Reset: the list records the same table again.
        let (_, pins) = cache
            .bind(
                &fake.seam,
                HANDLE,
                4,
                4,
                DescriptorKind::Srv,
                &entries,
                heaps(BASE),
            )
            .expect("the re-recorded list is a hit")
            .into_parts();
        assert_eq!(fake.resolver.calls(), (2, 2, 0));
        pins.release();

        // Reset with a rewritten descriptor re-resolves the whole table: the
        // cache is keyed by the table's content, and a changed content is a
        // different table (both entries resolve again).
        let rewritten = [buffer(0), buffer(5)];
        cache
            .bind(
                &fake.seam,
                HANDLE,
                4,
                4,
                DescriptorKind::Srv,
                &rewritten,
                heaps(BASE),
            )
            .expect("the rewritten table re-resolves");
        assert_eq!(fake.resolver.calls(), (4, 4, 0));
    }

    #[test]
    fn an_eviction_never_unpins_a_lease_a_live_list_still_names() {
        let cache = TableCache::with_limits(1, MAX_CACHE_BYTES, MAX_PINNED_RANGES);
        let fake = Fake::new();

        let (_, held) = cache
            .bind(
                &fake.seam,
                HANDLE,
                5,
                5,
                DescriptorKind::Srv,
                &[buffer(0)],
                heaps(BASE),
            )
            .expect("the first table is admitted")
            .into_parts();
        assert_eq!(cache.len(), 1);
        assert_eq!(fake.resolver.calls(), (1, 1, 0));

        // The cache is full and the only entry is leased, so this bind is not
        // admitted: it keeps the fresh pins the resolver just returned.
        let (_, rejected) = cache
            .bind(
                &fake.seam,
                OTHER_HANDLE,
                5,
                5,
                DescriptorKind::Srv,
                &[buffer(1)],
                heaps(BASE),
            )
            .expect("a not-admitted table still binds")
            .into_parts();
        assert!(matches!(rejected, TablePins::Fresh { .. }));
        assert_eq!(cache.stats().not_admitted, 1);
        assert_eq!(cache.len(), 1, "the leased entry stays cached");
        assert_eq!(
            fake.resolver.calls().2,
            0,
            "nothing is retired while it is leased"
        );

        // Rebinding the held table is still a hit.
        let (_, again) = cache
            .bind(
                &fake.seam,
                HANDLE,
                5,
                5,
                DescriptorKind::Srv,
                &[buffer(0)],
                heaps(BASE),
            )
            .expect("the leased entry is still served")
            .into_parts();
        assert_eq!(fake.resolver.calls(), (2, 2, 0));

        rejected.release();
        held.release();
        again.release();

        // Now the entry is evictable: the next miss evicts it and retires its
        // single pin exactly once.
        cache
            .bind(
                &fake.seam,
                OTHER_HANDLE,
                5,
                5,
                DescriptorKind::Srv,
                &[buffer(1)],
                heaps(BASE),
            )
            .expect("the replacement table is admitted");
        assert_eq!(cache.stats().evictions, 1);
        assert_eq!(cache.len(), 1);
        assert_eq!(
            fake.resolver.live_pins(),
            1,
            "the replacement's pin is live"
        );
        assert_eq!(
            fake.resolver.calls().2,
            2,
            "the evicted table's pin retired once"
        );
    }

    #[test]
    fn a_refused_table_is_never_cached_and_retires_what_it_resolved() {
        let cache = TableCache::new();
        let refused = BASE + 3 * PAGE;
        let fake = Fake::refusing(refused);
        let entries = [buffer(0), buffer(3)];

        let error = cache
            .bind(
                &fake.seam,
                HANDLE,
                6,
                6,
                DescriptorKind::Srv,
                &entries,
                heaps(BASE),
            )
            .err()
            .expect("the table refuses");
        assert_eq!(
            error,
            ResolveError::Unmapped {
                address: refused,
                len: 64,
            }
        );
        assert_eq!(
            fake.resolver.calls().1,
            1,
            "the first entry was pinned before the second refused"
        );
        assert_eq!(
            fake.resolver.live_pins(),
            0,
            "a failed bind retires what it resolved"
        );
        assert_eq!(fake.resolver.calls().2, 1);

        // The same refusal, named the same way, on the second bind too.
        let error = cache
            .bind(
                &fake.seam,
                HANDLE,
                6,
                6,
                DescriptorKind::Srv,
                &entries,
                heaps(BASE),
            )
            .err()
            .expect("the table refuses again");
        assert!(matches!(error, ResolveError::Unmapped { .. }));
        assert_eq!(cache.stats().hits, 0);
        assert_eq!(cache.stats().admitted, 0);
        assert_eq!(cache.len(), 0);
    }

    #[test]
    fn retained_lease_words_split_from_resolver_pins() {
        let cache = TableCache::new();
        let fake = Fake::new();
        let (_, pins) = cache
            .bind(
                &fake.seam,
                HANDLE,
                7,
                7,
                DescriptorKind::Srv,
                &[buffer(0)],
                heaps(BASE),
            )
            .expect("the table is admitted")
            .into_parts();
        let retained = pins.into_retained();
        assert_eq!(retained.len(), 1);
        assert!(retained[0] & LEASE_TAG != 0, "a lease id is tagged");

        let pins = cache.split_retained(retained.clone());
        assert!(pins.is_empty(), "a lease is not a resolver pin");
        assert_eq!(fake.resolver.calls().2, 0, "the cache keeps its own pin");
        // A second split of a lease that names nothing is a no-op, never a
        // second release of some other list's lease.
        assert!(cache.split_retained(retained).is_empty());
        assert_eq!(fake.resolver.calls().2, 0);
    }
}
