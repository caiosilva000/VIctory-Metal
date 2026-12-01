//! The portable half of the Cycle 58 compliant fatal-predicate capture.
//!
//! ADR-227 rejected the Cycle 57 capture: it mutated the trap flag, patched a
//! title opcode, formatted and logged inside the exception handler, printed
//! title instruction bytes, and assumed `[rsp]` was the caller's return
//! address. This module is the replacement's data path and is deliberately
//! free of process, memory and platform state, so every property below can be
//! tested on any host:
//!
//! * [`CaptureRecord`] is a fixed-size, `Copy` record of scalar metadata. It
//!   never holds a pointer, string, path or instruction byte.
//! * [`CaptureRing`] is a fixed-capacity ring of those records. Publication is
//!   lock-free (one atomic reservation per producer, one release store per
//!   slot); once full it counts drops and stops writing, so it cannot grow.
//! * [`capture_into_ring`] is the only function the Windows exception handler
//!   calls. It allocates nothing, formats nothing, logs nothing and makes no
//!   syscall; it evaluates the branch operands from the registers/context it
//!   is handed and publishes one record.
//! * [`format_record`] turns a published record into text. It is only ever
//!   called from the normal path (`crash::drain_capture_records`), never from
//!   the handler; `tests/c58_compliant_predicate.rs` asserts that structurally.
//! * [`request_from_env_value`] is the pure opt-in state: unset or empty means
//!   [`Request::Inert`] and [`Request::touches_debug_registers`] is false, so
//!   the Windows side never reads or writes DR0..DR3/DR7.
//!
//! The Windows side (`crash.rs`) owns the hardware execution breakpoint, the
//! per-thread DR save/restore and the deferred emission; this module never
//! sees a title pointer, string or byte.

use std::cell::UnsafeCell;
use std::ffi::OsStr;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::fatal_predicate::{
    Classification, CompareKind, Condition, OperandKind, Site, Values, classify, operand_value,
    register_name, taken,
};

/// How many capture records the ring holds. Fixed for the process's life.
pub const RING_CAPACITY: usize = 16;
/// The exact size of [`CaptureRecord`]. Fixed: the record is preallocated and
/// published by stores into a slot, never grown or reallocated.
pub const RECORD_SIZE: usize = 64;
/// Bit 0 of [`CaptureRecord::present`]: the left operand was read.
pub const PRESENT_LEFT: u8 = 1 << 0;
/// Bit 1: the right operand was read.
pub const PRESENT_RIGHT: u8 = 1 << 1;
/// Bit 2: the RIP-relative comparison constant was resolved at arm time.
pub const PRESENT_MEMORY: u8 = 1 << 2;

const _: () = assert!(RING_CAPACITY <= 64, "the emitted bitmask is a u64");
const _: () = assert!(
    std::mem::size_of::<CaptureRecord>() == RECORD_SIZE,
    "CaptureRecord must keep its fixed 64-byte layout"
);

/// One captured execution of the armed conditional branch.
///
/// Every field is a plain integer; the layout is `repr(C)` and exactly
/// [`RECORD_SIZE`] bytes. `condition`, `compare`, `edge` and `classification`
/// are the discriminants of their `fatal_predicate` enums (see
/// [`Condition::code`], [`CompareKind::code`] and [`Classification::code`]).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CaptureRecord {
    /// The ring slot (and publication order) of this record.
    pub slot: u32,
    /// The thread that executed the armed instruction.
    pub tid: u32,
    /// The RVA named by `VICTORY_FATAL_PREDICATE_CAPTURE` that was armed.
    pub arm_rva: u32,
    /// The decoded branch condition, as [`Condition::code`].
    pub condition: u8,
    /// The decoded flags producer, as [`CompareKind::code`].
    pub compare: u8,
    /// Whether the branch selected its taken edge: 0 no, 1 yes.
    pub edge: u8,
    /// The classification computed in place, as [`Classification::code`].
    pub classification: u8,
    /// `EFLAGS` as the branch sees them (before it executes).
    pub flags: u32,
    /// [`PRESENT_LEFT`], [`PRESENT_RIGHT`], [`PRESENT_MEMORY`].
    pub present: u8,
    /// Reserved so the layout stays fixed and aligned.
    pub reserved: [u8; 3],
    /// The evaluated left operand (0 when `present` does not say otherwise).
    pub left: u64,
    /// The evaluated right operand.
    pub right: u64,
    /// The RIP-relative constant resolved at arm time.
    pub memory: u64,
    /// The actual instruction pointer that raised the breakpoint.
    pub ip: u64,
    /// A monotonic TSC reading taken at capture.
    pub tsc: u64,
}

impl CaptureRecord {
    /// A zeroed record, for const initialization and tests.
    pub const EMPTY: Self = Self {
        slot: 0,
        tid: 0,
        arm_rva: 0,
        condition: 0,
        compare: 0,
        edge: 0,
        classification: 0,
        flags: 0,
        present: 0,
        reserved: [0; 3],
        left: 0,
        right: 0,
        memory: 0,
        ip: 0,
        tsc: 0,
    };

    /// The slot index as `usize`, for readers.
    pub fn index(&self) -> usize {
        self.slot as usize
    }

    /// Whether the left operand was read.
    pub fn has_left(&self) -> bool {
        self.present & PRESENT_LEFT != 0
    }

    /// Whether the right operand was read.
    pub fn has_right(&self) -> bool {
        self.present & PRESENT_RIGHT != 0
    }

    /// Whether the RIP-relative constant was resolved at arm time.
    pub fn has_memory(&self) -> bool {
        self.present & PRESENT_MEMORY != 0
    }
}

/// A fixed slot: a publication sequence and the record it publishes.
struct Slot {
    /// 0 while empty, `index + 1` once the record is published.
    seq: AtomicUsize,
    /// Written only by the producer that reserved this index, then published
    /// by `seq`; readers copy it only after an acquire load of `seq`.
    data: UnsafeCell<CaptureRecord>,
}

impl Slot {
    const fn new() -> Self {
        Self {
            seq: AtomicUsize::new(0),
            data: UnsafeCell::new(CaptureRecord::EMPTY),
        }
    }
}

/// The outcome of publishing one record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Push {
    /// The record was written to this slot.
    Captured(usize),
    /// The ring was full; the record was not written and is counted as
    /// dropped.
    Dropped,
}

/// A preallocated, lock-free ring of [`CaptureRecord`]s.
///
/// Producers reserve an index with one `fetch_add`, so each slot has exactly
/// one writer; the writer stores the record and then publishes the slot with a
/// release store. A reader that acquire-loads the publication sees the whole
/// record. The ring never allocates and never grows: reservations past
/// [`RING_CAPACITY`] only increment the drop counter.
pub struct CaptureRing {
    /// The number of reservations made (published plus dropped).
    next: AtomicUsize,
    /// How many reservations found the ring full.
    dropped: AtomicUsize,
    slots: [Slot; RING_CAPACITY],
}

// SAFETY: a slot is written by exactly one producer (the unique index from
// `next.fetch_add`) and read only after `seq` is published with Release and
// loaded with Acquire. No two threads access the same `data` unsynchronized.
unsafe impl Sync for CaptureRing {}

impl CaptureRing {
    /// An empty ring. `const` so it can be a process-static.
    pub const fn new() -> Self {
        Self {
            next: AtomicUsize::new(0),
            dropped: AtomicUsize::new(0),
            slots: [const { Slot::new() }; RING_CAPACITY],
        }
    }

    /// Commits and zeroes every record page before the handler can run.
    ///
    /// Called on the normal path at arm time, so the first capture never
    /// faults a page in (which would be a system operation inside the
    /// handler). It also resets the reservation and drop counters; call it
    /// only before the first capture.
    pub fn pretouch(&self) {
        for slot in &self.slots {
            let words = slot.data.get().cast::<u64>();
            for word in 0..RECORD_SIZE / 8 {
                // SAFETY: inside this slot's own record.
                unsafe { words.add(word).write_volatile(0) };
            }
            slot.seq.store(0, Ordering::Relaxed);
        }
        self.next.store(0, Ordering::Relaxed);
        self.dropped.store(0, Ordering::Relaxed);
    }

    /// Publishes `record`, or counts it as dropped when the ring is full.
    ///
    /// This is the handler-facing operation: atomics, one store, no system
    /// call.
    pub fn try_push(&self, mut record: CaptureRecord) -> Push {
        let index = self.next.fetch_add(1, Ordering::AcqRel);
        if index >= RING_CAPACITY {
            self.dropped.fetch_add(1, Ordering::Relaxed);
            return Push::Dropped;
        }
        record.slot = index as u32;
        let slot = &self.slots[index];
        // SAFETY: this call owns `index` (fetch_add gives each producer a
        // unique one), so no other writer touches this slot, and readers only
        // read it after the release store below.
        unsafe { slot.data.get().write(record) };
        slot.seq.store(index + 1, Ordering::Release);
        Push::Captured(index)
    }

    /// Copies slot `index` if it has been published.
    pub fn read(&self, index: usize) -> Option<CaptureRecord> {
        let slot = self.slots.get(index)?;
        if slot.seq.load(Ordering::Acquire) != index + 1 {
            return None;
        }
        // SAFETY: the acquire load above synchronizes with the producer's
        // release store; the slot is never rewritten.
        Some(unsafe { slot.data.get().read() })
    }

    /// How many slots have been reserved (capped at the capacity).
    pub fn published(&self) -> usize {
        self.next.load(Ordering::Acquire).min(RING_CAPACITY)
    }

    /// How many reservations found the ring full.
    pub fn dropped(&self) -> usize {
        self.dropped.load(Ordering::Relaxed)
    }

    /// The ring's fixed capacity.
    pub fn capacity(&self) -> usize {
        RING_CAPACITY
    }
}

impl Default for CaptureRing {
    fn default() -> Self {
        Self::new()
    }
}

/// What `VICTORY_FATAL_PREDICATE_CAPTURE` asks for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Request {
    /// Unset or empty: the capture is inert and touches no debug register.
    Inert,
    /// One or more explicitly named RVAs, in the order given.
    Rvas(Vec<u32>),
    /// Set to something that names no RVA; the capture stays inert, but the
    /// caller can name the refusal.
    Unparsable,
}

impl Request {
    /// Whether the Windows side may touch DR0..DR3/DR7 for this request.
    ///
    /// False for [`Request::Inert`] and [`Request::Unparsable`]: no arm plan
    /// exists, so per-thread arming returns before any debug-register API.
    pub fn touches_debug_registers(&self) -> bool {
        matches!(self, Self::Rvas(rvas) if !rvas.is_empty())
    }
}

/// Parses `VICTORY_FATAL_PREDICATE_CAPTURE` without touching the environment
/// when the caller passes `None`, so tests can assert the inert default.
pub fn request_from_env_value(value: Option<&OsStr>) -> Request {
    let Some(value) = value else {
        return Request::Inert;
    };
    let rvas = crate::fatal_predicate::parse_candidates(Some(value));
    if !rvas.is_empty() {
        return Request::Rvas(rvas);
    }
    if value.to_str().is_some_and(|text| text.trim().is_empty()) {
        Request::Inert
    } else {
        Request::Unparsable
    }
}

/// Why the Windows side could not arm the debug-register breakpoint, or could
/// not keep the record. Each has a stable name for logs and reports.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DrRefusal {
    /// This build does not have x86-64 debug registers.
    UnsupportedArchitecture,
    /// No title image was mapped when the arm was attempted.
    NoImage,
    /// The named RVA is not inside a mapped title image.
    OutsideImage,
    /// There is no room for a whole instruction at the RVA.
    NoRoom,
    /// DR0..DR3 were all in use by the thread or the debugger.
    NoFreeDebugRegister,
    /// `GetThreadContext`/`SetThreadContext` failed or the write did not take.
    DebugRegistersUnavailable,
    /// The fixed per-thread save table was full.
    ThreadTableFull,
}

impl DrRefusal {
    /// A stable numeric code, for the lock-free refusal slot.
    pub fn code(self) -> u8 {
        match self {
            Self::UnsupportedArchitecture => 1,
            Self::NoImage => 2,
            Self::OutsideImage => 3,
            Self::NoRoom => 4,
            Self::NoFreeDebugRegister => 5,
            Self::DebugRegistersUnavailable => 6,
            Self::ThreadTableFull => 7,
        }
    }

    /// The refusal for a stored code, if any.
    pub fn from_code(code: u8) -> Option<Self> {
        match code {
            1 => Some(Self::UnsupportedArchitecture),
            2 => Some(Self::NoImage),
            3 => Some(Self::OutsideImage),
            4 => Some(Self::NoRoom),
            5 => Some(Self::NoFreeDebugRegister),
            6 => Some(Self::DebugRegistersUnavailable),
            7 => Some(Self::ThreadTableFull),
            _ => None,
        }
    }

    /// The named refusal a log reports.
    pub fn name(self) -> &'static str {
        match self {
            Self::UnsupportedArchitecture => {
                "this architecture cannot set x86-64 debug registers (DR0..DR3/DR7)"
            }
            Self::NoImage => "no title image is mapped; refusing to arm",
            Self::OutsideImage => "the RVA is outside every mapped title image",
            Self::NoRoom => "no room for a whole instruction at the RVA",
            Self::NoFreeDebugRegister => {
                "the thread has no free execution breakpoint slot (DR0..DR3)"
            }
            Self::DebugRegistersUnavailable => {
                "the thread's debug registers could not be read or written"
            }
            Self::ThreadTableFull => "the fixed per-thread debug-register table is full",
        }
    }
}

/// Captures one execution of `site` into `ring`.
///
/// **Handler contract.** This is the only function the exception handler calls
/// to record a hit. It must stay allocation-, formatting-, logging- and
/// syscall-free; it evaluates the operands from the `registers`/`xmm`/`flags`
/// it is handed (which came from the exception's `CONTEXT`), classifies the
/// comparison in place, and publishes one fixed record. Do not add `format!`,
/// `String`, `Vec`, `tracing`, `Instant`, I/O, `Box` or a lock to this body.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub fn capture_into_ring(
    ring: &CaptureRing,
    site: &Site,
    arm_rva: u32,
    ip: u64,
    flags: u32,
    registers: &[u64; 16],
    xmm: &[u64; 16],
    memory: Option<u64>,
    tid: u32,
    tsc: u64,
) -> Push {
    let values = Values {
        registers,
        xmm,
        flags,
        memory,
    };
    let left = operand_value(&site.left, &values);
    let right = operand_value(&site.right, &values);
    let mut present = 0u8;
    if left.is_some() {
        present |= PRESENT_LEFT;
    }
    if right.is_some() {
        present |= PRESENT_RIGHT;
    }
    if memory.is_some() {
        present |= PRESENT_MEMORY;
    }
    let record = CaptureRecord {
        slot: 0,
        tid,
        arm_rva,
        condition: site.condition.code(),
        compare: site.compare.code(),
        edge: u8::from(taken(site, &values)),
        classification: classify(site, &values).code(),
        flags,
        present,
        reserved: [0; 3],
        left: left.unwrap_or(0),
        right: right.unwrap_or(0),
        memory: memory.unwrap_or(0),
        ip,
        tsc,
    };
    ring.try_push(record)
}

/// Formats one published record for the normal path.
///
/// This is where allocation and text live. It is never called from the
/// exception handler; `crash::drain_capture_records` calls it after the hit.
/// No instruction byte is ever included: the record has none, and the site is
/// named only by RVA, condition, compare kind and evaluated operands.
pub fn format_record(
    record: &CaptureRecord,
    site: &Site,
    image_base: u64,
    arm_tsc: u64,
) -> String {
    let ip_rva = record
        .ip
        .checked_sub(image_base)
        .map_or_else(|| "outside".to_owned(), |rva| format!("{rva:#x}"));
    let condition = Condition::from_code(record.condition).map_or("unknown", Condition::name);
    let compare = CompareKind::from_code(record.compare).map_or("unknown", CompareKind::name);
    let classification =
        Classification::from_code(record.classification).map_or("unknown", Classification::name);
    let left = if record.has_left() {
        format!("{}={:#x}", operand_label(&site.left), record.left)
    } else {
        format!("{}=unread", operand_label(&site.left))
    };
    let right = if record.has_right() {
        format!("{}={:#x}", operand_label(&site.right), record.right)
    } else {
        format!("{}=unread", operand_label(&site.right))
    };
    let memory = if record.has_memory() {
        format!("{:#x}", record.memory)
    } else {
        "unreadable".to_owned()
    };
    format!(
        "title_fatal_predicate_taken slot={} tid={} arm_rva={:#x} ip={:#x} ip_rva={} \
         condition={} compare={} edge={} classification={} flags={:#x} left={} right={} \
         memory={} ticks={}",
        record.slot,
        record.tid,
        record.arm_rva,
        record.ip,
        ip_rva,
        condition,
        compare,
        if record.edge != 0 { "taken" } else { "not-taken" },
        classification,
        record.flags,
        left,
        right,
        memory,
        record.tsc.wrapping_sub(arm_tsc),
    )
}

/// The operand's name without its value, for [`format_record`].
fn operand_label(operand: &crate::fatal_predicate::Operand) -> String {
    match operand.kind {
        OperandKind::Register => register_name(operand.reg).to_owned(),
        OperandKind::Xmm => format!("xmm{}", operand.reg),
        OperandKind::Immediate => "imm".to_owned(),
        OperandKind::Memory if operand.rip_relative => "const".to_owned(),
        OperandKind::Memory => "mem".to_owned(),
        OperandKind::None => "none".to_owned(),
    }
}
