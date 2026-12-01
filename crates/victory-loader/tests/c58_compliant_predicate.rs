//! Offline proof of the Cycle 58 compliant fatal-predicate capture.
//!
//! ADR-227 rejected the Cycle 57 capture (trap-flag mutation, opcode patch,
//! synchronous formatting/logging inside the handler, byte dumps, `[rsp]`
//! caller assumption). The replacement moves the data path into
//! `victory_loader::fatal_capture`, which is portable, so every property that
//! can be proven without a title is proven here:
//!
//! * the decoder/classifier still covers timing, HRESULT, consistency,
//!   unknown and refusal (the Windows arming code only trusts this decoder);
//! * the record has one fixed 64-byte layout with no pointer, string or byte;
//! * the ring is bounded: N records, then drops, and never grows;
//! * concurrent producers do not overwrite one another;
//! * the inert default touches no debug register;
//! * the handler body allocates, formats, logs and calls no system API, and
//!   the emission function is a separate normal-path entry point;
//! * every refusal has a stable name;
//! * capture and emission render the required metadata (never instruction
//!   bytes).
//!
//! The Windows-only hardware-breakpoint arming is compiled by
//! `cargo check --target x86_64-pc-windows-gnullvm` and **not executed** on
//! this host; see the report.

use std::ffi::OsStr;
use std::sync::Arc;

use victory_loader::fatal_capture::{
    CaptureRecord, CaptureRing, DrRefusal, PRESENT_LEFT, PRESENT_MEMORY, PRESENT_RIGHT, Push,
    RECORD_SIZE, RING_CAPACITY, Request, capture_into_ring, format_record, request_from_env_value,
};
use victory_loader::fatal_predicate::{
    Classification, CompareKind, Condition, OperandKind, Refusal, Site, Values, classify,
    decode_site, taken,
};

fn values(registers: [u64; 16], xmm: [u64; 16], flags: u32, memory: Option<u64>) -> Values<'static> {
    let registers: &'static [u64; 16] = Box::leak(Box::new(registers));
    let xmm: &'static [u64; 16] = Box::leak(Box::new(xmm));
    Values {
        registers,
        xmm,
        flags,
        memory,
    }
}

/// `cmp rax, 300; jb +5` with `rax = 5`: a count below a threshold is timing.
fn count_site() -> Site {
    decode_site(&[0x72, 0x05], &[0x48, 0x3d, 0x2c, 0x01, 0x00, 0x00])
        .expect("a conditional branch")
}

#[test]
fn decoder_still_classifies_timing_hresult_consistency_and_unknown() {
    let site = count_site();
    assert_eq!(site.condition, Condition::Below);
    assert_eq!(site.compare, CompareKind::Cmp);
    assert_eq!(site.right.kind, OperandKind::Immediate);
    assert_eq!(site.right.value, 300);
    let mut registers = [0u64; 16];
    registers[0] = 5_000;
    let state = values(registers, [0; 16], 0x0001, None); // CF set as the decoder's input says
    assert!(taken(&site, &state));
    assert_eq!(classify(&site, &state), Classification::Timing);

    // test eax, eax; js -> HRESULT.
    let site = decode_site(&[0x78, 0x05], &[0x85, 0xc0]).expect("a branch");
    let mut registers = [0u64; 16];
    registers[0] = 0x8007_000e;
    let state = values(registers, [0; 16], 0x0080, None);
    assert!(taken(&site, &state));
    assert_eq!(classify(&site, &state), Classification::Hresult);

    // cmp rcx, rdx; je -> consistency.
    let site = decode_site(&[0x74, 0x05], &[0x48, 0x39, 0xd1]).expect("a branch");
    let mut registers = [0u64; 16];
    registers[1] = 7;
    registers[2] = 7;
    let state = values(registers, [0; 16], 0x0040, None);
    assert_eq!(classify(&site, &state), Classification::Consistency);

    // A jcc whose predecessor is not a decoded comparison is unknown.
    let site = decode_site(&[0x75, 0x05], &[0x90]).expect("a branch");
    assert_eq!(classify(&site, &values([0; 16], [0; 16], 0, None)), Classification::Unknown);
}

#[test]
fn decoder_still_refuses_non_branches_by_name() {
    assert_eq!(decode_site(&[0xeb, 0x05], &[]), Err(Refusal::NotBranch)); // jmp
    assert_eq!(decode_site(&[0x48, 0x89, 0xc1], &[]), Err(Refusal::NotBranch)); // mov
    assert_eq!(decode_site(&[0xe0, 0x05], &[]), Err(Refusal::RegisterSideEffect)); // loopne
    assert_eq!(decode_site(&[0x0f], &[]), Err(Refusal::Truncated));
    assert!(Refusal::NotBranch.reason().contains("conditional branch"));
}

#[test]
fn the_record_layout_is_fixed_and_has_no_owned_data() {
    // The compile-time assertion in the module is the primary proof; this
    // repeats it at run time and checks the fields are all scalars.
    assert_eq!(std::mem::size_of::<CaptureRecord>(), RECORD_SIZE);
    assert_eq!(RECORD_SIZE, 64);
    assert!(!std::mem::needs_drop::<CaptureRecord>());
    // A fixed array of records is exactly the capacity times the record size.
    assert_eq!(
        std::mem::size_of::<[CaptureRecord; RING_CAPACITY]>(),
        RECORD_SIZE * RING_CAPACITY
    );
}

#[test]
fn the_ring_is_bounded_and_reports_drops() {
    let ring = CaptureRing::new();
    assert_eq!(ring.capacity(), RING_CAPACITY);
    for index in 0..RING_CAPACITY + 3 {
        let record = CaptureRecord {
            tid: index as u32,
            ..CaptureRecord::EMPTY
        };
        match ring.try_push(record) {
            Push::Captured(slot) => assert_eq!(slot, index),
            Push::Dropped => assert!(index >= RING_CAPACITY),
        }
    }
    assert_eq!(ring.published(), RING_CAPACITY);
    assert_eq!(ring.dropped(), 3);
    // Every published slot is readable and still holds its own record; the
    // drops did not overwrite the last slot.
    for index in 0..RING_CAPACITY {
        let record = ring.read(index).expect("published");
        assert_eq!(record.slot, index as u32);
        assert_eq!(record.tid, index as u32);
    }
    assert!(ring.read(RING_CAPACITY).is_none());
    // The ring's storage cannot grow: capacity is a const.
    assert_eq!(ring.capacity(), RING_CAPACITY);
}

#[test]
fn concurrent_producers_never_overwrite_one_another() {
    const THREADS: usize = 8;
    const PER_THREAD: usize = 4;
    let ring = Arc::new(CaptureRing::new());
    let mut handles = Vec::new();
    for thread in 0..THREADS {
        let ring = Arc::clone(&ring);
        handles.push(std::thread::spawn(move || {
            for item in 0..PER_THREAD {
                ring.try_push(CaptureRecord {
                    tid: (thread * PER_THREAD + item) as u32,
                    tsc: item as u64,
                    ..CaptureRecord::EMPTY
                });
            }
        }));
    }
    for handle in handles {
        handle.join().expect("producer");
    }
    let attempts = THREADS * PER_THREAD;
    assert_eq!(ring.published() + ring.dropped(), attempts);
    let mut seen = std::collections::HashSet::new();
    for index in 0..ring.published() {
        let record = ring.read(index).expect("published");
        assert!(seen.insert(record.tid), "slot {index} duplicated {}", record.tid);
        assert_eq!(record.slot, index as u32);
    }
    assert_eq!(seen.len(), ring.published());
}

#[test]
fn the_inert_default_touches_no_debug_registers() {
    assert_eq!(request_from_env_value(None), Request::Inert);
    assert_eq!(request_from_env_value(Some(OsStr::new(""))), Request::Inert);
    assert_eq!(request_from_env_value(Some(OsStr::new("   "))), Request::Inert);
    assert!(!Request::Inert.touches_debug_registers());
    assert!(!request_from_env_value(Some(OsStr::new("zz"))).touches_debug_registers());
    let armed = request_from_env_value(Some(OsStr::new("0x23cf683, 0x2215a60")));
    assert_eq!(armed, Request::Rvas(vec![0x23cf683, 0x2215a60]));
    assert!(armed.touches_debug_registers());
    assert_eq!(
        request_from_env_value(Some(OsStr::new("not-a-number"))),
        Request::Unparsable
    );
}

#[test]
fn the_handler_body_allocates_formats_and_logs_nothing() {
    let source = include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/src/fatal_capture.rs"));
    let start = source
        .find("pub fn capture_into_ring(")
        .expect("capture_into_ring is in the source");
    let end = source[start..]
        .find("\n}\n")
        .map(|offset| start + offset + 2)
        .expect("the capture body ends");
    let body = &source[start..end];
    for forbidden in [
        "format!",
        "String",
        "Vec<",
        "tracing",
        "Instant",
        "SystemTime",
        "std::io",
        "std::fs",
        "println!",
        "eprintln!",
        "eprint!",
        "print!",
        "Box<",
        "to_owned",
        "to_string",
        "Vec::",
        "format_record",
    ] {
        assert!(
            !body.contains(forbidden),
            "capture_into_ring must not contain {forbidden:?}:\n{body}"
        );
    }
    // Emission is a separate function and does format; the handler cannot
    // reach it.
    let emission = source
        .find("pub fn format_record(")
        .expect("format_record exists");
    assert!(source[emission..].contains("format!"));
    assert!(!body.contains("format_record"));
}

#[test]
fn capture_reads_the_operands_and_defers_classification_and_text() {
    let ring = CaptureRing::new();
    let site = count_site();
    let mut registers = [0u64; 16];
    registers[0] = 5_000; // the classifier sees a count at/above 1,000
    let push = capture_into_ring(
        &ring,
        &site,
        0x23cf683,
        0x6fff_ebd0_d549,
        0x0001, // CF: the synthetic predicate takes its below edge
        &registers,
        &[0u64; 16],
        None,
        372,
        0x1234,
    );
    assert_eq!(push, Push::Captured(0));
    let record = ring.read(0).expect("a published capture");
    assert_eq!(record.slot, 0);
    assert_eq!(record.tid, 372);
    assert_eq!(record.arm_rva, 0x23cf683);
    assert_eq!(record.ip, 0x6fff_ebd0_d549);
    assert_eq!(record.flags, 1);
    assert_eq!(record.condition, Condition::Below.code());
    assert_eq!(record.compare, CompareKind::Cmp.code());
    assert_eq!(record.classification, Classification::Timing.code());
    assert_eq!(record.edge, 1);
    assert!(record.has_left());
    assert!(record.has_right());
    assert!(!record.has_memory());
    assert_eq!(record.left, 5_000);
    assert_eq!(record.right, 300);
    assert_eq!(PRESENT_LEFT | PRESENT_RIGHT, record.present);

    let text = format_record(&record, &site, 0x6fff_e8a0_0000, 0x1234);
    assert!(text.contains("slot=0"));
    assert!(text.contains("tid=372"));
    assert!(text.contains("arm_rva=0x23cf683"));
    assert!(text.contains("condition=jb"));
    assert!(text.contains("compare=cmp"));
    assert!(text.contains("edge=taken"));
    assert!(text.contains("classification=timing"));
    assert!(text.contains("left=rax=0x1388"));
    assert!(text.contains("right=imm=0x12c"));
    assert!(text.contains("ip_rva=0x"));
    // No instruction dump: the report names the site and operands only.
    assert!(!text.contains("bytes="));
    assert!(!text.contains("code="));
}

#[test]
fn capture_resolves_a_rip_relative_constant_at_arm_time() {
    let ring = CaptureRing::new();
    // comiss xmm0, [rip+0]; ja +5, with the constant 300.0f passed in.
    let site = decode_site(&[0x77, 0x05], &[0x0f, 0x2f, 0x05, 0x00, 0x00, 0x00, 0x00])
        .expect("a branch");
    let mut xmm = [0u64; 16];
    xmm[0] = f32::to_bits(301.5) as u64;
    let memory = u64::from(f32::to_bits(300.0));
    let push = capture_into_ring(
        &ring,
        &site,
        0x6159e20,
        0,
        0,
        &[0u64; 16],
        &xmm,
        Some(memory),
        1,
        0,
    );
    assert!(matches!(push, Push::Captured(0)));
    let record = ring.read(0).expect("a capture");
    assert!(record.has_memory());
    assert_eq!(record.memory, memory);
    assert_eq!(record.present & PRESENT_MEMORY, PRESENT_MEMORY);
    assert_eq!(record.classification, Classification::Timing.code());
}

#[test]
fn every_refusal_has_a_stable_name_and_code() {
    for refusal in [
        DrRefusal::UnsupportedArchitecture,
        DrRefusal::NoImage,
        DrRefusal::OutsideImage,
        DrRefusal::NoRoom,
        DrRefusal::NoFreeDebugRegister,
        DrRefusal::DebugRegistersUnavailable,
        DrRefusal::ThreadTableFull,
    ] {
        assert!(!refusal.name().is_empty());
        assert_eq!(DrRefusal::from_code(refusal.code()), Some(refusal));
    }
    assert_eq!(DrRefusal::from_code(0), None);
    assert!(DrRefusal::UnsupportedArchitecture.name().contains("architecture"));
    assert!(DrRefusal::NoFreeDebugRegister.name().contains("DR0..DR3"));
}

#[test]
fn the_ring_is_pretouched_before_the_handler_budget() {
    let ring = CaptureRing::new();
    // Pretouch is normal-path preparation; it must cost no allocation and
    // leave the ring empty and ready.
    ring.pretouch();
    assert_eq!(ring.published(), 0);
    assert_eq!(ring.dropped(), 0);
    for index in 0..RING_CAPACITY {
        assert!(ring.read(index).is_none());
    }
    assert!(matches!(
        ring.try_push(CaptureRecord::EMPTY),
        Push::Captured(0)
    ));
}

/// The source of the Windows half, for the structural compliance assertions.
fn crash_source() -> &'static str {
    include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/src/crash.rs"))
}

/// The text from `signature` to the next top-level closing brace.
fn function_body<'a>(source: &'a str, signature: &str) -> &'a str {
    let start = source.find(signature).expect("the function exists");
    let end = source[start..]
        .find("\n}\n")
        .map(|offset| start + offset + 2)
        .expect("the function ends");
    &source[start..end]
}

#[test]
fn the_windows_side_is_inert_without_the_env() {
    // With no arm plan, per-thread arming returns before the first
    // debug-register API. This is the Windows half of the pure inert proof:
    // `ARMED` is only set by `arm_fatal_predicate`, which returns when the
    // environment variable is unset.
    let body = function_body(crash_source(), "pub(crate) fn arm_capture_on_current_thread()");
    let guard = body
        .find("let Some(armed) = ARMED.get() else")
        .expect("the ARMED guard is first");
    let debug_api = body
        .find("debug_registers::arm(")
        .expect("the debug-register arm exists");
    assert!(
        guard < debug_api,
        "the inert check must come before the debug-register arm:\n{body}"
    );
    let arm = function_body(crash_source(), "fn arm_fatal_predicate()");
    let env = arm.find("std::env::var_os").expect("the env is read");
    assert!(env < arm.find("MAIN_IMAGE").expect("an image is resolved"));
}

#[test]
fn the_rejected_cycle_57_mechanism_is_gone() {
    let source = crash_source();
    // No trap-flag mutation, no single-step state, no int3 patch, no byte
    // dump and no `[rsp]` caller assumption in the capture path.
    for forbidden in [
        "EFlags |= 0x100",
        "FATAL_PREDICATE_STEPPING",
        "FATAL_PREDICATE_CAPTURED",
        "(stack as *const u64)",
        "title_fatal_predicate_taken counter=",
    ] {
        assert!(!source.contains(forbidden), "still contains {forbidden:?}");
    }
    let arm = function_body(source, "fn arm_fatal_predicate()");
    assert!(!arm.contains("patch_code("), "the arm must not patch code");
    assert!(!arm.contains("0xcc"), "the arm must not write an int3");
    assert!(!arm.contains("bytes = %"), "the arm must not emit bytes");
    assert!(arm.contains("decode_site"), "the arm validates the decode");
    assert!(arm.contains("RING.pretouch()"), "the ring is pre-touched");
}

#[test]
fn the_handler_body_makes_no_system_call_formatting_or_flag_change() {
    let body = function_body(crash_source(), "unsafe fn fatal_predicate_exception(");
    for forbidden in [
        "format!",
        "tracing::",
        "Instant",
        "SystemTime",
        "GetThreadContext",
        "SetThreadContext",
        "VirtualQuery",
        "OpenThread",
        "SuspendThread",
        "ResumeThread",
        "std::io",
        "std::fs",
        "println!",
        "eprintln!",
        "Box<",
        "to_owned",
        "to_string",
        "Vec<",
    ] {
        assert!(
            !body.contains(forbidden),
            "fatal_predicate_exception must not contain {forbidden:?}"
        );
    }
    // The breakpoint is cleared through the context the OS applies, and the
    // title continues at the same instruction. No trap flag is touched.
    assert!(body.contains("context.Dr7"));
    assert!(body.contains("EXCEPTION_CONTINUE_EXECUTION"));
    assert!(!body.contains("EFlags |="));
    assert!(!body.contains("context.Rip ="));
}
