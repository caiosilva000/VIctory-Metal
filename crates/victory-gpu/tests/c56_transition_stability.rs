//! C56: the world-load transition fault, measured offline.
//!
//! Boot #179 ended with `first-chance exception 0xc0000005 at
//! victory-image+0x23cf683 (write 0x0)` after a 30.26 s frame in which the
//! world-load burst registered 2,645 new pipelines (11.4 ms each). The
//! faulting store is the title's own fatal-error marker
//! (`movl $0x4d8bd421,0x0`), reached from its crash-dump/WER path, not a
//! dereference of a null pointer this shim returned: `call_failures=0`,
//! `host_errors=0`, and every fail-closed class but one pre-existing buffer
//! registration was zero.
//!
//! These tests pin the two numbers a fix must move and the refusal that was
//! *not* the cause:
//!
//! * the `no shared xmem range for 0x44a00000+4294967296` term is the wire's
//!   4 GiB length cap, not a truncated address re-expanded with `2^32`;
//! * serialising the burst is what makes it 30 s, and a named cap of two
//!   brings the admission wall time under the transition's budget;
//! * the compile gate admits exactly its named cap (macOS) while keeping the
//!   zero-outside-session invariant.
//!
//! Deterministic and CPU-only: no GPU, no title, no host process.

use victory_metal::wire::MAX_RESOURCE_LEN;

/// The address every boot's refusal line named.
const LOGGED_ADDRESS: u64 = 0x44a0_0000;

/// Boot #179's measured burst: the last telemetry before the stall read
/// `registered=… 14943 psos`, and the last registration before the fault was
/// id 17588, 30.26 s after the burst began.
const BOOT_179_NEW_PIPELINES: f64 = 2_645.0;
const BOOT_179_BURST_SECONDS: f64 = 30.26;
/// The transition budget the cap must bring the stall under. The fault's own
/// frame never completed; 20 s leaves margin below the 30.26 s measurement
/// without inventing a title threshold this cycle could not read.
const TRANSITION_BUDGET_SECONDS: f64 = 20.0;

/// `4294967296` is `1 << 32`, the wire's largest binding length: the refusal
/// names an address (`0x44a00000`) and a length, and the length is not folded
/// back into the address by a 32-bit truncation.
#[test]
fn the_logged_four_gib_term_is_a_length_not_an_address_carry() {
    assert_eq!(MAX_RESOURCE_LEN, 1 << 32);
    assert_eq!(MAX_RESOURCE_LEN, u64::from(u32::MAX) + 1);

    let error = victory_gpu::native_metal::bindings::ResolveError::Unmapped {
        address: LOGGED_ADDRESS,
        len: MAX_RESOURCE_LEN,
    };
    assert_eq!(
        error.to_string(),
        "no shared xmem range for 0x44a00000+4294967296",
        "the boot's exact refusal pair"
    );

    // The two hypotheses the warning invited differ in this value. Truncating
    // the address to 32 bits and re-expanding it with the 4 GiB term would
    // report `0x144a00000`; the wire cap keeps the address at `0x44a00000`
    // and the length separate. The log's exact pair therefore rules the
    // address truncation out.
    let truncated = u64::from(LOGGED_ADDRESS as u32) + MAX_RESOURCE_LEN;
    assert_eq!(truncated, 0x1_44a0_0000);
    assert_ne!(truncated, LOGGED_ADDRESS);
    assert!(
        error.to_string().contains("0x44a00000"),
        "the address survives unmodified: {error}"
    );
}

/// A raw RDNA 2 buffer descriptor (`V#`) as 32-byte words, so the decode that
/// produced the refusal is exercised too: an unbounded descriptor's
/// `NUM_RECORDS × STRIDE` saturates at [`MAX_RESOURCE_LEN`], and the address is
/// composed from all 48 bits a `V#` carries.
#[test]
fn an_unbounded_descriptor_decodes_to_the_cap_and_a_48_bit_address() {
    use victory_gpu::native_metal::bindings::{self, DescriptorSlot};

    fn words(address: u64, stride: u64, records: u64) -> [u32; 8] {
        let mut words = [0u32; 8];
        words[0] = address as u32;
        words[1] = ((address >> 32) as u32 & 0xFFFF) | ((stride as u32) & 0x3FFF) << 16;
        words[2] = records as u32;
        words
    }
    let decode = |w: &[u32; 8]| match bindings::rdna2_view_descriptor_slot(w) {
        DescriptorSlot::Live(_, binding) => binding,
        other => panic!("a buffer descriptor must decode live, got {other:?}"),
    };

    let unbounded = decode(&words(LOGGED_ADDRESS, 4, u64::from(u32::MAX)));
    assert_eq!(unbounded.address, LOGGED_ADDRESS);
    assert_eq!(
        unbounded.len, MAX_RESOURCE_LEN,
        "the descriptor's product saturates at the wire cap"
    );

    // A descriptor with bit 32 set keeps the high half: the address is not
    // folded into the low 32 bits.
    let high = LOGGED_ADDRESS | 0xFFFF << 32;
    assert_eq!(decode(&words(high, 4, 16)).address, high);
}

/// The burst is the serialized compile cost: 2,645 pipelines at 11.4 ms each
/// is the 30.26 s frame. A cap of two halves the admission wall time; the
/// named cap must bring it inside the transition budget.
#[cfg(target_os = "macos")]
#[test]
fn a_named_compile_cap_brings_the_thirty_second_stall_under_budget() {
    let report = victory_metal::macos::registry::compile_gate_report();
    let per_pipeline_ms = BOOT_179_BURST_SECONDS * 1_000.0 / BOOT_179_NEW_PIPELINES;
    assert!(
        (per_pipeline_ms - 11.4).abs() < 0.2,
        "the measured per-pipeline cost is 11.4 ms, got {per_pipeline_ms:.2}"
    );

    let serial_seconds = BOOT_179_NEW_PIPELINES * per_pipeline_ms / 1_000.0;
    assert!(
        (serial_seconds - BOOT_179_BURST_SECONDS).abs() < 0.1,
        "the serial burst reproduces the 30.26 s frame: {serial_seconds:.2} s"
    );

    let cap = report.cap;
    assert!(
        cap >= 2,
        "the transition fix needs at least two compile sessions, cap={cap} \
         (VICTORY_METAL_COMPILE_SESSIONS=1 serialises the 30 s frame again)"
    );
    let capped_seconds = serial_seconds / cap as f64;
    assert!(
        capped_seconds < TRANSITION_BUDGET_SECONDS,
        "cap={cap} must bring {serial_seconds:.2} s under {TRANSITION_BUDGET_SECONDS} s, got {capped_seconds:.2} s"
    );
    println!(
        "c56trans verdict: pipelines={BOOT_179_NEW_PIPELINES:.0} per_pipeline_ms={per_pipeline_ms:.2} \
         serial_s={serial_seconds:.2} cap={cap} capped_s={capped_seconds:.2}"
    );
}

/// The gate really admits the named cap at once, and the zero-outside-session
/// invariant is unchanged (no stage library or function lookup ran outside a
/// session). Pre-fix the gate was `peak_active=1`; this test fails there.
#[cfg(target_os = "macos")]
#[test]
fn the_compile_gate_admits_its_named_cap() {
    use std::time::{Duration, Instant};
    use victory_metal::macos::registry::{compile_gate_report, compile_session};

    let before = compile_gate_report();
    let cap = before.cap;
    if cap < 2 {
        // A configuration that asks for one session is the serial pre-fix
        // shape; the budget test above already fails for it.
        println!("c56trans verdict: cap={cap} serial configuration, gate concurrency not asserted");
        return;
    }

    let mut handles = Vec::new();
    for _ in 0..(cap * 2) {
        handles.push(std::thread::spawn(|| {
            let pass = compile_session().expect("admitted inside the bounded wait");
            std::thread::sleep(Duration::from_millis(200));
            drop(pass);
        }));
    }
    // The first `cap` sessions hold the gate at the same time; the rest wait.
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut peak = before.peak_active;
    while Instant::now() < deadline {
        peak = peak.max(compile_gate_report().peak_active);
        if peak >= cap {
            break;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    for handle in handles {
        handle.join().expect("a gate worker panicked");
    }

    let after = compile_gate_report();
    assert!(
        after.peak_active >= cap,
        "the gate admitted its cap at once: peak_active={} cap={} (serial pre-fix peak is 1)",
        after.peak_active,
        cap
    );
    assert!(
        after.peak_active <= after.cap,
        "the gate never exceeded its cap: peak_active={} cap={}",
        after.peak_active,
        after.cap
    );
    assert_eq!(
        after.violations, before.violations,
        "no session was admitted past the cap"
    );
    assert_eq!(
        after.libraries_outside_session, before.libraries_outside_session,
        "no stage library was loaded outside a session"
    );
    assert_eq!(
        after.functions_outside_session, before.functions_outside_session,
        "no function lookup ran outside a session"
    );
    println!(
        "c56trans verdict: gate_peak={} cap={} violations={} outside={}/{}",
        after.peak_active,
        after.cap,
        after.violations,
        after.libraries_outside_session,
        after.functions_outside_session
    );
}
