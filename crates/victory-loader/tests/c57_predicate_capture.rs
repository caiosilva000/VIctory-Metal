//! Offline proof of the Cycle 57 fatal-predicate capture (ESC-20261201-115203).
//!
//! No title, image, GPU or process is needed: the decoder, the edge evaluation
//! and the classifier are pure, so the four classes the capture must tell
//! apart are exercised here with synthetic bytes. The Windows handler in
//! `crash.rs` reads the same `Site` and `Values`; a wrong RVA is refused by
//! `decode_site` before any byte is patched.

use std::ffi::OsStr;

use victory_loader::fatal_predicate::{
    Classification, CompareKind, Condition, OperandKind, Site, Values, classify, decode_site,
    parse_candidates, taken,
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

#[test]
fn timing_is_a_count_compared_against_a_small_threshold() {
    // cmp rax, 300; jb +5
    let site: Site = decode_site(&[0x72, 0x05], &[0x48, 0x3d, 0x2c, 0x01, 0x00, 0x00])
        .expect("a conditional branch");
    assert_eq!(site.compare, CompareKind::Cmp);
    assert_eq!(site.condition, Condition::Below);
    assert_eq!(site.right.kind, OperandKind::Immediate);
    let state = values([5_000, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0; 16], 0x0001, None);
    assert!(taken(&site, &state));
    assert_eq!(classify(&site, &state), Classification::Timing);
}

#[test]
fn hresult_is_a_sign_test_of_a_negative_thirty_two_bit_value() {
    // test eax, eax; js +5
    let site = decode_site(&[0x78, 0x05], &[0x85, 0xc0]).expect("a conditional branch");
    assert_eq!(site.compare, CompareKind::Test);
    assert_eq!(site.condition, Condition::Sign);
    let mut registers = [0u64; 16];
    registers[0] = 0x8007_000e; // E_FAIL
    let state = values(registers, [0; 16], 0x0080, None);
    assert!(taken(&site, &state));
    assert_eq!(classify(&site, &state), Classification::Hresult);
}

#[test]
fn consistency_is_an_equality_between_two_registers() {
    // cmp rcx, rdx; je +5
    let site = decode_site(&[0x74, 0x05], &[0x48, 0x39, 0xd1]).expect("a conditional branch");
    assert_eq!(site.condition, Condition::Equal);
    let mut registers = [0u64; 16];
    registers[1] = 0x44a0_0000;
    registers[2] = 0x44a0_0000;
    let state = values(registers, [0; 16], 0x0040, None);
    assert!(taken(&site, &state));
    assert_eq!(classify(&site, &state), Classification::Consistency);
}

#[test]
fn timing_is_also_a_float_duration_threshold() {
    // comiss xmm0, [rip+0]; ja +5, with the constant 300.0f
    let site = decode_site(
        &[0x77, 0x05],
        &[0x0f, 0x2f, 0x05, 0x00, 0x00, 0x00, 0x00],
    )
    .expect("a conditional branch");
    assert_eq!(site.compare, CompareKind::Comiss);
    let mut xmm = [0u64; 16];
    xmm[0] = f32::to_bits(301.5) as u64;
    let state = values([0; 16], xmm, 0, Some(300.0f32.to_bits() as u64));
    assert!(taken(&site, &state));
    assert_eq!(classify(&site, &state), Classification::Timing);
}

#[test]
fn an_unrecognised_shape_is_unknown_and_a_non_branch_is_refused() {
    // A jne whose predecessor is not a comparison the decoder knows.
    let site = decode_site(&[0x75, 0x05], &[0x90]).expect("a conditional branch");
    let state = values([0; 16], [0; 16], 0, None);
    assert_eq!(classify(&site, &state), Classification::Unknown);
    // A non-branch is refused, and so is `loop`, which also changes rcx.
    assert!(decode_site(&[0xeb, 0x05], &[]).is_err());
    assert!(decode_site(&[0xe0, 0x05], &[]).is_err());
}

#[test]
fn the_mode_is_inert_without_a_configuration() {
    assert!(parse_candidates(None).is_empty());
    assert!(parse_candidates(Some(OsStr::new(""))).is_empty());
    assert_eq!(
        parse_candidates(Some(OsStr::new("0x6159e20"))),
        vec![0x6159_e20]
    );
}
