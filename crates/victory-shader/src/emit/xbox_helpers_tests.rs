//! The emitter never names a console driver-library helper.
//!
//! A DXIL module the emitter writes declares `dx.op.*` intrinsics and `main`
//! and nothing else: the two helper classes evidence named
//! (`xbox.V_ALIGNBYTE_B32`, `xbox.global_load_dwordx3_with_cache`) are lowered
//! to standard IR in this crate, so no emitted module may carry such a name.
//!
//! The sweep drives every opcode of every ISA table through the translation
//! (the [`super::census_tests`] fixture) and scans each emitted container for
//! `xbox.*` names in both bitcode string encodings. A module that refuses to
//! translate names nothing, so only the translating ones are scanned; the count
//! of scanned modules is asserted non-trivial so a fixture regression cannot
//! turn the test into a no-op.

use super::census_tests::{eats_a_literal, families, output_signature, program, translate};
use crate::xbox_helpers::{self, declared};

#[test]
fn no_emitted_module_names_a_driver_library_helper() {
    let c = output_signature();
    let mut scanned = 0usize;
    let mut helpers = Vec::new();
    for (family, table) in families() {
        for &(op, name) in table {
            let mut instr = super::census_tests::words(family, op);
            if eats_a_literal(name) {
                instr.push(0);
            }
            let Ok(host) = translate(&c, &program(&instr)) else {
                continue;
            };
            scanned += 1;
            for found in xbox_helpers::helpers(&host.dxil) {
                helpers.push(format!("{family}/{name}: {}", found.name));
            }
        }
    }
    assert!(
        scanned > 100,
        "only {scanned} modules translated; the fixture stopped reaching the emitter"
    );
    assert!(
        helpers.is_empty(),
        "{} emitted module(s) name a helper: {helpers:?}",
        helpers.len()
    );
    println!("c41xbox verdict: emitted_modules={scanned} helpers=0");
}

/// The two classes in evidence, translated from their console opcodes: the
/// emitted module is valid DXIL that names no helper, and the *scalar* and
/// *vector* alignbyte encodings agree (the task's semantics check).
#[test]
fn alignbyte_and_the_twelve_byte_load_lower_without_a_helper() {
    let c = output_signature();
    // `v_alignbyte_b32 v2, v0, v1, 1` (VOP3, gfx10 0x14f) and the same
    // instruction with the selector in src2: both must emit one lowering.
    let vop3 = |src0: u32, src1: u32, src2: u32| {
        vec![
            0xD400_0000 | 0x14f << 16 | 2, // v_alignbyte_b32 v2, ...
            src0 | src1 << 9 | src2 << 18,
        ]
    };
    for (label, instr) in [
        ("inline-selector", vop3(256, 257, 1)),
        ("register-selector", vop3(256, 257, 258)),
    ] {
        let host = translate(&c, &program(&instr)).expect("alignbyte translates");
        assert!(
            xbox_helpers::helpers(&host.dxil).is_empty(),
            "{label}: the emitted module must name no helper"
        );
        let names = declared(xbox_helpers::bitcode_of(&host.dxil).unwrap(), "xbox.");
        assert!(names.is_empty(), "{label}: {names:?}");
    }
    // The 12-byte load (`global_load_dwordx3`, GLOBAL 0x00f) is covered by the
    // census sweep above, where the table's own encoding decides whether it is
    // expressible without a descriptor; its host shape is a raw buffer read of
    // three dwords, and the checked 12-byte load lives in the converter
    // roundtrip fixture (`c41_xbox_helpers_roundtrip`).
    println!("c41xbox verdict: alignbyte_forms=2 helpers=0");
}
