//! The five refusal families of a console wave64 compute program on a host of
//! 32-lane waves, lowered through the emitter's public API: each family's
//! admitted shape is translated in halves through the named staging buffer
//! (`half_stage`, two dwords per console wave, between two group barriers),
//! and each family's divergent shape keeps its refusal word unchanged.
//!
//! The design, the slot mapping and the byte bound are `emit::halves_cross`'s
//! module note; this test is the public-API table over it. The fixtures are
//! hand-encoded GFX10 words for one console compute shader each: a root table
//! load, a UAV store and the console's own lane-mask, LDS, reduction,
//! first-lane or lane-read sequence.

use victory_shader::emit::{self, HostShader, Options};
use victory_shader::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use victory_shader::{ShaderError, dxbc, io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;
const S_WAITCNT_LGKM: u32 = 0xBF8C_C07F; // s_waitcnt lgkmcnt(0)

/// `s[40:43]`: the raw UAV at table dword 16 (s0 is the table's address).
const PROLOGUE: [u32; 5] = [
    0xBE84_0300, // s_mov_b32 s4, s0
    0xBE85_0380, // s_mov_b32 s5, 0
    0xF408_0A02,
    0xFA00_0040, // s_load_dwordx4 s[40:43], s[4:5], 0x40
    S_WAITCNT_LGKM,
];

/// `buffer_store_dword v<vdata>, v16, s[40:43], 0 offen offset:<offset>`.
const fn store(vdata: u8, offset: u32) -> [u32; 2] {
    [0xE070_1000 | offset, 0x800A_0010 | (vdata as u32) << 8]
}

/// `v_lshlrev_b32 v16, 5, v0`: the UAV row of this lane.
const V_LSHLREV_V16_5_V0: u32 = 0x3420_0085;
/// `v_lshlrev_b32 v2, 2, v0`: the LDS dword of this lane.
const V_LSHLREV_V2_2_V0: u32 = 0x3404_0082;
/// `v_mbcnt_lo_u32_b32 v1, -1, 0`: this lane's index in its wave.
const V_MBCNT_V1: u32 = 0xD765_0001;
const V_MBCNT_V1_HI: u32 = 0x0001_00C1;
/// `ds_write_b32 v2, v1`.
const DS_WRITE_V2_V1: [u32; 2] = [0xD834_0000, 0x0000_0102];
/// `v_xor_b32 v4, 32, v0`: the lane 32 away, the other half.
const V_XOR_V4_32_V0: u32 = 0x3A08_00A0;
/// `v_lshlrev_b32 v4, 2, v4`.
const V_LSHLREV_V4_2_V4: u32 = 0x3408_0882;
/// `ds_read_b32 v3, v4`.
const DS_READ_V3_V4: [u32; 2] = [0xD8D8_0000, 0x0300_0004];
/// `s_bcnt1_i32_b64 s12, vcc`: the mask's number.
const S_BCNT1_S12_VCC: u32 = 0xBE8C_106A;
/// `s_and_saveexec_b64 s[0:1], vcc`.
const SAVE_EXEC: u32 = 0xBE80_246A;
/// `s_mov_b64 exec, s[0:1]`.
const RESTORE_EXEC: u32 = 0xBEFE_0400;
/// `s_cbranch_execz +n`.
const fn skip(n: u32) -> u32 {
    0xBF88_0000 | n
}
/// `v_readfirstlane_b32 s12, v0`.
const V_READFIRSTLANE_S12_V0: u32 = 0x7E18_0500;
/// `v_readlane_b32 s12, v0, 40`: a constant console lane.
const V_READLANE_S12_V0_40: [u32; 2] = [0xD760_000C, 0x0001_5100];
/// `v_readlane_b32 s12, v0, v1`: the lane this thread names.
const V_READLANE_S12_V0_V1: [u32; 2] = [0xD760_000C, 0x0002_0300];
/// `v_mov_b32 v<n>, s12`.
const fn mov_from_s12(vdst: u32) -> u32 {
    0x7E00_020C | vdst << 17
}
/// `v_mov_b32 v3, v0`: the value the reduction folds.
const V_MOV_V3_V0: u32 = 0x7E06_0300;
/// VOP2 opcode of `v_add_u32`.
const V_ADD_U32: u32 = 0x25;

/// `v_cmp_gt_u32 vcc, k, v0`: the lanes whose thread id is below `k`.
fn cmp_below(k: u32) -> u32 {
    0x7D88_0000 | (128 + k)
}

/// `region` run only by the lanes below `k`: a lane branch over the region
/// (`v_cmp_gt_u32 vcc, k, v0`, `s_and_saveexec_b64`, an EXEC-zero skip, EXEC
/// restored). The blocks inside are blocks no two host halves run together.
fn lane_region(k: u32, region: &[u32]) -> Vec<u32> {
    let mut w = vec![cmp_below(k), SAVE_EXEC, skip(region.len() as u32)];
    w.extend_from_slice(region);
    w.push(RESTORE_EXEC);
    w
}

/// The console compiler's whole-wave reduction of `v3` by the VOP2 `op`.
fn reduction_section(op: u32, ident: u32, input: u32) -> Vec<u32> {
    let vop2 = |word: u32| word & !(0x3F << 25) | op << 25;
    let mut w = vec![
        input,
        0xBE8C_25C1, // s_or_saveexec_b64 s[12:13], -1
        0xD501_0001,
        0x0032_0600 | ident, // v_cndmask_b32 v1, ident, v3, s[12:13]
    ];
    for control in [0x161, 0x162, 0x164, 0x168] {
        w.extend([
            vop2(0x0602_02FA),
            0xFF00_0001 | control << 8, // op v1, v1, v1 row_xmask
        ]);
    }
    w.extend([
        0xD778_0002,
        0x0201_0101,       // v_permlanex16_b32 v2, v1, 0, 0
        vop2(0x0602_0302), // op v1, v2, v1
        0xD760_000E,
        0x0001_4101, // v_readlane_b32 s14, v1, 32
        vop2(0x0602_020E),
        0xD760_000F,
        0x0001_0101, // v_readlane_b32 s15, v1, 0
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        0x7E02_020F, // v_mov_b32 v1, s15
    ]);
    w
}

/// A whole program: the prologue, `body`, this lane's UAV row, `stored`
/// dwords and the end.
fn program(body: &[u32], stored: &[u8]) -> Vec<u32> {
    let mut w = PROLOGUE.to_vec();
    w.push(V_LSHLREV_V16_5_V0);
    w.extend_from_slice(body);
    for v in stored {
        w.extend(store(*v, 0));
    }
    w.push(S_ENDPGM);
    w
}

/// A `before`/`body`/`after` loop on `s20 < s21`.
fn looped(before: &[u32], body: &[u32], after: &[u32]) -> Vec<u32> {
    let mut w = PROLOGUE.to_vec();
    w.push(V_LSHLREV_V16_5_V0);
    w.extend_from_slice(before);
    w.push(0xBE94_0380); // s_mov_b32 s20, 0
    w.extend_from_slice(body);
    let back = -(body.len() as i32 + 3);
    w.extend([
        0x8014_8114, // s_add_u32 s20, s20, 1
        0xBF0A_1514, // s_cmp_lt_u32 s20, s21
        0xBF85_0000 | (back as u32 & 0xFFFF),
    ]);
    w.extend_from_slice(after);
    w.push(S_ENDPGM);
    w
}

// ----- the five families: an admitted shape and a refused one -------------

/// Family 1, a lane mask read as data: the console ballot of `lanes < 40`, counted,
/// in the entry block.
fn mask_admitted() -> Vec<u32> {
    program(
        &[cmp_below(40), S_BCNT1_S12_VCC, mov_from_s12(1)],
        &[1],
    )
}

/// The same ballot computed and read inside one lane region.
fn mask_refused() -> Vec<u32> {
    program(
        &lane_region(32, &[cmp_below(16), S_BCNT1_S12_VCC, mov_from_s12(1)]),
        &[1],
    )
}

/// A mask read inside a loop whose count is one value per console wave: the
/// two host halves need not reach the read the same number of times.
fn mask_in_a_per_wave_loop() -> Vec<u32> {
    looped(
        &[
            0x2C04_0086, // v_lshrrev_b32 v2, 6, v0
            0x7E2A_0502, // v_readfirstlane_b32 s21, v2
        ],
        &[cmp_below(40), 0x7E02_026B], // v_mov_b32 v1, vcc_hi
        &store(1, 0),
    )
}

/// Family 2, LDS one console wave shares: this lane's dword written, the dword of
/// the lane 32 away read, in one block the host halves both run.
fn lds_admitted() -> Vec<u32> {
    program(
        &[
            V_LSHLREV_V2_2_V0,
            V_MBCNT_V1,
            V_MBCNT_V1_HI,
            DS_WRITE_V2_V1[0],
            DS_WRITE_V2_V1[1],
            S_WAITCNT_LGKM,
            V_XOR_V4_32_V0,
            V_LSHLREV_V4_2_V4,
            DS_READ_V3_V4[0],
            DS_READ_V3_V4[1],
            S_WAITCNT_LGKM,
        ],
        &[3],
    )
}

/// The same write and read inside one lane region.
fn lds_refused() -> Vec<u32> {
    program(
        &[
            V_LSHLREV_V2_2_V0,
            V_MBCNT_V1,
            V_MBCNT_V1_HI,
            V_XOR_V4_32_V0,
            V_LSHLREV_V4_2_V4,
        ]
        .into_iter()
        .chain(lane_region(
            32,
            &[
                DS_WRITE_V2_V1[0],
                DS_WRITE_V2_V1[1],
                S_WAITCNT_LGKM,
                DS_READ_V3_V4[0],
                DS_READ_V3_V4[1],
                S_WAITCNT_LGKM,
            ],
        ))
        .collect::<Vec<_>>(),
        &[3],
    )
}

/// Family 3, a whole-wave sum of the thread id, in the entry block.
fn reduction_admitted() -> Vec<u32> {
    program(
        &reduction_section(V_ADD_U32, 0x80, V_MOV_V3_V0),
        &[1],
    )
}

/// The same sum inside one lane region.
fn reduction_refused() -> Vec<u32> {
    program(
        &lane_region(32, &reduction_section(V_ADD_U32, 0x80, V_MOV_V3_V0)),
        &[1],
    )
}

/// Family 4, a first-lane read of a per-lane value: the lower half's first lane.
fn first_lane_admitted() -> Vec<u32> {
    program(
        &[
            V_MBCNT_V1,
            V_MBCNT_V1_HI,
            V_READFIRSTLANE_S12_V0,
            mov_from_s12(2),
        ],
        &[2],
    )
}

/// The same read inside one lane region. The lane count keeps the console
/// lanes needed (a first-lane read alone does not ask for them).
fn first_lane_refused() -> Vec<u32> {
    let mut body = vec![V_MBCNT_V1, V_MBCNT_V1_HI];
    body.extend(lane_region(32, &[V_READFIRSTLANE_S12_V0]));
    body.push(mov_from_s12(2));
    program(&body, &[2])
}

/// Family 5, a lane read of a constant console lane, in the entry block.
fn lane_read_admitted() -> Vec<u32> {
    program(
        &[
            V_READLANE_S12_V0_40[0],
            V_READLANE_S12_V0_40[1],
            mov_from_s12(1),
        ],
        &[1],
    )
}

/// Family 5, a lane read whose lane index differs per lane: the exchange carries one
/// value per half, not a 64-lane permutation.
fn lane_read_refused() -> Vec<u32> {
    program(
        &[
            V_MBCNT_V1,
            V_MBCNT_V1_HI,
            V_READLANE_S12_V0_V1[0],
            V_READLANE_S12_V0_V1[1],
            mov_from_s12(1),
        ],
        &[1],
    )
}

// ----- the harness --------------------------------------------------------

/// The five refusal words, as the console lowering publishes them.
const MASK_ACROSS: &str = "a lane mask read as data (wave64 on a 32-lane host)";
const LDS_ACROSS: &str =
    "LDS one console wave64 shares without barriers, on a host of 32-lane waves";
const REDUCTION_ACROSS: &str = "a wave reduction over both 32-lane halves (wave64 on a 32-lane host)";
const FIRST_ACROSS: &str =
    "a first-lane read of a value that may differ between 32-lane halves (wave64 on a 32-lane host)";
const LANE_READ_ACROSS: &str =
    "a lane read that may cross 32-lane halves (wave64 on a 32-lane host)";
const NO_STAGE: &str = "no group-shared memory left to pass values between 32-lane halves";

/// The staging buffer's name in the emitted module: two dwords per console
/// wave of the group.
const STAGE_NAME: &str = "half_stage";

/// A console compute program of `threads` threads declaring `lds_bytes` of
/// LDS, with a raw UAV at table dword 16.
fn native(words: &[u32], threads: u32, lds_bytes: u32) -> NativeProgram {
    let range = |kind, table_offset_dwords, dwords| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords,
        lower_bound: 0,
        stride: 0,
        dwords,
        user_data: 0,
        slot: 0,
    };
    NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 32,
        layout: vec![RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        used: vec![
            range(ResourceType::Srv, 0, 8),
            range(ResourceType::Srv, 8, 4),
            range(ResourceType::Uav, 16, 4),
        ],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 1 << 1 | lds_bytes.div_ceil(512) << 15,
            threads: [threads, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// An empty DXBC container: `emit` reads only signature parts, and a compute
/// shader has none.
fn empty_container() -> Vec<u8> {
    let mut out = Vec::with_capacity(32);
    out.extend_from_slice(b"DXBC");
    out.extend_from_slice(&[0; 16]);
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&32u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out
}

/// The program translated for a host whose waves are 32 lanes at most
/// (`host_wave32`), or the refusal.
fn translate(
    words: &[u32],
    threads: u32,
    lds_bytes: u32,
) -> Result<HostShader, ShaderError> {
    let native = native(words, threads, lds_bytes);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
    let raised = io::raise(&p, &native).expect("io::raise");
    let bytes = empty_container();
    let c = dxbc::Container::parse(&bytes).expect("empty container");
    emit::emit_with(
        &c,
        &native,
        &p,
        &st,
        &raised,
        &res,
        Options {
            host_wave32: true,
            ..Options::default()
        },
    )
}

/// The refusal word of a shape that must not translate.
fn refusal(shape: &str, words: &[u32], threads: u32, lds_bytes: u32) -> String {
    match translate(words, threads, lds_bytes) {
        Ok(_) => panic!("{shape}: a divergent shape translated"),
        Err(ShaderError::Unsupported { what, .. }) => what.to_string(),
        Err(e) => panic!("{shape}: expected a lowering refusal, got {e}"),
    }
}

/// The 6-bit units LLVM's `vbr` writes `v` as: five bits and a continuation
/// bit, little end first.
fn vbr6(mut v: u64) -> Vec<u8> {
    let mut out = Vec::new();
    while v >= 32 {
        out.push((v & 31) as u8 | 32);
        v >>= 5;
    }
    out.push(v as u8);
    out
}

/// The bits of a global's name in the module's value symbol table: each byte
/// as `vbr`-6 units, each unit little end first.
fn name_bits(name: &str) -> Vec<bool> {
    let mut bits = Vec::new();
    for b in name.bytes() {
        for unit in vbr6(u64::from(b)) {
            bits.extend((0..6).map(|k| unit >> k & 1 == 1));
        }
    }
    bits
}

/// Whether the emitted bitcode holds `bits` anywhere. A block's records pack
/// their operands into one LSB-first bit stream (`bitcode::Writer`), so a
/// name's units are contiguous there even though each 6-bit unit is packed
/// across byte boundaries.
fn holds_bits(dxil: &[u8], bits: &[bool]) -> bool {
    let stream: Vec<bool> = dxil
        .iter()
        .flat_map(|b| (0..8).map(move |k| (b >> k) & 1 == 1))
        .collect();
    stream.windows(bits.len()).any(|w| w == bits)
}

/// Whether the emitted module holds the staging buffer's name (a global's
/// name is in its value symbol table).
fn names(dxil: &[u8], name: &str) -> bool {
    holds_bits(dxil, &name_bits(name))
}

// ----- the table ----------------------------------------------------------

/// Each family: the admitted shape translates for a 32-lane host, declares
/// the staging buffer and a DXIL part; the divergent shape keeps its word.
#[test]
fn the_five_families_translate_or_keep_their_word() {
    struct Family {
        name: &'static str,
        admitted: Vec<u32>,
        refused: Vec<u32>,
        word: &'static str,
        threads: u32,
        lds_bytes: u32,
        staged: bool,
    }
    let families = vec![
        Family {
            name: "lane mask read as data",
            admitted: mask_admitted(),
            refused: mask_refused(),
            word: MASK_ACROSS,
            threads: 64,
            lds_bytes: 0,
            staged: true,
        },
        Family {
            name: "LDS one console wave",
            admitted: lds_admitted(),
            refused: lds_refused(),
            word: LDS_ACROSS,
            threads: 64,
            lds_bytes: 512,
            staged: false,
        },
        Family {
            name: "whole-wave reduction",
            admitted: reduction_admitted(),
            refused: reduction_refused(),
            word: REDUCTION_ACROSS,
            threads: 64,
            lds_bytes: 0,
            staged: true,
        },
        Family {
            name: "first-lane read",
            admitted: first_lane_admitted(),
            refused: first_lane_refused(),
            word: FIRST_ACROSS,
            threads: 64,
            lds_bytes: 0,
            staged: true,
        },
        Family {
            name: "lane read",
            admitted: lane_read_admitted(),
            refused: lane_read_refused(),
            word: LANE_READ_ACROSS,
            threads: 64,
            lds_bytes: 0,
            staged: true,
        },
    ];
    for f in families {
        let host = translate(&f.admitted, f.threads, f.lds_bytes)
            .unwrap_or_else(|e| panic!("{}: refused ({e})", f.name));
        assert!(
            host.dxil.windows(4).any(|w| w == b"DXIL"),
            "{}: no DXIL part",
            f.name
        );
        if f.staged {
            assert!(
                names(&host.dxil, STAGE_NAME),
                "{}: the staging buffer is not in the module",
                f.name
            );
        }
        assert_eq!(
            refusal(f.name, &f.refused, f.threads, f.lds_bytes),
            f.word,
            "{}: the divergent shape's word",
            f.name
        );
    }
}

/// A mask read in a loop whose count differs between console waves keeps its
/// word: no barrier can meet there.
#[test]
fn a_mask_read_inside_a_per_wave_loop_keeps_its_word() {
    assert_eq!(
        refusal("mask in a per-wave loop", &mask_in_a_per_wave_loop(), 128, 0),
        MASK_ACROSS
    );
}

/// A program that never crosses the halves allocates no staging, so the
/// buffer's name is absent: the staging is emitted only where it is used.
#[test]
fn a_program_that_reads_within_its_half_allocates_no_staging() {
    // A lane mask that is a literal: one value in every lane, no ballot.
    let literal_mask = program(
        &[
            0xBE94_04C4, // s_mov_b64 s[20:21], -4
            0xBE8C_1014, // s_bcnt1_i32_b64 s12, s[20:21]
            mov_from_s12(1),
        ],
        &[1],
    );
    let host = translate(&literal_mask, 64, 0).expect("a literal mask translates");
    assert!(
        !names(&host.dxil, STAGE_NAME),
        "a literal mask needs no exchange, so no staging"
    );
}

/// The staging budget, at the emitter's boundary: two dwords (8 bytes) per
/// console wave, counted beside the program's own LDS against the 32 KiB of
/// threadgroup memory a pipeline may declare.
#[test]
fn the_staging_bound_is_the_threadgroup_budget() {
    // A group of 128 threads is two console waves: 4 staging dwords (16
    // bytes). 32,256 bytes of LDS (63 blocks of 512) leaves room; all 32,768
    // does not.
    let host = translate(&reduction_admitted(), 128, 32_256).expect("32,256 bytes of LDS fit");
    assert!(names(&host.dxil, STAGE_NAME));
    assert_eq!(
        refusal("reduction, 128 threads", &reduction_admitted(), 128, 32_768),
        NO_STAGE
    );

    // A group of 64 threads is one console wave: 2 staging dwords (8 bytes).
    assert_eq!(
        refusal("reduction, 64 threads", &reduction_admitted(), 64, 32_768),
        NO_STAGE
    );
    let host = translate(&reduction_admitted(), 64, 32_256).expect("32,256 bytes of LDS fit");
    assert!(names(&host.dxil, STAGE_NAME));

    // Each console wave of the group adds its 8 bytes: 1,024 threads stage
    // 128 bytes, so 32,256 bytes of LDS still fit and 32,768 do not.
    let host = translate(&reduction_admitted(), 1024, 32_256).expect("32,256 bytes of LDS fit");
    assert!(names(&host.dxil, STAGE_NAME));
    assert_eq!(
        refusal("reduction, 1,024 threads", &reduction_admitted(), 1024, 32_768),
        NO_STAGE
    );
}
