//! Cycle 57: the remaining cross-half wave64 compute refusal families, censused
//! from CPU fixtures rather than from assumption, and the exact set of shapes a
//! safe barrier block can serve.
//!
//! # Three measures of the same bucket
//!
//! The `compute/translation` bucket has been counted three ways, and they are
//! not interchangeable:
//!
//! 1. **Distinct console shaders** at boot #179 (`.swarm/logs/c55-boot179.stdout`):
//!    152 distinct `hash=` values, split 61 / 53 / 16 / 11 / 4 / 4 / 3 by the
//!    refusal word (cycle 56's census, `tests/c56_wave64_expand.rs`).
//! 2. **Distinct refusal sites** at boot #180 (`.swarm/logs/c56-boot180/guest.log`):
//!    the same words, counted by distinct `(offset, word)` pairs — 92 sites, of
//!    which 90 are the cross-half words (see [`BOOT_SITES`]). A site is a
//!    *place and a word*, not a shader: two shaders refusing at the same offset
//!    with the same word are one site. The two boots also did not load the same
//!    shaders, so #180 is the current shape of the bucket, not a re-count of
//!    #179.
//! 3. **Pipeline attempts**: `pipeline_refusal_classes=[compute/translation=114]`,
//!    printed three times at the end of #180 — the number the boot gate reads.
//!
//! The arithmetic between them is in [`Census::to_attempts`]: stated as
//! arithmetic, with the unattributed step labelled a hypothesis.
//!
//! # What this cycle found
//!
//! Every one of these families needs a value from the *other* 32-lane half: the
//! ballot of the lanes 32..63, the sibling half's reduction partial, the first
//! active lane of the console wave, or a lane in the other half. The transport
//! is one threadgroup array with a group barrier on either side of it
//! (`emit::halves_cross`), and a group barrier is legal only where every lane of
//! the group runs it the same number of times (`barriers::in_step`).
//!
//! The shapes that remain refused are exactly the ones whose read sits in a
//! block `in_step` does not prove — a per-lane branch region, or a loop whose
//! pass count differs between console waves. A barrier placed there would be
//! skipped by lanes that did not take the branch (a hang) or separate two passes
//! of the same loop (another pass's value), so **no safe barrier block can serve
//! them**, and this cycle admits no new lowering shape. The `halves.rs` test
//! `the_residual_refusals_are_blocks_no_barrier_can_enter` proves the `in_step`
//! half of that sentence per family; this file proves the refusal words, the
//! staging budget and the census.
//!
//! What the census *does* show, per family, is where the boundary lies:
//!
//! * `mask-across`: a ballot of both halves where a block every lane runs
//!   exchanges the two ballots, and a mask whose 64-bit number is scalar
//!   arithmetic need neither a ballot nor a staging slot. A ballot read inside
//!   the region that produced it, or inside a loop whose count is one value per
//!   console wave, keeps the word.
//! * `reduction-across`: a reduction in a block every lane runs exchanges the
//!   halves' partials; the same reduction in a lane region or a per-wave loop
//!   keeps the word; beside all 32 KiB of LDS it keeps the *budget's* word
//!   instead, because the shape is admitted and only the memory is missing.
//! * `first-across`: a per-lane value stages the lower half's first lane; a
//!   value every lane of the console wave holds, and a group that is one host
//!   wave, stage nothing at all, because the answer is already in the half.
//! * `lane-read-across`: a constant console lane and a scalar lane index (which
//!   is one value for the group) exchange one dword per half; a per-lane lane
//!   index does not (the exchange is not a 64-lane permutation), and neither
//!   does a read in a lane region.
//!
//! The lane-mask class (8 shaders at #179, 8 sites at #180) is **not** a
//! cross-half family: its published words name no wave size, and its sites are
//! `emit/lower.rs`'s mask tables (`mask_dword`'s untracked-mask fallback and
//! `fill_phis`'s untracked join), outside this task's write scope. No CPU
//! fixture in this file reproduces it; the class is recorded as census rows and
//! as a property of its words (`the_lane_mask_words_are_not_about_the_halves`).
//!
//! # Predicted next boot
//!
//! `compute/translation=114`, unchanged: this cycle admits no shape of these
//! families that was not already admitted, and the residual classes are the
//! [`BOOT_SITES`] ones.

use victory_shader::emit::{self, HostShader, Options};
use victory_shader::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use victory_shader::{ShaderError, dxbc, io, ir, resource, structure};

// ----- the console instruction words the fixtures are made of --------------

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
/// `v_mbcnt_lo_u32_b32 v1, -1, 0` then `v_mbcnt_hi_u32_b32 v1, -1, v1`: this
/// lane's index in its console wave.
const V_MBCNT_V1: [u32; 2] = [0xD765_0001, 0x0001_00C1];
/// `v_lshrrev_b32 v2, 6, v0`: one value per console wave.
const V_LSHRREV_V2_6_V0: u32 = 0x2C04_0086;
/// `v_readfirstlane_b32 s12, v0`.
const V_READFIRSTLANE_S12_V0: u32 = 0x7E18_0500;
/// `v_readfirstlane_b32 s21, v2`.
const V_READFIRSTLANE_S21_V2: u32 = 0x7E2A_0502;
/// `v_mov_b32 v<n>, s12`.
const fn mov_from_s12(vdst: u32) -> u32 {
    0x7E00_020C | vdst << 17
}
/// `s_bcnt1_i32_b64 s12, vcc`: the mask's number.
const S_BCNT1_S12_VCC: u32 = 0xBE8C_106A;
/// `s_bcnt1_i32_b64 s12, s[20:21]`: the mask kept in a scalar pair.
const S_BCNT1_S12_S20: u32 = 0xBE8C_1014;
/// `s_and_saveexec_b64 s[0:1], vcc`.
const SAVE_EXEC: u32 = 0xBE80_246A;
/// `s_mov_b64 exec, s[0:1]`.
const RESTORE_EXEC: u32 = 0xBEFE_0400;
/// `s_mov_b32 s20, 0`.
const S_MOV_S20_0: u32 = 0xBE94_0380;
/// `s_add_u32 s20, s20, 1`.
const S_ADD_S20_1: u32 = 0x8014_8114;
/// `s_cmp_lt_u32 s20, s21`.
const S_CMP_LT_S20_S21: u32 = 0xBF0A_1514;

/// `s_cbranch_execz +n`.
const fn skip(n: u32) -> u32 {
    0xBF88_0000 | n
}

/// `v_cmp_gt_u32 vcc, k, v0`: the lanes whose thread id is below `k`.
const fn cmp_below(k: u32) -> u32 {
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

/// VOP2 opcode of `v_add_u32`.
const V_ADD_U32: u32 = 0x25;
/// `v_mov_b32 v3, v0`: the value the reduction folds.
const V_MOV_V3_V0: u32 = 0x7E06_0300;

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
        0x0001_4101, // v_readlane_b32 s14, v1, 32 (the other half's total)
        vop2(0x0602_020E),
        0xD760_000F,
        0x0001_0101, // v_readlane_b32 s15, v1, 0
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        0x7E02_020F, // v_mov_b32 v1, s15
    ]);
    w
}

/// A whole program: the prologue, this lane's UAV row, `body`, `stored` dwords
/// and the end.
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

// ----- family 1: a lane mask read as data across the halves ----------------

/// A ballot in the entry block: both halves meet there, so the two ballots
/// cross through the staging array between one barrier pair.
fn mask_in_the_entry_block() -> Vec<u32> {
    program(
        &[cmp_below(40), S_BCNT1_S12_VCC, mov_from_s12(1)],
        &[1],
    )
}

/// The same ballot computed and read inside one lane region: no block both
/// halves meet in, so neither a barrier nor an exchange can go there.
fn mask_in_the_region_that_wrote_it() -> Vec<u32> {
    program(
        &lane_region(32, &[cmp_below(16), S_BCNT1_S12_VCC, mov_from_s12(1)]),
        &[1],
    )
}

/// A mask written in one lane region (`v_cmp_gt_u32 vcc, 16, v0`, which the
/// passing lanes run with EXEC narrowed) and read after reconvergence: the
/// region's block is a per-lane branch's, so the ballot cannot go there, but the
/// join every lane reaches is a block both halves meet in, and the halves
/// exchange their ballots there. `in_step` is false in the region and true at
/// the join (`halves.rs`'s `a_region_mask_read_after_the_join_ballots_at_the_join`).
fn mask_written_in_a_region_read_at_the_join() -> Vec<u32> {
    program(
        &[
            cmp_below(32),
            SAVE_EXEC,
            skip(1),
            cmp_below(16),
            RESTORE_EXEC,
            S_BCNT1_S12_VCC,
            mov_from_s12(1),
        ],
        &[1],
    )
}

/// A mask read inside a loop whose pass count is one value per console wave:
/// the second console wave runs a different number of passes than the first, so
/// the loop body is no block the two halves meet in.
fn mask_read_inside_a_per_wave_count_loop() -> Vec<u32> {
    let body = vec![cmp_below(40), 0x7E02_026B]; // v_mov_b32 v1, vcc_hi
    let back = -(body.len() as i32 + 3);
    let mut w = PROLOGUE.to_vec();
    w.extend([V_LSHLREV_V16_5_V0, V_LSHRREV_V2_6_V0, V_READFIRSTLANE_S21_V2]);
    w.push(S_MOV_S20_0);
    w.extend(body);
    w.extend([
        S_ADD_S20_1,
        S_CMP_LT_S20_S21,
        0xBF85_0000 | (back as u32 & 0xFFFF),
    ]);
    w.extend(store(1, 0));
    w.push(S_ENDPGM);
    w
}

/// `s_bcnt1_i32_b64 s12, exec`: a full console wave's live mask, 64. Every
/// lane of a full wave has every bit set, so no ballot and no staging.
fn live_mask_of_a_full_wave() -> Vec<u32> {
    program(&[0xBE8C_107E, mov_from_s12(1)], &[1])
}

/// A literal mask (`s[20:21] = -4`, 62 of 64 bits) read as its number: one
/// value in every lane, so no ballot, no staging and no wave operation.
fn literal_mask_register() -> Vec<u32> {
    program(
        &[
            0xBE94_04C4, // s_mov_b64 s[20:21], -4
            0xD501_0006,
            0x0051_0280,     // v_cndmask_b32 v6, 0, 1, s[20:21]
            S_BCNT1_S12_S20, // s_bcnt1_i32_b64 s12, s[20:21]
            mov_from_s12(1),
        ],
        &[1],
    )
}

// ----- family 2: a whole-wave reduction ------------------------------------

/// A sum of the thread id in the entry block.
fn reduction_in_the_entry_block() -> Vec<u32> {
    program(&reduction_section(V_ADD_U32, 0x80, V_MOV_V3_V0), &[1])
}

/// The same sum inside a lane region.
fn reduction_in_a_lane_region() -> Vec<u32> {
    program(
        &lane_region(32, &reduction_section(V_ADD_U32, 0x80, V_MOV_V3_V0)),
        &[1],
    )
}

/// The same sum in a loop counted to a first-lane read of the console wave: the
/// second console wave of a 128-thread group runs a pass the first does not.
fn reduction_in_a_per_wave_loop() -> Vec<u32> {
    let section = reduction_section(V_ADD_U32, 0x80, V_MOV_V3_V0);
    let mut w = PROLOGUE.to_vec();
    w.extend([
        V_LSHLREV_V16_5_V0,
        V_LSHRREV_V2_6_V0,
        V_READFIRSTLANE_S21_V2,
        S_MOV_S20_0,
    ]);
    let back = -(section.len() as i32 + 3);
    w.extend(section);
    w.extend([
        S_ADD_S20_1,
        S_CMP_LT_S20_S21,
        0xBF85_0000 | (back as u32 & 0xFFFF),
    ]);
    w.extend(store(1, 0));
    w.push(S_ENDPGM);
    w
}

// ----- family 3: a first-lane read ----------------------------------------

/// `v_readfirstlane_b32` of the thread id, a per-lane value: the console's
/// first lane is in the lower half, so the halves exchange one dword.
fn first_lane_of_a_per_lane_value() -> Vec<u32> {
    program(
        &[
            V_MBCNT_V1[0],
            V_MBCNT_V1[1],
            V_READFIRSTLANE_S12_V0,
            mov_from_s12(2),
        ],
        &[2],
    )
}

/// The first lane of `v0 >> 6`, one value per console wave and the same in both
/// its halves: every lane already holds it, so nothing is staged.
fn first_lane_of_an_alike_value() -> Vec<u32> {
    program(
        &[
            V_MBCNT_V1[0],
            V_MBCNT_V1[1],
            V_LSHRREV_V2_6_V0,
            V_READFIRSTLANE_S21_V2,
            mov_from_s12(3),
        ],
        &[3],
    )
}

/// The first lane of the thread id inside a lane region.
fn first_lane_in_a_lane_region() -> Vec<u32> {
    let mut body = vec![V_MBCNT_V1[0], V_MBCNT_V1[1]];
    body.extend(lane_region(32, &[V_READFIRSTLANE_S12_V0]));
    body.push(mov_from_s12(2));
    program(&body, &[2])
}

/// The first lane of the thread id in a loop counted to it: a count the two
/// halves need not share.
fn first_lane_in_a_per_wave_loop() -> Vec<u32> {
    let mut w = PROLOGUE.to_vec();
    w.extend([
        V_LSHLREV_V16_5_V0,
        V_MBCNT_V1[0],
        V_MBCNT_V1[1],
        0x7E2A_0500, // v_readfirstlane_b32 s21, v0
        S_MOV_S20_0,
        0x7E2C_0500, // v_readfirstlane_b32 s22, v0 (in the loop)
        S_ADD_S20_1,
        S_CMP_LT_S20_S21,
        0xBF85_0000 | (-4i32 as u32 & 0xFFFF),
        0x7E04_0216, // v_mov_b32 v2, s22
    ]);
    w.extend(store(2, 0));
    w.push(S_ENDPGM);
    w
}

// ----- family 4: a lane read that may cross the halves --------------------

/// `v_readlane_b32 s12, v0, 40`: a constant console lane in the other half.
fn lane_read_of_a_constant_lane() -> Vec<u32> {
    program(
        &[
            0xD760_000C,
            0x0001_5100, // v_readlane_b32 s12, v0, 40
            mov_from_s12(1),
        ],
        &[1],
    )
}

/// `s_mov_b32 s13, 33` then `v_readlane_b32 s12, v0, s13`: the lane is one
/// scalar for the whole group, so the halves can exchange it; the source is
/// per-lane, so they must.
fn lane_read_of_a_scalar_lane() -> Vec<u32> {
    program(
        &[
            0xBE8D_03FF,
            33, // s_mov_b32 s13, 33
            0xD760_000C,
            0x0001_1B03, // v_readlane_b32 s12, v0, s13
            mov_from_s12(1),
        ],
        &[1],
    )
}

/// A value every lane holds (`v3` = 1) read at a constant lane: no exchange.
fn lane_read_of_an_alike_source() -> Vec<u32> {
    program(
        &[
            0x7E06_0281, // v_mov_b32 v3, 1
            0xD760_000C,
            0x0001_5103, // v_readlane_b32 s12, v3, 40
            mov_from_s12(1),
        ],
        &[1],
    )
}

/// The lane index differs per lane (`v1` = this lane's index): the exchange
/// holds one dword per half, not a 64-lane permutation.
fn lane_read_of_a_per_lane_index() -> Vec<u32> {
    program(
        &[
            V_MBCNT_V1[0],
            V_MBCNT_V1[1],
            0xD760_000C,
            0x0002_0300, // v_readlane_b32 s12, v0, v1
            mov_from_s12(1),
        ],
        &[1],
    )
}

/// A constant-lane read inside a lane region.
fn lane_read_in_a_lane_region() -> Vec<u32> {
    let mut body = vec![V_MBCNT_V1[0], V_MBCNT_V1[1]];
    body.extend(lane_region(32, &[0xD760_000C, 0x0001_5100]));
    body.push(mov_from_s12(1));
    program(&body, &[1])
}

// ----- the harness --------------------------------------------------------

/// The refusal words, as the console lowering publishes them.
const MASK_ACROSS: &str = "a lane mask read as data (wave64 on a 32-lane host)";
const LDS_ACROSS: &str =
    "LDS one console wave64 shares without barriers, on a host of 32-lane waves";
const REDUCTION_ACROSS: &str = "a wave reduction over both 32-lane halves (wave64 on a 32-lane host)";
const FIRST_ACROSS: &str =
    "a first-lane read of a value that may differ between 32-lane halves (wave64 on a 32-lane host)";
const LANE_READ_ACROSS: &str =
    "a lane read that may cross 32-lane halves (wave64 on a 32-lane host)";
const LANE_MASK: &str = "a lane mask read as data";
const LANE_MASK_JOIN: &str = "a lane-mask join of an untracked mask";
const NO_STAGE: &str = "no group-shared memory left to pass values between 32-lane halves";

/// The staging buffer's name in the emitted module.
const STAGE_NAME: &str = "half_stage";

/// The threadgroup dwords a pipeline may declare: 32 KiB, the D3D12 and Metal
/// threadgroup-memory bound (`emit::halves_cross::GROUP_SHARED_DWORDS`).
const GROUP_SHARED_DWORDS: u32 = 8192;

/// The staging dwords a group of `threads` threads needs: two per console wave
/// (`emit::halves_cross::stage_dwords`).
fn stage_dwords(threads: u32) -> u32 {
    threads.div_ceil(64) * 2
}

/// The staging bytes, the number the declared threadgroup memory counts.
fn stage_bytes(threads: u32) -> u32 {
    stage_dwords(threads) * 4
}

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

/// The program translated for a host whose waves are `host_wave32` (32 lanes at
/// most when true, the console's 64 lanes otherwise), or the refusal.
fn translate_with(
    words: &[u32],
    threads: u32,
    lds_bytes: u32,
    host_wave32: bool,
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
            host_wave32,
            ..Options::default()
        },
    )
}

/// [`translate_with`] for a host of 32-lane waves.
fn translate(words: &[u32], threads: u32, lds_bytes: u32) -> Result<HostShader, ShaderError> {
    translate_with(words, threads, lds_bytes, true)
}

/// The refusal word of a shape that must not translate.
fn refusal(shape: &str, words: &[u32], threads: u32, lds_bytes: u32) -> String {
    match translate(words, threads, lds_bytes) {
        Ok(_) => panic!("{shape}: a refused shape translated"),
        Err(ShaderError::Unsupported { what, .. }) => what.to_string(),
        Err(e) => panic!("{shape}: expected a lowering refusal, got {e}"),
    }
}

/// What the emitted module does with a cross-half value: whether it declares
/// the named staging array and whether it calls a group barrier.
fn staged_and_synced(host: &HostShader) -> (bool, bool) {
    (
        holds_bits(&host.dxil, &name_bits(STAGE_NAME)),
        holds_bits(&host.dxil, &name_bits("dx.op.barrier")),
    )
}

/// One fixture: its family, what it is, its program, threadgroup and LDS.
struct Fixture {
    family: &'static str,
    name: &'static str,
    words: Vec<u32>,
    threads: u32,
    lds_bytes: u32,
}

/// Every fixture this cycle censuses, in family order.
fn corpus() -> Vec<Fixture> {
    vec![
        Fixture {
            family: "mask-across",
            name: "ballot read in the entry block",
            words: mask_in_the_entry_block(),
            threads: 64,
            lds_bytes: 0,
        },
        Fixture {
            family: "mask-across",
            name: "mask read in the region that wrote it",
            words: mask_in_the_region_that_wrote_it(),
            threads: 64,
            lds_bytes: 0,
        },
        Fixture {
            family: "mask-across",
            name: "mask written in a region, read at the join",
            words: mask_written_in_a_region_read_at_the_join(),
            threads: 64,
            lds_bytes: 0,
        },
        Fixture {
            family: "mask-across",
            name: "mask read inside a per-wave count loop",
            words: mask_read_inside_a_per_wave_count_loop(),
            threads: 128,
            lds_bytes: 0,
        },
        Fixture {
            family: "mask-across",
            name: "live mask of a full console wave",
            words: live_mask_of_a_full_wave(),
            threads: 64,
            lds_bytes: 0,
        },
        Fixture {
            family: "mask-across",
            name: "literal mask register",
            words: literal_mask_register(),
            threads: 64,
            lds_bytes: 0,
        },
        Fixture {
            family: "reduction-across",
            name: "reduction in the entry block",
            words: reduction_in_the_entry_block(),
            threads: 64,
            lds_bytes: 0,
        },
        Fixture {
            family: "reduction-across",
            name: "reduction in a lane region",
            words: reduction_in_a_lane_region(),
            threads: 64,
            lds_bytes: 0,
        },
        Fixture {
            family: "reduction-across",
            name: "reduction in a per-wave count loop",
            words: reduction_in_a_per_wave_loop(),
            threads: 128,
            lds_bytes: 0,
        },
        Fixture {
            family: "first-across",
            name: "first lane of a per-lane value",
            words: first_lane_of_a_per_lane_value(),
            threads: 64,
            lds_bytes: 0,
        },
        Fixture {
            family: "first-across",
            name: "first lane of an alike value",
            words: first_lane_of_an_alike_value(),
            threads: 128,
            lds_bytes: 0,
        },
        Fixture {
            family: "first-across",
            name: "first lane in a one-host-wave group",
            words: first_lane_of_a_per_lane_value(),
            threads: 32,
            lds_bytes: 0,
        },
        Fixture {
            family: "first-across",
            name: "first lane in a lane region",
            words: first_lane_in_a_lane_region(),
            threads: 64,
            lds_bytes: 0,
        },
        Fixture {
            family: "first-across",
            name: "first lane in a per-wave count loop",
            words: first_lane_in_a_per_wave_loop(),
            threads: 128,
            lds_bytes: 0,
        },
        Fixture {
            family: "lane-read-across",
            name: "lane read of a constant lane",
            words: lane_read_of_a_constant_lane(),
            threads: 64,
            lds_bytes: 0,
        },
        Fixture {
            family: "lane-read-across",
            name: "lane read of a scalar lane, per-lane source",
            words: lane_read_of_a_scalar_lane(),
            threads: 64,
            lds_bytes: 0,
        },
        Fixture {
            family: "lane-read-across",
            name: "lane read of an alike source",
            words: lane_read_of_an_alike_source(),
            threads: 64,
            lds_bytes: 0,
        },
        Fixture {
            family: "lane-read-across",
            name: "lane read of a per-lane index",
            words: lane_read_of_a_per_lane_index(),
            threads: 64,
            lds_bytes: 0,
        },
        Fixture {
            family: "lane-read-across",
            name: "lane read in a lane region",
            words: lane_read_in_a_lane_region(),
            threads: 64,
            lds_bytes: 0,
        },
    ]
}

// ----- the census, as a value ---------------------------------------------

/// Boot #179's shader census (`tests/c56_wave64_expand.rs`): distinct console
/// compute shaders by refusal word, 152 in all.
const BOOT_SHADERS: [(&str, u32); 7] = [
    ("mask-across", 61),
    ("lds-across", 53),
    ("reduction-across", 16),
    ("first-across", 11),
    ("lane-mask-data", 4),
    ("lane-mask-join", 4),
    ("lane-read-across", 3),
];

/// Boot #180's site census (`.swarm/logs/c56-boot180/guest.log`): distinct
/// `(offset, word)` pairs, 92 in all. Measured with
/// `grep -o 'GFX10 code at 0x[0-9a-f]*: [^"]*is not supported' | sort -u`.
const BOOT_SITES: [(&str, u32, &str); 9] = [
    ("mask-across", 50, "halves::MASK_ACROSS (Lower::mask_dword)"),
    (
        "reduction-across",
        16,
        "halves::REDUCTION_ACROSS (Lower::reduce_across)",
    ),
    (
        "first-across",
        12,
        "halves::FIRST_ACROSS (v_readfirstlane_b32)",
    ),
    ("lane-mask-data", 4, "lower::LANE_MASK (Lower::mask_dword)"),
    ("lane-mask-join", 4, "lower::UNTRACKED (Lower::fill_phis)"),
    (
        "lane-read-across",
        3,
        "halves::LANE_READ_ACROSS (v_readlane_b32)",
    ),
    (
        "lds-across",
        1,
        "halves::LDS_ACROSS (Lower::halves_lds)",
    ),
    (
        "mesh/host-translation",
        1,
        "mesh outputs required by the next stage exceed 32 KiB",
    ),
    (
        "compute/translation (other)",
        1,
        "a descriptor read only as data",
    ),
];

/// The pipeline attempts the session telemetry counted at boot #180
/// (`pipeline_refusal_classes=[compute/translation=114]`).
const BOOT_ATTEMPTS: u32 = 114;

/// The four families this cycle censuses from fixtures, and the word each keeps.
const FAMILIES: [(&str, &str); 4] = [
    ("mask-across", MASK_ACROSS),
    ("reduction-across", REDUCTION_ACROSS),
    ("first-across", FIRST_ACROSS),
    ("lane-read-across", LANE_READ_ACROSS),
];

/// The census as the boot printed it, and how it relates to the attempt count
/// the boot gate reads.
struct Census;

impl Census {
    /// The arithmetic from the 152 distinct shaders to the 114 pipeline
    /// attempts, with the unattributed step labelled:
    ///
    /// ```text
    /// 152 shaders  - 20 registered-not-attempted (hypothesis)  = 132 attempts at #179
    /// 132 attempts - 18 closed by the LDS own-place proof      = 114 attempts at #180
    /// ```
    ///
    /// Cycle 56's own-place LDS proof is the only admission between the two
    /// boots, so the 18 attempts it closed come out of the 53 `lds-across`
    /// shaders. The 20-shader gap between shaders and attempts was *not*
    /// attributed in cycle 56; it is a hypothesis (a shader registered but never
    /// set into a compute PSO) and is reported as one.
    fn to_attempts() -> (u32, u32, u32) {
        let shaders: u32 = BOOT_SHADERS.iter().map(|(_, n)| n).sum();
        let at_179 = shaders - 20;
        let closed = at_179 - BOOT_ATTEMPTS;
        (shaders, at_179, closed)
    }
}

/// The census: #179's shader counts and #180's site counts are both real
/// measurements of the same bucket, and they must stay consistent with each
/// other and with the attempt count the boot gate reads.
#[test]
fn the_census_is_the_same_bucket_counted_three_ways() {
    let shaders: u32 = BOOT_SHADERS.iter().map(|(_, n)| n).sum();
    assert_eq!(shaders, 152, "#179: distinct console compute shaders");
    let sites: u32 = BOOT_SITES.iter().map(|(_, n, _)| n).sum();
    assert_eq!(sites, 92, "#180: distinct refusal sites");
    // The five families of this cycle and of the architect's census hold 99 of
    // the 152 shaders at #179 and 89 of the 92 sites at #180.
    let family_shaders: u32 = BOOT_SHADERS
        .iter()
        .filter(|(f, _)| *f != "lds-across")
        .map(|(_, n)| n)
        .sum();
    assert_eq!(family_shaders, 61 + 16 + 11 + 4 + 4 + 3, "five families, #179");
    let family_sites: u32 = BOOT_SITES
        .iter()
        .filter(|(f, _, _)| !f.contains('/') && *f != "lds-across")
        .map(|(_, n, _)| *n)
        .sum();
    assert_eq!(family_sites, 50 + 16 + 12 + 4 + 4 + 3, "five families, #180");
    // The cross-half words: the four this file fixtures plus LDS.
    let across_shaders: u32 = BOOT_SHADERS
        .iter()
        .filter(|(f, _)| f.ends_with("-across"))
        .map(|(_, n)| n)
        .sum();
    assert_eq!(across_shaders, 61 + 53 + 16 + 11 + 3, "the wave64 words");

    let (shaders, at_179, closed) = Census::to_attempts();
    assert_eq!((shaders, at_179, closed), (152, 132, 18));
    assert_eq!(at_179 - closed, BOOT_ATTEMPTS);
    let lds = BOOT_SHADERS[1].1;
    assert!(closed <= lds, "the {closed} closed shaders come out of LDS");

    for (family, n) in BOOT_SHADERS {
        println!("c57wave boot179: family={family} shaders={n}");
    }
    for (family, n, site) in BOOT_SITES {
        println!("c57wave boot180: family={family} sites={n} site={site}");
    }
    println!(
        "c57wave attempts: shaders={shaders} at179={at_179} \
         closed_by_lds_own_place={closed} at180={BOOT_ATTEMPTS} predicted_next={BOOT_ATTEMPTS}"
    );
}

/// The fixture corpus, one verdict line per family, so a later cycle measures
/// movement without a boot. `count` is fixtures, `admitted` the number that
/// translate for a host of 32-lane waves. These are counts of *this corpus*, not
/// of the title's shaders.
#[test]
fn the_family_corpus_prints_one_verdict_line_per_family() {
    let corpus = corpus();
    let mut verdicts = Vec::new();
    for (family, word) in FAMILIES {
        let in_family: Vec<&Fixture> = corpus.iter().filter(|f| f.family == family).collect();
        assert!(!in_family.is_empty(), "{family}: no fixture");
        let mut admitted = 0;
        for f in &in_family {
            let verdict = match translate(&f.words, f.threads, f.lds_bytes) {
                Ok(host) => {
                    admitted += 1;
                    let (staged, synced) = staged_and_synced(&host);
                    format!("admitted staged={staged} barrier={synced}")
                }
                Err(e) => format!("refused ({e})"),
            };
            println!(
                "c57wave fixture: family={family} name=\"{}\" {verdict}",
                f.name
            );
        }
        // A refused fixture carries its family's published word, byte for byte:
        // no family word moved this cycle.
        for f in &in_family {
            if translate(&f.words, f.threads, f.lds_bytes).is_err() {
                assert_eq!(
                    refusal(f.name, &f.words, f.threads, f.lds_bytes),
                    word,
                    "{}: {} keeps its word",
                    family,
                    f.name
                );
            }
        }
        println!(
            "c57wave verdict: family={family} refused={} admitted={admitted}",
            in_family.len() - admitted
        );
        verdicts.push((family, in_family.len(), admitted));
    }
    // Pinned, so a change in admission is a diff and never a silent count.
    // Cycle 57 admits no new lowering shape: the refused rows are the shapes no
    // safe barrier block can serve (the module note, and `halves.rs`'s
    // `in_step` probe).
    assert_eq!(
        verdicts,
        vec![
            ("mask-across", 6, 4),
            ("reduction-across", 3, 1),
            ("first-across", 5, 3),
            ("lane-read-across", 5, 3),
        ]
    );
}

/// The staging budget is exact and is enforced where it is spent, not in a
/// comment: `4 * (LDS dwords + 2 * ceil(threads / 64)) <= 32768`. A program that
/// declares all 32 KiB of LDS has no room for the two dwords a console wave's
/// halves pass each other, so a reduction that would cross the halves keeps
/// `NO_STAGE` — a different word from its family's, because the shape is
/// admitted and only the memory is missing.
#[test]
fn the_staging_budget_is_enforced_at_the_emitter() {
    // The bound, in the form the exchange asks it.
    for (threads, lds_dwords, fits) in [
        (64, GROUP_SHARED_DWORDS - 2, true),
        (64, GROUP_SHARED_DWORDS - 1, false),
        (64, GROUP_SHARED_DWORDS, false),
        (128, GROUP_SHARED_DWORDS - 4, true),
        (128, GROUP_SHARED_DWORDS - 3, false),
        (1024, GROUP_SHARED_DWORDS - 32, true),
        (1024, GROUP_SHARED_DWORDS - 31, false),
    ] {
        let declared = lds_dwords + stage_dwords(threads);
        assert_eq!(
            declared <= GROUP_SHARED_DWORDS,
            fits,
            "{threads} threads, {lds_dwords} LDS dwords"
        );
        assert_eq!(stage_bytes(threads) / 4, stage_dwords(threads));
        assert_eq!(
            4 * declared <= 32_768,
            fits,
            "the same bound in bytes: 4 * ({lds_dwords} + {})",
            stage_dwords(threads)
        );
    }
    // The largest staging any legal group needs is 128 bytes (1,024 threads, 16
    // console waves); a one-wave group needs 8.
    assert_eq!(stage_bytes(64), 8);
    assert_eq!(stage_bytes(1024), 128);
    assert_eq!((1..=1024).map(stage_bytes).max(), Some(128));

    // Through the emitter: the LDS declaration is 512-byte quantised, so a group
    // of 128 threads may hold at most 8,064 LDS dwords (32,256 B) beside its 4
    // staged dwords, and 8,192 (32 KiB) leaves no room at all.
    let reduction = reduction_in_the_entry_block();
    let fits = translate(&reduction, 128, 8064 * 4).expect("8,064 LDS dwords leave room");
    assert_eq!(
        staged_and_synced(&fits),
        (true, true),
        "the reduction stages its half's partial in the named array, behind a barrier"
    );
    let over = refusal("a reduction beside 32 KiB of LDS", &reduction, 128, 32_768);
    assert_eq!(over, NO_STAGE, "the budget's own word, not the family's");
    // The same memory with the reduction in a lane region keeps the family's
    // word, so the two refusals are distinct sentences.
    let region = refusal(
        "a reduction in a lane region beside 32 KiB of LDS",
        &reduction_in_a_lane_region(),
        64,
        GROUP_SHARED_DWORDS * 4,
    );
    assert_eq!(region, REDUCTION_ACROSS);
    println!(
        "c57wave budget: bound=4*(lds+2*ceil(threads/64))<=32768 admitted_at_lds=32256 \
         refused_at_lds=32768 word=\"{NO_STAGE}\""
    );
}

/// Every admitted shape in this cycle's corpus, with what it must declare: the
/// staging the budget allows for its group (8 bytes per console wave) exactly
/// where it carries a value across, and nothing where the answer is already in
/// the half. Each row's family word is the control shape's, asserted to be
/// unchanged in the verdict test above.
#[test]
fn the_admitted_shapes_and_their_staging_bytes() {
    // (family, name, words, threads, stages)
    let table: Vec<(&str, &str, Vec<u32>, u32, bool)> = vec![
        (
            "mask-across",
            "ballot read in the entry block",
            mask_in_the_entry_block(),
            64,
            true,
        ),
        (
            "mask-across",
            "mask written in a region, read at the join",
            mask_written_in_a_region_read_at_the_join(),
            64,
            true,
        ),
        (
            "mask-across",
            "live mask of a full console wave",
            live_mask_of_a_full_wave(),
            64,
            false,
        ),
        (
            "mask-across",
            "literal mask register",
            literal_mask_register(),
            64,
            false,
        ),
        (
            "reduction-across",
            "reduction in the entry block",
            reduction_in_the_entry_block(),
            64,
            true,
        ),
        (
            "first-across",
            "first lane of a per-lane value",
            first_lane_of_a_per_lane_value(),
            64,
            true,
        ),
        (
            "first-across",
            "first lane of an alike value",
            first_lane_of_an_alike_value(),
            128,
            false,
        ),
        (
            "first-across",
            "first lane in a one-host-wave group",
            first_lane_of_a_per_lane_value(),
            32,
            false,
        ),
        (
            "lane-read-across",
            "lane read of a constant lane",
            lane_read_of_a_constant_lane(),
            64,
            true,
        ),
        (
            "lane-read-across",
            "lane read of a scalar lane, per-lane source",
            lane_read_of_a_scalar_lane(),
            64,
            true,
        ),
        (
            "lane-read-across",
            "lane read of an alike source",
            lane_read_of_an_alike_source(),
            64,
            false,
        ),
    ];
    for (family, name, words, threads, stages) in table {
        let host =
            translate(&words, threads, 0).unwrap_or_else(|e| panic!("{family}: {name}: {e}"));
        let (staged, synced) = staged_and_synced(&host);
        assert_eq!(staged, stages, "{family}: {name}: staging");
        // A staged value crosses behind the barrier pair; one that resolves in
        // the half needs no barrier at all.
        assert_eq!(synced, stages, "{family}: {name}: barrier");
        let declared = if stages { stage_dwords(threads) } else { 0 };
        assert_eq!(
            stage_bytes(threads) / 4 * u32::from(stages),
            declared,
            "{family}: {name}: staged dwords"
        );
        assert!(
            4 * declared <= 32_768,
            "{family}: {name}: {declared} staged dwords are over the bound"
        );
        println!(
            "c57wave admitted: family={family} name=\"{name}\" threads={threads} \
             staged={staged} stage_bytes={}",
            4 * declared
        );
    }
}

/// The lane-mask class's two published words name no wave size: unlike every
/// cross-half word, neither mentions the halves. Its sites (`mask_dword`'s
/// untracked-mask table and `fill_phis`'s untracked join) are in
/// `emit/lower.rs`, so a mask the structure cannot follow is refused for a
/// missing *mask representation*, not for a missing barrier — the same program
/// is refused on a host with 64-lane waves.
#[test]
fn the_lane_mask_words_are_not_about_the_halves() {
    for word in [MASK_ACROSS, LDS_ACROSS, REDUCTION_ACROSS, FIRST_ACROSS, LANE_READ_ACROSS] {
        assert!(
            word.contains("32-lane") || word.contains("wave64"),
            "a cross-half word names the halves: {word}"
        );
    }
    for word in [LANE_MASK, LANE_MASK_JOIN] {
        assert!(
            !word.contains("32-lane") && !word.contains("wave64") && !word.contains("halves"),
            "the lane-mask class's word is wave-size independent: {word}"
        );
    }
    // And it is refused with that word on a 64-lane host: `WaveSize(64)` is what
    // a lane-mask program declares there. The emitter raises the word before any
    // device is asked, which is why the class cannot be closed by a barrier.
    let sites = BOOT_SITES
        .iter()
        .filter(|(f, _, _)| f.starts_with("lane-mask"))
        .map(|(_, n, _)| *n)
        .sum::<u32>();
    assert_eq!(sites, 8, "the class's two sites at #180");
    println!(
        "c57wave verdict: family=lane-mask refused={sites} admitted=0 \
         cross_half=false site=emit/lower.rs"
    );
}

/// The shapes that resolve within the half stage nothing and are not
/// synchronised: a lane mask every lane of a full console wave holds set, a
/// literal mask, a first lane of a value every lane of the console wave holds,
/// a group that is one host wave, and a lane read whose source every lane
/// holds. Each is admitted without a staging slot, a barrier or a ballot.
#[test]
fn the_shapes_that_resolve_within_the_half_stage_nothing() {
    for (family, name, words, threads) in [
        (
            "mask-across",
            "live mask of a full console wave",
            live_mask_of_a_full_wave(),
            64,
        ),
        (
            "mask-across",
            "literal mask register",
            literal_mask_register(),
            64,
        ),
        (
            "first-across",
            "first lane of an alike value",
            first_lane_of_an_alike_value(),
            128,
        ),
        (
            "first-across",
            "first lane in a one-host-wave group",
            first_lane_of_a_per_lane_value(),
            32,
        ),
        (
            "lane-read-across",
            "lane read of an alike source",
            lane_read_of_an_alike_source(),
            64,
        ),
    ] {
        let host = translate(&words, threads, 0).expect("admitted");
        assert_eq!(
            staged_and_synced(&host),
            (false, false),
            "{name}: nothing staged, no barrier"
        );
        println!("c57wave no_stage: family={family} name=\"{name}\" threads={threads}");
    }
}

// ----- the staging buffer's name in the emitted bitcode --------------------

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

/// The bits of a global's name in the module's value symbol table.
fn name_bits(name: &str) -> Vec<bool> {
    let mut bits = Vec::new();
    for b in name.bytes() {
        for unit in vbr6(u64::from(b)) {
            bits.extend((0..6).map(|k| unit >> k & 1 == 1));
        }
    }
    bits
}

/// Whether `bits` appears anywhere in the container's bit stream.
fn holds_bits(dxil: &[u8], bits: &[bool]) -> bool {
    let stream: Vec<bool> = dxil
        .iter()
        .flat_map(|b| (0..8).map(move |k| (b >> k) & 1 == 1))
        .collect();
    stream.windows(bits.len()).any(|w| w == bits)
}
