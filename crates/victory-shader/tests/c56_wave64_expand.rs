//! The `compute/translation` refusal bucket of boot #179, as a value: the
//! bucket's class words and counts as the boot printed them, and a fixed
//! synthetic corpus that prints one verdict line per class so a later cycle
//! can measure movement without a boot.
//!
//! # The boot census, as recorded
//!
//! Source: `/Users/ismadev/developer/compatibility/.swarm/logs/c55-boot179.stdout`
//! (49,536,380 bytes), the `victory_gpu::pipeline` lines
//! `shader does not translate ... stage="compute"` (152 distinct `hash=`
//! values, all `stage="compute"`). The session telemetry's
//! `pipeline_refusal_classes=[compute/translation=132; ...]` counts 132
//! pipeline attempts; the 152 are the console compute shaders the stage
//! selection refused. Every one of the 152 carried the prefix
//!
//! ```text
//! DXIL translation failed: the compute stage's console container carries no
//! real DXIL module (a bitcode size below 512 bytes is a stub) and it did not
//! translate; the console lowering refused: GFX10 code at 0x...: <word>
//! ```
//!
//! so the stub bitcode is the container's shape, not a class of its own, and
//! no shader failed on an instruction word: the census is entirely cross-half
//! wave64 lowering refusals. The split by word (the low dword's site in
//! `emit::lower`):
//!
//! | class | word | shaders | exact site |
//! |-------|------|--------:|------------|
//! | `mask-across` | `a lane mask read as data (wave64 on a 32-lane host)` | 61 | `halves::MASK_ACROSS`, raised in `Lower::mask_dword` |
//! | `lds-across` | `LDS one console wave64 shares without barriers, on a host of 32-lane waves` | 53 | `halves::LDS_ACROSS`, raised through `Lower::halves_lds` at offset `0x0` |
//! | `reduction-across` | `a wave reduction over both 32-lane halves (wave64 on a 32-lane host)` | 16 | `halves::REDUCTION_ACROSS`, `Lower::reduce_across`'s guard |
//! | `first-across` | `a first-lane read of a value that may differ between 32-lane halves (wave64 on a 32-lane host)` | 11 | `halves::FIRST_ACROSS`, the `v_readfirstlane_b32` arm of `Lower::integer` |
//! | `lane-mask-data` | `a lane mask read as data` | 4 | `lower::LANE_MASK`, the wave-size-independent mask read |
//! | `lane-mask-join` | `a lane-mask join of an untracked mask` | 4 | `Lower::fill_phis`' `UNTRACKED` |
//! | `lane-read-across` | `a lane read that may cross 32-lane halves (wave64 on a 32-lane host)` | 3 | `halves::LANE_READ_ACROSS`, the `v_readlane_b32` arm of `Lower::integer` |
//!
//! 61 + 53 + 16 + 11 + 4 + 4 + 3 = 152. The five wave64 words hold 144 of
//! them (94.7%); the two wave-size-independent mask words hold the other 8;
//! the stub-container class does not exist (it is the prefix every one of the
//! 152 carries).
//!
//! # The fixture corpus
//!
//! One hand-encoded console compute program per shape, the same words the
//! emitter's own tests use: a root-table load, a UAV store, and the console's
//! lane-mask, LDS, reduction, first-lane or lane-read sequence, in the entry
//! block (admitted) or inside a per-lane region (refused). `count` is the
//! number of fixtures in the class, `admitted` the number that translate for
//! a host of 32-lane waves. These are counts of the corpus, **not** of the
//! title's shaders: the title's bytes are not committed, so which of the 152
//! fall in a new shape is not claimable here.
//!
//! # Cycle 56's new shape
//!
//! `lds-across` now also admits a lane's own LDS dword written and read back
//! inside one lane region, at the same address value, offset, width and lanes:
//! the place the write went to is the place the read comes from, so each lane
//! reads its own write and no group barrier is needed (`barriers::
//! split_wave_barriers`'s own dword). A broadcast — the same place written
//! under a narrower EXEC — keeps `LDS_ACROSS`, and so does a read of another
//! lane's dword in the same region. The shape's register values are proven on
//! the Apple M4 Max GPU by `victory-metal/tests/wave_lower_gpu.rs`'s
//! `a_lanes_own_lds_place_in_a_region_runs_like_the_console_on_metal`.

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
/// `ds_read_b32 v3, v2`: the dword this lane wrote.
const DS_READ_V3_V2: [u32; 2] = [0xD8D8_0000, 0x0300_0002];
/// `s_bcnt1_i32_b64 s12, vcc`: the mask's number.
const S_BCNT1_S12_VCC: u32 = 0xBE8C_106A;
/// `s_bcnt1_i32_b64 s12, s[20:21]`: the mask's number of a mask in registers.
const S_BCNT1_S12_S20: u32 = 0xBE8C_1014;
/// `s_and_saveexec_b64 s[0:1], vcc`.
const SAVE_EXEC: u32 = 0xBE80_246A;
/// `s_mov_b64 exec, s[0:1]`.
const RESTORE_EXEC: u32 = 0xBEFE_0400;
/// `s_and_b64 s[20:21], exec, vcc`: the mask the lanes in EXEC have set.
const S_AND_B64_S20_EXEC_VCC: u32 = 0x8794_6A7E;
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
/// `v_mov_b32 v<n>, 0`.
const fn mov_zero(vdst: u32) -> u32 {
    0x7E00_0280 | vdst << 17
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

// ----- the five families: an admitted shape and a refused one -------------

/// Family 1: the console ballot of `lanes < 40`, counted, in the entry block.
fn mask_admitted() -> Vec<u32> {
    program(
        &[cmp_below(40), S_BCNT1_S12_VCC, mov_from_s12(1)],
        &[1],
    )
}

/// Family 1: the same ballot computed and read inside one lane region.
fn mask_refused() -> Vec<u32> {
    program(
        &lane_region(32, &[cmp_below(16), S_BCNT1_S12_VCC, mov_from_s12(1)]),
        &[1],
    )
}

/// Family 1, admitted (the "closing shape" the audit records, not a cycle-56
/// change): the mask written in one per-lane region and read in a second one,
/// with the register holding the empty mask before both. The read's block is
/// not `step`, but the join the first region reconverges to is, and the mask's
/// lane bits are a per-lane function fixed there, so the halves' ballots meet
/// at that join. Initialising the register with `s_mov_b64` (a literal mask)
/// instead of two 32-bit moves is what makes the join a pure-mask join.
fn mask_joined_with_a_register_word() -> Vec<u32> {
    let mut body = vec![
        0xBE94_04C1, // s_mov_b64 s[20:21], 0
        cmp_below(40),
        SAVE_EXEC,
        skip(1),
        S_AND_B64_S20_EXEC_VCC,
        RESTORE_EXEC,
    ];
    body.push(mov_zero(1));
    body.extend(lane_region(40, &[S_BCNT1_S12_S20, mov_from_s12(1)]));
    program(&body, &[1])
}

/// Family 2: this lane's dword written, the dword of the lane 32 away read, in
/// one block the host halves both run.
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

/// Family 2, admitted since cycle 56: a lane's own LDS dword written and read
/// back inside one lane region, at the same address value, offset and width.
/// No group barrier can go in the region, but none is needed: lane `n` reads
/// the dword lane `n` wrote (`barriers::split_wave_barriers`'s place).
fn lds_own_place_in_a_region() -> Vec<u32> {
    let mut body = vec![
        V_LSHLREV_V2_2_V0,
        V_MBCNT_V1,
        V_MBCNT_V1_HI,
        mov_zero(3),
    ];
    body.extend(lane_region(
        40,
        &[
            DS_WRITE_V2_V1[0],
            DS_WRITE_V2_V1[1],
            S_WAITCNT_LGKM,
            DS_READ_V3_V2[0],
            DS_READ_V3_V2[1],
            S_WAITCNT_LGKM,
        ],
    ));
    program(&body, &[3])
}

/// Family 2, still refused: a broadcast inside one lane region. Lane 0 writes
/// its value to one LDS dword under a nested EXEC narrowing, and every lane of
/// the region reads that dword. The place is the same dword, but the *lanes*
/// are not: the read is not the reader's own write, and the barrier it needs
/// can go nowhere in the region.
fn lds_broadcast_refused() -> Vec<u32> {
    let mut inner = vec![cmp_below(1), 0xBE82_246A, skip(3)]; // s_and_saveexec_b64 s[2:3], vcc
    inner.extend([DS_WRITE_V2_V1[0], DS_WRITE_V2_V1[1], S_WAITCNT_LGKM]);
    inner.push(0xBEFE_0402); // s_mov_b64 exec, s[2:3]
    inner.extend([DS_READ_V3_V2[0], DS_READ_V3_V2[1], S_WAITCNT_LGKM]);
    let mut body = vec![mov_zero(2), V_MBCNT_V1, V_MBCNT_V1_HI, mov_zero(3)];
    body.extend(lane_region(40, &inner));
    program(&body, &[3])
}

/// Family 2: the same write and read inside one lane region.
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

/// Family 3: a whole-wave sum of the thread id, in the entry block.
fn reduction_admitted() -> Vec<u32> {
    program(
        &reduction_section(V_ADD_U32, 0x80, V_MOV_V3_V0),
        &[1],
    )
}

/// Family 3: the same sum inside one lane region.
fn reduction_refused() -> Vec<u32> {
    program(
        &lane_region(32, &reduction_section(V_ADD_U32, 0x80, V_MOV_V3_V0)),
        &[1],
    )
}

/// Family 4: a first-lane read of a per-lane value, the lower half's first.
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

/// Family 4: the same read inside one lane region. The lane count keeps the
/// console lanes needed (a first-lane read alone does not ask for them).
fn first_lane_refused() -> Vec<u32> {
    let mut body = vec![V_MBCNT_V1, V_MBCNT_V1_HI];
    body.extend(lane_region(32, &[V_READFIRSTLANE_S12_V0]));
    body.push(mov_from_s12(2));
    program(&body, &[2])
}

/// Family 5: a lane read of a constant console lane, in the entry block.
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

/// Family 5: a lane read whose lane index differs per lane: the exchange
/// carries one value per half, not a 64-lane permutation.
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

/// The refusal words, as the console lowering publishes them.
const MASK_ACROSS: &str = "a lane mask read as data (wave64 on a 32-lane host)";
const LDS_ACROSS: &str =
    "LDS one console wave64 shares without barriers, on a host of 32-lane waves";
const REDUCTION_ACROSS: &str = "a wave reduction over both 32-lane halves (wave64 on a 32-lane host)";
const FIRST_ACROSS: &str =
    "a first-lane read of a value that may differ between 32-lane halves (wave64 on a 32-lane host)";
const LANE_READ_ACROSS: &str =
    "a lane read that may cross 32-lane halves (wave64 on a 32-lane host)";

/// The staging buffer's name in the emitted module.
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
fn translate(words: &[u32], threads: u32, lds_bytes: u32) -> Result<HostShader, ShaderError> {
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

/// One fixture: its class, program, threadgroup and LDS request.
struct Fixture {
    class: &'static str,
    name: &'static str,
    words: Vec<u32>,
    threads: u32,
    lds_bytes: u32,
}

// ----- the census as a value ---------------------------------------------

/// The boot's counts, per class: (class, shaders, site as the boot's word
/// names it). Nothing here is derived from the fixtures below: it is the
/// recorded census of boot #179, which the fixtures are shaped after.
const BOOT_CENSUS: [(&str, u32, &str); 7] = [
    ("mask-across", 61, "halves::MASK_ACROSS (Lower::mask_dword)"),
    ("lds-across", 53, "halves::LDS_ACROSS (Lower::halves_lds)"),
    (
        "reduction-across",
        16,
        "halves::REDUCTION_ACROSS (Lower::reduce_across)",
    ),
    (
        "first-across",
        11,
        "halves::FIRST_ACROSS (v_readfirstlane_b32)",
    ),
    ("lane-mask-data", 4, "lower::LANE_MASK"),
    ("lane-mask-join", 4, "lower::UNTRACKED"),
    (
        "lane-read-across",
        3,
        "halves::LANE_READ_ACROSS (v_readlane_b32)",
    ),
];

/// The seven waves a boot's `compute/translation` bucket splits into sum to
/// the 152 distinct compute shaders the boot refused, and the five wave64
/// words hold 144 of them: no shader of this bucket failed on a GFX10
/// instruction word, so the bucket is not an instruction gap.
#[test]
fn the_census_splits_the_boot_bucket() {
    let total: u32 = BOOT_CENSUS.iter().map(|c| c.1).sum();
    assert_eq!(total, 152, "the boot's 152 distinct refused compute shaders");
    let wave64: u32 = BOOT_CENSUS
        .iter()
        .filter(|(class, _, _)| class.ends_with("-across"))
        .map(|c| c.1)
        .sum();
    assert_eq!(wave64, 144, "the five wave64 words");
    // The container's stub bitcode is the prefix every refusal carries, not a
    // class: the census has no entry for it. The words are the reason tails.
    for (class, count, site) in BOOT_CENSUS {
        println!("c56compute boot: class={class} shaders={count} site={site}");
    }
    println!("c56compute boot: shaders={total} instruction-word-gaps=0 stub-only=0");
}

/// The fixture corpus: one verdict line per class, so cycle 57 can measure
/// movement without a boot. `count` is fixtures, `admitted` the ones that
/// translate for a 32-lane host.
#[test]
fn the_fixture_corpus_prints_one_verdict_line_per_class() {
    let corpus = vec![
        Fixture {
            class: "mask-across",
            name: "mask in the entry block",
            words: mask_admitted(),
            threads: 64,
            lds_bytes: 0,
        },
        Fixture {
            class: "mask-across",
            name: "mask read in the region that wrote it",
            words: mask_refused(),
            threads: 64,
            lds_bytes: 0,
        },
        Fixture {
            class: "mask-across",
            name: "mask written in one region, read in another",
            words: mask_joined_with_a_register_word(),
            threads: 64,
            lds_bytes: 0,
        },
        Fixture {
            class: "lds-across",
            name: "LDS across the halves in the entry block",
            words: lds_admitted(),
            threads: 64,
            lds_bytes: 512,
        },
        Fixture {
            class: "lds-across",
            name: "LDS across the halves in a lane region",
            words: lds_refused(),
            threads: 64,
            lds_bytes: 512,
        },
        Fixture {
            class: "lds-across",
            name: "a lane's own LDS dword in a lane region",
            words: lds_own_place_in_a_region(),
            threads: 64,
            lds_bytes: 512,
        },
        Fixture {
            class: "lds-across",
            name: "one lane's LDS dword broadcast to the group",
            words: lds_broadcast_refused(),
            threads: 64,
            lds_bytes: 512,
        },
        Fixture {
            class: "reduction-across",
            name: "reduction in the entry block",
            words: reduction_admitted(),
            threads: 64,
            lds_bytes: 0,
        },
        Fixture {
            class: "reduction-across",
            name: "reduction in a lane region",
            words: reduction_refused(),
            threads: 64,
            lds_bytes: 0,
        },
        Fixture {
            class: "first-across",
            name: "first lane in the entry block",
            words: first_lane_admitted(),
            threads: 64,
            lds_bytes: 0,
        },
        Fixture {
            class: "first-across",
            name: "first lane in a lane region",
            words: first_lane_refused(),
            threads: 64,
            lds_bytes: 0,
        },
        Fixture {
            class: "lane-read-across",
            name: "lane read of a constant lane",
            words: lane_read_admitted(),
            threads: 64,
            lds_bytes: 0,
        },
        Fixture {
            class: "lane-read-across",
            name: "lane read of a per-lane lane index",
            words: lane_read_refused(),
            threads: 64,
            lds_bytes: 0,
        },
    ];
    let mut classes: Vec<&'static str> = Vec::new();
    for f in &corpus {
        if !classes.contains(&f.class) {
            classes.push(f.class);
        }
    }
    let mut verdicts = Vec::new();
    for class in classes {
        let in_class: Vec<&Fixture> = corpus.iter().filter(|f| f.class == class).collect();
        let admitted = in_class
            .iter()
            .filter(|f| translate(&f.words, f.threads, f.lds_bytes).is_ok())
            .count();
        println!(
            "c56compute verdict: class={class} count={} admitted={admitted} refused={}",
            in_class.len(),
            in_class.len() - admitted
        );
        for f in &in_class {
            let verdict = match translate(&f.words, f.threads, f.lds_bytes) {
                Ok(_) => "admitted".to_string(),
                Err(e) => format!("refused ({e})"),
            };
            println!("c56compute fixture: class={class} name=\"{}\" {verdict}", f.name);
        }
        verdicts.push((class, in_class.len(), admitted));
    }
    // Pinned, so a change in admission is a diff and never a silent count.
    assert_eq!(
        verdicts,
        vec![
            ("mask-across", 3, 2),
            ("lds-across", 4, 2),
            ("reduction-across", 2, 1),
            ("first-across", 2, 1),
            ("lane-read-across", 2, 1),
        ]
    );
}

/// Cycle 56's new admission: a lane's own LDS dword written and read back
/// inside one lane region, where no group barrier can go. The address value,
/// offset and width of the write and of the read are the same, so each lane
/// reads the dword it wrote and the group needs no barrier at all
/// (`barriers::split_wave_barriers`'s place).
#[test]
fn a_lanes_own_lds_place_in_a_region_translates() {
    let words = lds_own_place_in_a_region();
    let host = translate(&words, 64, 512).expect("a lane's own LDS place translates");
    assert!(
        host.dxil.windows(4).any(|w| w == b"DXIL"),
        "no DXIL part"
    );
    // The program has no cross-half value, so it allocates no staging.
    assert!(
        !holds_bits(&host.dxil, &name_bits(STAGE_NAME)),
        "a same-place LDS program needs no staging"
    );
    // No group barrier could go in the region, and none is needed: the module
    // never calls `dx.op.barrier`, where the same write and a read of another
    // lane's dword needs one.
    assert!(
        !holds_bits(&host.dxil, &name_bits("dx.op.barrier")),
        "a lane's own place needs no barrier"
    );
    let crossed = translate(&lds_admitted(), 64, 512).expect("LDS across the halves translates");
    assert!(
        holds_bits(&crossed.dxil, &name_bits("dx.op.barrier")),
        "a read of the other half's dword gets the group barrier"
    );
}

/// The divergent shapes keep their words, unchanged.
#[test]
fn the_divergent_shapes_keep_their_words() {
    assert_eq!(
        refusal("mask in its own region", &mask_refused(), 64, 0),
        MASK_ACROSS
    );
    assert_eq!(
        refusal("lds in a lane region", &lds_refused(), 64, 512),
        LDS_ACROSS
    );
    // A broadcast keeps its word: the same place, but not the same lanes.
    assert_eq!(
        refusal("lds broadcast", &lds_broadcast_refused(), 64, 512),
        LDS_ACROSS
    );
    assert_eq!(
        refusal("reduction in a lane region", &reduction_refused(), 64, 0),
        REDUCTION_ACROSS
    );
    assert_eq!(
        refusal("first lane in a lane region", &first_lane_refused(), 64, 0),
        FIRST_ACROSS
    );
    assert_eq!(
        refusal("lane read of a per-lane index", &lane_read_refused(), 64, 0),
        LANE_READ_ACROSS
    );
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
