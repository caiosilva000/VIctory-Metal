//! Cycle 37: every compute construct the emitter can produce converts.
//!
//! Cycle 36's largest compute refusal class was a converter diagnostic that
//! ended in `IRCom…` after the pool's 70-character summary cut. The title's
//! bytecode is not available here, so this harness builds one synthetic
//! console compute program per construct class the emitter supports
//! (`victory_shader::emit`), translates it to DXIL, and runs the *real*
//! x86_64 IRConverter through the same `ProcessWorker` the runtime uses.
//!
//! Each case prints `c37conv verdict: case=<name> status=<n>`: `0` converts,
//! `1` is a refusal (the converter's own message follows), `skip` means no
//! converter worker/library was available. A regression in the emitter that
//! makes a construct unconvertible fails the test with the case name.
//!
//! Cycle 40 added `every_compute_metallib_loads_as_a_pipeline_state`: the
//! second half of a host registration. Boot #94's 224 compute pipelines were
//! refused after the converter succeeded, with Metal's own
//! `<path> compilation failed: IRCom…` library-compiler text, which the
//! status-only test cannot see. That test takes the converter's metallib
//! through `newLibraryWithData:error:`, the kernel lookup and
//! `newComputePipelineStateWithFunction:error:`, and checks the kernel's
//! `maxTotalThreadsPerThreadgroup` against the container's `PSV0` size (the
//! host's registration witness).
//!
//! Run serially: the x86_64 worker is a process and the converter is not
//! reentrant across the pool's helper.

#![cfg(target_os = "macos")]

use std::path::PathBuf;

use victory_metal::macos::cache::TranslationOptions;
use victory_metal::macos::irconverter::{ProcessWorker, translate_dxil_with};
use victory_shader::emit::{self, Options};
use victory_shader::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use victory_shader::{dxbc, io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;
const S_WAITCNT_LGKM: u32 = 0xBF8C_C07F; // s_waitcnt lgkmcnt(0)
const S_WAITCNT_ALL: u32 = 0xBF8C_0000; // s_waitcnt vmcnt(0) lgkmcnt(0)
const CS_STAGE: u32 = 8;

/// One synthetic console compute program.
struct Program {
    words: Vec<u32>,
    wave64: bool,
    vgprs: u16,
    layout: Vec<RootParam>,
    used: Vec<UsedResource>,
    threads: [u32; 3],
    lds_bytes: u32,
    options: Options,
}

impl Program {
    /// A wave32 compute program with a root table at user data 0 and one raw
    /// UAV at table dword 16, the shape most fixtures use.
    fn table_and_uav(words: Vec<u32>, threads: [u32; 3]) -> Self {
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
        Program {
            words,
            wave64: false,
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
                range(ResourceType::Uav, 16, 4),
            ],
            threads,
            lds_bytes: 0,
            options: Options::default(),
        }
    }
}

/// A zero-part DXBC container: `emit` reads only signature parts, and a
/// compute program declares none. The bytes are the minimum
/// `Container::parse` accepts (as in `wave_lower_gpu`).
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

/// Emits the DXIL for one synthetic program (no converter, no GPU work).
fn emitted_dxil(program: &Program) -> Result<Vec<u8>, victory_shader::ShaderError> {
    let code: Vec<u8> = program.words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: program.wave64,
        vgprs: program.vgprs,
        layout: program.layout.clone(),
        used: program.used.clone(),
        io: StageIo::Cs(ComputeIo {
            rsrc2: (program.layout.iter().map(|p| p.sgprs).sum::<u32>().max(1) << 1)
                | program.lds_bytes.div_ceil(512) << 15,
            threads: program.threads,
        }),
        code,
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs)?;
    let st = structure::structure(&p)?;
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    let raised = io::raise(&p, &native)?;
    let bytes = empty_container();
    let c = dxbc::Container::parse(&bytes).expect("the empty container parses");
    Ok(emit::emit_with(&c, &native, &p, &st, &raised, &res, program.options)?.dxil)
}

/// The x86_64 Rosetta converter worker and the x86_64 IRConverter library.
fn converter_paths() -> Result<(PathBuf, PathBuf), String> {
    let worker = std::env::var_os("VICTORY_IRCONVERTER_WORKER")
        .map(PathBuf::from)
        .filter(|p| p.is_file())
        .or_else(|| {
            let p = workspace_root()?.join("target/x86_64-apple-darwin/debug/victory-irconverter");
            p.is_file().then_some(p)
        })
        .ok_or_else(|| {
            "no x86_64 victory-irconverter worker: build it with \
             `cargo build -p victory-metal --bin victory-irconverter \
             --target x86_64-apple-darwin` or set VICTORY_IRCONVERTER_WORKER"
                .to_string()
        })?;
    let library = std::env::var_os("VICTORY_METAL_IRCONVERTER")
        .map(PathBuf::from)
        .filter(|p| p.is_file())
        .or_else(|| {
            std::env::var_os("D3DMETAL_RES")
                .map(|root| PathBuf::from(root).join("libmetalirconverter.dylib"))
                .filter(|p| p.is_file())
        })
        .or_else(|| {
            let p = PathBuf::from(std::env::var_os("HOME")?).join(
                "Library/Caches/victory-macos/target/wine-cx/lib/external/\
                 D3DMetal.framework/Versions/A/Resources/libmetalirconverter.dylib",
            );
            p.is_file().then_some(p)
        })
        .ok_or_else(|| {
            "no libmetalirconverter.dylib (set VICTORY_METAL_IRCONVERTER or D3DMETAL_RES)"
                .to_string()
        })?;
    Ok((worker, library))
}

fn workspace_root() -> Option<PathBuf> {
    // `CARGO_MANIFEST_DIR` is `crates/victory-metal`; the workspace is two up.
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .map(PathBuf::from)
}

/// Converts one emitted DXIL container with the real converter.
///
/// `Ok(())` is status 0; the error text is the converter's own diagnostic.
fn convert(worker: &PathBuf, library: &PathBuf, dxil: &[u8]) -> Result<(), String> {
    convert_metallib(worker, library, dxil).map(|_| ())
}

/// [`convert`], keeping the converter's metallib bytes.
fn convert_metallib(worker: &PathBuf, library: &PathBuf, dxil: &[u8]) -> Result<Vec<u8>, String> {
    let worker = ProcessWorker::new(worker.clone(), library.clone());
    translate_dxil_with(
        None,
        &worker,
        dxil,
        "main",
        CS_STAGE,
        None,
        &TranslationOptions::default(),
        &[],
    )
    .map(|outcome| outcome.metallib)
    .map_err(|error| error.to_string())
}

// ----- synthetic console programs ------------------------------------------

/// `s_mov_b32 sdst, src0`.
const fn s_mov_b32(sdst: u8, src0: u8) -> u32 {
    0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | src0 as u32
}

/// `s_load_dwordx4 s[dst:dst+3], s[base:base+1], 0`.
const fn s_load_dwordx4(dst: u8, base: u8) -> [u32; 2] {
    [
        0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1),
        125 << 25,
    ]
}

/// VOP1 `op vdst, src0` (no modifiers).
const fn vop1(op: u16, vdst: u8, src0: u16) -> u32 {
    0x7E00_0000 | (vdst as u32) << 17 | (op as u32) << 9 | (src0 as u32 & 0x1FF)
}

const fn sgpr(n: u8) -> u16 {
    n as u16
}

/// MUBUF `buffer_store_dword vdata, off, s[srsrc:srsrc+3], 0 offset:byte_off`.
const fn buffer_store_dword(vdata: u8, srsrc: u8, byte_off: u16) -> [u32; 2] {
    [
        0x38 << 26 | 0x1C << 18 | (byte_off as u32 & 0xFFF),
        0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8,
    ]
}

/// The prologue shared by the buffer fixtures: `s[4:5]` is the table at `s0`
/// and `s[40:43]` is the UAV descriptor at table dword 16.
fn table_prologue() -> Vec<u32> {
    let mut w = vec![
        s_mov_b32(4, 0),
        s_mov_b32(5, 0x80), // inline 0
    ];
    w.extend(s_load_dwordx4(40, 4));
    w.push(S_WAITCNT_LGKM);
    w
}

/// A wave64 whole-wave reduction with cross-lane operations: declares
/// `WaveSize(64)` without reading a lane mask as data.
fn wave64_reduction(options: Options) -> Program {
    let mut w = table_prologue();
    w.extend([
        0x3420_0085, // v_lshlrev_b32 v16, 5, v0
        0x7E06_0D00, // v_mov_b32 v3, v0
        0xBE8C_25C1, // s_or_saveexec_b64 s[12:13], -1
        0xD501_0001,
        0x0032_0680, // v_cndmask_b32 v1, 0x80, v3, s[12:13]
    ]);
    for control in [0x161, 0x162, 0x164, 0x168] {
        w.extend([
            0x4A02_02FA,                 // v_add_nc_u32 v1, v1, v1
            0xFF00_0001 | control << 8,  // row_xmask
        ]);
    }
    w.extend([
        0xD778_0002,
        0x0201_0101, // v_permlanex16_b32 v2, v1, 0, 0
        0x4A02_0302, // v_add_nc_u32 v1, v2, v1
        0xD760_000E,
        0x0001_4101, // v_readlane_b32 s14, v1, 32
        0x4A02_020E, // v_add_nc_u32 v1, s14, v1
        0xD760_000F,
        0x0001_0101, // v_readlane_b32 s15, v1, 0
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        0x7E02_020F, // v_mov_b32 v1, s15
    ]);
    w.extend(buffer_store_dword(1, 40, 0));
    w.push(S_ENDPGM);
    let mut program = Program::table_and_uav(w, [64, 1, 1]);
    program.wave64 = true;
    program.options = options;
    program
}

/// A literal lane mask read as data: no ballot, one value in every lane.
fn wave64_literal_mask(options: Options) -> Program {
    let mut w = table_prologue();
    w.extend([
        0x3420_0085, // v_lshlrev_b32 v16, 5, v0
        0xBE94_04C4, // s_mov_b64 s[20:21], -4
        0xD501_0006,
        0x0051_0280, // v_cndmask_b32 v6, 0, 1, s[20:21]
        0xBE8C_1014, // s_bcnt1_i32_b64 s12, s[20:21]
        0x7E02_020C, // v_mov_b32 v1, s12
    ]);
    w.extend(buffer_store_dword(1, 40, 0));
    w.push(S_ENDPGM);
    let mut program = Program::table_and_uav(w, [64, 1, 1]);
    program.wave64 = true;
    program.options = options;
    program
}

/// A wave64 program that needs the console's lane numbers but uses no 64-bit
/// wave operation: `v_mbcnt_lo_u32_b32 v1, -1, 0`.
fn wave64_lane_index(options: Options) -> Program {
    let mut w = table_prologue();
    w.extend([
        0x3420_0085, // v_lshlrev_b32 v16, 5, v0
        0xD765_0001,
        0x0001_00C1, // v_mbcnt_lo_u32_b32 v1, -1, 0
    ]);
    w.extend(buffer_store_dword(1, 40, 0));
    w.push(S_ENDPGM);
    let mut program = Program::table_and_uav(w, [64, 1, 1]);
    program.wave64 = true;
    program.options = options;
    program
}

/// A first-lane read (`v_readfirstlane_b32`) with no other cross-lane use.
fn read_first_lane(wave64: bool, options: Options) -> Program {
    let mut w = table_prologue();
    w.extend([
        0x3420_0085, // v_lshlrev_b32 v16, 5, v0
        0x7E18_0500, // v_readfirstlane_b32 s12, v0
        0x7E02_020C, // v_mov_b32 v1, s12
    ]);
    w.extend(buffer_store_dword(1, 40, 0));
    w.push(S_ENDPGM);
    let mut program = Program::table_and_uav(w, [64, 1, 1]);
    program.wave64 = wave64;
    program.options = options;
    program
}

/// A 64-bit image atomic (`image_atomic_umax`/exchange/compare-exchange) with
/// the host's lock lowering, the alpha-prepass shape from `valu_tests`.
fn image_atomic_64(options: Options) -> Program {
    let v0 = 256u32; // vgpr(0)
    let v5 = 261u32; // vgpr(5)
    let mut w = vec![s_mov_b32(5, 0x80)];
    w.extend([0x3D << 26 | 0x03 << 18 | 8 << 6 | 4 >> 1, 125 << 25]);
    w.extend([
        0x1B << 25 | 5 << 17 | v0 << 9 | 131, // v_and_b32 v5, 3, v0
        0x26 << 25 | 1 << 17 | v0 << 9 | 159, // v_sub_nc_u32 v1, 31, v0
        0x1A << 25 | 2 << 17 | v5 << 9 | 158, // v_lshlrev_b32 v2, 30, v5
        vop1(0x001, 14, 128),
        vop1(0x001, 15, 128),
        vop1(0x001, 3, 256), // v_mov_b32 v3, v0
        vop1(0x001, 4, 129),
        vop1(0x001, 8, 256), // v_mov_b32 v8, v0
        vop1(0x001, 9, 129),
    ]);
    w.extend(image_atomic(0x17, 1, 14, 8, 3, false));
    w.extend(image_atomic(0x17, 1, 3, 8, 3, false));
    w.extend(image_atomic(0x17, 8, 3, 8, 3, true));
    w.push(vop1(0x001, 4, 130));
    w.extend(image_atomic(0x0F, 8, 3, 8, 3, false));
    w.extend([
        vop1(0x001, 4, 131),
        vop1(0x001, 10, 256), // v_mov_b32 v10, v0
        vop1(0x001, 11, 129),
        vop1(0x001, 12, 128),
        vop1(0x001, 13, 128),
    ]);
    w.extend(image_atomic(0x10, 10, 3, 8, 0xF, false));
    w.push(S_ENDPGM);
    Program {
        words: w,
        wave64: false,
        vgprs: 32,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 6,
                slot: 2,
            },
        ],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 4,
            slot: 1,
        }],
        threads: [32, 1, 1],
        lds_bytes: 0,
        options,
    }
}

/// MIMG `image_atomic_<op>` (see `valu_tests::image_atomic`).
fn image_atomic(op: u32, vdata: u8, vaddr: u8, srsrc: u8, dmask: u32, glc: bool) -> [u32; 2] {
    [
        0xF000_0000 | op << 18 | (glc as u32) << 13 | 1 << 12 | dmask << 8 | 1 << 3,
        vaddr as u32 | (vdata as u32) << 8 | (srsrc as u32 >> 2) << 16,
    ]
}

/// A compute-stage biased sample under the host's gradient lowering
/// (`bias_as_gradients`), which D3DMetal needs (#30).
fn compute_bias_gradients() -> Program {
    let mut w = table_prologue();
    w.extend([
        0xF40C_0302,
        0xFA00_0000, // s_load_dwordx8 s[12:19], s[4:5], 0x0
        0xBE88_03FF,
        0x0000_0092, // s_mov_b32 s8, 0x92 (an immediate sampler)
        0xBE89_0380,
        0xBE8A_0380,
        0xBE8B_0380, // s9..s11 = 0
        0x7E04_02F0, // v_mov_b32 v2, 0.5
        0x7E06_02F0, // v_mov_b32 v3, 0.5
        0x3420_0082, // v_lshlrev_b32 v16, 2, v0
        S_WAITCNT_LGKM,
        0xF094_0F08,
        0x0043_0C02, // image_sample_b v[12:15], v[2:3], s[12:19], s[8:11]
        S_WAITCNT_ALL,
    ]);
    w.extend(buffer_store_dword(12, 40, 0));
    w.push(S_ENDPGM);
    let mut program = Program::table_and_uav(w, [1, 1, 1]);
    program.options = Options {
        bias_as_gradients: true,
        ..Options::default()
    };
    program
}

/// A lane mask (`exec`) read as data: `s_bcnt1_i32_b64 s12, exec`.
fn wave_lane_mask(options: Options) -> Program {
    let mut w = table_prologue();
    w.extend([
        0x3420_0085, // v_lshlrev_b32 v16, 5, v0
        0xBE8C_107E, // s_bcnt1_i32_b64 s12, exec
        0x7E02_020C, // v_mov_b32 v1, s12
    ]);
    w.extend(buffer_store_dword(1, 40, 0));
    w.push(S_ENDPGM);
    let mut program = Program::table_and_uav(w, [64, 1, 1]);
    program.wave64 = true;
    program.options = options;
    program
}

/// A wave64 program with no cross-lane read: the control for whether the
/// converter rejects the `WaveSize(64)` declaration itself.
fn wave64_plain_store(options: Options) -> Program {
    let mut w = table_prologue();
    w.extend([
        0x3420_0085, // v_lshlrev_b32 v16, 5, v0
        0x7E02_0200, // v_mov_b32 v1, s0
    ]);
    w.extend(buffer_store_dword(1, 40, 0));
    w.push(S_ENDPGM);
    let mut program = Program::table_and_uav(w, [64, 1, 1]);
    program.wave64 = true;
    program.options = options;
    program
}

/// 64-bit integer arithmetic: `s_ashr_i64 s[6:7], -100, 4`.
fn i64_arithmetic() -> Program {
    let mut w = vec![
        s_mov_b32(5, 0x80),
    ];
    w.extend(s_load_dwordx4(8, 4));
    for i in 0..4u8 {
        w.push(vop1(0x001, i + 1, sgpr(i)));
    }
    w.extend([
        0x9186_84FF, // s_ashr_i64 s[6:7], -100, 4
        0xFFFF_FF9C, // -100 literal
        0x7E00_0207, // v_mov_b32 v0, s7
    ]);
    w.extend(buffer_store_dword(0, 8, 0));
    w.push(S_ENDPGM);
    let mut program = Program::table_and_uav(w, [1, 1, 1]);
    program.used = vec![UsedResource {
        kind: ResourceType::Uav,
        root: RootType::Table,
        table_offset_dwords: 0,
        lower_bound: 0,
        stride: 0,
        dwords: 4,
        user_data: 4,
        slot: 1,
    }];
    program.layout = vec![
        RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 4,
            slot: 1,
        },
    ];
    program.vgprs = 16;
    program
}

/// 64-bit multiply-add: `v_mad_u64_u32 v[8:9], s[20:21], v3, 1, s[0:1]`.
fn u64_mad() -> Program {
    let mut w = table_prologue();
    w.extend([
        0x7E06_0202, // v_mov_b32 v3, s2
        0xD576_1408,
        0x0001_0303, // v_mad_u64_u32 v[8:9], s[20:21], v3, 1, s[0:1]
    ]);
    w.extend(buffer_store_dword(8, 40, 0));
    w.push(S_ENDPGM);
    Program::table_and_uav(w, [1, 1, 1])
}

/// Typed UAV/SRV load and store plus a raw round trip (the `victory-shader`
/// `ROUND_TRIP_WAVE32` program): user data s0 typed UAV, s1 raw SRV, s2 raw
/// UAV, s3 typed SRV.
fn typed_buffer_roundtrip() -> Program {
    let words = vec![
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0x0
        0xBE86_0301, // s_mov_b32 s6, s1
        0xBE87_0380,
        0xF408_0303,
        0xFA00_0000, // s_load_dwordx4 s[12:15], s[6:7], 0x0
        0xBE94_0302, // s_mov_b32 s20, s2
        0xBE95_0380,
        0xF408_040A,
        0xFA00_0000, // s_load_dwordx4 s[16:19], s[20:21], 0x0
        0xBE96_0303, // s_mov_b32 s22, s3
        0xBE97_0380,
        0xF408_060B,
        0xFA00_0000, // s_load_dwordx4 s[24:27], s[22:23], 0x0
        0x3406_0084, // v_lshlrev_b32 v3, 4, v0
        0x1614_00B0, // v_mul_u32_u24 v10, 48, v0
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xE038_1000,
        0x8003_0103, // buffer_load_dwordx4 v[1:4], v3, s[12:15], 0 offen
        0xBF8C_3F70,
        0xE078_1000,
        0x8004_010A, // buffer_store_dwordx4 v[1:4], v10, s[16:19], 0 offen
        0xE01C_2000,
        0x8002_0100, // buffer_store_format_xyzw v[1:4], v0, s[8:11], 0 idxen
        0xBF8C_3F70,
        0xE00C_2000,
        0x8002_0500, // buffer_load_format_xyzw v[5:8], v0, s[8:11], 0 idxen
        0xBF8C_3F70,
        0xE00C_2000,
        0x8006_0C00, // buffer_load_format_xyzw v[12:15], v0, s[24:27], 0 idxen
        0xBF8C_3F70,
        0xE078_1010,
        0x8004_050A, // buffer_store_dwordx4 v[5:8], v10, s[16:19], offset:16
        0xE078_1020,
        0x8004_0C0A, // buffer_store_dwordx4 v[12:15], v10, s[16:19], offset:32
        S_ENDPGM,
    ];
    let range = |kind, slot| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords: 0,
        lower_bound: 0,
        stride: 0,
        dwords: 4,
        user_data: slot,
        slot,
    };
    Program {
        words,
        wave64: false,
        vgprs: 32,
        layout: (0..4)
            .map(|slot| RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: slot,
                slot,
            })
            .collect(),
        used: vec![
            range(ResourceType::Uav, 0),
            range(ResourceType::Srv, 1),
            range(ResourceType::Uav, 2),
            range(ResourceType::Srv, 3),
        ],
        threads: [32, 1, 1],
        lds_bytes: 0,
        options: Options::default(),
    }
}

/// A buffer atomic: `buffer_atomic_add v3, v1, s[8:11], 0 offen`.
fn buffer_atomic() -> Program {
    let mut w = table_prologue();
    w.extend(s_load_dwordx4(8, 4));
    w.extend([
        0x7E02_0200, // v_mov_b32 v1, s0 (the address)
        0x7E06_0200, // v_mov_b32 v3, s0 (the addend)
        S_WAITCNT_LGKM,
        0xE0C8_0000,
        0x8002_0300, // buffer_atomic_add v3, v1, s[8:11], 0 offen
        S_WAITCNT_ALL,
    ]);
    w.extend(buffer_store_dword(3, 8, 0));
    w.push(S_ENDPGM);
    let mut program = Program::table_and_uav(w, [1, 1, 1]);
    program.used = vec![UsedResource {
        kind: ResourceType::Uav,
        root: RootType::Table,
        table_offset_dwords: 0,
        lower_bound: 0,
        stride: 0,
        dwords: 4,
        user_data: 0,
        slot: 0,
    }];
    program
}

/// A group barrier ordering an LDS write and a read of another lane.
fn group_barrier() -> Program {
    let mut w = table_prologue();
    w.extend([
        0x7E02_0200, // v_mov_b32 v1, s0 (LDS offset)
        0x7E04_0200, // v_mov_b32 v2, s0 (value)
        0xD834_0000,
        0x0000_0102, // ds_write_b32 v1, v2
        S_WAITCNT_LGKM,
        0xBF8A_0000, // s_barrier
        0xD8D8_0000,
        0x0300_0001, // ds_read_b32 v3, v1
        S_WAITCNT_LGKM,
    ]);
    w.extend(buffer_store_dword(3, 40, 0));
    w.push(S_ENDPGM);
    let mut program = Program::table_and_uav(w, [64, 1, 1]);
    program.lds_bytes = 512;
    program
}

/// A structured-buffer read: indexed `buffer_load_dword` with a 16-byte
/// stride from the used-resource entry.
fn structured_buffer() -> Program {
    let mut w = table_prologue();
    w.extend(s_load_dwordx4(8, 4));
    w.extend([
        0x7E02_0200, // v_mov_b32 v1, s0 (the element index)
        S_WAITCNT_LGKM,
        0xE030_2000,
        0x8002_0200, // buffer_load_dword v2, v1, s[8:11], 0 idxen
        S_WAITCNT_ALL,
    ]);
    w.extend(buffer_store_dword(2, 8, 0));
    w.push(S_ENDPGM);
    let mut program = Program::table_and_uav(w, [1, 1, 1]);
    program.used = vec![UsedResource {
        kind: ResourceType::Srv,
        root: RootType::Table,
        table_offset_dwords: 0,
        lower_bound: 0,
        stride: 16,
        dwords: 4,
        user_data: 0,
        slot: 0,
    }];
    program
}

/// Explicit derivatives in a compute sample: `image_sample_d` reads its
/// gradient operands and lowers to `sample.dx`/`sample.dy`.
fn compute_derivatives() -> Program {
    let mut w = table_prologue();
    w.extend([
        0xF40C_0302,
        0xFA00_0000, // s_load_dwordx8 s[12:19], s[4:5], 0x0
        0xBE88_03FF,
        0x0000_0092, // s_mov_b32 s8, 0x92 (an immediate sampler)
        0xBE89_0380,
        0xBE8A_0380,
        0xBE8B_0380, // s9..s11 = 0
        0x7E04_02F0, // v_mov_b32 v2, 0.5
        0x7E06_02F0, // v_mov_b32 v3, 0.5
        0x7E08_02F0, // v_mov_b32 v4, 0.5 (ddx)
        0x7E0A_02F0, // v_mov_b32 v5, 0.5 (ddy)
        0x3420_0082, // v_lshlrev_b32 v16, 2, v0
        S_WAITCNT_LGKM,
        0xF088_0F08,
        0x0043_0C02, // image_sample_d v[12:15], v[2:3], s[12:19], s[8:11]
        S_WAITCNT_ALL,
    ]);
    w.extend(buffer_store_dword(12, 40, 0));
    w.push(S_ENDPGM);
    Program::table_and_uav(w, [1, 1, 1])
}

/// A conditional early return: a branch over an `s_endpgm`.
fn control_flow_early_return() -> Program {
    let mut w = table_prologue();
    w.extend(s_load_dwordx4(8, 4));
    w.extend([
        0x7E02_0200, // v_mov_b32 v1, s0
        0x7D88_008A, // v_cmp_gt_u32 vcc, 10, v0
        0xBF86_0003, // s_cbranch_vccz +3 (skip the early return)
        0x7E02_0280, // v_mov_b32 v1, 0
        S_ENDPGM,    // early return
    ]);
    w.extend(buffer_store_dword(1, 8, 0));
    w.push(S_ENDPGM);
    Program::table_and_uav(w, [1, 1, 1])
}

/// Every case, and whether it must convert.
fn cases() -> Vec<(&'static str, Program)> {
    vec![
        ("wave_lane_mask", wave_lane_mask(Options::default())),
        (
            "wave_lane_mask_host_wave32",
            wave_lane_mask(Options {
                host_wave32: true,
                ..Options::default()
            }),
        ),
        (
            "wave_lane_mask_narrow",
            wave_lane_mask(Options {
                host_wave32: true,
                narrow_waves: true,
                ..Options::default()
            }),
        ),
        ("wave64_plain_store", wave64_plain_store(Options::default())),
        ("wave64_lane_index", wave64_lane_index(Options::default())),
        ("read_first_lane_wave32", read_first_lane(false, Options::default())),
        ("read_first_lane_wave64", read_first_lane(true, Options::default())),
        (
            "read_first_lane_wave64_host_wave32",
            read_first_lane(
                true,
                Options {
                    host_wave32: true,
                    ..Options::default()
                },
            ),
        ),
        (
            "wave64_lane_index_host_wave32",
            wave64_lane_index(Options {
                host_wave32: true,
                ..Options::default()
            }),
        ),
        ("wave64_reduction", wave64_reduction(Options::default())),
        (
            "wave64_reduction_host_wave32",
            wave64_reduction(Options {
                host_wave32: true,
                ..Options::default()
            }),
        ),
        (
            "wave64_reduction_narrow",
            wave64_reduction(Options {
                host_wave32: true,
                narrow_waves: true,
                ..Options::default()
            }),
        ),
        ("wave64_literal_mask", wave64_literal_mask(Options::default())),
        (
            "wave64_literal_mask_host_wave32",
            wave64_literal_mask(Options {
                host_wave32: true,
                ..Options::default()
            }),
        ),
        ("i64_arithmetic", i64_arithmetic()),
        ("u64_mad", u64_mad()),
        ("typed_buffer_roundtrip", typed_buffer_roundtrip()),
        (
            "typed_buffer_roundtrip_view_marks",
            with_options(typed_buffer_roundtrip(), Options {
                view_marks: true,
                ..Options::default()
            }),
        ),
        ("buffer_atomic", buffer_atomic()),
        ("group_barrier", group_barrier()),
        ("structured_buffer", structured_buffer()),
        ("compute_derivatives", compute_derivatives()),
        ("compute_bias_gradients", compute_bias_gradients()),
        ("control_flow_early_return", control_flow_early_return()),
        (
            "image_atomic_64_locks",
            image_atomic_64(Options {
                atomic_locks: true,
                ..Options::default()
            }),
        ),
        (
            "image_atomic_64_locks_rounds",
            image_atomic_64(Options {
                atomic_locks: true,
                atomic_lock_rounds: true,
                ..Options::default()
            }),
        ),
        (
            "image_atomic_64_runtime",
            image_atomic_64(Options {
                view_marks: true,
                atomic_locks: true,
                atomic_lock_rounds: true,
                bias_as_gradients: true,
                host_wave32: true,
                narrow_waves: true,
                ..Options::default()
            }),
        ),
    ]
}

/// A copy of `program` with different translation options.
fn with_options(mut program: Program, options: Options) -> Program {
    program.options = options;
    program
}

/// Every construct the emitter produces for a compute stage converts with
/// status 0. This is the permanent regression for the Cycle 36 `IRCom…`
/// refusals: a failed case names itself in the printed verdict.
#[test]
fn every_compute_construct_converts() {
    let (worker, library) = match converter_paths() {
        Ok(paths) => paths,
        Err(reason) => {
            eprintln!("c37conv verdict: case=all status=skip ({reason})");
            return;
        }
    };

    let mut failures = Vec::new();
    for (name, program) in cases() {
        let dxil = match emitted_dxil(&program) {
            Ok(dxil) => dxil,
            Err(error) => {
                println!("c37conv verdict: case={name} status=1 (emit: {error})");
                failures.push(format!("{name}: emit refused: {error}"));
                continue;
            }
        };
        if let Some(dir) = std::env::var_os("C37_DUMP_DIR") {
            // Diagnosis only: write the DXIL part so `llvm-dis` can read the
            // emitted bitcode. Never part of the assertion.
            let dir = PathBuf::from(dir);
            let _ = std::fs::create_dir_all(&dir);
            if let Ok(container) = dxbc::Container::parse(&dxil) {
                if let Some(part) = container.part(victory_shader::FourCC(*b"DXIL")) {
                    let _ = std::fs::write(dir.join(format!("{name}.bc")), part.data);
                }
            }
            let _ = std::fs::write(dir.join(format!("{name}.dxbc")), &dxil);
        }
        match convert(&worker, &library, &dxil) {
            Ok(()) => println!("c37conv verdict: case={name} status=0"),
            Err(error) => {
                println!("c37conv verdict: case={name} status=1 ({error})");
                failures.push(format!("{name}: conversion refused: {error}"));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} compute construct(s) did not convert:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

// ----- Cycle 40: the host's second stage -----------------------------------
//
// The converter returning bytes is only the first half of what a compute
// registration does. The host then hands those bytes to Metal's own library
// compiler (`newLibraryWithData:error:`) and builds an
// `MTLComputePipelineState` from the kernel. Boot #94's 224 compute pipelines
// were refused at *that* stage: its reason began
// `<path> compilation failed: IRCom…`, which is Metal's library/compiler
// `NSError`, not the converter's `IRError`. `every_compute_construct_converts`
// cannot see it because it stops at status 0. This test runs the whole path so
// an emitted construct that only fails the host's second stage names itself.

/// Cycle 40: every compute construct's metallib loads and builds a pipeline
/// state on the real Metal device.
#[test]
fn every_compute_metallib_loads_as_a_pipeline_state() {
    let (worker, library) = match converter_paths() {
        Ok(paths) => paths,
        Err(reason) => {
            eprintln!("c40conv verdict: case=all status=skip ({reason})");
            return;
        }
    };
    let Some(_lock) = GpuLock::acquire() else {
        eprintln!("c40conv verdict: case=all status=skip (another GPU run holds the lock)");
        return;
    };
    let device = metal_device();
    let _pool = AutoreleasePool::new();

    let mut failures = Vec::new();
    for (name, program) in cases().into_iter().chain(extra_cases()) {
        let dxil = match emitted_dxil(&program) {
            Ok(dxil) => dxil,
            Err(error) => {
                println!("c40conv verdict: case={name} status=1 (emit: {error})");
                failures.push(format!("{name}: emit refused: {error}"));
                continue;
            }
        };
        let metallib = match convert_metallib(&worker, &library, &dxil) {
            Ok(metallib) => metallib,
            Err(error) => {
                println!("c40conv verdict: case={name} status=1 (converter: {error})");
                failures.push(format!("{name}: conversion refused: {error}"));
                continue;
            }
        };
        let declared =
            victory_metal::macos::registry::compute_threadgroup_from_dxil_container(&dxil);
        match load_compute_pipeline(device, &metallib, "main") {
            Ok(pipeline_threads) => {
                // The host registers the pipeline with the container's `PSV0`
                // size: the kernel's own `maxTotalThreadsPerThreadgroup` must
                // agree, or Metal refuses the PSO exactly as it refused the
                // mesh pipeline in Boot #94 ("Kernel specified max total
                // threads per threadgroup (X) must match compute pipeline
                // specified max total threads per threadgroup (Y)").
                match declared {
                    None => {
                        println!(
                            "c40conv verdict: case={name} status=1 (threadgroup: PSV0 has no \
                             compute size)"
                        );
                        failures.push(format!(
                            "{name}: the container carries no PSV0 compute threadgroup"
                        ));
                        continue;
                    }
                    Some(declared) => {
                        let declared = (declared[0] * declared[1] * declared[2]) as usize;
                        if pipeline_threads != declared {
                        println!(
                            "c40conv verdict: case={name} status=1 (threadgroup: psv0={declared} \
                             kernel={pipeline_threads})"
                        );
                            failures.push(format!(
                                "{name}: PSV0 declares {declared} threads, the kernel states \
                                 {pipeline_threads}"
                            ));
                            continue;
                        }
                    }
                }
                println!("c40conv verdict: case={name} status=0");
            }
            Err(error) => {
                println!("c40conv verdict: case={name} status=1 (metal: {error})");
                failures.push(format!("{name}: Metal refused the metallib: {error}"));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} compute construct(s) passed the converter but not Metal:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// Emission shapes the Cycle 37 list does not exercise: the opt-in atomic
/// `umax` reduction on the full runtime option set, and a plain 2D image store
/// (a texture UAV written by `image_store`, a construct a compute world's
/// material resolve uses and Cycle 37 never covered).
fn extra_cases() -> Vec<(&'static str, Program)> {
    vec![
        (
            "image_atomic_64_umax",
            image_atomic_64(Options {
                atomic_locks: true,
                atomic_lock_rounds: true,
                atomic_umax: true,
                view_marks: true,
                bias_as_gradients: true,
                host_wave32: true,
                narrow_waves: true,
                ..Options::default()
            }),
        ),
        ("image_store_2d_xyzw", image_store_2d(0xF)),
        ("image_store_2d_xy", image_store_2d(0x3)),
        // A multi-dimensional console threadgroup: the container's `PSV0`
        // size and the kernel's `maxTotalThreadsPerThreadgroup` must agree.
        (
            "wave64_plain_store_threads_8x4",
            Program {
                threads: [8, 4, 1],
                ..wave64_plain_store(Options {
                    host_wave32: true,
                    narrow_waves: true,
                    ..Options::default()
                })
            },
        ),
    ]
}

/// SMEM `s_load_dwordx8 s[dst:dst+7], s[base:base+1], offset`.
const fn s_load_dwordx8(dst: u8, base: u8, offset: u32) -> [u32; 2] {
    [
        0x3D << 26 | 3 << 18 | (dst as u32) << 6 | (base as u32 >> 1),
        125 << 25 | offset,
    ]
}

/// MIMG `image_store vdata, vaddr, s[srsrc:srsrc+7] dmask:2D unorm`.
const fn mimg_store_2d(vdata: u8, vaddr: u8, srsrc: u8, dmask: u8) -> [u32; 2] {
    [
        0x3C << 26 | 0x08 << 18 | 1 << 12 | (dmask as u32) << 8 | 1 << 3,
        (srsrc as u32 >> 2) << 16 | (vdata as u32) << 8 | vaddr as u32,
    ]
}

/// A 2D texture UAV written by two `image_store`s: the first fills all four
/// channels, the second stores `dmask` channels. Root constants s0..s10 (the
/// fill, the data and the texel) with the texture's table at user data 12.
fn image_store_2d(dmask: u8) -> Program {
    let mut w = vec![s_mov_b32(13, 0x80)]; // s13 = 0: the table's high dword
    w.extend(s_load_dwordx8(16, 12, 0));
    w.extend([vop1(0x001, 4, 8), vop1(0x001, 5, 9)]); // texel s8, s9
    for k in 0..4u8 {
        w.push(vop1(0x001, k, u16::from(k)));
    }
    w.extend(mimg_store_2d(0, 4, 16, 0xF));
    for k in 0..4u8 {
        w.push(vop1(0x001, k, u16::from(4 + k)));
    }
    w.extend(mimg_store_2d(0, 4, 16, dmask));
    w.push(S_ENDPGM);
    Program {
        words: w,
        wave64: false,
        vgprs: 8,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 12,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 12,
                slot: 1,
            },
        ],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 12,
            slot: 1,
        }],
        threads: [1, 1, 1],
        lds_bytes: 0,
        options: Options::default(),
    }
}

// ----- minimal Metal / Objective-C glue ------------------------------------

type Id = *mut std::ffi::c_void;
type Sel = *mut std::ffi::c_void;

#[link(name = "objc")]
unsafe extern "C" {
    fn objc_msgSend();
    fn objc_getClass(name: *const std::ffi::c_char) -> Id;
    fn sel_registerName(name: *const std::ffi::c_char) -> Sel;
    fn objc_autoreleasePoolPush() -> *mut std::ffi::c_void;
    fn objc_autoreleasePoolPop(pool: *mut std::ffi::c_void);
}

#[link(name = "Metal", kind = "framework")]
unsafe extern "C" {
    fn MTLCreateSystemDefaultDevice() -> Id;
}

#[link(name = "System")]
unsafe extern "C" {
    fn dispatch_data_create(
        buffer: *const std::ffi::c_void,
        size: usize,
        queue: *mut std::ffi::c_void,
        destructor: *mut std::ffi::c_void,
    ) -> Id;
}

fn sel(name: &std::ffi::CStr) -> Sel {
    // SAFETY: `name` is a valid NUL-terminated C string.
    unsafe { sel_registerName(name.as_ptr()) }
}

fn metal_device() -> Id {
    // SAFETY: `MTLCreateSystemDefaultDevice` has no preconditions.
    let device = unsafe { MTLCreateSystemDefaultDevice() };
    assert!(!device.is_null(), "no Metal device");
    device
}

struct AutoreleasePool {
    token: *mut std::ffi::c_void,
}

impl AutoreleasePool {
    fn new() -> Self {
        // SAFETY: pushing an autorelease pool is valid on any OS thread.
        let token = unsafe { objc_autoreleasePoolPush() };
        Self { token }
    }
}

impl Drop for AutoreleasePool {
    fn drop(&mut self) {
        if !self.token.is_null() {
            // SAFETY: `token` came from the matching push on this thread.
            unsafe { objc_autoreleasePoolPop(self.token) };
        }
    }
}

unsafe fn send_id0(target: Id, s: Sel) -> Id {
    type Fn = unsafe extern "C" fn(Id, Sel) -> Id;
    // SAFETY: caller supplies a live receiver and an object-returning selector.
    unsafe {
        let f: Fn = std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
        f(target, s)
    }
}

unsafe fn send_id1(target: Id, s: Sel, a0: Id) -> Id {
    type Fn = unsafe extern "C" fn(Id, Sel, Id) -> Id;
    // SAFETY: caller supplies a live receiver and one object argument.
    unsafe {
        let f: Fn = std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
        f(target, s, a0)
    }
}

unsafe fn send_id_err(target: Id, s: Sel, a0: Id, err: *mut Id) -> Id {
    type Fn = unsafe extern "C" fn(Id, Sel, Id, *mut Id) -> Id;
    // SAFETY: caller supplies a live receiver and an `NSError **` slot.
    unsafe {
        let f: Fn = std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
        f(target, s, a0, err)
    }
}

unsafe fn send_id_cstr(target: Id, s: Sel, text: *const std::ffi::c_char) -> Id {
    type Fn = unsafe extern "C" fn(Id, Sel, *const std::ffi::c_char) -> Id;
    // SAFETY: caller supplies a live receiver and a NUL-terminated C string.
    unsafe {
        let f: Fn = std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
        f(target, s, text)
    }
}

unsafe fn send_usize0(target: Id, s: Sel) -> usize {
    type Fn = unsafe extern "C" fn(Id, Sel) -> usize;
    // SAFETY: caller supplies a live receiver and an NSUInteger selector.
    unsafe {
        let f: Fn = std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
        f(target, s)
    }
}

unsafe fn send_cstr0(target: Id, s: Sel) -> *const std::ffi::c_char {
    type Fn = unsafe extern "C" fn(Id, Sel) -> *const std::ffi::c_char;
    // SAFETY: caller supplies a live receiver and a C-string selector.
    unsafe {
        let f: Fn = std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
        f(target, s)
    }
}

fn nsstring(text: &str) -> Id {
    let text = std::ffi::CString::new(text).expect("entry name has no NUL");
    // SAFETY: `objc_getClass` returns the class object for a valid name.
    let cls = unsafe { objc_getClass(c"NSString".as_ptr()) };
    assert!(!cls.is_null(), "no NSString class");
    // SAFETY: `cls` is `NSString` and `text` is a valid C string.
    let string = unsafe { send_id_cstr(cls, sel(c"stringWithUTF8String:"), text.as_ptr()) };
    assert!(!string.is_null(), "NSString creation failed");
    string
}

fn nserror_message(error: Id) -> String {
    if error.is_null() {
        return "unknown Metal error".to_string();
    }
    // SAFETY: `error` is an `NSError *`; `localizedDescription` is autoreleased.
    let description = unsafe { send_id0(error, sel(c"localizedDescription")) };
    if description.is_null() {
        return "unknown Metal error".to_string();
    }
    // SAFETY: `description` is an `NSString *`; `UTF8String` is valid inside the pool.
    let utf8 = unsafe { send_cstr0(description, sel(c"UTF8String")) };
    if utf8.is_null() {
        return "unknown Metal error".to_string();
    }
    // SAFETY: `UTF8String` returns a NUL-terminated C string.
    unsafe { std::ffi::CStr::from_ptr(utf8) }
        .to_string_lossy()
        .into_owned()
}

/// The host's compute registration tail: library, kernel, pipeline state.
fn load_compute_pipeline(device: Id, metallib: &[u8], entry: &str) -> Result<usize, String> {
    if metallib.is_empty() {
        return Err("the converter returned no metallib".to_string());
    }
    // SAFETY: the buffer is valid for `metallib.len()` during the call; a null
    // queue and destructor request the copying path.
    let data = unsafe {
        dispatch_data_create(
            metallib.as_ptr().cast(),
            metallib.len(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    };
    if data.is_null() {
        return Err("dispatch_data_create failed".to_string());
    }
    let mut error: Id = std::ptr::null_mut();
    // SAFETY: `device` is live, `data` a dispatch data object, `error` an out slot.
    let library =
        unsafe { send_id_err(device, sel(c"newLibraryWithData:error:"), data, &mut error) };
    if library.is_null() {
        return Err(format!(
            "newLibraryWithData: {}",
            nserror_message(error)
        ));
    }
    let name = nsstring(entry);
    // SAFETY: `library` is a live `MTLLibrary` and `name` an `NSString`.
    let function = unsafe { send_id1(library, sel(c"newFunctionWithName:"), name) };
    if function.is_null() {
        return Err(format!("entry point `{entry}` not found"));
    }
    // MTLFunctionTypeKernel == 3.
    // SAFETY: `function` is a live `MTLFunction`.
    let kind = unsafe { send_usize0(function, sel(c"functionType")) };
    if kind != 3 {
        return Err(format!("entry point `{entry}` is not a kernel (type {kind})"));
    }
    let mut error: Id = std::ptr::null_mut();
    // SAFETY: `device` is live, `function` a live `MTLFunction`, `error` an out slot.
    let pipeline = unsafe {
        send_id_err(
            device,
            sel(c"newComputePipelineStateWithFunction:error:"),
            function,
            &mut error,
        )
    };
    if pipeline.is_null() {
        return Err(format!(
            "newComputePipelineStateWithFunction: {}",
            nserror_message(error)
        ));
    }
    // SAFETY: `pipeline` is a live `MTLComputePipelineState`.
    let threads = unsafe { send_usize0(pipeline, sel(c"maxTotalThreadsPerThreadgroup")) };
    Ok(threads)
}

// ----- shared GPU lock ------------------------------------------------------

struct GpuLock {
    path: PathBuf,
}

impl GpuLock {
    /// Takes `/tmp/victory-gpu.lock` (an atomic `mkdir`), waiting up to two
    /// minutes for another run and reclaiming a lock whose owner is gone.
    fn acquire() -> Option<Self> {
        let path = PathBuf::from("/tmp/victory-gpu.lock");
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(120);
        loop {
            match std::fs::create_dir(&path) {
                Ok(()) => {
                    let pid = std::process::id();
                    let _ = std::fs::write(path.join("owner"), format!("{pid} 0\n"));
                    return Some(Self { path });
                }
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                    if lock_owner_is_gone(&path) {
                        let _ = std::fs::remove_dir_all(&path);
                        continue;
                    }
                    if std::time::Instant::now() >= deadline {
                        return None;
                    }
                    std::thread::sleep(std::time::Duration::from_secs(1));
                }
                Err(_) => return None,
            }
        }
    }
}

/// Whether the recorded owner PID is gone (or the record is too old to trust).
fn lock_owner_is_gone(path: &std::path::Path) -> bool {
    let owner = std::fs::read_to_string(path.join("owner")).unwrap_or_default();
    let pid = owner
        .split_whitespace()
        .next()
        .and_then(|pid| pid.parse::<u32>().ok());
    let Some(pid) = pid else {
        return std::fs::metadata(path)
            .and_then(|m| m.modified())
            .ok()
            .and_then(|t| t.elapsed().ok())
            .is_some_and(|age| age.as_secs() > 600);
    };
    // SAFETY: `kill(pid, 0)` only probes for existence; it signals nothing.
    unsafe { libc_kill(pid as i32, 0) != 0 }
}

unsafe extern "C" {
    #[link_name = "kill"]
    fn libc_kill(pid: i32, sig: i32) -> i32;
}

impl Drop for GpuLock {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}
