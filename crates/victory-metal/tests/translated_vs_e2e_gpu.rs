//! Cycle 29 hardware proof: **our own translated DXIL**, not a hand-written
//! MSL fixture, covers the two vertex shapes the real drawing pipelines use.
//!
//! `vertexless_fullscreen_gpu` already proved that a hand-written MSL vertex
//! function of the `p1`/`p3` shape covers a target, and `vertex_stage_gpu`
//! proved that a converted stage-in vertex program with a fragment-stage root
//! CBV draws. Neither covers the two shapes this file does, end to end:
//!
//! 1. a console program that reads no vertex buffer, synthesises the
//!    full-screen triangle from the vertex id, exports `pos0`, with a pixel
//!    program exporting one constant colour, no vertex descriptor and no
//!    vertex buffer bound (the `p1`/`p3` shape);
//! 2. a console program with one `R32G32_FLOAT` position input over a ±32765
//!    range multiplied by a scale the **vertex stage** reads from a root
//!    buffer view (CBV), a pixel program exporting a different constant
//!    colour, and the draw's real sixteen-byte wire stride (the `p6` shape).
//!
//! Both vertex programs are this repository's own synthetic console code,
//! lowered by `victory_shader::emit`, given a translated `RTS0`, converted by
//! Apple's Metal Shader Converter through the real `victory-irconverter`
//! worker, and drawn on the real GPU through `DirectMetalTransport`. The
//! hardware visibility counter says how many fragments reached the tests, and
//! the colour target is read back and compared exactly.
//!
//! Cases 3 to 6 take the same two shapes to the boundaries boot #58 measured:
//!
//! 3. case 1's program and state drawn into a 3,840 x 2,160 target, which
//!    excludes the target's size or extent as the reason no fragment lands;
//! 4. a vertex program that exports four clip-position channels while the
//!    console `OSG1` it is emitted with declares three, the suspected root
//!    cause (`sv-position-w` when hardware drops every fragment);
//! 5. a vertex program exporting `pos0` whose output signature also declares
//!    `SV_ClipDistance` that nothing writes (`clip-distance` when the clipper
//!    drops the geometry);
//! 6. the `p6` wire shape: two `uchar_norm4` rows then a `float2` position at
//!    offset 8 of a sixteen-byte strand, scaled by a root view the vertex
//!    stage reads, exporting `w = 1.0`.
//!
//! Each case publishes one measured line:
//!
//! ```text
//! e2e verdict: case=<n> samples=<n> pixels=<n>/<n> first_failing_link=<word>
//! ```
//!
//! `first_failing_link` names the first link the observations cannot exclude:
//! `dxil`, `rts0`, `vrab`, `argbuf-buffer2`, `useresource-stages`,
//! `sv-position-w`, `clip-distance`, `stage-in`, or `none` when the case
//! passed. A case that reproduces `samples == 0` is a success for this task:
//! it is the whole bug in a one-second reproducer, and the assertions are
//! deliberately kept honest so the regression run reports it. Cases 4 and 5
//! may measure zero samples on purpose; their verdict line names the link and
//! their assertions check the measured outcome rather than assume it.
//!
//! Clean-room: one small synthetic program per stage, one index buffer, one
//! vertex stream, one constant colour, no guest binary, path, asset or dump.
//! The test takes no outer GPU lock (ADR-089); `--test-threads=1` serialises
//! it and the harness wraps the binary.
//!
//! ```text
//! export PATH="/opt/homebrew/opt/rustup/bin:$PATH";
//! cargo test --locked -p victory-metal --target aarch64-apple-darwin \
//!   --test translated_vs_e2e_gpu -- --test-threads=1 --nocapture
//! ```

#![cfg(target_os = "macos")]

use std::collections::HashMap;
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::ptr::null_mut;
use std::time::Duration;

use victory_metal::MetalTransport;
use victory_metal::VmBufferId;
use victory_metal::compiler_pool::{CompileJob, CompilerPool, PoolConfig};
use victory_metal::macos::bindings::{
    ReflectedStage, RootParameterKind, RootParameterMap, RootSignatureLayout,
};
use victory_metal::macos::device::{DirectMetalTransport, PipelineAbi, reset_draw_visibility};
use victory_metal::macos::draw_probe;
use victory_metal::macos::registry::{
    FunctionRole, PipelineStage as RegistryPipelineStage, PipelineState, StageLibrary, TextureFormat,
};
use victory_metal::macos::render::PixelFormat;
use victory_metal::macos::trace;
use victory_metal::macos::vertex_layout::{
    VertexAttribute, VertexFormat, VertexLayout, VertexSlot, VertexStepFunction,
};
use victory_metal::wire::ReplyStatus;
use victory_metal::wire_v3::{
    BeginRenderPass, ColorAttachment, CommandV3, CullMode, DrawIndexedState, FillMode,
    FrontFaceWinding, IndexBufferBinding, IndexFormat, LoadOp, PipelineRef, PrimitiveTopology,
    RasterizerState, RootBufferView, ScissorRect, StoreOp, SubmissionV3, VertexBuffer,
    VertexBufferSet, Viewport,
};
use victory_shader::emit::{
    HostShader, Options, PositionRow, PositionSource, ROOT_CBV_SPACE, SignatureFlags, emit,
    emit_with_row, translated_pipeline_root_signature,
};
use victory_shader::native::{
    HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, Usage, UsedResource,
    VsInput,
};
use victory_shader::{Container, FourCC, io, ir, resource, structure};

/// Attachment edge in texels.
const EDGE: u32 = 64;
/// Pixels in the attachment.
const PIXELS: usize = (EDGE * EDGE) as usize;
/// Case 3's attachment: the guest's 3,840 x 2,160 surface.
const FULL_WIDTH: u32 = 3840;
const FULL_HEIGHT: u32 = 2160;
/// Pixels in case 3's attachment.
const FULL_PIXELS: usize = (FULL_WIDTH * FULL_HEIGHT) as usize;
/// The draw's real wire stride for the stage-in case: `R32G32_FLOAT` plus
/// padding, the pitch the console draw used. Not chosen to look right.
const WIRE_STRIDE: u32 = 16;
/// Scale written into the root CBV: an exact power of two, so the product of
/// a ±32765 position and this scale is exact on the GPU and coverage is
/// decided by geometry alone.
const CBV_SCALE: f32 = 1.0 / 32768.0;

/// Inline constant codes in AMD's encoding.
const ZERO: u16 = 128;
/// Inline integer constant `1` (codes 128..192 are the integers `0..=64`).
const INT_ONE: u16 = 129;
/// Inline integer constant `-1` (codes 193..208 are the integers `-1..=-16`).
const INT_MINUS_ONE: u16 = 193;
const HALF: u16 = 240;
const ONE: u16 = 242;
const MINUS_ONE: u16 = 243;
const FOUR: u16 = 246;

/// Case 1's constant colour: `(0.0, 1.0, 0.5, 1.0)`. `0.5` is an exact
/// unorm8 value (128) and an inline constant, so the readback is compared
/// exactly.
const COLOUR_VERTEXLESS: [u8; 4] = [0, 255, 128, 255];
const VERTEXLESS_CONSTANTS: [u16; 4] = [ZERO, ONE, HALF, ONE];
/// Case 2's constant colour: opaque red, distinct from case 1.
const COLOUR_STAGE_IN: [u8; 4] = [255, 0, 0, 255];
const STAGE_IN_CONSTANTS: [u16; 4] = [ONE, ZERO, ZERO, ONE];
/// Case 4's constant colour: opaque blue. Its program exports the same
/// geometry as case 1, so a fragment that reaches the target is the only
/// difference between passing and the reproducer.
const COLOUR_THREE_COLUMN: [u8; 4] = [0, 0, 255, 255];
const THREE_COLUMN_CONSTANTS: [u16; 4] = [ZERO, ZERO, ONE, ONE];
/// Case 5's constant colour: opaque yellow.
const COLOUR_CLIP: [u8; 4] = [255, 255, 0, 255];
const CLIP_CONSTANTS: [u16; 4] = [ONE, ONE, ZERO, ONE];
/// Case 6's constant colour: opaque magenta.
const COLOUR_P6: [u8; 4] = [255, 0, 255, 255];
const P6_CONSTANTS: [u16; 4] = [ONE, ZERO, ONE, ONE];
/// Case 7's constant colour: opaque cyan. Case 7 draws case 1's geometry with
/// the clip position's `z` taken from a leftover, so a pixel here is the
/// observation that the classification changed no value.
const COLOUR_LAUNDERED: [u8; 4] = [0, 255, 255, 255];
const LAUNDERED_CONSTANTS: [u16; 4] = [ZERO, ONE, ONE, ONE];
/// Case 8's constant colour: opaque purple, `(0.5, 0, 0.5, 1)`.
const COLOUR_THREE_EXPORT: [u8; 4] = [128, 0, 128, 255];
const THREE_EXPORT_CONSTANTS: [u16; 4] = [HALF, ZERO, HALF, ONE];

/// Clear colour `0, 0, 0, 1` as float.
const CLEAR_FLOAT: [f64; 4] = [0.0, 0.0, 0.0, 1.0];

/// Pipeline handles.
const HANDLE_VERTEXLESS: u64 = 0xC291;
const HANDLE_STAGE_IN: u64 = 0xC292;
const HANDLE_FULL_TARGET: u64 = 0xC293;
const HANDLE_THREE_COLUMN: u64 = 0xC294;
const HANDLE_CLIP: u64 = 0xC295;
const HANDLE_P6: u64 = 0xC296;
const HANDLE_LAUNDERED: u64 = 0xC297;
const HANDLE_THREE_EXPORT: u64 = 0xC298;
/// Wire allocation ids.
const ALLOC_TARGET_VERTEXLESS: u64 = 1;
const ALLOC_TARGET_STAGE_IN: u64 = 2;
const ALLOC_INDEX_VERTEXLESS: u64 = 3;
const ALLOC_INDEX_STAGE_IN: u64 = 4;
const ALLOC_VERTEX_STAGE_IN: u64 = 5;
const ALLOC_CBV: u64 = 6;
const ALLOC_TARGET_FULL: u64 = 7;
const ALLOC_INDEX_FULL: u64 = 8;
const ALLOC_TARGET_THREE_COLUMN: u64 = 9;
const ALLOC_INDEX_THREE_COLUMN: u64 = 10;
const ALLOC_TARGET_CLIP: u64 = 11;
const ALLOC_INDEX_CLIP: u64 = 12;
const ALLOC_TARGET_P6: u64 = 13;
const ALLOC_INDEX_P6: u64 = 14;
const ALLOC_VERTEX_P6: u64 = 15;
const ALLOC_CBV_P6: u64 = 16;
const ALLOC_TARGET_LAUNDERED: u64 = 17;
const ALLOC_INDEX_LAUNDERED: u64 = 18;
const ALLOC_TARGET_THREE_EXPORT: u64 = 19;
const ALLOC_INDEX_THREE_EXPORT: u64 = 20;

const S_ENDPGM: u32 = 0xBF81_0000;
const S_WAITCNT_ALL: u32 = 0xBF8C_0000;
/// Signed byte offset zero on an `s_load`/`s_buffer_load`: the operand encoder
/// wants the null soffset.
const NULL_SOFFSET: u32 = 0xFA00_0000;

// ---------------------------------------------------------------------------
// AMD GFX10 encoders for the two synthetic programs.
// ---------------------------------------------------------------------------

const fn sgpr(n: u8) -> u16 {
    n as u16
}

const fn vgpr(n: u8) -> u16 {
    256 + n as u16
}

/// VOP1 `v_mov_b32 vdst, src0`.
const fn v_mov_b32(vdst: u8, src0: u16) -> u32 {
    0x7E00_0000 | (vdst as u32) << 17 | 0x01 << 9 | (src0 as u32 & 0x1FF)
}

/// VOP1 `v_cvt_f32_u32 vdst, src0`.
const fn v_cvt_f32_u32(vdst: u8, src0: u16) -> u32 {
    0x7E00_0000 | (vdst as u32) << 17 | 0x06 << 9 | (src0 as u32 & 0x1FF)
}

/// VOP2 `v_add_f32 vdst, src0, vsrc1` (`vsrc1` is a VGPR, `src0` any source).
const fn v_add_f32(vdst: u8, src0: u16, vsrc1: u8) -> u32 {
    0x0600_0000 | (vdst as u32) << 17 | (vsrc1 as u32) << 9 | (src0 as u32 & 0x1FF)
}

/// VOP2 `v_mul_f32 vdst, src0, vsrc1`.
const fn v_mul_f32(vdst: u8, src0: u16, vsrc1: u8) -> u32 {
    0x1000_0000 | (vdst as u32) << 17 | (vsrc1 as u32) << 9 | (src0 as u32 & 0x1FF)
}

/// VOP2 `v_and_b32 vdst, src0, vsrc1`.
const fn v_and_b32(vdst: u8, src0: u16, vsrc1: u8) -> u32 {
    0x3600_0000 | (vdst as u32) << 17 | (vsrc1 as u32) << 9 | (src0 as u32 & 0x1FF)
}

/// VOP2 `v_lshrrev_b32 vdst, src0, vsrc1` (result `vsrc1 >> src0`).
const fn v_lshrrev_b32(vdst: u8, src0: u16, vsrc1: u8) -> u32 {
    0x2C00_0000 | (vdst as u32) << 17 | (vsrc1 as u32) << 9 | (src0 as u32 & 0x1FF)
}

/// SOP1 `s_mov_b32 sdst, ssrc`.
const fn s_mov_b32(sdst: u8, ssrc: u16) -> u32 {
    0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | (ssrc as u32 & 0xFF)
}

// ---------------------------------------------------------------------------
// Synthetic console fixtures.
// ---------------------------------------------------------------------------

/// One input/output-signature row.
struct Row<'a> {
    name: &'a str,
    index: u32,
    /// D3D system value (`0` arbitrary, `1` position, `64` target).
    sv: u32,
    register: u32,
    mask: u8,
    /// Raw component type (`3` is float32).
    raw: u32,
}

/// A `DXBC` container from parts (the shader crate's builder is test-only).
fn build_container(parts: &[(FourCC, Vec<u8>)]) -> Vec<u8> {
    let table = 0x20 + 4 * parts.len();
    let total = table + parts.iter().map(|(_, data)| 8 + data.len()).sum::<usize>();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"DXBC");
    out.extend_from_slice(&[0; 16]);
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(parts.len() as u32).to_le_bytes());
    let mut offset = table;
    for (_, data) in parts {
        out.extend_from_slice(&(offset as u32).to_le_bytes());
        offset += 8 + data.len();
    }
    for (fourcc, data) in parts {
        out.extend_from_slice(&fourcc.0);
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(data);
    }
    out
}

/// Encodes one `ISG1`/`OSG1` signature part.
fn signature_part(rows: &[Row<'_>]) -> Vec<u8> {
    let mut names = Vec::new();
    let mut offsets = Vec::with_capacity(rows.len());
    for row in rows {
        offsets.push((8 + 32 * rows.len() + names.len()) as u32);
        names.extend_from_slice(row.name.as_bytes());
        names.push(0);
    }
    let mut out = Vec::new();
    out.extend((rows.len() as u32).to_le_bytes());
    out.extend(8u32.to_le_bytes());
    for (row, &offset) in rows.iter().zip(&offsets) {
        out.extend(0u32.to_le_bytes());
        out.extend(offset.to_le_bytes());
        out.extend(row.index.to_le_bytes());
        out.extend(row.sv.to_le_bytes());
        out.extend(row.raw.to_le_bytes());
        out.extend(row.register.to_le_bytes());
        out.extend([row.mask, 0, 0, 0]);
        out.extend(0u32.to_le_bytes());
    }
    out.extend(names);
    out
}

/// Adds the translated pipeline's `RTS0` part to an emitted container.
fn embed_root_signature(container: &[u8], blob: &[u8]) -> Vec<u8> {
    let parsed = Container::parse(container).expect("emitted container parses");
    let mut parts: Vec<(FourCC, Vec<u8>)> = parsed
        .parts
        .iter()
        .map(|part| (part.fourcc, part.data.to_vec()))
        .collect();
    parts.push((FourCC(*b"RTS0"), blob.to_vec()));
    build_container(&parts)
}

/// Runs the repository's own lowering for one console program.
fn translate(
    container: &[u8],
    native: &NativeProgram,
) -> Result<HostShader, victory_shader::ShaderError> {
    let c = Container::parse(container)?;
    let p = ir::build(&native.patched_code(), native.wave64, native.vgprs)?;
    let st = structure::structure(&p)?;
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    let raised = io::raise(&p, native)?;
    emit(&c, native, &p, &st, &raised, &res)
}

/// [`translate`], beside the clip position's provenance row: both come from
/// the one lowering, so a case can assert what a receiver of this payload is
/// told about the position it draws with (ADR-111).
fn translate_row(
    container: &[u8],
    native: &NativeProgram,
) -> Result<(HostShader, Option<PositionRow>), victory_shader::ShaderError> {
    let c = Container::parse(container)?;
    let p = ir::build(&native.patched_code(), native.wave64, native.vgprs)?;
    let st = structure::structure(&p)?;
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    let raised = io::raise(&p, native)?;
    emit_with_row(&c, native, &p, &st, &raised, &res, Options::default())
}

/// The magnitude in the stage-in stream: `32765`, the console coordinate range
/// named by the task, with room inside an exact power-of-two scale.
const POSITION_MAGNITUDE: f32 = 32765.0;

/// Case 1's vertex program: no vertex input, the full-screen triangle from the
/// vertex id.
///
/// `v4 = 4 * (id & 1) - 1`, `v5 = 4 * (id >> 1) - 1`, so ids 0, 1, 2 export
/// `(-1,-1)`, `(-1,3)`, `(3,-1)`: a triangle that covers every sample of a
/// 64x64 target. The program reads only `v0` (the hardware vertex id), so no
/// vertex descriptor or vertex buffer is involved.
fn vertexless_words() -> Vec<u32> {
    vec![
        v_and_b32(4, INT_ONE, 0),    // v4 = v0 & 1
        v_cvt_f32_u32(4, vgpr(4)),   // v4 = float(v4)
        v_mul_f32(4, FOUR, 4),       // v4 = 4.0 * v4
        v_add_f32(4, MINUS_ONE, 4),  // v4 = v4 - 1.0
        v_lshrrev_b32(5, INT_ONE, 0), // v5 = v0 >> 1
        v_cvt_f32_u32(5, vgpr(5)),   // v5 = float(v5)
        v_mul_f32(5, FOUR, 5),       // v5 = 4.0 * v5
        v_add_f32(5, MINUS_ONE, 5),  // v5 = v5 - 1.0
        v_mov_b32(6, ZERO),          // v6 = 0.0 (z)
        v_mov_b32(7, ONE),           // v7 = 1.0 (w)
        0xF800_08CF,                 // exp pos0 v5, v4, v6, v7 done
        0x0706_0405,
        S_ENDPGM,
    ]
}

fn vertexless_vertex() -> Result<HostShader, victory_shader::ShaderError> {
    vertexless_vertex_with_position_mask(0xF)
}

/// Case 1's program emitted with a console `OSG1` that declares `mask`
/// channels for `SV_Position`. The program always exports four channels, so a
/// mask narrower than `0xF` is exactly case 4's contradiction: four clip
/// position channels enabled by the lowering, three declared by the signature
/// it was emitted with.
fn vertexless_vertex_with_position_mask(
    mask: u8,
) -> Result<HostShader, victory_shader::ShaderError> {
    let words = vertexless_words();
    let native = NativeProgram {
        stage: HwStage::Vs,
        wave64: false,
        vgprs: 8,
        layout: Vec::new(),
        used: Vec::new(),
        io: StageIo::Vs {
            inputs: Vec::new(),
            outputs: Vec::new(),
        },
        code: words.iter().flat_map(|word| word.to_le_bytes()).collect(),
    };
    // No ISG row: the program reads no fetched attribute.
    let isg = signature_part(&[]);
    let osg = signature_part(&[Row {
        name: "SV_Position",
        index: 0,
        sv: 1,
        register: 0,
        mask,
        raw: 3,
    }]);
    let container = build_container(&[(FourCC::ISG1, isg), (FourCC::OSG1, osg)]);
    translate(&container, &native)
}

/// The vertexless shape around `words`, emitted with a console `OSG1` that
/// declares `mask` channels for `SV_Position`, beside the provenance row the
/// same lowering produced.
fn vertexless_row(
    words: &[u32],
    mask: u8,
) -> Result<(HostShader, Option<PositionRow>), victory_shader::ShaderError> {
    let native = NativeProgram {
        stage: HwStage::Vs,
        wave64: false,
        vgprs: 8,
        layout: Vec::new(),
        used: Vec::new(),
        io: StageIo::Vs {
            inputs: Vec::new(),
            outputs: Vec::new(),
        },
        code: words.iter().flat_map(|word| word.to_le_bytes()).collect(),
    };
    // No ISG row: the program reads no fetched attribute.
    let isg = signature_part(&[]);
    let osg = signature_part(&[Row {
        name: "SV_Position",
        index: 0,
        sv: 1,
        register: 0,
        mask,
        raw: 3,
    }]);
    let container = build_container(&[(FourCC::ISG1, isg), (FourCC::OSG1, osg)]);
    translate_row(&container, &native)
}

/// Case 7's vertex program: case 1's triangle with `z` computed from `v1`, a
/// VGPR no instruction writes and no fetch fills, through a move and a mask.
///
/// `v1` reads as `0.0`, so the geometry is case 1's; what changes is what the
/// row says about `z`. Before this change one `v_mov` laundered the leftover
/// into `program`.
fn laundered_vertex() -> Result<(HostShader, Option<PositionRow>), victory_shader::ShaderError> {
    let words: Vec<u32> = vec![
        v_and_b32(4, INT_ONE, 0),       // v4 = v0 & 1
        v_cvt_f32_u32(4, vgpr(4)),      // v4 = float(v4)
        v_mul_f32(4, FOUR, 4),          // v4 = 4.0 * v4
        v_add_f32(4, MINUS_ONE, 4),     // v4 = v4 - 1.0
        v_lshrrev_b32(5, INT_ONE, 0),   // v5 = v0 >> 1
        v_cvt_f32_u32(5, vgpr(5)),      // v5 = float(v5)
        v_mul_f32(5, FOUR, 5),          // v5 = 4.0 * v5
        v_add_f32(5, MINUS_ONE, 5),     // v5 = v5 - 1.0
        v_mov_b32(6, vgpr(1)),          // v6 = v1: no instruction writes v1
        v_and_b32(6, INT_MINUS_ONE, 6), // v6 = v6 & -1: still only the leftover
        v_mov_b32(7, ONE),              // v7 = 1.0 (w)
        0xF800_08CF,                    // exp pos0 v5, v4, v6, v7 done
        0x0706_0405,
        S_ENDPGM,
    ];
    vertexless_row(&words, 0xF)
}

/// Case 8's vertex program: case 1's triangle exported with three channels,
/// against a console `OSG1` that declares three columns.
///
/// `exp pos0, v5, v4, v6, off done` names no fourth value. Left to the
/// element's zero initialiser, `w = 0` clips every vertex of every draw
/// (measured: 0 of 4,096 samples for three columns and 4,096 for four on the
/// identical geometry), so the draw itself is the proof that the exporter
/// stores D3D's `1.0` and declares the column.
fn three_channel_vertex() -> Result<(HostShader, Option<PositionRow>), victory_shader::ShaderError>
{
    let words: Vec<u32> = vec![
        v_and_b32(4, INT_ONE, 0),     // v4 = v0 & 1
        v_cvt_f32_u32(4, vgpr(4)),    // v4 = float(v4)
        v_mul_f32(4, FOUR, 4),        // v4 = 4.0 * v4
        v_add_f32(4, MINUS_ONE, 4),   // v4 = v4 - 1.0
        v_lshrrev_b32(5, INT_ONE, 0), // v5 = v0 >> 1
        v_cvt_f32_u32(5, vgpr(5)),    // v5 = float(v5)
        v_mul_f32(5, FOUR, 5),        // v5 = 4.0 * v5
        v_add_f32(5, MINUS_ONE, 5),   // v5 = v5 - 1.0
        v_mov_b32(6, ZERO),           // v6 = 0.0 (z)
        0xF800_08C7,                  // exp pos0 v5, v4, v6, off done (no w)
        0x0006_0405,
        S_ENDPGM,
    ];
    vertexless_row(&words, 0x7)
}

/// Case 2's vertex program: one `float2` position input over ±32765 multiplied
/// by a scale read from the vertex-stage root CBV.
///
/// `s[0:1]` is the root descriptor's address; the program builds the
/// four-dword buffer descriptor that `s_buffer_load_dwordx4` needs (the shape
/// the console compiler emits for `cbuffer.xy * position`), loads two floats
/// from it, and exports `(position.x * scale.x, position.y * scale.y, 0, 1)`.
fn stage_in_vertex() -> Result<HostShader, victory_shader::ShaderError> {
    let words: Vec<u32> = vec![
        s_mov_b32(4, sgpr(0)), // s4 = address.lo
        s_mov_b32(5, sgpr(1)), // s5 = address.hi
        s_mov_b32(6, 193),     // s6 = -1 (buffer record count)
        s_mov_b32(7, 255),     // s7 = literal descriptor word
        0x1101_4FAC,
        // s_buffer_load_dwordx4 s[8:11], s[4:7], null
        0xF428_0202,
        NULL_SOFFSET,
        S_WAITCNT_ALL,
        v_mul_f32(0, sgpr(8), 4),  // v0 = position.x * scale.x
        v_mul_f32(1, sgpr(9), 5),  // v1 = position.y * scale.y
        v_mov_b32(6, ZERO),        // v6 = 0.0 (z)
        v_mov_b32(7, ONE),         // v7 = 1.0 (w)
        0xF800_08CF,               // exp pos0 v0, v1, v6, v7 done
        0x0706_0100,
        S_ENDPGM,
    ];
    let native = NativeProgram {
        stage: HwStage::Vs,
        wave64: false,
        vgprs: 8,
        layout: vec![RootParam {
            root: RootType::Descriptor,
            table_offset_dwords: 0,
            sgprs: 2,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        used: vec![UsedResource {
            kind: ResourceType::Cbv,
            root: RootType::Descriptor,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 1,
            dwords: 2,
            user_data: 0,
            slot: 0,
        }],
        io: StageIo::Vs {
            inputs: vec![VsInput {
                usage: Usage::Generic,
                row: 0,
                mask: 0x3,
                vgpr: 4,
            }],
            outputs: Vec::new(),
        },
        code: words.iter().flat_map(|word| word.to_le_bytes()).collect(),
    };
    let isg = signature_part(&[Row {
        name: "POSITION",
        index: 0,
        sv: 0,
        register: 0,
        mask: 0x3,
        raw: 3,
    }]);
    let osg = signature_part(&[Row {
        name: "SV_Position",
        index: 0,
        sv: 1,
        register: 0,
        mask: 0xF,
        raw: 3,
    }]);
    let container = build_container(&[(FourCC::ISG1, isg), (FourCC::OSG1, osg)]);
    translate(&container, &native)
}

/// Case 5's vertex program: case 1's export with a console `OSG1` that also
/// declares `SV_ClipDistance` at row 1. Nothing exports `pos1`, so no distance
/// is stored and the declared row is unwritten. Whether the clipper then drops
/// every primitive, or the unwritten row is simply never enabled, is what the
/// case measures.
fn zero_clip_distance_vertex() -> Result<HostShader, victory_shader::ShaderError> {
    let words = vertexless_words();
    let native = NativeProgram {
        stage: HwStage::Vs,
        wave64: false,
        vgprs: 8,
        layout: Vec::new(),
        used: Vec::new(),
        io: StageIo::Vs {
            inputs: Vec::new(),
            outputs: Vec::new(),
        },
        code: words.iter().flat_map(|word| word.to_le_bytes()).collect(),
    };
    let isg = signature_part(&[]);
    let osg = signature_part(&[
        Row {
            name: "SV_Position",
            index: 0,
            sv: 1,
            register: 0,
            mask: 0xF,
            raw: 3,
        },
        Row {
            name: "SV_ClipDistance",
            index: 0,
            sv: 2,
            register: 1,
            mask: 0xF,
            raw: 3,
        },
    ]);
    let container = build_container(&[(FourCC::ISG1, isg), (FourCC::OSG1, osg)]);
    translate(&container, &native)
}

/// Case 6's vertex program: the `p6` wire shape. The input signature declares
/// two `uchar_norm4` colour rows and then the `float2` position at offset 8 of
/// the sixteen-byte strand; the program fetches only the position row (`row 2`,
/// into `v4`), scales it by the vertex-stage root view exactly as case 2 does,
/// and exports `w = 1.0`.
fn p6_vertex() -> Result<HostShader, victory_shader::ShaderError> {
    let words: Vec<u32> = vec![
        s_mov_b32(4, sgpr(0)), // s4 = address.lo
        s_mov_b32(5, sgpr(1)), // s5 = address.hi
        s_mov_b32(6, 193),     // s6 = -1 (buffer record count)
        s_mov_b32(7, 255),     // s7 = literal descriptor word
        0x1101_4FAC,
        // s_buffer_load_dwordx4 s[8:11], s[4:7], null
        0xF428_0202,
        NULL_SOFFSET,
        S_WAITCNT_ALL,
        v_mul_f32(0, sgpr(8), 4), // v0 = position.x * scale.x
        v_mul_f32(1, sgpr(9), 5), // v1 = position.y * scale.y
        v_mov_b32(6, ZERO),       // v6 = 0.0 (z)
        v_mov_b32(7, ONE),        // v7 = 1.0 (w)
        0xF800_08CF,              // exp pos0 v0, v1, v6, v7 done
        0x0706_0100,
        S_ENDPGM,
    ];
    let native = NativeProgram {
        stage: HwStage::Vs,
        wave64: false,
        vgprs: 8,
        layout: vec![RootParam {
            root: RootType::Descriptor,
            table_offset_dwords: 0,
            sgprs: 2,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        used: vec![UsedResource {
            kind: ResourceType::Cbv,
            root: RootType::Descriptor,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 1,
            dwords: 2,
            user_data: 0,
            slot: 0,
        }],
        io: StageIo::Vs {
            inputs: vec![VsInput {
                usage: Usage::Generic,
                row: 2,
                mask: 0x3,
                vgpr: 4,
            }],
            outputs: Vec::new(),
        },
        code: words.iter().flat_map(|word| word.to_le_bytes()).collect(),
    };
    // Two eight-bit colour rows then the position, in the console's order.
    let isg = signature_part(&[
        Row {
            name: "COLOR",
            index: 0,
            sv: 0,
            register: 0,
            mask: 0xF,
            raw: 3,
        },
        Row {
            name: "COLOR",
            index: 1,
            sv: 0,
            register: 1,
            mask: 0xF,
            raw: 3,
        },
        Row {
            name: "POSITION",
            index: 0,
            sv: 0,
            register: 2,
            mask: 0x3,
            raw: 3,
        },
    ]);
    let osg = signature_part(&[Row {
        name: "SV_Position",
        index: 0,
        sv: 1,
        register: 0,
        mask: 0xF,
        raw: 3,
    }]);
    let container = build_container(&[(FourCC::ISG1, isg), (FourCC::OSG1, osg)]);
    translate(&container, &native)
}

/// The pixel program: export four inline constants as the `float4` colour.
fn constant_pixel(constants: [u16; 4]) -> Result<HostShader, victory_shader::ShaderError> {
    let words: Vec<u32> = vec![
        v_mov_b32(0, constants[0]),
        v_mov_b32(1, constants[1]),
        v_mov_b32(2, constants[2]),
        v_mov_b32(3, constants[3]),
        0xF800_180F, // exp mrt0 v0, v1, v2, v3 done vm
        0x0302_0100,
        S_ENDPGM,
    ];
    let native = NativeProgram {
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 4,
        layout: Vec::new(),
        used: Vec::new(),
        io: StageIo::Ps {
            inputs: Vec::new(),
            input_addr: 0,
            db_shader_control: 0,
            patches: Vec::new(),
        },
        code: words.iter().flat_map(|word| word.to_le_bytes()).collect(),
    };
    let isg = signature_part(&[]);
    let osg = signature_part(&[Row {
        name: "SV_Target",
        index: 0,
        sv: 64,
        register: 0,
        mask: 0xF,
        raw: 3,
    }]);
    let container = build_container(&[(FourCC::ISG1, isg), (FourCC::OSG1, osg)]);
    translate(&container, &native)
}

/// The component mask of the emitted output row carrying `system_value`, if
/// the emitted container declares it. `Some(0xF)` for `SV_Position` is the
/// observation that the translated position export has its `w` channel.
fn output_row_mask(container: &[u8], system_value: u32) -> Option<u8> {
    let parsed = Container::parse(container).ok()?;
    let part = parsed.parts.iter().find(|part| part.fourcc == FourCC::OSG1)?;
    let data = part.data;
    let count = u32::from_le_bytes(data.get(0..4)?.try_into().ok()?) as usize;
    for index in 0..count {
        let row = data.get(8 + 32 * index..8 + 32 * (index + 1))?;
        let sv = u32::from_le_bytes(row.get(12..16)?.try_into().ok()?);
        if sv == system_value {
            return row.get(24).copied();
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Converter discovery.
// ---------------------------------------------------------------------------

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

fn resolve_var(name: &str) -> Option<PathBuf> {
    let raw = PathBuf::from(std::env::var_os(name)?);
    let candidates: Vec<PathBuf> = std::iter::once(raw.clone())
        .chain(std::env::current_dir().ok().map(|cwd| cwd.join(&raw)))
        .chain(std::iter::once(workspace_root().join(&raw)))
        .collect();
    candidates.into_iter().find(|path| path.is_file())
}

fn converter_paths() -> Result<(PathBuf, PathBuf), String> {
    let worker = resolve_var("VICTORY_IRCONVERTER_WORKER")
        .or_else(|| {
            let path = workspace_root().join("target/x86_64-apple-darwin/debug/victory-irconverter");
            path.is_file().then_some(path)
        })
        .ok_or_else(|| {
            "no x86_64 victory-irconverter worker (set VICTORY_IRCONVERTER_WORKER or build \
             target/x86_64-apple-darwin/debug/victory-irconverter)"
                .to_string()
        })?;
    let library = resolve_var("VICTORY_METAL_IRCONVERTER")
        .or_else(|| {
            std::env::var_os("D3DMETAL_RES")
                .map(|root| PathBuf::from(root).join("libmetalirconverter.dylib"))
                .filter(|path| path.is_file())
        })
        .or_else(|| {
            let path = PathBuf::from(std::env::var_os("HOME")?).join(
                "Library/Caches/victory-macos/target/wine-cx/lib/external/\
                 D3DMetal.framework/Versions/A/Resources/libmetalirconverter.dylib",
            );
            path.is_file().then_some(path)
        })
        .ok_or_else(|| {
            "no libmetalirconverter.dylib (set VICTORY_METAL_IRCONVERTER or D3DMETAL_RES)"
                .to_string()
        })?;
    Ok((worker, library))
}

/// Sets the converter library variable for the life of one test.
struct ConverterEnv {
    old: Option<std::ffi::OsString>,
}

impl ConverterEnv {
    fn set(library: &Path) -> Self {
        let old = std::env::var_os("VICTORY_METAL_IRCONVERTER");
        // SAFETY: this binary runs with --test-threads=1 and no other test
        // reads the variable at the same time.
        unsafe { std::env::set_var("VICTORY_METAL_IRCONVERTER", library) };
        Self { old }
    }
}

impl Drop for ConverterEnv {
    fn drop(&mut self) {
        // SAFETY: see `ConverterEnv::set`.
        unsafe {
            match &self.old {
                Some(value) => std::env::set_var("VICTORY_METAL_IRCONVERTER", value),
                None => std::env::remove_var("VICTORY_METAL_IRCONVERTER"),
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Host pages and wire helpers.
// ---------------------------------------------------------------------------

/// A page-aligned zero-copy host page.
struct HostPage {
    ptr: *mut c_void,
    len: usize,
}

impl HostPage {
    fn new(len: usize) -> Self {
        unsafe extern "C" {
            fn posix_memalign(memptr: *mut *mut c_void, alignment: usize, size: usize) -> i32;
        }
        let mut raw: *mut c_void = null_mut();
        // SAFETY: `posix_memalign` writes a valid aligned allocation.
        let rc = unsafe { posix_memalign(&mut raw, 16 * 1024, len) };
        assert_eq!(rc, 0, "posix_memalign failed");
        assert!(!raw.is_null());
        // SAFETY: `raw` is a fresh allocation of `len` writable bytes.
        unsafe { std::ptr::write_bytes(raw.cast::<u8>(), 0, len) };
        Self { ptr: raw, len }
    }

    fn write(&mut self, offset: usize, bytes: &[u8]) {
        assert!(offset + bytes.len() <= self.len, "host page write out of bounds");
        // SAFETY: the range is in bounds and `self.ptr` is live.
        unsafe {
            let destination = self.ptr.cast::<u8>().add(offset);
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), destination, bytes.len());
        }
    }

    fn raw(&self) -> *mut u8 {
        self.ptr.cast()
    }
}

impl Drop for HostPage {
    fn drop(&mut self) {
        unsafe extern "C" {
            fn free(ptr: *mut c_void);
        }
        // SAFETY: `self.ptr` came from `posix_memalign`.
        unsafe { free(self.ptr) };
    }
}

/// `float2` values at `stride` bytes per element (tail zeroed).
fn float2_bytes(values: &[[f32; 2]], stride: usize) -> Vec<u8> {
    assert!(stride >= 8, "a float2 needs eight bytes");
    let mut out = Vec::with_capacity(values.len() * stride);
    for value in values {
        let mut element = vec![0u8; stride];
        element[0..4].copy_from_slice(&value[0].to_le_bytes());
        element[4..8].copy_from_slice(&value[1].to_le_bytes());
        out.extend_from_slice(&element);
    }
    out
}

/// `p6` wire elements at `stride` bytes: two non-zero `uchar_norm4` colour rows
/// at offsets 0 and 4, then the `float2` position at offset 8.
fn p6_bytes(values: &[[f32; 2]], stride: usize) -> Vec<u8> {
    assert!(
        stride >= 16,
        "a p6 strand carries two colour rows and a float2"
    );
    let mut out = Vec::with_capacity(values.len() * stride);
    for value in values {
        let mut element = vec![0u8; stride];
        element[0..4].copy_from_slice(&[255, 0, 0, 255]);
        element[4..8].copy_from_slice(&[0, 255, 0, 255]);
        element[8..12].copy_from_slice(&value[0].to_le_bytes());
        element[12..16].copy_from_slice(&value[1].to_le_bytes());
        out.extend_from_slice(&element);
    }
    out
}

fn viewport_size(width: u32, height: u32) -> Viewport {
    Viewport {
        x: 0.0,
        y: 0.0,
        width: f64::from(width),
        height: f64::from(height),
        near: 0.0,
        far: 1.0,
    }
}

fn scissor_size(width: u32, height: u32) -> ScissorRect {
    ScissorRect {
        x: 0,
        y: 0,
        width,
        height,
    }
}

fn viewport_for(edge: u32) -> Viewport {
    viewport_size(edge, edge)
}

fn scissor_for(edge: u32) -> ScissorRect {
    scissor_size(edge, edge)
}

fn full_viewport() -> Viewport {
    viewport_for(EDGE)
}

fn full_scissor() -> ScissorRect {
    scissor_for(EDGE)
}

fn cull_none() -> RasterizerState {
    RasterizerState {
        fill: FillMode::Solid,
        cull: CullMode::None,
        front_face: FrontFaceWinding::CounterClockwise,
        depth_bias: 0,
        slope_scaled_depth_bias: 0.0,
        depth_bias_clamp: 0.0,
        depth_clip: true,
    }
}

fn colour_attachment(allocation_id: u64) -> ColorAttachment {
    ColorAttachment {
        view_format: 0,
        allocation_id,
        generation: 1,
        mip_level: 0,
        slice: 0,
        load: LoadOp::Clear,
        store: StoreOp::Store,
        clear_color: CLEAR_FLOAT,
    }
}

/// Pixel at a named coordinate of an `edge`-wide target, rows top-to-bottom.
fn pixel_at_in(pixels: &[[u8; 4]], edge: usize, x: usize, y: usize) -> [u8; 4] {
    pixels[y * edge + x]
}

/// Pixel at a named coordinate of the 64-wide target.
fn pixel_at(pixels: &[[u8; 4]], x: usize, y: usize) -> [u8; 4] {
    pixel_at_in(pixels, EDGE as usize, x, y)
}

/// The first link the observations cannot exclude, in the task's chain order.
///
/// `facts` is ordered: each entry is a link and whether the measurement holds
/// up to that point. A passing draw answers `none`; a draw with no samples
/// answers the first false link, or `fallback` when every CPU-side check held
/// and the remaining link is the one only the GPU can exercise.
fn failing_link(
    samples: u64,
    drawn: usize,
    expected: usize,
    facts: &[(&'static str, bool)],
    fallback: &'static str,
) -> &'static str {
    if samples > 0 && drawn == expected {
        return "none";
    }
    facts
        .iter()
        .find(|(_, held)| !held)
        .map_or(fallback, |(link, _)| *link)
}

/// Registers one converted vertex/fragment pair as a content-hashed graphics
/// pipeline. The state bytes and ABI are exactly what `PipelineState::encode`
/// and `PipelineAbi` produce for the converted root signature.
fn register_pipeline(
    transport: &DirectMetalTransport,
    handle: u64,
    vertex_metallib: &[u8],
    pixel_metallib: &[u8],
    state: PipelineState,
    abi: PipelineAbi,
) {
    let encoded = state.encode(RegistryPipelineStage::Graphics);
    transport
        .register_content_hashed_graphics_pipeline_stages(
            handle,
            &[
                StageLibrary {
                    role: FunctionRole::Vertex,
                    metallib: vertex_metallib,
                    entry: "main",
                },
                StageLibrary {
                    role: FunctionRole::Fragment,
                    metallib: pixel_metallib,
                    entry: "main",
                },
            ],
            &encoded,
            abi,
        )
        .expect("the translated pipeline must register");
}

/// One converted stage: metallib and reflected layout.
struct Stage {
    metallib: Vec<u8>,
    layout: RootSignatureLayout,
}

/// Converts one emitted stage, keeping a refusal as text so a case whose shape
/// the converter cannot accept publishes a verdict instead of aborting the
/// suite with a panic the regression cannot grep.
fn try_convert_stage(
    pool: &CompilerPool,
    id: u64,
    stage: u32,
    host: &HostShader,
    blob: &[u8],
    expected: ReflectedStage,
) -> Result<Stage, String> {
    let container = embed_root_signature(&host.dxil, blob);
    let compiled = pool
        .compile_with_reflection(&CompileJob {
            id,
            stage,
            entry: "main",
            dxil: &container,
        })
        .map_err(|error| error.to_string())?;
    if !compiled.metallib.starts_with(b"MTLB") {
        return Err(format!("stage {stage}: the converter returned no metallib"));
    }
    let text = std::str::from_utf8(&compiled.reflection)
        .map_err(|_| "the reflection is not UTF-8 JSON".to_string())?;
    let layout = RootSignatureLayout::from_converter_reflection_json(text)
        .map_err(|error| error.to_string())?;
    if layout.stage() != expected {
        return Err(format!(
            "stage {stage}: the converter reflected {:?}, not {expected:?}",
            layout.stage()
        ));
    }
    Ok(Stage {
        metallib: compiled.metallib,
        layout,
    })
}

/// Converts one emitted stage, panicking on refusal (the two proven shapes).
fn convert_stage(
    pool: &CompilerPool,
    id: u64,
    stage: u32,
    host: &HostShader,
    blob: &[u8],
    expected: ReflectedStage,
) -> Stage {
    try_convert_stage(pool, id, stage, host, blob, expected)
        .unwrap_or_else(|error| panic!("the stage must translate: {error}"))
}

/// The fixed word a lowering refusal is named by, when the emitter names one:
/// a named refusal is a single hyphenated token, so anything with whitespace
/// in it is not one and the verdict stays at `dxil`.
fn refusal_word(error: &victory_shader::ShaderError) -> &'static str {
    match error {
        victory_shader::ShaderError::Unsupported { what, .. }
            if !what.chars().any(char::is_whitespace) =>
        {
            what
        }
        _ => "dxil",
    }
}

// ---------------------------------------------------------------------------
// Case 1: the vertexless shape.
// ---------------------------------------------------------------------------

#[test]
fn case_1_vertexless_translated_pipeline_covers_the_target() {
    let (worker, library) = match converter_paths() {
        Ok(paths) => paths,
        Err(reason) => {
            eprintln!("PARTIAL: {reason}; case 1 skipped");
            return;
        }
    };
    let _env = ConverterEnv::set(&library);

    let vertex = match vertexless_vertex() {
        Ok(host) => host,
        Err(error) => {
            eprintln!(
                "e2e verdict: case=1 samples=0 pixels=0/{PIXELS} first_failing_link=dxil"
            );
            panic!("the vertexless console program did not translate: {error}");
        }
    };
    let pixel_host = constant_pixel(VERTEXLESS_CONSTANTS).expect("the constant pixel translates");

    // The translated root signature is empty for this shape (no bindings), but
    // the containers still carry a well-formed `RTS0`, exactly as production
    // embeds it.
    let signature = translated_pipeline_root_signature(
        &[&vertex, &pixel_host],
        SignatureFlags {
            allow_input_assembler_input_layout: true,
            ..SignatureFlags::default()
        },
    )
    .expect("root signature");
    let blob = signature.to_versioned_blob().expect("serialize root signature");
    let map = RootParameterMap::from_versioned_blob(&blob).expect("parse slot map");
    assert!(map.is_empty(), "a vertexless pipeline binds no root parameter");

    let pool = CompilerPool::new(
        PoolConfig {
            workers: 1,
            queue_depth: 4,
            job_timeout: Duration::from_secs(120),
            cache_dir: None,
            converter_version: "victory-metal-test/c29-vertexless/1".to_string(),
        },
        Some(worker),
    );
    let vs = convert_stage(&pool, 1, 1, &vertex, &blob, ReflectedStage::Vertex);
    let ps = convert_stage(&pool, 2, 2, &pixel_host, &blob, ReflectedStage::Fragment);

    // No stage-in: the emitted signature declares no attribute and the host
    // installs no descriptor.
    let derived = VertexLayout::from_dxil_container(&vertex.dxil)
        .expect("a vertexless signature lays out as no attributes");
    assert!(derived.attributes().is_empty(), "no fetched attribute");
    let position_mask = output_row_mask(&vertex.dxil, 1);

    // SAFETY: this binary runs with --test-threads=1.
    unsafe { std::env::set_var(trace::DRAW_TRACE_ENV, "1") };
    trace::reset();
    draw_probe::reset();

    let transport = DirectMetalTransport::new().expect("Metal device should open");
    let info = transport.device_info().expect("device info");
    let target = transport
        .create_render_target_2d(EDGE, EDGE, PixelFormat::Rgba8Unorm)
        .expect("colour target");
    let target_id = transport
        .register_render_target(&target)
        .expect("register target");

    let state = PipelineState {
        color_formats: vec![TextureFormat::Rgba8Unorm],
        depth_format: None,
        fragment_entry: Some("main".to_string()),
        vertex_layout: None,
        rasterizer: Some(cull_none()),
        ..PipelineState::default()
    };
    let abi = PipelineAbi::graphics(Some(vs.layout.clone()), Some(ps.layout.clone()))
        .with_root_parameters(map);
    register_pipeline(
        &transport,
        HANDLE_VERTEXLESS,
        &vs.metallib,
        &ps.metallib,
        state,
        abi,
    );

    // One page naming vertex ids only; no vertex buffer is bound.
    let mut index_page = HostPage::new(16 * 1024);
    index_page.write(0, &[0u8, 0, 1, 0, 2, 0]);
    // SAFETY: the page outlives every submission below.
    let index_id = unsafe { transport.register_zerocopy(index_page.raw(), 16 * 1024) }
        .expect("index page registers");

    let mut allocations = HashMap::new();
    allocations.insert((ALLOC_TARGET_VERTEXLESS, 1u32), VmBufferId(target_id.0));
    allocations.insert((ALLOC_INDEX_VERTEXLESS, 1u32), index_id);

    let commands = vec![
        CommandV3::BeginRenderPass(BeginRenderPass {
            colors: vec![colour_attachment(ALLOC_TARGET_VERTEXLESS)],
            depth_stencil: None,
        }),
        CommandV3::SetGraphicsPipeline(PipelineRef {
            pipeline_id: HANDLE_VERTEXLESS,
        }),
        CommandV3::SetViewport(full_viewport()),
        CommandV3::SetScissor(full_scissor()),
        CommandV3::SetPrimitiveTopology(PrimitiveTopology::TriangleList),
        // No `SetVertexBuffers`: the pipeline installs no vertex descriptor.
        CommandV3::SetIndexBuffer(IndexBufferBinding {
            allocation_id: ALLOC_INDEX_VERTEXLESS,
            generation: 1,
            offset: 0,
            length: 6,
            format: IndexFormat::Uint16,
        }),
        CommandV3::DrawIndexed(DrawIndexedState {
            index_count: 3,
            instance_count: 1,
            start_index: 0,
            base_vertex: 0,
            start_instance: 0,
        }),
        CommandV3::EndRenderPass,
    ];
    assert!(
        !commands
            .iter()
            .any(|command| matches!(command, CommandV3::SetVertexBuffers(_))),
        "the vertexless shape must not bind a vertex buffer"
    );

    reset_draw_visibility();
    let (reply, stats) = transport
        .submit_v3_with_stats(
            &SubmissionV3 {
                sequence: 2901,
                list: None,
                commands,
            },
            &allocations,
        )
        .expect("the vertexless pass must execute");
    assert_eq!(reply.status, ReplyStatus::Ok, "submission status");
    assert_eq!(stats.render_encoders, 1, "one render pass");
    transport.wait_for_gpu().expect("GPU completion");

    let pixels = transport
        .read_render_target_rgba8(&target)
        .expect("colour readback");
    let drawn = pixels.iter().filter(|pixel| **pixel == COLOUR_VERTEXLESS).count();
    let row = draw_probe::pipeline(HANDLE_VERTEXLESS);
    let samples = row.as_ref().map_or(0, |row| row.visibility_samples_passed);
    let draws = row.as_ref().map_or(0, |row| row.visibility_draws);
    let vertexless_draws = row.as_ref().map_or(0, |row| row.vertexless_draws);
    let vmvd_slots = row
        .as_ref()
        .and_then(|row| row.vmvd.as_ref())
        .map_or(0, |vmvd| vmvd.slots.len());

    // The chain the verdict walks: each fact is what the test actually
    // observed, not an assumption that the link cannot fail.
    let facts = [
        (
            "dxil",
            !vertex.dxil.is_empty() && position_mask == Some(0xF),
        ),
        ("rts0", vs.metallib.starts_with(b"MTLB") && ps.metallib.starts_with(b"MTLB")),
        ("vrab", vertexless_draws == 1 && vmvd_slots == 0),
        (
            "argbuf-buffer2",
            vs.layout.parameters().is_empty() && ps.layout.parameters().is_empty(),
        ),
        (
            "useresource-stages",
            vs.layout.stage() == ReflectedStage::Vertex
                && ps.layout.stage() == ReflectedStage::Fragment,
        ),
        ("sv-position-w", position_mask == Some(0xF)),
        ("stage-in", derived.attributes().is_empty()),
    ];
    let link = failing_link(samples, drawn, PIXELS, &facts, "vrab");

    eprintln!(
        "e2e verdict: case=1 samples={samples} pixels={drawn}/{PIXELS} first_failing_link={link}"
    );
    eprintln!(
        "e2e detail: case=1 device={} draws={draws} vertexless_draws={vertexless_draws} \
         vmvd_slots={vmvd_slots} position_mask={position_mask:?} \
         vertex_attributes={} vs_parameters={} ps_parameters={} facts={facts:?}",
        info.name_str(),
        derived.attributes().len(),
        vs.layout.parameters().len(),
        ps.layout.parameters().len(),
    );

    // Honest assertions: the measurement above is the evidence, and a case
    // that reproduces zero samples must stay red rather than be weakened.
    assert_eq!(draws, 1, "one traced indexed draw: {row:?}");
    assert!(
        samples > 0,
        "the translated vertexless pipeline must pass visibility samples: {row:?}"
    );
    assert_eq!(
        pixel_at(&pixels, 0, 0),
        COLOUR_VERTEXLESS,
        "top-left sample is drawn"
    );
    assert_eq!(
        pixel_at(&pixels, 32, 32),
        COLOUR_VERTEXLESS,
        "centre sample is drawn"
    );
    assert_eq!(
        pixel_at(&pixels, 63, 63),
        COLOUR_VERTEXLESS,
        "bottom-right sample is drawn"
    );
    assert_eq!(
        drawn, PIXELS,
        "the full-screen triangle must cover every pixel; it covered {drawn}"
    );

    transport
        .unregister_buffer(index_id)
        .expect("unregister the index page");
}

// ---------------------------------------------------------------------------
// Case 2: the stage-in + vertex-stage root CBV shape.
// ---------------------------------------------------------------------------

#[test]
fn case_2_stage_in_with_a_vertex_stage_root_cbv_covers_the_target() {
    let (worker, library) = match converter_paths() {
        Ok(paths) => paths,
        Err(reason) => {
            eprintln!("PARTIAL: {reason}; case 2 skipped");
            return;
        }
    };
    let _env = ConverterEnv::set(&library);

    let vertex = match stage_in_vertex() {
        Ok(host) => host,
        Err(error) => {
            eprintln!(
                "e2e verdict: case=2 samples=0 pixels=0/{PIXELS} first_failing_link=dxil"
            );
            panic!("the stage-in console program did not translate: {error}");
        }
    };
    let pixel_host = constant_pixel(STAGE_IN_CONSTANTS).expect("the constant pixel translates");

    let signature = translated_pipeline_root_signature(
        &[&vertex, &pixel_host],
        SignatureFlags {
            allow_input_assembler_input_layout: true,
            ..SignatureFlags::default()
        },
    )
    .expect("root signature");
    let blob = signature.to_versioned_blob().expect("serialize root signature");
    let map = RootParameterMap::from_versioned_blob(&blob).expect("parse slot map");
    assert_eq!(map.len(), 1, "one vertex-stage root CBV");

    let pool = CompilerPool::new(
        PoolConfig {
            workers: 1,
            queue_depth: 4,
            job_timeout: Duration::from_secs(120),
            cache_dir: None,
            converter_version: "victory-metal-test/c29-root-cbv/1".to_string(),
        },
        Some(worker),
    );
    let vs = convert_stage(&pool, 1, 1, &vertex, &blob, ReflectedStage::Vertex);
    let ps = convert_stage(&pool, 2, 2, &pixel_host, &blob, ReflectedStage::Fragment);

    // The emitter must have lowered the CBV read to a root CBV the host binds.
    assert_eq!(
        vertex.root_cbvs,
        vec![0],
        "the vertex stage reads one root CBV at slot 0"
    );
    let position_mask = output_row_mask(&vertex.dxil, 1);

    // The vertex descriptor must be built in the converter's signature order
    // and use the draw's real wire stride.
    let derived = VertexLayout::from_dxil_container(&vertex.dxil)
        .expect("the one-attribute signature lays out");
    assert_eq!(derived.attributes().len(), 1, "one vertex attribute");
    let float2 = VertexFormat::with_components(VertexFormat::FLOAT, 2).unwrap();
    assert_eq!(derived.attributes()[0].format, float2, "R32G32_FLOAT");
    let layout = VertexLayout::from_attributes_and_slots(
        vec![VertexAttribute {
            index: derived.attributes()[0].index,
            format: float2,
            offset: 0,
            buffer_index: 0,
            stride: WIRE_STRIDE,
        }],
        vec![VertexSlot {
            buffer_index: 0,
            stride: WIRE_STRIDE,
            step_function: VertexStepFunction::PerVertex,
            step_rate: 1,
        }],
    )
    .expect("one-slot vertex layout at the wire stride");

    // SAFETY: this binary runs with --test-threads=1.
    unsafe { std::env::set_var(trace::DRAW_TRACE_ENV, "1") };
    trace::reset();
    draw_probe::reset();

    let transport = DirectMetalTransport::new().expect("Metal device should open");
    let info = transport.device_info().expect("device info");
    let target = transport
        .create_render_target_2d(EDGE, EDGE, PixelFormat::Rgba8Unorm)
        .expect("colour target");
    let target_id = transport
        .register_render_target(&target)
        .expect("register target");

    let state = PipelineState {
        color_formats: vec![TextureFormat::Rgba8Unorm],
        depth_format: None,
        fragment_entry: Some("main".to_string()),
        vertex_layout: Some(layout),
        rasterizer: Some(cull_none()),
        ..PipelineState::default()
    };
    let abi = PipelineAbi::graphics(Some(vs.layout.clone()), Some(ps.layout.clone()))
        .with_root_parameters(map.clone());
    register_pipeline(
        &transport,
        HANDLE_STAGE_IN,
        &vs.metallib,
        &ps.metallib,
        state,
        abi,
    );

    // The vertex stream: a quad over the ±32765 console range, sixteen bytes
    // per vertex (float2 plus padding).
    let corners = [
        [-POSITION_MAGNITUDE, -POSITION_MAGNITUDE],
        [POSITION_MAGNITUDE, -POSITION_MAGNITUDE],
        [-POSITION_MAGNITUDE, POSITION_MAGNITUDE],
        [POSITION_MAGNITUDE, POSITION_MAGNITUDE],
    ];
    let mut vertex_page = HostPage::new(16 * 1024);
    vertex_page.write(0, &float2_bytes(&corners, WIRE_STRIDE as usize));
    // SAFETY: the page outlives every submission below.
    let vertex_id = unsafe { transport.register_zerocopy(vertex_page.raw(), 16 * 1024) }
        .expect("vertex page registers");

    let mut index_page = HostPage::new(16 * 1024);
    index_page.write(0, &[0u8, 0, 1, 0, 2, 0, 2, 0, 1, 0, 3, 0]);
    // SAFETY: the page outlives every submission below.
    let index_id = unsafe { transport.register_zerocopy(index_page.raw(), 16 * 1024) }
        .expect("index page registers");

    // The root CBV's contents: the exact scale in x and y, zero elsewhere.
    let mut cbv_page = HostPage::new(16 * 1024);
    let cbv_bytes = [
        CBV_SCALE.to_le_bytes(),
        CBV_SCALE.to_le_bytes(),
        0.0f32.to_le_bytes(),
        0.0f32.to_le_bytes(),
    ]
    .concat();
    cbv_page.write(0, &cbv_bytes);
    // SAFETY: the page outlives every submission below.
    let cbv_id = unsafe { transport.register_zerocopy(cbv_page.raw(), 16 * 1024) }
        .expect("root view page registers");
    assert!(
        cbv_bytes.iter().any(|byte| *byte != 0),
        "the bound root view is written, so its content is not the fault"
    );

    let mut allocations = HashMap::new();
    allocations.insert((ALLOC_TARGET_STAGE_IN, 1u32), VmBufferId(target_id.0));
    allocations.insert((ALLOC_INDEX_STAGE_IN, 1u32), index_id);
    allocations.insert((ALLOC_VERTEX_STAGE_IN, 1u32), vertex_id);
    allocations.insert((ALLOC_CBV, 1u32), cbv_id);

    let commands = vec![
        CommandV3::BeginRenderPass(BeginRenderPass {
            colors: vec![colour_attachment(ALLOC_TARGET_STAGE_IN)],
            depth_stencil: None,
        }),
        CommandV3::SetGraphicsPipeline(PipelineRef {
            pipeline_id: HANDLE_STAGE_IN,
        }),
        CommandV3::SetViewport(full_viewport()),
        CommandV3::SetScissor(full_scissor()),
        CommandV3::SetPrimitiveTopology(PrimitiveTopology::TriangleList),
        CommandV3::SetVertexBuffers(VertexBufferSet {
            start_slot: 0,
            buffers: vec![VertexBuffer {
                allocation_id: ALLOC_VERTEX_STAGE_IN,
                generation: 1,
                offset: 0,
                stride: WIRE_STRIDE,
                length: 4 * u64::from(WIRE_STRIDE),
            }],
        }),
        CommandV3::SetIndexBuffer(IndexBufferBinding {
            allocation_id: ALLOC_INDEX_STAGE_IN,
            generation: 1,
            offset: 0,
            length: 12,
            format: IndexFormat::Uint16,
        }),
        // The vertex stage's root CBV, read through the converted top-level
        // argument buffer at `buffer(2)`.
        CommandV3::SetRootBufferView(RootBufferView {
            slot: 0,
            allocation_id: ALLOC_CBV,
            generation: 1,
            offset: 0,
            length: cbv_bytes.len() as u64,
        }),
        CommandV3::DrawIndexed(DrawIndexedState {
            index_count: 6,
            instance_count: 1,
            start_index: 0,
            base_vertex: 0,
            start_instance: 0,
        }),
        CommandV3::EndRenderPass,
    ];

    reset_draw_visibility();
    let (reply, stats) = transport
        .submit_v3_with_stats(
            &SubmissionV3 {
                sequence: 2902,
                list: None,
                commands,
            },
            &allocations,
        )
        .expect("the stage-in pass must execute");
    assert_eq!(reply.status, ReplyStatus::Ok, "submission status");
    assert_eq!(stats.render_encoders, 1, "one render pass");
    transport.wait_for_gpu().expect("GPU completion");

    let pixels = transport
        .read_render_target_rgba8(&target)
        .expect("colour readback");
    let drawn = pixels.iter().filter(|pixel| **pixel == COLOUR_STAGE_IN).count();
    let row = draw_probe::pipeline(HANDLE_STAGE_IN);
    let samples = row.as_ref().map_or(0, |row| row.visibility_samples_passed);
    let draws = row.as_ref().map_or(0, |row| row.visibility_draws);
    let effective_wire_stride = row.as_ref().and_then(|row| row.effective_wire_stride);

    let reflected_cbv = vs.layout.parameters().iter().find(|parameter| {
        parameter.kind() == RootParameterKind::ConstantBufferView
            && parameter.register() == 0
            && parameter.space() == ROOT_CBV_SPACE
    });
    let cbv_argument_offset = reflected_cbv.map(|parameter| parameter.argument_offset());

    // The chain the verdict walks, in the task's order.
    let facts = [
        (
            "dxil",
            vertex.root_cbvs == vec![0]
                && !vertex.dxil.is_empty()
                && position_mask == Some(0xF),
        ),
        (
            "rts0",
            map.len() == 1
                && map.slot(0).is_some_and(|slot| {
                    slot.kind() == RootParameterKind::ConstantBufferView
                        && slot.register() == 0
                        && slot.space() == ROOT_CBV_SPACE
                }),
        ),
        ("vrab", reflected_cbv.is_some()),
        (
            "argbuf-buffer2",
            vs.layout.argument_buffer_index() == 2
                && cbv_argument_offset == Some(0)
                && cbv_bytes.iter().any(|byte| *byte != 0),
        ),
        (
            "useresource-stages",
            vs.layout.stage() == ReflectedStage::Vertex && reflected_cbv.is_some(),
        ),
        ("sv-position-w", position_mask == Some(0xF)),
        (
            "stage-in",
            derived.attributes().len() == 1
                && derived.attributes()[0].format == float2
                && effective_wire_stride == Some(WIRE_STRIDE),
        ),
    ];
    let link = failing_link(samples, drawn, PIXELS, &facts, "stage-in");

    eprintln!(
        "e2e verdict: case=2 samples={samples} pixels={drawn}/{PIXELS} first_failing_link={link}"
    );
    eprintln!(
        "e2e detail: case=2 device={} draws={draws} root_cbvs={:?} vs_parameters={} \
         argbuf_index={} cbv_argument_offset={cbv_argument_offset:?} \
         effective_wire_stride={effective_wire_stride:?} position_mask={position_mask:?} \
         vertex_attributes={} facts={facts:?}",
        info.name_str(),
        vertex.root_cbvs,
        vs.layout.parameters().len(),
        vs.layout.argument_buffer_index(),
        derived.attributes().len(),
    );

    // Honest assertions: the measurement above is the evidence, and a case
    // that reproduces zero samples must stay red rather than be weakened.
    assert_eq!(draws, 1, "one traced indexed draw: {row:?}");
    assert_eq!(
        effective_wire_stride,
        Some(WIRE_STRIDE),
        "the trace must publish the draw's real sixteen-byte wire stride: {row:?}"
    );
    assert!(
        samples > 0,
        "the translated stage-in pipeline must pass visibility samples: {row:?}"
    );
    assert_eq!(
        pixel_at(&pixels, 0, 0),
        COLOUR_STAGE_IN,
        "top-left sample is drawn"
    );
    assert_eq!(
        pixel_at(&pixels, 32, 32),
        COLOUR_STAGE_IN,
        "centre sample is drawn"
    );
    assert_eq!(
        pixel_at(&pixels, 63, 63),
        COLOUR_STAGE_IN,
        "bottom-right sample is drawn"
    );
    assert_eq!(
        drawn, PIXELS,
        "the scaled quad must cover every pixel; it covered {drawn}"
    );

    for id in [vertex_id, index_id, cbv_id] {
        transport
            .unregister_buffer(id)
            .expect("unregister a test page");
    }
}

// ---------------------------------------------------------------------------
// Shared measurement helpers for cases 3 to 6.
// ---------------------------------------------------------------------------

/// What one pipeline's hardware visibility counter and descriptor census say.
struct Probe {
    samples: u64,
    draws: u64,
    vertexless_draws: u64,
    vmvd_slots: usize,
}

fn probe(handle: u64) -> Probe {
    let row = draw_probe::pipeline(handle);
    Probe {
        samples: row.as_ref().map_or(0, |row| row.visibility_samples_passed),
        draws: row.as_ref().map_or(0, |row| row.visibility_draws),
        vertexless_draws: row.as_ref().map_or(0, |row| row.vertexless_draws),
        vmvd_slots: row
            .as_ref()
            .and_then(|row| row.vmvd.as_ref())
            .map_or(0, |vmvd| vmvd.slots.len()),
    }
}

/// The command list the vertexless shape needs: a render pass into
/// `target_alloc`, the pipeline, a full viewport and scissor of `width` by
/// `height`, three index-only vertices and no vertex buffer.
fn vertexless_commands(
    handle: u64,
    target_alloc: u64,
    index_alloc: u64,
    width: u32,
    height: u32,
) -> Vec<CommandV3> {
    vec![
        CommandV3::BeginRenderPass(BeginRenderPass {
            colors: vec![colour_attachment(target_alloc)],
            depth_stencil: None,
        }),
        CommandV3::SetGraphicsPipeline(PipelineRef {
            pipeline_id: handle,
        }),
        CommandV3::SetViewport(viewport_size(width, height)),
        CommandV3::SetScissor(scissor_size(width, height)),
        CommandV3::SetPrimitiveTopology(PrimitiveTopology::TriangleList),
        CommandV3::SetIndexBuffer(IndexBufferBinding {
            allocation_id: index_alloc,
            generation: 1,
            offset: 0,
            length: 6,
            format: IndexFormat::Uint16,
        }),
        CommandV3::DrawIndexed(DrawIndexedState {
            index_count: 3,
            instance_count: 1,
            start_index: 0,
            base_vertex: 0,
            start_instance: 0,
        }),
        CommandV3::EndRenderPass,
    ]
}

/// A registered sixteen-kilobyte index page; the caller keeps it alive.
fn index_page(transport: &DirectMetalTransport, indices: &[u8]) -> (HostPage, VmBufferId) {
    let mut page = HostPage::new(16 * 1024);
    page.write(0, indices);
    // SAFETY: the returned page outlives every submission the caller makes.
    let id = unsafe { transport.register_zerocopy(page.raw(), 16 * 1024) }
        .expect("index page registers");
    (page, id)
}

/// The two converted stages of the vertexless shape and its root slot map.
struct VertexlessPair {
    vertex: Stage,
    pixel: Stage,
    map: RootParameterMap,
}

/// Signs the pair's translated root signature and converts both stages through
/// the real converter, keeping a refusal as text.
fn convert_vertexless_pair(
    worker: PathBuf,
    label: &str,
    vertex_host: &HostShader,
    pixel_host: &HostShader,
) -> Result<VertexlessPair, String> {
    let signature = translated_pipeline_root_signature(
        &[vertex_host, pixel_host],
        SignatureFlags {
            allow_input_assembler_input_layout: true,
            ..SignatureFlags::default()
        },
    )
    .map_err(|error| error.to_string())?;
    let blob = signature
        .to_versioned_blob()
        .map_err(|error| error.to_string())?;
    let map = RootParameterMap::from_versioned_blob(&blob).map_err(|error| error.to_string())?;
    let pool = CompilerPool::new(
        PoolConfig {
            workers: 1,
            queue_depth: 4,
            job_timeout: Duration::from_secs(120),
            cache_dir: None,
            converter_version: format!("victory-metal-test/{label}/1"),
        },
        Some(worker),
    );
    let vertex = try_convert_stage(&pool, 1, 1, vertex_host, &blob, ReflectedStage::Vertex)?;
    let pixel = try_convert_stage(&pool, 2, 2, pixel_host, &blob, ReflectedStage::Fragment)?;
    Ok(VertexlessPair {
        vertex,
        pixel,
        map,
    })
}

/// The facts every vertexless-shaped case shares: the emitted program, the two
/// converted payloads, the descriptor census, the root binding set and the
/// stage each converted layout was reflected for.
fn vertexless_facts(
    vertex: &HostShader,
    position_mask: Option<u8>,
    pair: &VertexlessPair,
    vertex_attributes: usize,
    probe: &Probe,
) -> [(&'static str, bool); 6] {
    [
        ("dxil", !vertex.dxil.is_empty() && position_mask == Some(0xF)),
        (
            "rts0",
            pair.vertex.metallib.starts_with(b"MTLB") && pair.pixel.metallib.starts_with(b"MTLB"),
        ),
        ("vrab", probe.vertexless_draws == 1 && probe.vmvd_slots == 0),
        (
            "argbuf-buffer2",
            pair.vertex.layout.parameters().is_empty()
                && pair.pixel.layout.parameters().is_empty(),
        ),
        (
            "useresource-stages",
            pair.vertex.layout.stage() == ReflectedStage::Vertex
                && pair.pixel.layout.stage() == ReflectedStage::Fragment,
        ),
        ("stage-in", vertex_attributes == 0),
    ]
}

// ---------------------------------------------------------------------------
// Case 3: the vertexless shape at the guest's full target size.
// ---------------------------------------------------------------------------

/// Case 1's program and state, drawn into 3,840 x 2,160 instead of 64 x 64.
/// This excludes the target's size or the extent it covers as the reason the
/// guest's five pipelines pass no sample: the same translated DXIL must light
/// every pixel of the larger surface.
#[test]
fn case_3_vertexless_shape_covers_a_full_size_target() {
    let (worker, library) = match converter_paths() {
        Ok(paths) => paths,
        Err(reason) => {
            eprintln!("PARTIAL: {reason}; case 3 skipped");
            return;
        }
    };
    let _env = ConverterEnv::set(&library);

    let vertex = match vertexless_vertex() {
        Ok(host) => host,
        Err(error) => {
            eprintln!(
                "e2e verdict: case=3 samples=0 pixels=0/{FULL_PIXELS} first_failing_link=dxil"
            );
            panic!("the vertexless console program did not translate: {error}");
        }
    };
    let pixel_host = constant_pixel(VERTEXLESS_CONSTANTS).expect("the constant pixel translates");
    let pair = convert_vertexless_pair(worker, "c29-full-target", &vertex, &pixel_host)
        .unwrap_or_else(|error| panic!("the full-size pair must convert: {error}"));
    assert!(pair.map.is_empty(), "a vertexless pipeline binds no root parameter");

    let derived = VertexLayout::from_dxil_container(&vertex.dxil)
        .expect("a vertexless signature lays out as no attributes");
    assert!(derived.attributes().is_empty(), "no fetched attribute");
    let position_mask = output_row_mask(&vertex.dxil, 1);

    // SAFETY: this binary runs with --test-threads=1.
    unsafe { std::env::set_var(trace::DRAW_TRACE_ENV, "1") };
    trace::reset();
    draw_probe::reset();

    let transport = DirectMetalTransport::new().expect("Metal device should open");
    let info = transport.device_info().expect("device info");
    let target = transport
        .create_render_target_2d(FULL_WIDTH, FULL_HEIGHT, PixelFormat::Rgba8Unorm)
        .expect("full-size colour target");
    let target_id = transport
        .register_render_target(&target)
        .expect("register target");

    let state = PipelineState {
        color_formats: vec![TextureFormat::Rgba8Unorm],
        depth_format: None,
        fragment_entry: Some("main".to_string()),
        vertex_layout: None,
        rasterizer: Some(cull_none()),
        ..PipelineState::default()
    };
    let abi = PipelineAbi::graphics(Some(pair.vertex.layout.clone()), Some(pair.pixel.layout.clone()))
        .with_root_parameters(pair.map.clone());
    register_pipeline(
        &transport,
        HANDLE_FULL_TARGET,
        &pair.vertex.metallib,
        &pair.pixel.metallib,
        state,
        abi,
    );

    let (_index_page, index_id) = index_page(&transport, &[0u8, 0, 1, 0, 2, 0]);

    let mut allocations = HashMap::new();
    allocations.insert((ALLOC_TARGET_FULL, 1u32), VmBufferId(target_id.0));
    allocations.insert((ALLOC_INDEX_FULL, 1u32), index_id);

    let commands = vertexless_commands(
        HANDLE_FULL_TARGET,
        ALLOC_TARGET_FULL,
        ALLOC_INDEX_FULL,
        FULL_WIDTH,
        FULL_HEIGHT,
    );

    reset_draw_visibility();
    let (reply, stats) = transport
        .submit_v3_with_stats(
            &SubmissionV3 {
                sequence: 2903,
                list: None,
                commands,
            },
            &allocations,
        )
        .expect("the full-size pass must execute");
    assert_eq!(reply.status, ReplyStatus::Ok, "submission status");
    assert_eq!(stats.render_encoders, 1, "one render pass");
    transport.wait_for_gpu().expect("GPU completion");

    let pixels = transport
        .read_render_target_rgba8(&target)
        .expect("colour readback");
    let drawn = pixels
        .iter()
        .filter(|pixel| **pixel == COLOUR_VERTEXLESS)
        .count();
    let probe = probe(HANDLE_FULL_TARGET);
    let facts = vertexless_facts(
        &vertex,
        position_mask,
        &pair,
        derived.attributes().len(),
        &probe,
    );
    let link = failing_link(probe.samples, drawn, FULL_PIXELS, &facts, "vrab");

    eprintln!(
        "e2e verdict: case=3 samples={} pixels={drawn}/{FULL_PIXELS} first_failing_link={link}",
        probe.samples
    );
    eprintln!(
        "e2e detail: case=3 device={} extent={FULL_WIDTH}x{FULL_HEIGHT} draws={} \
         vertexless_draws={} vmvd_slots={} position_mask={position_mask:?} \
         vertex_attributes={} facts={facts:?}",
        info.name_str(),
        probe.draws,
        probe.vertexless_draws,
        probe.vmvd_slots,
        derived.attributes().len(),
    );

    let edge = FULL_WIDTH as usize;
    let height = FULL_HEIGHT as usize;
    assert_eq!(probe.draws, 1, "one traced indexed draw");
    assert!(
        probe.samples > 0,
        "the translated vertexless pipeline must pass visibility samples on a full-size target"
    );
    assert_eq!(
        pixel_at_in(&pixels, edge, 0, 0),
        COLOUR_VERTEXLESS,
        "top-left sample of the full-size target is drawn"
    );
    assert_eq!(
        pixel_at_in(&pixels, edge, edge / 2, height / 2),
        COLOUR_VERTEXLESS,
        "centre sample of the full-size target is drawn"
    );
    assert_eq!(
        pixel_at_in(&pixels, edge, edge - 1, height - 1),
        COLOUR_VERTEXLESS,
        "bottom-right sample of the full-size target is drawn"
    );
    assert_eq!(
        drawn, FULL_PIXELS,
        "the full-screen triangle must cover every pixel of the full-size target; it covered {drawn}"
    );

    transport
        .unregister_buffer(index_id)
        .expect("unregister the index page");
}

// ---------------------------------------------------------------------------
// Case 4: four clip-position channels, three declared columns.
// ---------------------------------------------------------------------------

/// The suspected root cause: the lowering enables all four clip-position
/// channels while the console `OSG1` the program is emitted with declares only
/// three. The geometry is case 1's, so the only variable is the contradiction.
///
/// If the draw passes no sample, this is the reproducer and the verdict names
/// `sv-position-w`; if the emitter or the converter refuses the shape, the
/// verdict names the refusal and the case stays as the documented boundary.
#[test]
fn case_4_four_channel_export_into_a_three_column_clip_position() {
    let (worker, library) = match converter_paths() {
        Ok(paths) => paths,
        Err(reason) => {
            eprintln!("PARTIAL: {reason}; case 4 skipped");
            return;
        }
    };
    let _env = ConverterEnv::set(&library);

    let vertex = match vertexless_vertex_with_position_mask(0x7) {
        Ok(host) => host,
        Err(error) => {
            let word = refusal_word(&error);
            eprintln!(
                "e2e verdict: case=4 samples=0 pixels=0/{PIXELS} first_failing_link={word}"
            );
            eprintln!(
                "e2e detail: case=4 the emitter refused the three-column clip position: {error}"
            );
            return;
        }
    };
    let pixel_host = constant_pixel(THREE_COLUMN_CONSTANTS).expect("the constant pixel translates");
    let pair = match convert_vertexless_pair(worker, "c29-three-column", &vertex, &pixel_host) {
        Ok(pair) => pair,
        Err(error) => {
            eprintln!(
                "e2e verdict: case=4 samples=0 pixels=0/{PIXELS} first_failing_link=dxil"
            );
            eprintln!(
                "e2e detail: case=4 the converter did not accept the three-column DXIL: {error}"
            );
            return;
        }
    };
    assert!(pair.map.is_empty(), "a vertexless pipeline binds no root parameter");

    let derived = VertexLayout::from_dxil_container(&vertex.dxil)
        .expect("a vertexless signature lays out as no attributes");
    assert!(derived.attributes().is_empty(), "no fetched attribute");
    let position_mask = output_row_mask(&vertex.dxil, 1);

    // SAFETY: this binary runs with --test-threads=1.
    unsafe { std::env::set_var(trace::DRAW_TRACE_ENV, "1") };
    trace::reset();
    draw_probe::reset();

    let transport = DirectMetalTransport::new().expect("Metal device should open");
    let info = transport.device_info().expect("device info");
    let target = transport
        .create_render_target_2d(EDGE, EDGE, PixelFormat::Rgba8Unorm)
        .expect("colour target");
    let target_id = transport
        .register_render_target(&target)
        .expect("register target");

    let state = PipelineState {
        color_formats: vec![TextureFormat::Rgba8Unorm],
        depth_format: None,
        fragment_entry: Some("main".to_string()),
        vertex_layout: None,
        rasterizer: Some(cull_none()),
        ..PipelineState::default()
    };
    let abi = PipelineAbi::graphics(Some(pair.vertex.layout.clone()), Some(pair.pixel.layout.clone()))
        .with_root_parameters(pair.map.clone());
    register_pipeline(
        &transport,
        HANDLE_THREE_COLUMN,
        &pair.vertex.metallib,
        &pair.pixel.metallib,
        state,
        abi,
    );

    let (_index_page, index_id) = index_page(&transport, &[0u8, 0, 1, 0, 2, 0]);

    let mut allocations = HashMap::new();
    allocations.insert((ALLOC_TARGET_THREE_COLUMN, 1u32), VmBufferId(target_id.0));
    allocations.insert((ALLOC_INDEX_THREE_COLUMN, 1u32), index_id);

    let commands = vertexless_commands(
        HANDLE_THREE_COLUMN,
        ALLOC_TARGET_THREE_COLUMN,
        ALLOC_INDEX_THREE_COLUMN,
        EDGE,
        EDGE,
    );

    reset_draw_visibility();
    let (reply, stats) = transport
        .submit_v3_with_stats(
            &SubmissionV3 {
                sequence: 2904,
                list: None,
                commands,
            },
            &allocations,
        )
        .expect("the three-column pass must execute");
    assert_eq!(reply.status, ReplyStatus::Ok, "submission status");
    assert_eq!(stats.render_encoders, 1, "one render pass");
    transport.wait_for_gpu().expect("GPU completion");

    let pixels = transport
        .read_render_target_rgba8(&target)
        .expect("colour readback");
    let drawn = pixels
        .iter()
        .filter(|pixel| **pixel == COLOUR_THREE_COLUMN)
        .count();
    let probe = probe(HANDLE_THREE_COLUMN);

    // The shape is the case: the container the emitter stored declares three
    // columns, so an observation that all CPU-side links held leaves only the
    // fourth channel to explain zero samples.
    let mut facts = vertexless_facts(
        &vertex,
        position_mask,
        &pair,
        derived.attributes().len(),
        &probe,
    );
    facts[0].1 = !vertex.dxil.is_empty() && position_mask.is_some();
    let link = failing_link(probe.samples, drawn, PIXELS, &facts, "sv-position-w");

    eprintln!(
        "e2e verdict: case=4 samples={} pixels={drawn}/{PIXELS} first_failing_link={link}",
        probe.samples
    );
    eprintln!(
        "e2e detail: case=4 device={} emitted_position_mask={position_mask:?} draws={} \
         vertexless_draws={} vmvd_slots={} facts={facts:?}",
        info.name_str(),
        probe.draws,
        probe.vertexless_draws,
        probe.vmvd_slots,
    );

    // Cycle 29: the container the emitter stores now declares four columns
    // even when the console's own signature declares three, because DXIL
    // declares `SV_Position` as a `float4` with mask `0xF` and a narrower
    // element silently dropped the fourth channel: this file measured 0 of
    // 4,096 samples for the three-column shape and 4,096 for the four-column
    // one. The case stays because it is the regression guard for that drop.
    assert_eq!(
        position_mask,
        Some(0xF),
        "the stored container declares four SV_Position columns"
    );
    assert_eq!(probe.draws, 1, "one traced indexed draw");
    if probe.samples == 0 {
        // The reproducer: identical geometry passes in cases 1 and 3, so the
        // three-column clip position is the first link that cannot be excluded.
        assert_eq!(
            link, "sv-position-w",
            "zero samples must be attributed to the clip position's fourth channel"
        );
    } else {
        assert_eq!(
            drawn, PIXELS,
            "if hardware accepts the three-column clip position the same geometry must still cover every pixel; it covered {drawn}"
        );
        assert_eq!(
            pixel_at(&pixels, 32, 32),
            COLOUR_THREE_COLUMN,
            "centre sample is drawn"
        );
    }

    transport
        .unregister_buffer(index_id)
        .expect("unregister the index page");
}

// ---------------------------------------------------------------------------
// Case 5: a declared, unwritten SV_ClipDistance.
// ---------------------------------------------------------------------------

/// A vertex program that exports `pos0` and whose output signature also
/// declares `SV_ClipDistance` that nothing writes. Nothing forces the outcome:
/// a clipper that drops every primitive reports `clip-distance`, one that
/// leaves the distance disabled covers the target like case 1.
#[test]
fn case_5_unwritten_clip_distance_output() {
    let (worker, library) = match converter_paths() {
        Ok(paths) => paths,
        Err(reason) => {
            eprintln!("PARTIAL: {reason}; case 5 skipped");
            return;
        }
    };
    let _env = ConverterEnv::set(&library);

    let vertex = match zero_clip_distance_vertex() {
        Ok(host) => host,
        Err(error) => {
            let word = refusal_word(&error);
            eprintln!(
                "e2e verdict: case=5 samples=0 pixels=0/{PIXELS} first_failing_link={word}"
            );
            eprintln!(
                "e2e detail: case=5 the emitter refused the declared clip distance: {error}"
            );
            return;
        }
    };
    let pixel_host = constant_pixel(CLIP_CONSTANTS).expect("the constant pixel translates");
    let pair = match convert_vertexless_pair(worker, "c29-zero-clip", &vertex, &pixel_host) {
        Ok(pair) => pair,
        Err(error) => {
            eprintln!(
                "e2e verdict: case=5 samples=0 pixels=0/{PIXELS} first_failing_link=dxil"
            );
            eprintln!(
                "e2e detail: case=5 the converter did not accept the clip-distance DXIL: {error}"
            );
            return;
        }
    };
    assert!(pair.map.is_empty(), "a vertexless pipeline binds no root parameter");

    let derived = VertexLayout::from_dxil_container(&vertex.dxil)
        .expect("a vertexless signature lays out as no attributes");
    assert!(derived.attributes().is_empty(), "no fetched attribute");
    let position_mask = output_row_mask(&vertex.dxil, 1);
    let clip_mask = output_row_mask(&vertex.dxil, 2);

    // SAFETY: this binary runs with --test-threads=1.
    unsafe { std::env::set_var(trace::DRAW_TRACE_ENV, "1") };
    trace::reset();
    draw_probe::reset();

    let transport = DirectMetalTransport::new().expect("Metal device should open");
    let info = transport.device_info().expect("device info");
    let target = transport
        .create_render_target_2d(EDGE, EDGE, PixelFormat::Rgba8Unorm)
        .expect("colour target");
    let target_id = transport
        .register_render_target(&target)
        .expect("register target");

    let state = PipelineState {
        color_formats: vec![TextureFormat::Rgba8Unorm],
        depth_format: None,
        fragment_entry: Some("main".to_string()),
        vertex_layout: None,
        rasterizer: Some(cull_none()),
        ..PipelineState::default()
    };
    let abi = PipelineAbi::graphics(Some(pair.vertex.layout.clone()), Some(pair.pixel.layout.clone()))
        .with_root_parameters(pair.map.clone());
    register_pipeline(
        &transport,
        HANDLE_CLIP,
        &pair.vertex.metallib,
        &pair.pixel.metallib,
        state,
        abi,
    );

    let (_index_page, index_id) = index_page(&transport, &[0u8, 0, 1, 0, 2, 0]);

    let mut allocations = HashMap::new();
    allocations.insert((ALLOC_TARGET_CLIP, 1u32), VmBufferId(target_id.0));
    allocations.insert((ALLOC_INDEX_CLIP, 1u32), index_id);

    let commands = vertexless_commands(HANDLE_CLIP, ALLOC_TARGET_CLIP, ALLOC_INDEX_CLIP, EDGE, EDGE);

    reset_draw_visibility();
    let (reply, stats) = transport
        .submit_v3_with_stats(
            &SubmissionV3 {
                sequence: 2905,
                list: None,
                commands,
            },
            &allocations,
        )
        .expect("the clip-distance pass must execute");
    assert_eq!(reply.status, ReplyStatus::Ok, "submission status");
    assert_eq!(stats.render_encoders, 1, "one render pass");
    transport.wait_for_gpu().expect("GPU completion");

    let pixels = transport
        .read_render_target_rgba8(&target)
        .expect("colour readback");
    let drawn = pixels.iter().filter(|pixel| **pixel == COLOUR_CLIP).count();
    let probe = probe(HANDLE_CLIP);

    let mut facts = vertexless_facts(
        &vertex,
        position_mask,
        &pair,
        derived.attributes().len(),
        &probe,
    );
    facts[0].1 &= clip_mask.is_some();
    let link = failing_link(probe.samples, drawn, PIXELS, &facts, "clip-distance");

    eprintln!(
        "e2e verdict: case=5 samples={} pixels={drawn}/{PIXELS} first_failing_link={link}",
        probe.samples
    );
    eprintln!(
        "e2e detail: case=5 device={} emitted_position_mask={position_mask:?} \
         emitted_clip_mask={clip_mask:?} draws={} vertexless_draws={} vmvd_slots={} \
         facts={facts:?}",
        info.name_str(),
        probe.draws,
        probe.vertexless_draws,
        probe.vmvd_slots,
    );

    // Cycle 29: the lowering now omits a clip/cull distance element that no
    // instruction writes, because a declared distance of zero clips a vertex.
    // Measured before that change: a declared-but-unwritten row still covered
    // every pixel (4,096 of 4,096), so it was not this build's blocker; the
    // guard stays because the omission is what makes that true by construction
    // rather than by luck.
    assert!(
        clip_mask.is_none(),
        "an unwritten SV_ClipDistance row is omitted, never declared"
    );
    assert_eq!(position_mask, Some(0xF), "the position row keeps four columns");
    assert_eq!(probe.draws, 1, "one traced indexed draw");
    if probe.samples == 0 {
        assert_eq!(
            link, "clip-distance",
            "zero samples must be attributed to the unwritten clip distance"
        );
    } else {
        assert_eq!(
            drawn, PIXELS,
            "if the clipper leaves the distance disabled the same geometry must cover every pixel; it covered {drawn}"
        );
        assert_eq!(pixel_at(&pixels, 32, 32), COLOUR_CLIP, "centre sample is drawn");
    }

    transport
        .unregister_buffer(index_id)
        .expect("unregister the index page");
}

// ---------------------------------------------------------------------------
// Case 6: the p6 wire shape with a vertex-stage root view.
// ---------------------------------------------------------------------------

/// The live geometry pipeline's shape: two `uchar_norm4` colour rows then a
/// `float2` position at offset 8 of a sixteen-byte strand, scaled in the
/// vertex stage by a root buffer view, exporting `w = 1.0`.
#[test]
fn case_6_p6_wire_shape_with_a_vertex_stage_root_view() {
    let (worker, library) = match converter_paths() {
        Ok(paths) => paths,
        Err(reason) => {
            eprintln!("PARTIAL: {reason}; case 6 skipped");
            return;
        }
    };
    let _env = ConverterEnv::set(&library);

    let vertex = match p6_vertex() {
        Ok(host) => host,
        Err(error) => {
            eprintln!(
                "e2e verdict: case=6 samples=0 pixels=0/{PIXELS} first_failing_link=dxil"
            );
            panic!("the p6 console program did not translate: {error}");
        }
    };
    let pixel_host = constant_pixel(P6_CONSTANTS).expect("the constant pixel translates");

    let signature = translated_pipeline_root_signature(
        &[&vertex, &pixel_host],
        SignatureFlags {
            allow_input_assembler_input_layout: true,
            ..SignatureFlags::default()
        },
    )
    .expect("root signature");
    let blob = signature.to_versioned_blob().expect("serialize root signature");
    let map = RootParameterMap::from_versioned_blob(&blob).expect("parse slot map");
    assert_eq!(map.len(), 1, "one vertex-stage root CBV");

    let pool = CompilerPool::new(
        PoolConfig {
            workers: 1,
            queue_depth: 4,
            job_timeout: Duration::from_secs(120),
            cache_dir: None,
            converter_version: "victory-metal-test/c29-p6-wire/1".to_string(),
        },
        Some(worker),
    );
    let vs = convert_stage(&pool, 1, 1, &vertex, &blob, ReflectedStage::Vertex);
    let ps = convert_stage(&pool, 2, 2, &pixel_host, &blob, ReflectedStage::Fragment);

    assert_eq!(
        vertex.root_cbvs,
        vec![0],
        "the vertex stage reads one root CBV at slot 0"
    );
    let position_mask = output_row_mask(&vertex.dxil, 1);

    // Three attributes in the console's order; the wire offsets and formats
    // are the p6 stream's (two normalized bytes rows, then the float2).
    let derived = VertexLayout::from_dxil_container(&vertex.dxil)
        .expect("the three-attribute signature lays out");
    assert_eq!(derived.attributes().len(), 3, "two colour rows and a position");
    let unorm4 = VertexFormat::with_components(VertexFormat::UNORM8, 4).unwrap();
    let float2 = VertexFormat::with_components(VertexFormat::FLOAT, 2).unwrap();
    let layout = VertexLayout::from_attributes_and_slots(
        vec![
            VertexAttribute {
                index: derived.attributes()[0].index,
                format: unorm4,
                offset: 0,
                buffer_index: 0,
                stride: WIRE_STRIDE,
            },
            VertexAttribute {
                index: derived.attributes()[1].index,
                format: unorm4,
                offset: 4,
                buffer_index: 0,
                stride: WIRE_STRIDE,
            },
            VertexAttribute {
                index: derived.attributes()[2].index,
                format: float2,
                offset: 8,
                buffer_index: 0,
                stride: WIRE_STRIDE,
            },
        ],
        vec![VertexSlot {
            buffer_index: 0,
            stride: WIRE_STRIDE,
            step_function: VertexStepFunction::PerVertex,
            step_rate: 1,
        }],
    )
    .expect("the p6 descriptor at the sixteen-byte wire stride");

    // SAFETY: this binary runs with --test-threads=1.
    unsafe { std::env::set_var(trace::DRAW_TRACE_ENV, "1") };
    trace::reset();
    draw_probe::reset();

    let transport = DirectMetalTransport::new().expect("Metal device should open");
    let info = transport.device_info().expect("device info");
    let target = transport
        .create_render_target_2d(EDGE, EDGE, PixelFormat::Rgba8Unorm)
        .expect("colour target");
    let target_id = transport
        .register_render_target(&target)
        .expect("register target");

    let state = PipelineState {
        color_formats: vec![TextureFormat::Rgba8Unorm],
        depth_format: None,
        fragment_entry: Some("main".to_string()),
        vertex_layout: Some(layout.clone()),
        rasterizer: Some(cull_none()),
        ..PipelineState::default()
    };
    let abi = PipelineAbi::graphics(Some(vs.layout.clone()), Some(ps.layout.clone()))
        .with_root_parameters(map.clone());
    register_pipeline(
        &transport,
        HANDLE_P6,
        &vs.metallib,
        &ps.metallib,
        state,
        abi,
    );

    // The p6 stream: two non-zero byte colour rows and the ±32765 float2.
    let corners = [
        [-POSITION_MAGNITUDE, -POSITION_MAGNITUDE],
        [POSITION_MAGNITUDE, -POSITION_MAGNITUDE],
        [-POSITION_MAGNITUDE, POSITION_MAGNITUDE],
        [POSITION_MAGNITUDE, POSITION_MAGNITUDE],
    ];
    let mut vertex_page = HostPage::new(16 * 1024);
    vertex_page.write(0, &p6_bytes(&corners, WIRE_STRIDE as usize));
    // SAFETY: the page outlives every submission below.
    let vertex_id = unsafe { transport.register_zerocopy(vertex_page.raw(), 16 * 1024) }
        .expect("vertex page registers");

    let (_index_page, index_id) = index_page(&transport, &[0u8, 0, 1, 0, 2, 0, 2, 0, 1, 0, 3, 0]);

    let mut cbv_page = HostPage::new(16 * 1024);
    let cbv_bytes = [
        CBV_SCALE.to_le_bytes(),
        CBV_SCALE.to_le_bytes(),
        0.0f32.to_le_bytes(),
        0.0f32.to_le_bytes(),
    ]
    .concat();
    cbv_page.write(0, &cbv_bytes);
    // SAFETY: the page outlives every submission below.
    let cbv_id = unsafe { transport.register_zerocopy(cbv_page.raw(), 16 * 1024) }
        .expect("root view page registers");
    assert!(
        cbv_bytes.iter().any(|byte| *byte != 0),
        "the bound root view is written, so its content is not the fault"
    );

    let mut allocations = HashMap::new();
    allocations.insert((ALLOC_TARGET_P6, 1u32), VmBufferId(target_id.0));
    allocations.insert((ALLOC_INDEX_P6, 1u32), index_id);
    allocations.insert((ALLOC_VERTEX_P6, 1u32), vertex_id);
    allocations.insert((ALLOC_CBV_P6, 1u32), cbv_id);

    let commands = vec![
        CommandV3::BeginRenderPass(BeginRenderPass {
            colors: vec![colour_attachment(ALLOC_TARGET_P6)],
            depth_stencil: None,
        }),
        CommandV3::SetGraphicsPipeline(PipelineRef {
            pipeline_id: HANDLE_P6,
        }),
        CommandV3::SetViewport(full_viewport()),
        CommandV3::SetScissor(full_scissor()),
        CommandV3::SetPrimitiveTopology(PrimitiveTopology::TriangleList),
        CommandV3::SetVertexBuffers(VertexBufferSet {
            start_slot: 0,
            buffers: vec![VertexBuffer {
                allocation_id: ALLOC_VERTEX_P6,
                generation: 1,
                offset: 0,
                stride: WIRE_STRIDE,
                length: 4 * u64::from(WIRE_STRIDE),
            }],
        }),
        CommandV3::SetIndexBuffer(IndexBufferBinding {
            allocation_id: ALLOC_INDEX_P6,
            generation: 1,
            offset: 0,
            length: 12,
            format: IndexFormat::Uint16,
        }),
        CommandV3::SetRootBufferView(RootBufferView {
            slot: 0,
            allocation_id: ALLOC_CBV_P6,
            generation: 1,
            offset: 0,
            length: cbv_bytes.len() as u64,
        }),
        CommandV3::DrawIndexed(DrawIndexedState {
            index_count: 6,
            instance_count: 1,
            start_index: 0,
            base_vertex: 0,
            start_instance: 0,
        }),
        CommandV3::EndRenderPass,
    ];

    reset_draw_visibility();
    let (reply, stats) = transport
        .submit_v3_with_stats(
            &SubmissionV3 {
                sequence: 2906,
                list: None,
                commands,
            },
            &allocations,
        )
        .expect("the p6 pass must execute");
    assert_eq!(reply.status, ReplyStatus::Ok, "submission status");
    assert_eq!(stats.render_encoders, 1, "one render pass");
    transport.wait_for_gpu().expect("GPU completion");

    let pixels = transport
        .read_render_target_rgba8(&target)
        .expect("colour readback");
    let drawn = pixels.iter().filter(|pixel| **pixel == COLOUR_P6).count();
    let row = draw_probe::pipeline(HANDLE_P6);
    let samples = row.as_ref().map_or(0, |row| row.visibility_samples_passed);
    let draws = row.as_ref().map_or(0, |row| row.visibility_draws);
    let effective_wire_stride = row.as_ref().and_then(|row| row.effective_wire_stride);

    let reflected_cbv = vs.layout.parameters().iter().find(|parameter| {
        parameter.kind() == RootParameterKind::ConstantBufferView
            && parameter.register() == 0
            && parameter.space() == ROOT_CBV_SPACE
    });
    let cbv_argument_offset = reflected_cbv.map(|parameter| parameter.argument_offset());

    let facts = [
        (
            "dxil",
            vertex.root_cbvs == vec![0]
                && !vertex.dxil.is_empty()
                && position_mask == Some(0xF),
        ),
        (
            "rts0",
            map.len() == 1
                && map.slot(0).is_some_and(|slot| {
                    slot.kind() == RootParameterKind::ConstantBufferView
                        && slot.register() == 0
                        && slot.space() == ROOT_CBV_SPACE
                }),
        ),
        ("vrab", reflected_cbv.is_some()),
        (
            "argbuf-buffer2",
            vs.layout.argument_buffer_index() == 2
                && cbv_argument_offset == Some(0)
                && cbv_bytes.iter().any(|byte| *byte != 0),
        ),
        (
            "useresource-stages",
            vs.layout.stage() == ReflectedStage::Vertex && reflected_cbv.is_some(),
        ),
        ("sv-position-w", position_mask == Some(0xF)),
        (
            "stage-in",
            layout.attributes().len() == 3
                && layout
                    .attributes()
                    .get(2)
                    .is_some_and(|attribute| attribute.format == float2 && attribute.offset == 8)
                && effective_wire_stride == Some(WIRE_STRIDE),
        ),
    ];
    let link = failing_link(samples, drawn, PIXELS, &facts, "stage-in");

    eprintln!(
        "e2e verdict: case=6 samples={samples} pixels={drawn}/{PIXELS} first_failing_link={link}"
    );
    eprintln!(
        "e2e detail: case=6 device={} draws={draws} root_cbvs={:?} vs_parameters={} \
         argbuf_index={} cbv_argument_offset={cbv_argument_offset:?} \
         effective_wire_stride={effective_wire_stride:?} position_mask={position_mask:?} \
         vertex_attributes={} facts={facts:?}",
        info.name_str(),
        vertex.root_cbvs,
        vs.layout.parameters().len(),
        vs.layout.argument_buffer_index(),
        derived.attributes().len(),
    );

    assert_eq!(draws, 1, "one traced indexed draw: {row:?}");
    assert_eq!(
        effective_wire_stride,
        Some(WIRE_STRIDE),
        "the trace must publish the draw's real sixteen-byte wire stride: {row:?}"
    );
    assert!(
        samples > 0,
        "the p6-shaped pipeline must pass visibility samples: {row:?}"
    );
    assert_eq!(
        pixel_at(&pixels, 0, 0),
        COLOUR_P6,
        "top-left sample is drawn"
    );
    assert_eq!(
        pixel_at(&pixels, 32, 32),
        COLOUR_P6,
        "centre sample is drawn"
    );
    assert_eq!(
        pixel_at(&pixels, 63, 63),
        COLOUR_P6,
        "bottom-right sample is drawn"
    );
    assert_eq!(
        drawn, PIXELS,
        "the p6-shaped quad must cover every pixel; it covered {drawn}"
    );

    for id in [vertex_id, index_id, cbv_id] {
        transport
            .unregister_buffer(id)
            .expect("unregister a test page");
    }
}

// ---------------------------------------------------------------------------
// Case 7: a clip-position channel laundered from a leftover register.
// ---------------------------------------------------------------------------

/// A position channel computed from a VGPR no instruction writes, through a
/// `v_mov` and a `v_and_b32`. The stored value is `0.0`, as before; what the
/// case asserts is that the provenance row now says so (`unsourced`) instead of
/// calling it the program's own value, and that recognising it changed no
/// register: the same triangle still covers the target.
#[test]
fn case_7_laundered_leftover_position_is_reported_unsourced() {
    let (vertex, row) = match laundered_vertex() {
        Ok(pair) => pair,
        Err(error) => {
            eprintln!(
                "e2e verdict: case=7 samples=0 pixels=0/{PIXELS} first_failing_link=dxil"
            );
            panic!("the laundered-position console program did not translate: {error}");
        }
    };
    let row = row.expect("the program exports a clip position");
    let channels = row.sources.map(|source| source.word());
    // The row is the one the translation beside it produced (ADR-111): `z` is
    // a move and a mask away from a register nothing supplies.
    assert_eq!(
        row.sources,
        [
            PositionSource::Program,
            PositionSource::Program,
            PositionSource::Unsourced,
            PositionSource::Program,
        ],
        "the laundered channel must be unsourced, never the program's"
    );
    assert!(
        row.sources.contains(&PositionSource::Unsourced),
        "any_unsourced must be true for a channel nothing supplies"
    );
    assert!(row.reads_vertex_id, "the program reads the vertex id");
    assert!(!row.reads_stage_in, "and declares no stage-in");

    let (worker, library) = match converter_paths() {
        Ok(paths) => paths,
        Err(reason) => {
            eprintln!(
                "PARTIAL: {reason}; case 7's draw skipped (the row above is asserted)"
            );
            return;
        }
    };
    let _env = ConverterEnv::set(&library);

    let pixel_host = constant_pixel(LAUNDERED_CONSTANTS).expect("the constant pixel translates");
    let pair = match convert_vertexless_pair(worker, "c30b-laundered", &vertex, &pixel_host) {
        Ok(pair) => pair,
        Err(error) => {
            eprintln!("e2e verdict: case=7 samples=0 pixels=0/{PIXELS} first_failing_link=dxil");
            eprintln!("e2e detail: case=7 the converter did not accept the DXIL: {error}");
            return;
        }
    };
    assert!(pair.map.is_empty(), "a vertexless pipeline binds no root parameter");

    let derived = VertexLayout::from_dxil_container(&vertex.dxil)
        .expect("a vertexless signature lays out as no attributes");
    assert!(derived.attributes().is_empty(), "no fetched attribute");
    let position_mask = output_row_mask(&vertex.dxil, 1);

    // SAFETY: this binary runs with --test-threads=1.
    unsafe { std::env::set_var(trace::DRAW_TRACE_ENV, "1") };
    trace::reset();
    draw_probe::reset();

    let transport = DirectMetalTransport::new().expect("Metal device should open");
    let info = transport.device_info().expect("device info");
    let target = transport
        .create_render_target_2d(EDGE, EDGE, PixelFormat::Rgba8Unorm)
        .expect("colour target");
    let target_id = transport
        .register_render_target(&target)
        .expect("register target");

    let state = PipelineState {
        color_formats: vec![TextureFormat::Rgba8Unorm],
        depth_format: None,
        fragment_entry: Some("main".to_string()),
        vertex_layout: None,
        rasterizer: Some(cull_none()),
        ..PipelineState::default()
    };
    let abi = PipelineAbi::graphics(
        Some(pair.vertex.layout.clone()),
        Some(pair.pixel.layout.clone()),
    )
    .with_root_parameters(pair.map.clone());
    register_pipeline(
        &transport,
        HANDLE_LAUNDERED,
        &pair.vertex.metallib,
        &pair.pixel.metallib,
        state,
        abi,
    );

    let (_index_page, index_id) = index_page(&transport, &[0u8, 0, 1, 0, 2, 0]);

    let mut allocations = HashMap::new();
    allocations.insert((ALLOC_TARGET_LAUNDERED, 1u32), VmBufferId(target_id.0));
    allocations.insert((ALLOC_INDEX_LAUNDERED, 1u32), index_id);

    let commands = vertexless_commands(
        HANDLE_LAUNDERED,
        ALLOC_TARGET_LAUNDERED,
        ALLOC_INDEX_LAUNDERED,
        EDGE,
        EDGE,
    );

    reset_draw_visibility();
    let (reply, stats) = transport
        .submit_v3_with_stats(
            &SubmissionV3 {
                sequence: 2907,
                list: None,
                commands,
            },
            &allocations,
        )
        .expect("the laundered-position pass must execute");
    assert_eq!(reply.status, ReplyStatus::Ok, "submission status");
    assert_eq!(stats.render_encoders, 1, "one render pass");
    transport.wait_for_gpu().expect("GPU completion");

    let pixels = transport
        .read_render_target_rgba8(&target)
        .expect("colour readback");
    let drawn = pixels.iter().filter(|pixel| **pixel == COLOUR_LAUNDERED).count();
    let probe = probe(HANDLE_LAUNDERED);
    let mut facts = vertexless_facts(
        &vertex,
        position_mask,
        &pair,
        derived.attributes().len(),
        &probe,
    );
    facts[0].1 = !vertex.dxil.is_empty() && position_mask.is_some();
    let link = failing_link(probe.samples, drawn, PIXELS, &facts, "sv-position-w");

    eprintln!(
        "e2e verdict: case=7 samples={} pixels={drawn}/{PIXELS} first_failing_link={link}",
        probe.samples
    );
    eprintln!(
        "e2e detail: case=7 device={} covered={drawn}/{PIXELS} emitted_position_mask={position_mask:?} \
         channels={channels:?} any_unsourced=true draws={} vertexless_draws={} vmvd_slots={} facts={facts:?}",
        info.name_str(),
        probe.draws,
        probe.vertexless_draws,
        probe.vmvd_slots,
    );

    assert_eq!(
        position_mask,
        Some(0xF),
        "the emitted container declares four SV_Position columns"
    );
    assert_eq!(probe.draws, 1, "one traced indexed draw");
    // The leftover reads as `0.0` and `w` is `1.0`, so the classification
    // changed no value: the triangle covers the target exactly as case 1's.
    assert!(
        probe.samples > 0,
        "the laundered triangle must still reach the clipper; the row, not the geometry, changed"
    );
    assert_eq!(
        drawn, PIXELS,
        "the laundered-position triangle must cover every pixel; it covered {drawn} \
         (first_failing_link={link})"
    );
    assert_eq!(
        pixel_at(&pixels, 32, 32),
        COLOUR_LAUNDERED,
        "centre sample is drawn"
    );

    transport
        .unregister_buffer(index_id)
        .expect("unregister the index page");
}

// ---------------------------------------------------------------------------
// Case 8: a three-channel `pos0` export.
// ---------------------------------------------------------------------------

/// A console program exporting three clip-position channels against an
/// `OSG1` that declares three columns: neither the export nor the signature
/// names a fourth value. The exporter stores D3D's `1.0` and declares the
/// column, so the draw covers the target; before that change `w` kept its zero
/// initialiser and every vertex was clipped.
#[test]
fn case_8_three_channel_position_export_covers_the_target() {
    let (vertex, row) = match three_channel_vertex() {
        Ok(pair) => pair,
        Err(error) => {
            eprintln!(
                "e2e verdict: case=8 samples=0 pixels=0/{PIXELS} first_failing_link=dxil"
            );
            panic!("the three-channel console program did not translate: {error}");
        }
    };
    let row = row.expect("the program exports a clip position");
    let channels = row.sources.map(|source| source.word());
    assert_eq!(
        row.sources,
        [
            PositionSource::Program,
            PositionSource::Program,
            PositionSource::Program,
            PositionSource::Default,
        ],
        "the fourth channel is D3D's fill, not the program's value"
    );
    assert_eq!(
        row.fill_one, 0b1000,
        "and that fill is the clip position's 1.0, not its 0.0"
    );
    assert!(
        !row.sources.contains(&PositionSource::Unsourced),
        "a completed position has no unsourced channel"
    );

    let (worker, library) = match converter_paths() {
        Ok(paths) => paths,
        Err(reason) => {
            eprintln!(
                "PARTIAL: {reason}; case 8's draw skipped (the row above is asserted)"
            );
            return;
        }
    };
    let _env = ConverterEnv::set(&library);

    let pixel_host = constant_pixel(THREE_EXPORT_CONSTANTS).expect("the constant pixel translates");
    let pair = match convert_vertexless_pair(worker, "c30b-three-export", &vertex, &pixel_host) {
        Ok(pair) => pair,
        Err(error) => {
            eprintln!("e2e verdict: case=8 samples=0 pixels=0/{PIXELS} first_failing_link=dxil");
            eprintln!("e2e detail: case=8 the converter did not accept the DXIL: {error}");
            return;
        }
    };
    assert!(pair.map.is_empty(), "a vertexless pipeline binds no root parameter");

    let derived = VertexLayout::from_dxil_container(&vertex.dxil)
        .expect("a vertexless signature lays out as no attributes");
    assert!(derived.attributes().is_empty(), "no fetched attribute");
    let position_mask = output_row_mask(&vertex.dxil, 1);
    assert_eq!(
        position_mask,
        Some(0xF),
        "the console's three columns were widened to the four D3D links"
    );

    // SAFETY: this binary runs with --test-threads=1.
    unsafe { std::env::set_var(trace::DRAW_TRACE_ENV, "1") };
    trace::reset();
    draw_probe::reset();

    let transport = DirectMetalTransport::new().expect("Metal device should open");
    let info = transport.device_info().expect("device info");
    let target = transport
        .create_render_target_2d(EDGE, EDGE, PixelFormat::Rgba8Unorm)
        .expect("colour target");
    let target_id = transport
        .register_render_target(&target)
        .expect("register target");

    let state = PipelineState {
        color_formats: vec![TextureFormat::Rgba8Unorm],
        depth_format: None,
        fragment_entry: Some("main".to_string()),
        vertex_layout: None,
        rasterizer: Some(cull_none()),
        ..PipelineState::default()
    };
    let abi = PipelineAbi::graphics(
        Some(pair.vertex.layout.clone()),
        Some(pair.pixel.layout.clone()),
    )
    .with_root_parameters(pair.map.clone());
    register_pipeline(
        &transport,
        HANDLE_THREE_EXPORT,
        &pair.vertex.metallib,
        &pair.pixel.metallib,
        state,
        abi,
    );

    let (_index_page, index_id) = index_page(&transport, &[0u8, 0, 1, 0, 2, 0]);

    let mut allocations = HashMap::new();
    allocations.insert((ALLOC_TARGET_THREE_EXPORT, 1u32), VmBufferId(target_id.0));
    allocations.insert((ALLOC_INDEX_THREE_EXPORT, 1u32), index_id);

    let commands = vertexless_commands(
        HANDLE_THREE_EXPORT,
        ALLOC_TARGET_THREE_EXPORT,
        ALLOC_INDEX_THREE_EXPORT,
        EDGE,
        EDGE,
    );

    reset_draw_visibility();
    let (reply, stats) = transport
        .submit_v3_with_stats(
            &SubmissionV3 {
                sequence: 2908,
                list: None,
                commands,
            },
            &allocations,
        )
        .expect("the three-channel pass must execute");
    assert_eq!(reply.status, ReplyStatus::Ok, "submission status");
    assert_eq!(stats.render_encoders, 1, "one render pass");
    transport.wait_for_gpu().expect("GPU completion");

    let pixels = transport
        .read_render_target_rgba8(&target)
        .expect("colour readback");
    let drawn = pixels
        .iter()
        .filter(|pixel| **pixel == COLOUR_THREE_EXPORT)
        .count();
    let probe = probe(HANDLE_THREE_EXPORT);
    let facts = vertexless_facts(
        &vertex,
        position_mask,
        &pair,
        derived.attributes().len(),
        &probe,
    );
    let link = failing_link(probe.samples, drawn, PIXELS, &facts, "sv-position-w");

    eprintln!(
        "e2e verdict: case=8 samples={} pixels={drawn}/{PIXELS} first_failing_link={link}",
        probe.samples
    );
    eprintln!(
        "e2e detail: case=8 device={} covered={drawn}/{PIXELS} emitted_position_mask={position_mask:?} \
         channels={channels:?} fill_one={:#06b} draws={} vertexless_draws={} vmvd_slots={} facts={facts:?}",
        info.name_str(),
        row.fill_one,
        probe.draws,
        probe.vertexless_draws,
        probe.vmvd_slots,
    );

    assert_eq!(probe.draws, 1, "one traced indexed draw");
    assert_eq!(
        drawn, PIXELS,
        "a three-channel clip position must cover every pixel through the completed w = 1.0; \
         it covered {drawn} (first_failing_link={link})"
    );
    assert_eq!(
        pixel_at(&pixels, 32, 32),
        COLOUR_THREE_EXPORT,
        "centre sample is drawn"
    );

    transport
        .unregister_buffer(index_id)
        .expect("unregister the index page");
}
