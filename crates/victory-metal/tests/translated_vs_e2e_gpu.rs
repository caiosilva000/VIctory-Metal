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
//! Each case publishes one measured line:
//!
//! ```text
//! e2e verdict: case=<n> samples=<n> pixels=<n>/4096 first_failing_link=<word>
//! ```
//!
//! `first_failing_link` names the first link the observations cannot exclude:
//! `dxil`, `rts0`, `vrab`, `argbuf-buffer2`, `useresource-stages`,
//! `sv-position-w`, `stage-in`, or `none` when the case passed. A case that
//! reproduces `samples == 0` is a success for this task: it is the whole bug
//! in a one-second reproducer, and the assertions are deliberately kept
//! honest so the regression run reports it.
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
    HostShader, ROOT_CBV_SPACE, SignatureFlags, emit, translated_pipeline_root_signature,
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

/// Clear colour `0, 0, 0, 1` as float.
const CLEAR_FLOAT: [f64; 4] = [0.0, 0.0, 0.0, 1.0];

/// Pipeline handles.
const HANDLE_VERTEXLESS: u64 = 0xC291;
const HANDLE_STAGE_IN: u64 = 0xC292;
/// Wire allocation ids.
const ALLOC_TARGET_VERTEXLESS: u64 = 1;
const ALLOC_TARGET_STAGE_IN: u64 = 2;
const ALLOC_INDEX_VERTEXLESS: u64 = 3;
const ALLOC_INDEX_STAGE_IN: u64 = 4;
const ALLOC_VERTEX_STAGE_IN: u64 = 5;
const ALLOC_CBV: u64 = 6;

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
        mask: 0xF,
        raw: 3,
    }]);
    let container = build_container(&[(FourCC::ISG1, isg), (FourCC::OSG1, osg)]);
    translate(&container, &native)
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

fn translated_layout(reflection: &[u8], stage: ReflectedStage) -> RootSignatureLayout {
    let text = std::str::from_utf8(reflection).expect("reflection is UTF-8 JSON");
    let layout =
        RootSignatureLayout::from_converter_reflection_json(text).expect("reflection layout");
    assert_eq!(layout.stage(), stage, "converter stage");
    layout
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

fn full_viewport() -> Viewport {
    Viewport {
        x: 0.0,
        y: 0.0,
        width: f64::from(EDGE),
        height: f64::from(EDGE),
        near: 0.0,
        far: 1.0,
    }
}

fn full_scissor() -> ScissorRect {
    ScissorRect {
        x: 0,
        y: 0,
        width: EDGE,
        height: EDGE,
    }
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
        allocation_id,
        generation: 1,
        mip_level: 0,
        slice: 0,
        load: LoadOp::Clear,
        store: StoreOp::Store,
        clear_color: CLEAR_FLOAT,
    }
}

/// Pixel at a named coordinate, rows top-to-bottom.
fn pixel_at(pixels: &[[u8; 4]], x: usize, y: usize) -> [u8; 4] {
    pixels[y * EDGE as usize + x]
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
    facts: &[(&'static str, bool)],
    fallback: &'static str,
) -> &'static str {
    if samples > 0 && drawn == PIXELS {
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

/// Converts one emitted stage through the real irconverter worker.
fn convert_stage(
    pool: &CompilerPool,
    id: u64,
    stage: u32,
    host: &HostShader,
    blob: &[u8],
    expected: ReflectedStage,
) -> Stage {
    let container = embed_root_signature(&host.dxil, blob);
    let compiled = pool
        .compile_with_reflection(&CompileJob {
            id,
            stage,
            entry: "main",
            dxil: &container,
        })
        .expect("the stage must translate");
    assert!(compiled.metallib.starts_with(b"MTLB"), "stage {stage} metallib");
    let layout = translated_layout(&compiled.reflection, expected);
    Stage {
        metallib: compiled.metallib,
        layout,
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
    let link = failing_link(samples, drawn, &facts, "vrab");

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
    let link = failing_link(samples, drawn, &facts, "stage-in");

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
