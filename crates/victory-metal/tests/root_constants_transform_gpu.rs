//! Cycle 32 hardware proof: a title `Set*Root32BitConstants` write reaches the
//! converted shader through the **whole** chain, not just the host's arm.
//!
//! Boot #63 (tag `cycle-31`) measured `root_constants_writes = 966`,
//! `root_constants_applied = 0`, `root_constants_dropped_undeclared = 966`: the
//! guest sent the title's 32-bit constant writes and the host applied none of
//! them. This file is the counterexample that pins the host half of the defect
//! on the real ARM64 Metal device, with nothing hand-declared:
//!
//! ```text
//! synthetic console program -> victory_shader::emit -> translated RTS0
//!   -> Apple's Metal Shader Converter (victory-irconverter worker)
//!   -> RootSignatureLayout::from_converter_reflection_json
//!   -> DirectMetalTransport -> pixels
//! ```
//!
//! The two shapes are the ones the title's own pipelines use:
//!
//! * **Case A (`p3` shape):** a vertex program takes a pixel-space rect
//!   `[0,0]..[64,64]` and reads a four-dword user-data block
//!   `scale = [2/64, -2/64]`, `bias = [-1, 1]`, exporting NDC. One indexed draw
//!   of two triangles must cover every one of the 64 x 64 target's samples and
//!   write an exact non-zero RGBA.
//! * **Case B (`p6` shape):** `R32G32_FLOAT` positions at the console's
//!   `+-32765` range, one indexed triangle, and one dword of user data
//!   `scale = 1/32768` mapping the range into NDC.
//!
//! Each case asserts the **delta** of `root_constants_applied` is exactly one
//! and that `root_constants_dropped_undeclared` did not move: the write was
//! declared by the converted layout, not folded into the undeclared counter.
//!
//! Case A also draws the negative control: the identical pipeline, geometry and
//! state with the constants write suppressed. The block then reads zero, every
//! vertex lands on NDC `(0, 0)`, no sample passes, and every pixel keeps the
//! clear colour. A positive result can therefore only come from the inline
//! bytes the host wrote at the reflected argument-buffer offset.
//!
//! Each case publishes one measured line:
//!
//! ```text
//! rc32 verdict: case=A samples=4096 pixels=4096/4096 applied=1 ... vs_parameters=1 ps_parameters=0
//! ```
//!
//! The test takes **no** outer GPU lock (ADR-089 reserves self-locking for
//! `descriptor_table_kind_gpu` only): `--test-threads=1` serialises it and the
//! harness wraps the binary in the PID-verified `/tmp/victory-gpu.lock`.
//!
//! Clean-room: two small synthetic programs, one index buffer, one vertex
//! stream, numeric constants only. No guest binary, asset, path or dump.
//!
//! ```text
//! export PATH="/opt/homebrew/opt/rustup/bin:$PATH";
//! /Users/ismadev/developer/compatibility/.swarm/bin/gpu-lock --lock \
//!   /tmp/victory-gpu.lock --wait 2400 -- \
//!   cargo test --locked -p victory-metal --target aarch64-apple-darwin \
//!   --test root_constants_transform_gpu -- --test-threads=1 --nocapture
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
use victory_metal::macos::device::{DirectMetalTransport, PipelineAbi};
use victory_metal::macos::draw_probe;
use victory_metal::macos::registry::{
    FunctionRole, PipelineStage as RegistryPipelineStage, PipelineState, StageLibrary,
    TextureFormat,
};
use victory_metal::macos::render::PixelFormat;
use victory_metal::macos::trace;
use victory_metal::macos::vertex_layout::{
    VertexAttribute, VertexFormat, VertexLayout, VertexSlot, VertexStepFunction,
};
use victory_metal::root_arguments::{PlanArgumentKind, RootParameterPlan, RootPlanEntry};
use victory_metal::wire::ReplyStatus;
use victory_metal::wire_v3::{
    BeginRenderPass, ColorAttachment, CommandV3, CullMode, DrawIndexedState, FillMode,
    FrontFaceWinding, IndexBufferBinding, IndexFormat, LoadOp, PipelineRef, PrimitiveTopology,
    RasterizerState, RootConstantsV3, ScissorRect, StoreOp, SubmissionV3, VertexBuffer,
    VertexBufferSet, Viewport,
};
use victory_shader::emit::{HostShader, SignatureFlags, emit, translated_pipeline_root_signature};
use victory_shader::native::{
    HwStage, NativeProgram, RootParam, RootType, StageIo, Usage, VsInput,
};
use victory_shader::{Container, FourCC, io, ir, resource, structure};

/// Edge of the colour target in texels.
const EDGE: u32 = 64;
/// Pixels the colour target holds.
const PIXELS: usize = (EDGE * EDGE) as usize;
/// `float2` position, interleaved.
const VERTEX_STRIDE: u32 = 8;

/// Pipeline handles.
const HANDLE_CASE_A: u64 = 0xC32A;
const HANDLE_CASE_B: u64 = 0xC32B;

/// Wire allocation ids.
const ALLOC_TARGET_A: u64 = 1;
const ALLOC_TARGET_A_NEGATIVE: u64 = 2;
const ALLOC_VERTICES_A: u64 = 3;
const ALLOC_TARGET_B: u64 = 4;
const ALLOC_VERTICES_B: u64 = 5;

/// Case A's user-data block: `scale = [2/64, -2/64]`, `bias = [-1, 1]`.
///
/// Both scales are exact powers of two and both biases are exact integers, so a
/// pixel-space corner maps to NDC exactly and coverage is decided by geometry
/// alone. A `[0,0]..[64,64]` rect becomes the full `[-1,1]^2` clip square.
const CASE_A_SCALE: [f32; 2] = [2.0 / 64.0, -2.0 / 64.0];
const CASE_A_BIAS: [f32; 2] = [-1.0, 1.0];

/// The `p6` console coordinate magnitude and the exact power-of-two scale that
/// maps it inside NDC.
const POSITION_MAGNITUDE: f32 = 32765.0;
const CASE_B_SCALE: f32 = 1.0 / 32768.0;

/// Case A's constant colour: `(0.5, 1.0, 0.5, 1.0)`. Every component is an
/// inline console constant (`0.5` is `HALF`, `1.0` is `ONE`) and an exact
/// unorm8 value, so the readback is compared exactly.
const COLOUR_A: [u8; 4] = [128, 255, 128, 255];
/// Case B's constant colour: opaque magenta.
const COLOUR_B: [u8; 4] = [255, 0, 255, 255];
/// The exact clear colour both cases load with.
const CLEAR_FLOAT: [f64; 4] = [0.0, 0.0, 0.0, 1.0];
const CLEAR: [u8; 4] = [0, 0, 0, 255];

/// Inline constant codes in AMD's encoding.
const ZERO: u16 = 128;
const HALF: u16 = 240;
const ONE: u16 = 242;

const S_ENDPGM: u32 = 0xBF81_0000;

// ---------------------------------------------------------------------------
// AMD GFX10 encoders for the two synthetic programs.
// ---------------------------------------------------------------------------

const fn sgpr(n: u8) -> u16 {
    n as u16
}

/// VOP1 `v_mov_b32 vdst, src0`.
const fn v_mov_b32(vdst: u8, src0: u16) -> u32 {
    0x7E00_0000 | (vdst as u32) << 17 | 0x01 << 9 | (src0 as u32 & 0x1FF)
}

/// VOP2 `v_mul_f32 vdst, src0, vsrc1`.
const fn v_mul_f32(vdst: u8, src0: u16, vsrc1: u8) -> u32 {
    0x1000_0000 | (vdst as u32) << 17 | (vsrc1 as u32) << 9 | (src0 as u32 & 0x1FF)
}

/// VOP2 `v_add_f32 vdst, src0, vsrc1`.
const fn v_add_f32(vdst: u8, src0: u16, vsrc1: u8) -> u32 {
    0x0600_0000 | (vdst as u32) << 17 | (vsrc1 as u32) << 9 | (src0 as u32 & 0x1FF)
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

/// The four-dword user-data root parameter both cases declare at `b0`, space 0.
fn user_data_root(sgprs: u32) -> RootParam {
    RootParam {
        root: RootType::Constants,
        table_offset_dwords: 0,
        sgprs,
        base_register: 0,
        user_data: 0,
        slot: 0,
    }
}

/// Case A's vertex program: a pixel-space position scaled and biased by four
/// user-data dwords into NDC.
///
/// `v0 = pos.x * s0 + s2`, `v1 = pos.y * s1 + s3`, exported with `z = 0`,
/// `w = 1`. The user-data words are the console's root-constants block, every
/// one of them read straight out of the SGPRs the root signature fills.
fn case_a_vertex() -> Result<HostShader, victory_shader::ShaderError> {
    let words: Vec<u32> = vec![
        v_mul_f32(0, sgpr(0), 4), // v0 = position.x * scale.x (dword 0)
        v_mul_f32(1, sgpr(1), 5), // v1 = position.y * scale.y (dword 1)
        v_add_f32(0, sgpr(2), 0), // v0 = v0 + bias.x        (dword 2)
        v_add_f32(1, sgpr(3), 1), // v1 = v1 + bias.y        (dword 3)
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
        layout: vec![user_data_root(4)],
        used: Vec::new(),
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

/// Case B's vertex program: the `p6` console range scaled by one user-data
/// dword into NDC.
///
/// `v0 = pos.x * s0`, `v1 = pos.y * s0`, exported with `z = 0`, `w = 1`.
fn case_b_vertex() -> Result<HostShader, victory_shader::ShaderError> {
    let words: Vec<u32> = vec![
        v_mul_f32(0, sgpr(0), 4), // v0 = position.x * scale (dword 0)
        v_mul_f32(1, sgpr(0), 5), // v1 = position.y * scale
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
        layout: vec![user_data_root(1)],
        used: Vec::new(),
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
            let path =
                workspace_root().join("target/x86_64-apple-darwin/debug/victory-irconverter");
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
// Device-side fixtures.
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
        // SAFETY: `posix_memalign` writes a valid 16 KiB-aligned allocation.
        let rc = unsafe { posix_memalign(&mut raw, 16 * 1024, len) };
        assert_eq!(rc, 0, "posix_memalign failed");
        assert!(!raw.is_null());
        // SAFETY: `raw` is a fresh allocation of `len` writable bytes.
        unsafe { std::ptr::write_bytes(raw.cast::<u8>(), 0, len) };
        Self { ptr: raw, len }
    }

    fn write(&mut self, offset: usize, bytes: &[u8]) {
        assert!(
            offset + bytes.len() <= self.len,
            "host page write out of bounds"
        );
        // SAFETY: `offset + bytes.len() <= self.len` and `self.ptr` is live.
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

/// Pixel at a named coordinate of the 64-wide target, rows top-to-bottom.
fn pixel_at(pixels: &[[u8; 4]], x: usize, y: usize) -> [u8; 4] {
    pixels[y * EDGE as usize + x]
}

// ---------------------------------------------------------------------------
// The conversion chain.
// ---------------------------------------------------------------------------

/// One converted stage: metallib and reflected layout.
struct Stage {
    metallib: Vec<u8>,
    layout: RootSignatureLayout,
}

/// Converts one emitted stage through the real worker, keeping a refusal as
/// text so a case publishes a verdict instead of an unlabelled panic.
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

/// Registers one converted vertex/fragment pair as a content-hashed graphics
/// pipeline, with the ABI exactly what `PipelineState::encode` and
/// `PipelineAbi` produce for the converted root signature.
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

/// A converted vertex/fragment pair, its reflected layouts and its `RTS0` map.
struct Pair {
    vertex: Stage,
    pixel: Stage,
    map: RootParameterMap,
}

/// Emits, embeds `RTS0`, converts both stages and parses the reflected
/// layouts.
///
/// `vertex_host` must be a program that reads the title's user-data block, so
/// its converted layout declares one `Constants` parameter; `pixel_host` is a
/// constant-colour program that reads no user data. The cases assert the
/// fragment side's measured shape themselves, because the converter lays the
/// pipeline's block out per stage rather than filtering it by use.
fn convert_pair(vertex_host: &HostShader, pixel_host: &HostShader, tag: &str) -> Pair {
    let signature = translated_pipeline_root_signature(
        &[vertex_host, pixel_host],
        SignatureFlags {
            allow_input_assembler_input_layout: true,
            ..SignatureFlags::default()
        },
    )
    .expect("root signature");
    let blob = signature
        .to_versioned_blob()
        .expect("serialize root signature");
    let map = RootParameterMap::from_versioned_blob(&blob).expect("parse slot map");

    let (worker, library) = converter_paths().expect("converter paths");
    let _env = ConverterEnv::set(&library);
    let pool = CompilerPool::new(
        PoolConfig {
            workers: 1,
            queue_depth: 4,
            job_timeout: Duration::from_secs(120),
            cache_dir: None,
            converter_version: format!("victory-metal-test/c32-{tag}/1"),
        },
        Some(worker),
    );
    let vertex = convert_stage(&pool, 1, 1, vertex_host, &blob, ReflectedStage::Vertex);
    let pixel = convert_stage(&pool, 2, 2, pixel_host, &blob, ReflectedStage::Fragment);
    Pair { vertex, pixel, map }
}

/// The counters a case asserts on, read as a delta around one submission.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ConstantsCounters {
    writes: u64,
    applied: u64,
    dropped_undeclared: u64,
}

impl ConstantsCounters {
    fn read(transport: &DirectMetalTransport) -> Self {
        Self {
            writes: transport.root_constants_writes_count(),
            applied: transport.root_constants_applied_count(),
            dropped_undeclared: transport.root_constants_dropped_undeclared_count(),
        }
    }

    fn delta(self, before: Self) -> Self {
        Self {
            writes: self.writes - before.writes,
            applied: self.applied - before.applied,
            dropped_undeclared: self.dropped_undeclared - before.dropped_undeclared,
        }
    }
}

/// The count of declared parameters of one kind in a layout.
fn constants_parameters(layout: &RootSignatureLayout) -> usize {
    layout
        .parameters()
        .iter()
        .filter(|parameter| parameter.kind() == RootParameterKind::Constants)
        .count()
}

/// Submits one command list with the plan, asserts it was not refused, and
/// returns the constants counters' delta plus the draw's visibility samples.
fn submit_one(
    transport: &DirectMetalTransport,
    allocations: &HashMap<(u64, u32), VmBufferId>,
    sequence: u32,
    commands: Vec<CommandV3>,
    plan: &RootParameterPlan,
    pipeline: u64,
) -> (ConstantsCounters, u64) {
    let before = ConstantsCounters::read(transport);
    let refusals_before = transport.abi_refusal_count();
    draw_probe::reset();
    let (reply, stats) = transport
        .submit_v3_with_stats_and_plan(
            &SubmissionV3 {
                sequence,
                list: None,
                commands,
            },
            allocations,
            Some(plan),
        )
        .expect("the submission executes, not refuses");
    assert_eq!(reply.status, ReplyStatus::Ok, "the list is not refused");
    assert_eq!(stats.render_encoders, 1, "one render pass");
    transport.wait_for_gpu().expect("the GPU drains");
    assert_eq!(
        transport.abi_refusal_count() - refusals_before,
        0,
        "no root argument was refused"
    );
    let row = draw_probe::pipeline(pipeline);
    let samples = row.as_ref().map_or(0, |row| row.visibility_samples_passed);
    let draws = row.as_ref().map_or(0, |row| row.visibility_draws);
    assert_eq!(draws, 1, "one traced indexed draw: {row:?}");
    (ConstantsCounters::read(transport).delta(before), samples)
}

/// The command list both case-A submissions share, minus the constants write.
fn case_a_commands(target: u64) -> Vec<CommandV3> {
    vec![
        CommandV3::BeginRenderPass(BeginRenderPass {
            colors: vec![colour_attachment(target)],
            depth_stencil: None,
        }),
        CommandV3::SetGraphicsPipeline(PipelineRef {
            pipeline_id: HANDLE_CASE_A,
        }),
        CommandV3::SetViewport(full_viewport()),
        CommandV3::SetScissor(full_scissor()),
        CommandV3::SetPrimitiveTopology(PrimitiveTopology::TriangleList),
        CommandV3::SetVertexBuffers(VertexBufferSet {
            start_slot: 0,
            buffers: vec![VertexBuffer {
                allocation_id: ALLOC_VERTICES_A,
                generation: 1,
                offset: 0,
                stride: VERTEX_STRIDE,
                length: (4 * VERTEX_STRIDE) as u64,
            }],
        }),
        CommandV3::SetIndexBuffer(IndexBufferBinding {
            allocation_id: ALLOC_VERTICES_A,
            generation: 1,
            offset: 32,
            length: 12,
            format: IndexFormat::Uint16,
        }),
        CommandV3::DrawIndexed(DrawIndexedState {
            index_count: 6,
            instance_count: 1,
            start_index: 0,
            base_vertex: 0,
            start_instance: 0,
        }),
        CommandV3::EndRenderPass,
    ]
}

/// Insert the root-constants write after the pipeline selection, so it is
/// recorded before the draw that reads it.
fn with_root_constants(mut commands: Vec<CommandV3>, write: CommandV3) -> Vec<CommandV3> {
    let at = commands
        .iter()
        .position(|command| matches!(command, CommandV3::SetGraphicsPipeline(_)))
        .expect("the list selects the pipeline")
        + 1;
    commands.insert(at, write);
    commands
}

// ---------------------------------------------------------------------------
// Case A: the `p3` shape, a pixel-space rect mapped by four constant dwords.
// ---------------------------------------------------------------------------

#[test]
fn case_a_root_constants_transform_a_pixel_rect_into_full_coverage() {
    let vertex = match case_a_vertex() {
        Ok(host) => host,
        Err(error) => {
            eprintln!("rc32 verdict: case=A samples=0 pixels=0/{PIXELS} refused=dxil");
            panic!("case A's console program did not translate: {error}");
        }
    };
    let pixel_host = constant_pixel([HALF, ONE, HALF, ONE]).expect("the constant pixel translates");

    // The emitter must have declared exactly one four-dword user-data block:
    // the read is a root-constants block, not a root descriptor.
    assert_eq!(
        vertex.user_data_dwords(),
        4,
        "the vertex stage reads four user-data dwords"
    );
    assert!(
        vertex.root_cbvs.is_empty() && vertex.root_srvs.is_empty(),
        "case A's vertex stage reads no root view"
    );

    let pair = convert_pair(&vertex, &pixel_host, "case-a");
    assert_eq!(
        constants_parameters(&pair.vertex.layout),
        1,
        "the converted vertex layout declares exactly one constants parameter"
    );
    // Measured on this converter: the pipeline's user-data block appears in
    // *both* stage layouts, including a fragment program that reads nothing
    // (its reflection reports no used resource). It is the same identity and
    // the same extent, so the host writes the same bytes at the same offset in
    // both argument buffers.
    let fragment_constants: Vec<(u32, u32, usize, usize)> = pair
        .pixel
        .layout
        .parameters()
        .iter()
        .filter(|parameter| parameter.kind() == RootParameterKind::Constants)
        .map(|parameter| {
            (
                parameter.space(),
                parameter.register(),
                parameter.argument_offset(),
                parameter.size(),
            )
        })
        .collect();
    assert!(
        fragment_constants.is_empty() || fragment_constants == vec![(0, 0, 0, 16)],
        "the fragment layout declares nothing or the shared user-data block, measured {fragment_constants:?}"
    );
    let declared = pair
        .vertex
        .layout
        .parameters()
        .iter()
        .find(|parameter| parameter.kind() == RootParameterKind::Constants)
        .expect("one constants parameter");
    assert_eq!(
        (declared.space(), declared.register()),
        (0, 0),
        "the user-data block is at b0 of space 0"
    );
    assert_eq!(declared.size(), 16, "four dwords of root constants");
    assert_eq!(
        declared.argument_offset() % 4,
        0,
        "the block is dword-aligned in the argument buffer"
    );

    let derived = VertexLayout::from_dxil_container(&vertex.dxil)
        .expect("the one-attribute signature lays out");
    assert_eq!(derived.attributes().len(), 1, "one vertex attribute");
    let float2 = VertexFormat::with_components(VertexFormat::FLOAT, 2).expect("R32G32_FLOAT");
    assert_eq!(derived.attributes()[0].format, float2, "R32G32_FLOAT");
    let layout = VertexLayout::from_attributes_and_slots(
        vec![VertexAttribute {
            index: derived.attributes()[0].index,
            format: float2,
            offset: 0,
            buffer_index: 0,
            stride: VERTEX_STRIDE,
        }],
        vec![VertexSlot {
            buffer_index: 0,
            stride: VERTEX_STRIDE,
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
    let negative = transport
        .create_render_target_2d(EDGE, EDGE, PixelFormat::Rgba8Unorm)
        .expect("negative-control colour target");
    let negative_id = transport
        .register_render_target(&negative)
        .expect("register negative target");

    let state = PipelineState {
        color_formats: vec![TextureFormat::Rgba8Unorm],
        depth_format: None,
        fragment_entry: Some("main".to_string()),
        vertex_layout: Some(layout),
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
        HANDLE_CASE_A,
        &pair.vertex.metallib,
        &pair.pixel.metallib,
        state,
        abi,
    );

    // The pixel-space rect, in wire order, then the two-triangle index list.
    let corners = [[0.0, 0.0], [64.0, 0.0], [64.0, 64.0], [0.0, 64.0]];
    let mut page = HostPage::new(16 * 1024);
    page.write(0, &float2_bytes(&corners, VERTEX_STRIDE as usize));
    page.write(32, &[0u8, 0, 1, 0, 2, 0, 0, 0, 2, 0, 3, 0]);
    // SAFETY: the page outlives every submission below.
    let page_id = unsafe { transport.register_zerocopy(page.raw(), 16 * 1024) }
        .expect("vertex/index page registers");

    let mut allocations = HashMap::new();
    allocations.insert((ALLOC_TARGET_A, 1u32), VmBufferId(target_id.0));
    allocations.insert((ALLOC_TARGET_A_NEGATIVE, 1u32), VmBufferId(negative_id.0));
    allocations.insert((ALLOC_VERTICES_A, 1u32), page_id);

    // The plan entry is the title's: its root parameter 0 is a four-dword
    // constants block at dword 0 of the translated `b0` space-0 parameter.
    let plan = RootParameterPlan::from_entries(vec![RootPlanEntry {
        root_parameter: 0,
        space: 0,
        kind: PlanArgumentKind::Constants,
        register: 0,
        offset: 0,
        size: 16,
    }])
    .expect("the plan is valid");

    let mut words = Vec::with_capacity(16);
    for value in [
        CASE_A_SCALE[0],
        CASE_A_SCALE[1],
        CASE_A_BIAS[0],
        CASE_A_BIAS[1],
    ] {
        words.extend_from_slice(&value.to_le_bytes());
    }
    let commands = with_root_constants(
        case_a_commands(ALLOC_TARGET_A),
        CommandV3::SetRootConstants(RootConstantsV3 {
            slot: 0,
            bytes: words,
        }),
    );
    let (applied, samples) = submit_one(
        &transport,
        &allocations,
        3201,
        commands,
        &plan,
        HANDLE_CASE_A,
    );
    assert_eq!(applied.writes, 1, "one constants write was handed over");
    assert_eq!(
        applied.applied, 1,
        "the declared constants write reached the argument buffer"
    );
    assert_eq!(
        applied.dropped_undeclared, 0,
        "a declared write is never counted as undeclared"
    );
    assert_eq!(samples, PIXELS as u64, "every sample of the 64x64 target");

    let pixels = transport
        .read_render_target_rgba8(&target)
        .expect("colour readback");
    let drawn = pixels.iter().filter(|pixel| **pixel == COLOUR_A).count();
    for (x, y) in [(0, 0), (32, 32), (63, 63), (1, 62)] {
        assert_eq!(
            pixel_at(&pixels, x, y),
            COLOUR_A,
            "the constants-mapped rect covers pixel ({x},{y})"
        );
    }
    assert_eq!(drawn, PIXELS, "the whole target is the exact colour");

    // Negative control: the identical pipeline, geometry and state, with the
    // constants write suppressed. The block reads zero, so every vertex lands
    // on NDC (0, 0) and no sample passes.
    let (suppressed, negative_samples) = submit_one(
        &transport,
        &allocations,
        3202,
        case_a_commands(ALLOC_TARGET_A_NEGATIVE),
        &plan,
        HANDLE_CASE_A,
    );
    assert_eq!(suppressed.writes, 0, "no write was handed over");
    assert_eq!(
        suppressed.applied, 0,
        "nothing was applied, so the block stays zero"
    );
    assert_eq!(
        suppressed.dropped_undeclared, 0,
        "no write means no drop either"
    );
    assert_eq!(
        negative_samples, 0,
        "without the constants the degenerate rect passes no sample"
    );
    let untouched = transport
        .read_render_target_rgba8(&negative)
        .expect("negative colour readback");
    let negative_drawn = untouched.iter().filter(|pixel| **pixel == COLOUR_A).count();
    assert_eq!(negative_drawn, 0, "the negative control draws no pixel");
    assert!(
        untouched.iter().all(|pixel| *pixel == CLEAR),
        "the negative control leaves only the clear colour"
    );

    let applied_constants = pair
        .vertex
        .layout
        .parameters()
        .iter()
        .filter(|parameter| parameter.kind() == RootParameterKind::Constants)
        .map(|parameter| parameter.argument_offset())
        .collect::<Vec<_>>();
    eprintln!(
        "rc32 verdict: case=A samples={samples} pixels={drawn}/{PIXELS} applied={} \
         writes={} dropped_undeclared={} negative_samples={negative_samples} \
         negative_pixels={negative_drawn}/{PIXELS} vs_parameters={} ps_parameters={} declared_offsets={applied_constants:?} \
         device={}",
        applied.applied,
        applied.writes,
        applied.dropped_undeclared,
        pair.vertex.layout.parameters().len(),
        pair.pixel.layout.parameters().len(),
        info.name_str(),
    );
}

// ---------------------------------------------------------------------------
// Case B: the `p6` shape, the +-32765 console range scaled by one dword.
// ---------------------------------------------------------------------------

#[test]
fn case_b_one_constant_dword_maps_the_console_range_into_ndc() {
    let vertex = match case_b_vertex() {
        Ok(host) => host,
        Err(error) => {
            eprintln!("rc32 verdict: case=B samples=0 refused=dxil");
            panic!("case B's console program did not translate: {error}");
        }
    };
    let pixel_host = constant_pixel([ONE, ZERO, ONE, ONE]).expect("the constant pixel translates");

    assert_eq!(
        vertex.user_data_dwords(),
        4,
        "the emitter pads the one dword it reads to a dword multiple"
    );

    let pair = convert_pair(&vertex, &pixel_host, "case-b");
    assert_eq!(
        constants_parameters(&pair.vertex.layout),
        1,
        "the converted vertex layout declares exactly one constants parameter"
    );
    let fragment_constants: Vec<(u32, u32, usize, usize)> = pair
        .pixel
        .layout
        .parameters()
        .iter()
        .filter(|parameter| parameter.kind() == RootParameterKind::Constants)
        .map(|parameter| {
            (
                parameter.space(),
                parameter.register(),
                parameter.argument_offset(),
                parameter.size(),
            )
        })
        .collect();
    assert!(
        fragment_constants.is_empty() || fragment_constants == vec![(0, 0, 0, 16)],
        "the fragment layout declares nothing or the shared user-data block, measured {fragment_constants:?}"
    );
    let declared = pair
        .vertex
        .layout
        .parameters()
        .iter()
        .find(|parameter| parameter.kind() == RootParameterKind::Constants)
        .expect("one constants parameter");
    assert_eq!((declared.space(), declared.register()), (0, 0));
    assert!(
        declared.size() >= 4,
        "the block covers the dword the program reads"
    );

    let derived = VertexLayout::from_dxil_container(&vertex.dxil)
        .expect("the one-attribute signature lays out");
    assert_eq!(derived.attributes().len(), 1, "one vertex attribute");
    let float2 = VertexFormat::with_components(VertexFormat::FLOAT, 2).expect("R32G32_FLOAT");
    let layout = VertexLayout::from_attributes_and_slots(
        vec![VertexAttribute {
            index: derived.attributes()[0].index,
            format: float2,
            offset: 0,
            buffer_index: 0,
            stride: VERTEX_STRIDE,
        }],
        vec![VertexSlot {
            buffer_index: 0,
            stride: VERTEX_STRIDE,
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
    let abi = PipelineAbi::graphics(
        Some(pair.vertex.layout.clone()),
        Some(pair.pixel.layout.clone()),
    )
    .with_root_parameters(pair.map.clone());
    register_pipeline(
        &transport,
        HANDLE_CASE_B,
        &pair.vertex.metallib,
        &pair.pixel.metallib,
        state,
        abi,
    );

    // One triangle over the console range: bottom-left, bottom-right, apex.
    let corners = [
        [-POSITION_MAGNITUDE, -POSITION_MAGNITUDE],
        [POSITION_MAGNITUDE, -POSITION_MAGNITUDE],
        [0.0, POSITION_MAGNITUDE],
    ];
    let mut page = HostPage::new(16 * 1024);
    page.write(0, &float2_bytes(&corners, VERTEX_STRIDE as usize));
    page.write(24, &[0u8, 0, 1, 0, 2, 0]);
    // SAFETY: the page outlives the submission below.
    let page_id = unsafe { transport.register_zerocopy(page.raw(), 16 * 1024) }
        .expect("vertex/index page registers");

    let mut allocations = HashMap::new();
    allocations.insert((ALLOC_TARGET_B, 1u32), VmBufferId(target_id.0));
    allocations.insert((ALLOC_VERTICES_B, 1u32), page_id);

    let plan = RootParameterPlan::from_entries(vec![RootPlanEntry {
        root_parameter: 0,
        space: 0,
        kind: PlanArgumentKind::Constants,
        register: 0,
        offset: 0,
        size: 4,
    }])
    .expect("the plan is valid");

    let commands = vec![
        CommandV3::BeginRenderPass(BeginRenderPass {
            colors: vec![colour_attachment(ALLOC_TARGET_B)],
            depth_stencil: None,
        }),
        CommandV3::SetGraphicsPipeline(PipelineRef {
            pipeline_id: HANDLE_CASE_B,
        }),
        CommandV3::SetViewport(full_viewport()),
        CommandV3::SetScissor(full_scissor()),
        CommandV3::SetPrimitiveTopology(PrimitiveTopology::TriangleList),
        CommandV3::SetRootConstants(RootConstantsV3 {
            slot: 0,
            bytes: CASE_B_SCALE.to_le_bytes().to_vec(),
        }),
        CommandV3::SetVertexBuffers(VertexBufferSet {
            start_slot: 0,
            buffers: vec![VertexBuffer {
                allocation_id: ALLOC_VERTICES_B,
                generation: 1,
                offset: 0,
                stride: VERTEX_STRIDE,
                length: (3 * VERTEX_STRIDE) as u64,
            }],
        }),
        CommandV3::SetIndexBuffer(IndexBufferBinding {
            allocation_id: ALLOC_VERTICES_B,
            generation: 1,
            offset: 24,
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
    let (applied, samples) = submit_one(
        &transport,
        &allocations,
        3203,
        commands,
        &plan,
        HANDLE_CASE_B,
    );
    assert_eq!(applied.writes, 1, "one constants write was handed over");
    assert_eq!(
        applied.applied, 1,
        "the one-dword declared write reached the argument buffer"
    );
    assert_eq!(
        applied.dropped_undeclared, 0,
        "a declared write is never counted as undeclared"
    );
    assert!(samples > 0, "the scaled triangle covers samples");

    let pixels = transport
        .read_render_target_rgba8(&target)
        .expect("colour readback");
    let drawn = pixels.iter().filter(|pixel| **pixel == COLOUR_B).count();
    assert!(drawn > 0, "the scaled triangle wrote its exact colour");
    // The apex and the interior are the same colour: coverage, not a corner.
    assert_eq!(
        pixel_at(&pixels, (EDGE / 2) as usize, 8),
        COLOUR_B,
        "the centre column under the apex is drawn"
    );
    assert_eq!(
        pixel_at(&pixels, (EDGE - 1) as usize, 0),
        CLEAR,
        "the top-right corner outside the triangle keeps the clear colour"
    );

    let offsets = pair
        .vertex
        .layout
        .parameters()
        .iter()
        .filter(|parameter| parameter.kind() == RootParameterKind::Constants)
        .map(|parameter| (parameter.argument_offset(), parameter.size()))
        .collect::<Vec<_>>();
    eprintln!(
        "rc32 verdict: case=B samples={samples} pixels={drawn}/{PIXELS} applied={} \
         writes={} dropped_undeclared={} declared={offsets:?} vs_parameters={} \
         ps_parameters={} device={}",
        applied.applied,
        applied.writes,
        applied.dropped_undeclared,
        pair.vertex.layout.parameters().len(),
        pair.pixel.layout.parameters().len(),
        info.name_str(),
    );
}
