//! Cycle 37 hardware proof for the UI/2D text pipeline: a translated vertex
//! program's **console-declared clip distances** stop a wide quad at the run's
//! right boundary, and the same quad without them extrudes to the render
//! target's last column.
//!
//! Cycle 36 measured the defect on frame 180 of the live title: a text run was
//! cut mid-glyph while the last glyph's vertical profile repeated to the
//! surface's right edge (`right_edge_diff_pixels = 39` in column 3839 of
//! 3840). The console stage data names the distances the title's clipper
//! consumes (`exp pos1`/`pos2`), but the container's `OSG1` can omit them. The
//! lowering then had no element for `Target::Position(1..=2)`, dropped the
//! stores, and D3D12 clipped only at `x = ±w`: a quad meant to stop at a
//! boundary reaches the target's edge.
//!
//! This file reproduces both sides on the real GPU, through this repository's
//! own emitter and Apple's Metal Shader Converter:
//!
//! * `case=fixed`: the stage data declares the distance, the emitted signature
//!   carries `SV_ClipDistance`, and the quad's coverage ends inside the
//!   intended rect. Every pixel of the final column is clear.
//! * `case=negative-control`: the identical console program and container,
//!   with no console distance declaration (the pre-fix shape). The exported
//!   distance is dropped and the quad reaches the final column: the control
//!   must extrude, or the proof is vacuous.
//!
//! Each case prints one line:
//!
//! ```text
//! c37p6 verdict: case=fixed samples=<n> pixels=<n>/<n> right_edge=0 last=<n> intended_end=<n> interior=<n>/<n>
//! c37p6 verdict: case=negative-control samples=<n> pixels=<n>/<n> right_edge=<n> last=<n> intended_end=<n>
//! ```
//!
//! Clean-room: one synthetic screen-quad program, one synthetic constant pixel
//! program, one index buffer, no guest binary, path, asset or dump.
//!
//! ```text
//! export PATH="/opt/homebrew/opt/rustup/bin:$PATH";
//! cargo test --locked -p victory-metal --target aarch64-apple-darwin \
//!   --test c37_pipeline6_gpu -- --test-threads=1 --nocapture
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
use victory_metal::macos::bindings::{ReflectedStage, RootParameterMap, RootSignatureLayout};
use victory_metal::macos::device::{DirectMetalTransport, PipelineAbi};
use victory_metal::macos::registry::{
    FunctionRole, PipelineStage as RegistryPipelineStage, PipelineState, StageLibrary,
    TextureFormat,
};
use victory_metal::macos::render::PixelFormat;
use victory_metal::wire::ReplyStatus;
use victory_metal::wire_v3::{
    BeginRenderPass, BlendAttachment, BlendFactor, BlendOperation, BlendState, ColorAttachment,
    CommandV3, CullMode, DrawIndexedState, FillMode, FrontFaceWinding, IndexBufferBinding,
    IndexFormat, LoadOp, PipelineRef, PrimitiveTopology, RasterizerState, ScissorRect, StoreOp,
    SubmissionV3, Viewport,
};
use victory_shader::emit::{HostShader, SignatureFlags, emit, translated_pipeline_root_signature};
use victory_shader::native::{HwStage, NativeProgram, StageIo, Usage, VsOutput};
use victory_shader::{Container, FourCC, io, ir, resource, structure};

/// The live surface's width and height.
const WIDTH: u32 = 3840;
const HEIGHT: u32 = 2160;
const PIXELS: usize = (WIDTH as usize) * (HEIGHT as usize);
/// Where the intended rect ends: clip `x = 0.5` maps to `(0.5 + 1) / 2 * width`.
const INTENDED_END: usize = 2880;

/// The fixed case's colour: `(0.5, 0, 0.5, 1)`, exact in unorm8.
const COLOUR: [u8; 4] = [128, 0, 128, 255];
/// The clear the pass starts from: opaque black.
const CLEAR_FLOAT: [f64; 4] = [0.0, 0.0, 0.0, 1.0];

const HANDLE_FIXED: u64 = 0xC370;
const HANDLE_CONTROL: u64 = 0xC371;
const ALLOC_TARGET_FIXED: u64 = 1;
const ALLOC_TARGET_CONTROL: u64 = 2;
const ALLOC_INDEX_FIXED: u64 = 3;
const ALLOC_INDEX_CONTROL: u64 = 4;

const S_ENDPGM: u32 = 0xBF81_0000;

// Inline constant codes in AMD's encoding.
const ZERO: u16 = 128;
const HALF: u16 = 240;
const ONE: u16 = 242;
const MINUS_ONE: u16 = 243;
const TWO: u16 = 244;
const FOUR: u16 = 246;

/// VOP3 scalar operand encoding helper for the tests' inline source registers.
#[allow(dead_code)]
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
/// VOP2 `v_add_f32 vdst, src0, vsrc1`.
const fn v_add_f32(vdst: u8, src0: u16, vsrc1: u8) -> u32 {
    0x0600_0000 | (vdst as u32) << 17 | (vsrc1 as u32) << 9 | (src0 as u32 & 0x1FF)
}
/// VOP2 `v_sub_f32 vdst, src0, vsrc1` (`src0 - vsrc1`).
const fn v_sub_f32(vdst: u8, src0: u16, vsrc1: u8) -> u32 {
    0x0800_0000 | (vdst as u32) << 17 | (vsrc1 as u32) << 9 | (src0 as u32 & 0x1FF)
}
/// VOP2 `v_mul_f32 vdst, src0, vsrc1`.
const fn v_mul_f32(vdst: u8, src0: u16, vsrc1: u8) -> u32 {
    0x1000_0000 | (vdst as u32) << 17 | (vsrc1 as u32) << 9 | (src0 as u32 & 0x1FF)
}
/// VOP2 `v_and_b32 vdst, src0, vsrc1`.
const fn v_and_b32(vdst: u8, src0: u16, vsrc1: u8) -> u32 {
    0x3600_0000 | (vdst as u32) << 17 | (vsrc1 as u32) << 9 | (src0 as u32 & 0x1FF)
}
/// VOP2 `v_lshrrev_b32 vdst, src0, vsrc1` (`vsrc1 >> src0`).
const fn v_lshrrev_b32(vdst: u8, src0: u16, vsrc1: u8) -> u32 {
    0x2C00_0000 | (vdst as u32) << 17 | (vsrc1 as u32) << 9 | (src0 as u32 & 0x1FF)
}

// ---------------------------------------------------------------------------
// Synthetic container and lowering helpers.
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

/// Runs this repository's own lowering for one console program.
fn translate(container: &[u8], native: &NativeProgram) -> Result<HostShader, victory_shader::ShaderError> {
    let c = Container::parse(container)?;
    let p = ir::build(&native.patched_code(), native.wave64, native.vgprs)?;
    let st = structure::structure(&p)?;
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    let raised = io::raise(&p, native)?;
    emit(&c, native, &p, &st, &raised, &res)
}

/// The quad's vertex program: a screen quad from the vertex id with clip
/// distances that stop it at clip `x = 0.5`, and a second positive distance.
///
/// ids 0, 1, 2, 3 export `(-1,-1)`, `(7,-1)`, `(-1,1)`, `(7,1)`: the quad
/// reaches far outside the clip volume on the right. `pos1` carries
/// `0.5 - x` (negative beyond `x = 0.5`, so D3D clips there) and `1.0`.
fn quad_words() -> Vec<u32> {
    vec![
        v_and_b32(4, 129, 0),          // v4 = v0 & 1
        v_cvt_f32_u32(4, vgpr(4)),     // v4 = float(v4)
        v_mul_f32(4, FOUR, 4),         // v4 = 4.0 * v4
        v_mul_f32(4, TWO, 4),          // v4 = 8.0 * v4
        v_add_f32(4, MINUS_ONE, 4),    // v4 = x (-1 or 7)
        v_lshrrev_b32(5, 129, 0),      // v5 = v0 >> 1
        v_cvt_f32_u32(5, vgpr(5)),     // v5 = float(v5)
        v_mul_f32(5, TWO, 5),          // v5 = 2.0 * v5
        v_add_f32(5, MINUS_ONE, 5),    // v5 = y (-1 or 1)
        v_mov_b32(6, ZERO),            // v6 = 0.0 (z)
        v_mov_b32(7, ONE),             // v7 = 1.0 (w)
        v_sub_f32(8, HALF, 4),         // v8 = 0.5 - x
        v_mov_b32(9, ONE),             // v9 = 1.0
        0xF800_00D3,                   // exp pos1 v8, v9, off, off (not done)
        0x0000_0908,
        0xF800_08CF,                   // exp pos0 v4, v5, v6, v7 done
        0x0706_0504,
        S_ENDPGM,
    ]
}

/// The quad program emitted with `console` as its stage-data outputs. The
/// container's `OSG1` declares only `SV_Position`: the distance element, when
/// it appears, comes from the console declaration.
fn quad_vertex(console: Vec<VsOutput>) -> Result<HostShader, victory_shader::ShaderError> {
    let words = quad_words();
    let native = NativeProgram {
        stage: HwStage::Vs,
        wave64: true,
        vgprs: 10,
        layout: Vec::new(),
        used: Vec::new(),
        io: StageIo::Vs {
            inputs: Vec::new(),
            outputs: console,
        },
        code: words.iter().flat_map(|word| word.to_le_bytes()).collect(),
    };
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

/// The pixel program: export one exact unorm colour, no texture.
fn constant_pixel() -> Result<HostShader, victory_shader::ShaderError> {
    // 0.5, 0.0, 0.5, 1.0 as inline constants (128 is the integer 0).
    let words: Vec<u32> = vec![
        v_mov_b32(0, HALF),
        v_mov_b32(1, ZERO),
        v_mov_b32(2, HALF),
        v_mov_b32(3, ONE),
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

/// The component mask of the emitted output row carrying `system_value`.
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

fn viewport() -> Viewport {
    Viewport {
        x: 0.0,
        y: 0.0,
        width: f64::from(WIDTH),
        height: f64::from(HEIGHT),
        near: 0.0,
        far: 1.0,
    }
}

fn scissor() -> ScissorRect {
    ScissorRect {
        x: 0,
        y: 0,
        width: WIDTH,
        height: HEIGHT,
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

/// Source-alpha blending, as the live text pass declares it.
fn source_alpha_blend() -> BlendState {
    let attachment = BlendAttachment {
        enable: true,
        src_color: BlendFactor::SrcAlpha,
        dst_color: BlendFactor::InvSrcAlpha,
        color_op: BlendOperation::Add,
        src_alpha: BlendFactor::One,
        dst_alpha: BlendFactor::Zero,
        alpha_op: BlendOperation::Add,
        write_mask: 0x0f,
    };
    BlendState {
        independent_blend: false,
        alpha_to_coverage: false,
        attachments: vec![attachment],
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

/// Registers one converted vertex/fragment pair as a content-hashed graphics
/// pipeline.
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
        .unwrap_or_else(|error| panic!("stage {stage} must translate: {error}"));
    assert!(
        compiled.metallib.starts_with(b"MTLB"),
        "stage {stage}: the converter returned no metallib"
    );
    let text = std::str::from_utf8(&compiled.reflection)
        .expect("the reflection is UTF-8 JSON");
    let layout = RootSignatureLayout::from_converter_reflection_json(text)
        .unwrap_or_else(|error| panic!("stage {stage}: {error}"));
    assert_eq!(
        layout.stage(),
        expected,
        "stage {stage}: the converter reflected another stage"
    );
    Stage {
        metallib: compiled.metallib,
        layout,
    }
}

/// One draw's readback and the numbers the verdict prints.
struct Measured {
    drawn: usize,
    /// Rows of the final column that differ from the clear.
    right_edge: usize,
    /// The last column any pixel of `COLOUR` occupies.
    last: Option<usize>,
    /// Whether the named interior columns carry `COLOUR` on every row.
    interior_rows: usize,
}

/// The interior columns the proof checks: near the left edge, the middle of
/// the intended rect, and its last drawn column.
const INTERIOR: [usize; 3] = [0, 1000, INTENDED_END - 1];

fn measure(pixels: &[[u8; 4]]) -> Measured {
    assert_eq!(pixels.len(), PIXELS, "the whole target is read back");
    let row = |y: usize| &pixels[y * WIDTH as usize..(y + 1) * WIDTH as usize];
    let clear = [0u8, 0, 0, 255];
    let drawn = pixels.iter().filter(|p| **p == COLOUR).count();
    let right_edge = (0..HEIGHT as usize)
        .filter(|&y| row(y)[WIDTH as usize - 1] != clear)
        .count();
    let mut last = None;
    for y in 0..HEIGHT as usize {
        for x in 0..WIDTH as usize {
            if row(y)[x] == COLOUR {
                last = Some(x);
            }
        }
    }
    let interior_rows = (0..HEIGHT as usize)
        .filter(|&y| INTERIOR.iter().all(|&x| row(y)[x] == COLOUR))
        .count();
    Measured {
        drawn,
        right_edge,
        last,
        interior_rows,
    }
}

// ---------------------------------------------------------------------------
// The proof.
// ---------------------------------------------------------------------------

/// The console-declared clip distance the container omits, and its absence.
#[test]
fn a_console_clip_distance_stops_the_text_quad_at_the_run_edge() {
    let (worker, library) = converter_paths().unwrap_or_else(|reason| {
        panic!("the GPU proof needs the Metal shader converter: {reason}")
    });
    let _env = ConverterEnv::set(&library);

    // `case=fixed`: the console stage data names the clip distance (`pos1`).
    let fixed_vs = quad_vertex(vec![VsOutput {
        usage: Usage::ClipDistance,
        row: 1,
        param: 1,
        fp16: false,
        pack2: false,
    }])
    .expect("the fixed quad translates");
    // `case=negative-control`: the identical program and container without the
    // console declaration. Its `exp pos1` stores have no element and are
    // dropped, exactly the pre-fix shape.
    let control_vs = quad_vertex(Vec::new()).expect("the control quad translates");
    let ps = constant_pixel().expect("the constant pixel translates");

    // The fixed signature declares the distance element; the control does not.
    assert_eq!(
        output_row_mask(&fixed_vs.dxil, 2),
        Some(0x3),
        "the fixed VS declares SV_ClipDistance with the two exported columns"
    );
    assert_eq!(
        output_row_mask(&control_vs.dxil, 2),
        None,
        "the control VS declares no clip distance"
    );
    assert_eq!(output_row_mask(&fixed_vs.dxil, 1), Some(0xF));

    let signature = translated_pipeline_root_signature(
        &[&fixed_vs, &ps],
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
            converter_version: "victory-metal-test/c37-p6/1".to_string(),
        },
        Some(worker),
    );
    let fixed = convert_stage(&pool, 1, 1, &fixed_vs, &blob, ReflectedStage::Vertex);
    let control = convert_stage(&pool, 2, 1, &control_vs, &blob, ReflectedStage::Vertex);
    let ps = convert_stage(&pool, 3, 2, &ps, &blob, ReflectedStage::Fragment);

    // The device is required: a missing device fails, it does not skip.
    let transport = DirectMetalTransport::new().expect("this GPU proof needs a Metal device");
    let info = transport.device_info().expect("device info");
    let fixed_target = transport
        .create_render_target_2d(WIDTH, HEIGHT, PixelFormat::Rgba8Unorm)
        .expect("fixed target");
    let fixed_target_id = transport
        .register_render_target(&fixed_target)
        .expect("register fixed target");
    let control_target = transport
        .create_render_target_2d(WIDTH, HEIGHT, PixelFormat::Rgba8Unorm)
        .expect("control target");
    let control_target_id = transport
        .register_render_target(&control_target)
        .expect("register control target");

    // One index page per pass: two triangles over the four corners.
    let indices = [0u8, 0, 1, 0, 2, 0, 2, 0, 1, 0, 3, 0];
    let mut fixed_index_page = HostPage::new(16 * 1024);
    fixed_index_page.write(0, &indices);
    // SAFETY: the page outlives every submission below.
    let fixed_index = unsafe { transport.register_zerocopy(fixed_index_page.raw(), 16 * 1024) }
        .expect("fixed index page registers");
    let mut control_index_page = HostPage::new(16 * 1024);
    control_index_page.write(0, &indices);
    // SAFETY: the page outlives every submission below.
    let control_index = unsafe { transport.register_zerocopy(control_index_page.raw(), 16 * 1024) }
        .expect("control index page registers");

    let mut allocations = HashMap::new();
    allocations.insert((ALLOC_TARGET_FIXED, 1u32), VmBufferId(fixed_target_id.0));
    allocations.insert((ALLOC_TARGET_CONTROL, 1u32), VmBufferId(control_target_id.0));
    allocations.insert((ALLOC_INDEX_FIXED, 1u32), fixed_index);
    allocations.insert((ALLOC_INDEX_CONTROL, 1u32), control_index);

    for (handle, vs, target, index, sequence) in [
        (HANDLE_FIXED, &fixed, ALLOC_TARGET_FIXED, ALLOC_INDEX_FIXED, 3701u32),
        (
            HANDLE_CONTROL,
            &control,
            ALLOC_TARGET_CONTROL,
            ALLOC_INDEX_CONTROL,
            3702u32,
        ),
    ] {
        let state = PipelineState {
            color_formats: vec![TextureFormat::Rgba8Unorm],
            depth_format: None,
            fragment_entry: Some("main".to_string()),
            vertex_layout: None,
            rasterizer: Some(cull_none()),
            blend: Some(source_alpha_blend()),
            ..PipelineState::default()
        };
        let abi = PipelineAbi::graphics(Some(vs.layout.clone()), Some(ps.layout.clone()))
            .with_root_parameters(map.clone());
        register_pipeline(
            &transport,
            handle,
            &vs.metallib,
            &ps.metallib,
            state,
            abi,
        );

        let commands = vec![
            CommandV3::BeginRenderPass(BeginRenderPass {
                colors: vec![colour_attachment(target)],
                depth_stencil: None,
            }),
            CommandV3::SetGraphicsPipeline(PipelineRef { pipeline_id: handle }),
            CommandV3::SetViewport(viewport()),
            CommandV3::SetScissor(scissor()),
            CommandV3::SetPrimitiveTopology(PrimitiveTopology::TriangleList),
            CommandV3::SetIndexBuffer(IndexBufferBinding {
                allocation_id: index,
                generation: 1,
                offset: 0,
                length: indices.len() as u64,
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
        ];
        let (reply, stats) = transport
            .submit_v3_with_stats(
                &SubmissionV3 {
                    sequence,
                    list: None,
                    commands,
                },
                &allocations,
            )
            .expect("the pass must execute");
        assert_eq!(reply.status, ReplyStatus::Ok, "submission status");
        assert_eq!(stats.render_encoders, 1, "one render pass");
    }
    transport.wait_for_gpu().expect("GPU completion");

    let fixed_pixels = transport
        .read_render_target_rgba8(&fixed_target)
        .expect("fixed readback");
    let control_pixels = transport
        .read_render_target_rgba8(&control_target)
        .expect("control readback");
    let fixed_measured = measure(&fixed_pixels);
    let control_measured = measure(&control_pixels);

    eprintln!(
        "c37p6 verdict: case=fixed pixels={}/{} right_edge={} last={:?} \
         intended_end={INTENDED_END} interior={}/{}",
        fixed_measured.drawn,
        PIXELS,
        fixed_measured.right_edge,
        fixed_measured.last,
        fixed_measured.interior_rows,
        HEIGHT,
    );
    eprintln!(
        "c37p6 verdict: case=negative-control pixels={}/{} right_edge={} last={:?} \
         intended_end={INTENDED_END}",
        control_measured.drawn,
        PIXELS,
        control_measured.right_edge,
        control_measured.last,
    );
    eprintln!(
        "c37p6 detail: device={} fixed_drawn={} control_drawn={} blend=source-alpha textures=0",
        info.name_str(),
        fixed_measured.drawn,
        control_measured.drawn,
    );

    // The fixed draw covers the intended rect exactly and never the last
    // column.
    assert_eq!(
        fixed_measured.right_edge, 0,
        "the fixed quad must leave every pixel of column {} clear",
        WIDTH - 1
    );
    assert_eq!(
        fixed_measured.drawn,
        INTENDED_END * HEIGHT as usize,
        "the clip distance must stop the quad exactly at the intended boundary"
    );
    assert_eq!(
        fixed_measured.interior_rows,
        HEIGHT as usize,
        "every interior column keeps the expected colour on every row"
    );
    assert_eq!(
        fixed_measured.last,
        Some(INTENDED_END - 1),
        "the last drawn column is the intended rect's last column"
    );

    // The negative control reproduces the extrusion: dropping the element
    // lets the quad reach the final column, so the proof is not vacuous.
    assert!(
        control_measured.right_edge > 0,
        "the control without the console clip distance must extrude to the final column; \
         right_edge was {}",
        control_measured.right_edge
    );
    assert_eq!(
        control_measured.last,
        Some(WIDTH as usize - 1),
        "the control's quad reaches the surface's right edge"
    );

    for id in [fixed_index, control_index] {
        transport
            .unregister_buffer(id)
            .expect("unregister the index page");
    }
}
