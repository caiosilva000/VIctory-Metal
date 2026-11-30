//! Cycle 38 hardware proof for the 2D-text pipeline's interpolant payload.
//!
//! The live 2D text vertex program carries an integer glyph/record selector
//! through a **float** output row and stores its bit pattern unchanged. Its
//! pixel program reads that row as a flat console input (`v_interp_mov_f32`,
//! `PsInput::flat`). When the emitter ignores the flat flag, DXIL declares the
//! row linear and the rasterizer interpolates the payload across every
//! fragment: the trailing part of a text run reads a different record and the
//! last glyph's profile smears to the surface's right edge.
//!
//! This file reproduces both sides on the real GPU through this repository's
//! emitter and Apple's Metal Shader Converter:
//!
//! * `case=fixed`: the console stage data marks the pixel input flat. The
//!   payload is constant across the quad, the interior and the final column
//!   carry the same colour, and the verdict's `right_edge` is zero.
//! * `case=negative-control`: the identical program and container with the
//!   flat flag clear (the pre-fix shape). The payload interpolates, the final
//!   column differs from the interior, and the control must smear.
//!
//! Each case prints one line:
//!
//! ```text
//! c38p6 verdict: case=fixed instances=1 capacity=1 right_edge=0 interior=64/64
//! c38p6 verdict: case=negative-control instances=1 capacity=1 right_edge=64 interior=64/64
//! ```
//!
//! The live pipeline's console input layout is per-vertex (`classes=[0,0,0]`)
//! and telemetry records `draw_instances_total == draw_indexed`, so the draw
//! is single-instance; `instances=1 capacity=1` states that measurement. The
//! defect is not a per-instance overrun, it is the dropped flat qualifier.
//!
//! Clean-room: one synthetic quad program, one synthetic interpolating pixel
//! program, one index buffer, no guest binary, path, asset or dump.
//!
//! ```text
//! export PATH="/opt/homebrew/opt/rustup/bin:$PATH";
//! cargo test --locked -p victory-metal --target aarch64-apple-darwin \
//!   --test c38_p6_instance_gpu -- --test-threads=1 --nocapture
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
    FunctionRole, PipelineStage as RegistryPipelineStage, PipelineState, StageLibrary, TextureFormat,
};
use victory_metal::macos::render::PixelFormat;
use victory_metal::wire::ReplyStatus;
use victory_metal::wire_v3::{
    BeginRenderPass, ColorAttachment, CommandV3, DrawIndexedState, FillMode, FrontFaceWinding,
    IndexBufferBinding, IndexFormat, LoadOp, PipelineRef, PrimitiveTopology, RasterizerState,
    ScissorRect, StoreOp, SubmissionV3, Viewport,
};
use victory_shader::emit::{HostShader, SignatureFlags, emit, translated_pipeline_root_signature};
use victory_shader::native::{HwStage, NativeProgram, PsInput, StageIo, Usage, VsOutput};
use victory_shader::{Container, FourCC, io, ir, resource, structure};

/// Small surface: the verdict is per-column, not per-pixel-count.
const WIDTH: u32 = 256;
const HEIGHT: u32 = 64;
const PIXELS: usize = (WIDTH as usize) * (HEIGHT as usize);
/// A non-black clear so the drawn quad's coverage is unambiguous.
const CLEAR: [f64; 4] = [0.0, 0.0, 0.0, 1.0];

const HANDLE_FIXED: u64 = 0xC380;
const HANDLE_CONTROL: u64 = 0xC381;
const ALLOC_TARGET_FIXED: u64 = 1;
const ALLOC_TARGET_CONTROL: u64 = 2;
const ALLOC_INDEX_FIXED: u64 = 3;
const ALLOC_INDEX_CONTROL: u64 = 4;

const S_ENDPGM: u32 = 0xBF81_0000;

const ZERO: u16 = 128;
const ONE: u16 = 242;
const MINUS_ONE: u16 = 243;
const TWO: u16 = 244;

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

struct Row<'a> {
    name: &'a str,
    index: u32,
    sv: u32,
    register: u32,
    mask: u8,
    raw: u32,
}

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

/// A screen quad from the vertex id plus an integer payload the console
/// carries through a float output row: row x has payload 0, row 1 payload 1.
fn quad_words() -> Vec<u32> {
    vec![
        v_and_b32(4, 129, 0),       // v4 = v0 & 1
        v_cvt_f32_u32(4, vgpr(4)),  // v4 = float(v4)
        v_mul_f32(4, TWO, 4),       // v4 = 2 * v4
        v_add_f32(4, MINUS_ONE, 4), // v4 = x (-1 or 1)
        v_lshrrev_b32(5, 129, 0),   // v5 = v0 >> 1
        v_cvt_f32_u32(5, vgpr(5)),  // v5 = float(v5)
        v_mul_f32(5, TWO, 5),       // v5 = 2 * v5
        v_add_f32(5, MINUS_ONE, 5), // v5 = y (-1 or 1)
        v_mov_b32(6, ZERO),         // v6 = 0.0 (z)
        v_mov_b32(7, ONE),          // v7 = 1.0 (w)
        v_and_b32(8, 129, 0),       // v8 = v0 & 1 (payload)
        v_cvt_f32_u32(8, vgpr(8)),  // v8 = float(payload)
        0xF800_0201,                // exp param0 v8, off, off, off
        0x0000_0008,
        0xF800_08CF, // exp pos0 v4, v5, v6, v7 done
        0x0706_0504,
        S_ENDPGM,
    ]
}

fn quad_vertex() -> Result<HostShader, victory_shader::ShaderError> {
    let words = quad_words();
    let native = NativeProgram {
        stage: HwStage::Vs,
        wave64: true,
        vgprs: 9,
        layout: Vec::new(),
        used: Vec::new(),
        io: StageIo::Vs {
            inputs: Vec::new(),
            outputs: vec![VsOutput {
                usage: Usage::Other(0),
                row: 0,
                param: 0,
                fp16: false,
                pack2: false,
            }],
        },
        code: words.iter().flat_map(|word| word.to_le_bytes()).collect(),
    };
    let isg = signature_part(&[]);
    let osg = signature_part(&[
        Row {
            name: "TEXCOORD",
            index: 0,
            sv: 0,
            register: 0,
            mask: 0xF,
            raw: 3,
        },
        Row {
            name: "SV_Position",
            index: 0,
            sv: 1,
            register: 1,
            mask: 0xF,
            raw: 3,
        },
    ]);
    let container = build_container(&[(FourCC::ISG1, isg), (FourCC::OSG1, osg)]);
    translate(&container, &native)
}

/// The pixel program: interpolate attribute 0 and export `(1, payload, 0, 1)`.
fn payload_pixel(flat: bool) -> Result<HostShader, victory_shader::ShaderError> {
    let words: Vec<u32> = vec![
        0xC808_0000,           // v_interp_p1_f32 v2, v0, attr0.x
        0xC809_0001,           // v_interp_p2_f32 v2, v1, attr0.x
        v_mov_b32(3, ONE),     // v3 = 1.0
        v_mov_b32(4, ZERO),    // v4 = 0.0
        v_mov_b32(5, ONE),     // v5 = 1.0
        0xF800_180F,           // exp mrt0 v3, v2, v4, v5 done vm
        0x0504_0203,
        S_ENDPGM,
    ];
    let native = NativeProgram {
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 6,
        layout: Vec::new(),
        used: Vec::new(),
        io: StageIo::Ps {
            inputs: vec![PsInput {
                usage: Usage::Generic,
                row: 0,
                mask: 0b1111,
                attr: 0,
                flat,
                fp16: false,
                pack2: false,
                row2: 0,
            }],
            input_addr: 1 << 1,
            db_shader_control: 0,
            patches: Vec::new(),
        },
        code: words.iter().flat_map(|word| word.to_le_bytes()).collect(),
    };
    let isg = signature_part(&[Row {
        name: "TEXCOORD",
        index: 0,
        sv: 0,
        register: 0,
        mask: 0xF,
        raw: 3,
    }]);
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
// Converter discovery and host pages.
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
        cull: victory_metal::wire_v3::CullMode::None,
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
        clear_color: CLEAR,
    }
}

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
    let text = std::str::from_utf8(&compiled.reflection).expect("reflection is UTF-8 JSON");
    let layout = RootSignatureLayout::from_converter_reflection_json(text)
        .unwrap_or_else(|error| panic!("stage {stage}: {error}"));
    assert_eq!(layout.stage(), expected, "stage {stage}: reflected another stage");
    Stage {
        metallib: compiled.metallib,
        layout,
    }
}

/// One draw's readback and the numbers the verdict prints.
struct Measured {
    /// Rows whose final column differs from the same row's interior column.
    right_edge: usize,
    /// Rows whose three interior columns carry the same colour.
    interior: usize,
}
const INTERIOR: [usize; 3] = [WIDTH as usize / 4, WIDTH as usize / 2, 3 * WIDTH as usize / 4];

fn measure(pixels: &[[u8; 4]]) -> Measured {
    assert_eq!(pixels.len(), PIXELS, "the whole target is read back");
    let row = |y: usize| &pixels[y * WIDTH as usize..(y + 1) * WIDTH as usize];
    let right_edge = (0..HEIGHT as usize)
        .filter(|&y| {
            let r = row(y);
            r[WIDTH as usize - 1] != r[INTERIOR[0]]
        })
        .count();
    let interior = (0..HEIGHT as usize)
        .filter(|&y| {
            let r = row(y);
            INTERIOR.iter().all(|&x| r[x] == r[INTERIOR[0]])
        })
        .count();
    Measured {
        right_edge,
        interior,
    }
}

// ---------------------------------------------------------------------------
// The proof.
// ---------------------------------------------------------------------------

/// A dropped `flat` console input makes the text payload interpolate, so the
/// trailing column differs from the run's interior; preserving it keeps the
/// payload constant and the final column identical.
#[test]
fn a_flat_console_input_keeps_the_text_payload_constant() {
    let (worker, library) = converter_paths()
        .unwrap_or_else(|reason| panic!("the GPU proof needs the Metal shader converter: {reason}"));
    let _env = ConverterEnv::set(&library);

    let vs = quad_vertex().expect("the quad VS translates");
    let fixed_ps = payload_pixel(true).expect("the flat payload PS translates");
    let control_ps = payload_pixel(false).expect("the linear payload PS translates");

    let signature = translated_pipeline_root_signature(
        &[&vs, &fixed_ps],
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
            converter_version: "victory-metal-test/c38-p6/1".to_string(),
        },
        Some(worker),
    );
    let vs = convert_stage(&pool, 1, 1, &vs, &blob, ReflectedStage::Vertex);
    let fixed = convert_stage(&pool, 2, 2, &fixed_ps, &blob, ReflectedStage::Fragment);
    let control = convert_stage(&pool, 3, 2, &control_ps, &blob, ReflectedStage::Fragment);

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

    for (handle, ps, target, index, sequence) in [
        (HANDLE_FIXED, &fixed, ALLOC_TARGET_FIXED, ALLOC_INDEX_FIXED, 3801u32),
        (
            HANDLE_CONTROL,
            &control,
            ALLOC_TARGET_CONTROL,
            ALLOC_INDEX_CONTROL,
            3802u32,
        ),
    ] {
        let state = PipelineState {
            color_formats: vec![TextureFormat::Rgba8Unorm],
            depth_format: None,
            fragment_entry: Some("main".to_string()),
            vertex_layout: None,
            rasterizer: Some(cull_none()),
            blend: None,
            ..PipelineState::default()
        };
        let abi = PipelineAbi::graphics(Some(vs.layout.clone()), Some(ps.layout.clone()))
            .with_root_parameters(map.clone());
        register_pipeline(&transport, handle, &vs.metallib, &ps.metallib, state, abi);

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
        "c38p6 verdict: case=fixed instances=1 capacity=1 right_edge={} interior={}/{}",
        fixed_measured.right_edge, fixed_measured.interior, HEIGHT,
    );
    eprintln!(
        "c38p6 verdict: case=negative-control instances=1 capacity=1 right_edge={} interior={}/{}",
        control_measured.right_edge, control_measured.interior, HEIGHT,
    );
    eprintln!(
        "c38p6 detail: device={} fixed_edge={} control_edge={} blend=off textures=0 flat=constant",
        info.name_str(),
        fixed_measured.right_edge,
        control_measured.right_edge,
    );

    assert_eq!(
        fixed_measured.right_edge, 0,
        "the flat payload must leave the final column equal to the interior"
    );
    assert_eq!(
        fixed_measured.interior,
        HEIGHT as usize,
        "every interior column carries the flat payload's colour"
    );
    assert!(
        control_measured.right_edge > 0,
        "the linear control must smear the payload to the final column; right_edge was {}",
        control_measured.right_edge
    );

    for id in [fixed_index, control_index] {
        transport
            .unregister_buffer(id)
            .expect("unregister the index page");
    }
}
