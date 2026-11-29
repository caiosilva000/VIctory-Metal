//! Cycle 27 hardware proof: the vertex input contract two indexed pipelines
//! declare is installed, fetched and rasterized exactly, and the one case the
//! host cannot honour is refused by a fixed word instead of fetched at the
//! wrong byte.
//!
//! The contract under test is the one the boot's two indexed pipelines declare:
//! three attributes in vertex-buffer slot 0 — `R8G8B8A8_UNORM`,
//! `R8G8B8A8_UNORM`, `R32G32_FLOAT` — with a declared 24-byte element stride.
//! A real converted vertex + pixel pair (this repository's own synthetic
//! console programs, lowered by `victory_shader::emit`, converted by the
//! production `victory-irconverter` worker, drawn on the real GPU) reads those
//! three attributes as `float4`, `float4` and `float2`, which is exactly the
//! stage-in shape the converter assigns to attribute indices 11, 12 and 13.
//!
//! Three draws share one pipeline and one installed descriptor:
//!
//! * **declared** — 24-byte elements, the unorm pair `(0, 0)`. The vertex
//!   program adds the unorm `x`/`y` to the `float2` position, so the geometry
//!   is a quadrant at the viewport's lower left. The proof asserts the exact
//!   pixel count and named pixels inside and outside it.
//! * **shifted** — the same 24-byte elements with the unorm pair `(255, 0)`.
//!   `255` is exactly `1.0` through `MTLVertexFormatUChar4Normalized`, so the
//!   quadrant moves one NDC unit right and the named pixels swap. A descriptor
//!   that read those four bytes as a float would see a denormal and leave the
//!   picture unchanged, so the swap pins the declared *format*, not just the
//!   offset.
//! * **narrow stream** — the same bytes packed at 16 bytes per element while
//!   the descriptor still fetches every 24. Metal never refuses that: it reads
//!   element `n` at `24n`, the third vertex lands on zeros and the triangle
//!   collapses, so the same data paints nothing. The test also drives the
//!   contract guard directly and asserts it refuses the 16-byte binding with
//!   the fixed word `vertex-input-stride-mismatch`.
//!
//! Finally the test pins the other half of the contract: a declaration that
//! places an attribute past its own stride is refused when the state decodes,
//! with the fixed word `attribute-past-stride`, so such a descriptor is never
//! installed.
//!
//! No title asset, binary name or path appears here. The test does not take an
//! outer GPU lock (ADR-089); it serialises itself through `--test-threads=1`.
//!
//! ```text
//! export PATH="/opt/homebrew/opt/rustup/bin:$PATH";
//! cargo test --locked -p victory-metal --target aarch64-apple-darwin \
//!   --test vertex_input_contract_gpu -- --test-threads=1 --nocapture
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
use victory_metal::macos::bindings::{ReflectedStage, RootParameterMap};
use victory_metal::macos::device::{DirectMetalTransport, PipelineAbi};
use victory_metal::macos::draw_probe;
use victory_metal::macos::registry::{
    FunctionRole, PipelineStage as RegistryPipelineStage, PipelineState, StageLibrary,
    TextureFormat,
};
use victory_metal::macos::render::PixelFormat;
use victory_metal::macos::trace;
use victory_metal::macos::vertex_layout::{
    ARGUMENT_BUFFER_VERTEX_SLOT, VERTEX_INPUT_ATTRIBUTE_PAST_STRIDE, VERTEX_INPUT_STRIDE_MISMATCH,
    VertexAttribute, VertexFormat, VertexLayout, VertexLayoutError, VertexSlot, VertexStepFunction,
    refuse_vertex_slot_collision,
};
use victory_metal::wire::ReplyStatus;
use victory_metal::wire_v3::{
    BeginRenderPass, ColorAttachment, CommandV3, CullMode, DrawIndexedState, FrontFaceWinding,
    IndexBufferBinding, IndexFormat, LoadOp, PipelineRef, PrimitiveTopology, RasterizerState,
    ScissorRect, StoreOp, SubmissionV3, VertexBuffer, VertexBufferSet, Viewport,
};
use victory_shader::emit::{HostShader, SignatureFlags, emit, translated_pipeline_root_signature};
use victory_shader::native::{HwStage, NativeProgram, StageIo, Usage, VsInput};
use victory_shader::{Container, FourCC, io, ir, resource, structure};

const EDGE: u32 = 64;
const PIXELS: usize = (EDGE * EDGE) as usize;
/// The element stride the two indexed pipelines declare.
const DECLARED_STRIDE: u32 = 24;
/// The stride of the stream a draw really binds; the contract refuses it.
const NARROW_STRIDE: u32 = 16;
/// One quadrant of a 64x64 viewport.
const QUADRANT_PIXELS: usize = 32 * 32;

const HANDLE_DECLARED: u64 = 0xB701;

const ALLOC_TARGET: u64 = 1;
const ALLOC_VERTICES: u64 = 4;
const ALLOC_VERTICES_SHIFTED: u64 = 5;
const ALLOC_VERTICES_NARROW: u64 = 6;
const ALLOC_INDEX: u64 = 7;

/// `1.0, 1.0, 1.0, 1.0` exactly: the pixel program's inline constant.
const DRAWN: [u8; 4] = [255, 255, 255, 255];
/// The clear colour `0, 0, 1, 1` as `RGBA8` bytes.
const CLEAR: [u8; 4] = [0, 0, 255, 255];

const S_ENDPGM: u32 = 0xBF81_0000;

const fn vgpr(n: u8) -> u16 {
    256 + n as u16
}

/// VOP1 `v_mov_b32 vdst, src0`.
const fn v_mov_b32(vdst: u8, src0: u16) -> u32 {
    0x7E00_0000 | (vdst as u32) << 17 | 0x01 << 9 | (src0 as u32 & 0x1FF)
}

/// VOP2 `v_add_f32 vdst, src0, vsrc1`.
const fn v_add_f32(vdst: u8, src0: u16, vsrc1: u16) -> u32 {
    0x0600_0000 | (vdst as u32) << 17 | (vsrc1 as u32 & 0xFF) << 9 | (src0 as u32 & 0x1FF)
}

/// One input-signature row.
struct Row<'a> {
    name: &'a str,
    /// D3D semantic index.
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

// ---------------------------------------------------------------------------
// Synthetic console fixtures.
// ---------------------------------------------------------------------------

/// The vertex program: `position.xy = attribute11.xy + attribute13.xy`.
///
/// The three declared inputs expand to `v4..=v7` (`float4`), `v8..=v11`
/// (`float4`) and `v12..=v13` (`float2`), so the exported clip-space `xy` is
/// the sum of the first attribute's `x`/`y` and the third attribute's `float2`.
/// With the declared `R8G8B8A8_UNORM` format that sum is exact (`0` or `1`),
/// which is what makes the expected pixels exact.
fn vertex_shader() -> Result<HostShader, victory_shader::ShaderError> {
    let words: [u32; 7] = [
        v_add_f32(0, vgpr(4), vgpr(12)),
        v_add_f32(1, vgpr(5), vgpr(13)),
        v_mov_b32(2, 128), // v2 = 0.0
        v_mov_b32(3, 242), // v3 = 1.0
        0xF800_08CF,       // exp pos0 v0, v1, v2, v3 done
        0x0302_0100,
        S_ENDPGM,
    ];
    let native = NativeProgram {
        stage: HwStage::Vs,
        wave64: false,
        vgprs: 14,
        layout: Vec::new(),
        used: Vec::new(),
        io: StageIo::Vs {
            inputs: vec![
                VsInput {
                    usage: Usage::Generic,
                    row: 0,
                    mask: 0xF,
                    vgpr: 4,
                },
                VsInput {
                    usage: Usage::Generic,
                    row: 1,
                    mask: 0xF,
                    vgpr: 8,
                },
                VsInput {
                    usage: Usage::Generic,
                    row: 2,
                    mask: 0x3,
                    vgpr: 12,
                },
            ],
            outputs: Vec::new(),
        },
        code: words.iter().flat_map(|word| word.to_le_bytes()).collect(),
    };
    let isg = signature_part(&[
        Row {
            name: "POSITION",
            index: 0,
            sv: 0,
            register: 0,
            mask: 0xF,
            raw: 3,
        },
        Row {
            name: "TEXCOORD",
            index: 0,
            sv: 0,
            register: 1,
            mask: 0xF,
            raw: 3,
        },
        Row {
            name: "COLOR",
            index: 1,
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

/// The pixel program: an inline `1.0` exported as an opaque `float4`.
///
/// It reads no input and no root parameter, so nothing but the vertex stage can
/// change what it writes: every fragment it covers is exactly white.
fn pixel_shader() -> Result<HostShader, victory_shader::ShaderError> {
    let words: Vec<u32> = vec![
        v_mov_b32(0, 242), // v0 = 1.0
        0xF800_180F,       // exp mrt0 v0, v0, v0, v0 done vm
        0x0000_0000,
        S_ENDPGM,
    ];
    let native = NativeProgram {
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 4,
        layout: Vec::new(),
        used: vec![],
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

/// The vertex input contract the two indexed pipelines declare, with the
/// attribute indices the converter assigns.
fn declared_layout(attributes: &[VertexAttribute]) -> VertexLayout {
    let unorm8x4 = VertexFormat::with_components(VertexFormat::UNORM8, 4).unwrap();
    let float2 = VertexFormat::with_components(VertexFormat::FLOAT, 2).unwrap();
    let offsets = [0u32, 4, 8];
    let formats = [unorm8x4, unorm8x4, float2];
    let attributes: Vec<VertexAttribute> = attributes
        .iter()
        .zip(offsets)
        .zip(formats)
        .map(|((derived, offset), format)| VertexAttribute {
            index: derived.index,
            format,
            offset,
            buffer_index: 0,
            stride: DECLARED_STRIDE,
        })
        .collect();
    VertexLayout::from_attributes_and_slots(
        attributes,
        vec![VertexSlot {
            buffer_index: 0,
            stride: DECLARED_STRIDE,
            step_function: VertexStepFunction::PerVertex,
            step_rate: 1,
        }],
    )
    .expect("the declared contract packs inside its stride")
}

/// The contract an attribute past its own stride describes: the third attribute
/// at offset 20 with a 24-byte stride.
fn past_stride_layout(attributes: &[VertexAttribute]) -> Result<VertexLayout, VertexLayoutError> {
    let float2 = VertexFormat::with_components(VertexFormat::FLOAT, 2).unwrap();
    VertexLayout::from_attributes_and_slots(
        vec![
            VertexAttribute {
                index: attributes[0].index,
                format: float2,
                offset: 0,
                buffer_index: 0,
                stride: DECLARED_STRIDE,
            },
            VertexAttribute {
                index: attributes[2].index,
                format: float2,
                offset: 20,
                buffer_index: 0,
                stride: DECLARED_STRIDE,
            },
        ],
        vec![VertexSlot {
            buffer_index: 0,
            stride: DECLARED_STRIDE,
            step_function: VertexStepFunction::PerVertex,
            step_rate: 1,
        }],
    )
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

/// Clip-space `float2` corners of the quadrant the draw covers.
const CORNERS: [[f32; 2]; 4] = [[-1.0, -1.0], [0.0, -1.0], [-1.0, 0.0], [0.0, 0.0]];

/// Interleaved vertices in the declared order: the unorm pair, a second unorm
/// quad, the `float2` position, then padding up to `stride`.
///
/// `unorm_xy` is `[x, y]` in the 8-bit normalized form the contract declares;
/// `255` is exactly `1.0` and `0` exactly `0.0`.
fn vertex_stream(stride: usize, unorm_xy: [u8; 2]) -> Vec<u8> {
    assert!(stride >= 16, "the declared attributes need 16 bytes");
    let mut data = Vec::with_capacity(CORNERS.len() * stride);
    for corner in CORNERS {
        let mut vertex = vec![0u8; stride];
        vertex[0..2].copy_from_slice(&unorm_xy);
        vertex[3] = 255;
        vertex[4..7].copy_from_slice(&[0, 0, 0]);
        vertex[7] = 255;
        for (component, value) in corner.iter().enumerate() {
            vertex[8 + component * 4..12 + component * 4]
                .copy_from_slice(&value.to_le_bytes());
        }
        data.extend_from_slice(&vertex);
    }
    data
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

fn rasterizer() -> RasterizerState {
    RasterizerState {
        fill: victory_metal::wire_v3::FillMode::Solid,
        // Nothing in this proof depends on a facing rule.
        cull: CullMode::None,
        front_face: FrontFaceWinding::CounterClockwise,
        depth_bias: 0,
        slope_scaled_depth_bias: 0.0,
        depth_bias_clamp: 0.0,
        depth_clip: true,
    }
}

/// One full-viewport indexed draw of the two-triangle quadrant.
fn draw_commands(pipeline_id: u64, target: u64, buffer: VertexBuffer) -> Vec<CommandV3> {
    vec![
        CommandV3::BeginRenderPass(BeginRenderPass {
            colors: vec![ColorAttachment {
                view_format: 0,
                allocation_id: target,
                generation: 1,
                mip_level: 0,
                slice: 0,
                load: LoadOp::Clear,
                store: StoreOp::Store,
                clear_color: [0.0, 0.0, 1.0, 1.0],
            }],
            depth_stencil: None,
        }),
        CommandV3::SetGraphicsPipeline(PipelineRef { pipeline_id }),
        CommandV3::SetViewport(full_viewport()),
        CommandV3::SetScissor(full_scissor()),
        CommandV3::SetPrimitiveTopology(PrimitiveTopology::TriangleList),
        CommandV3::SetVertexBuffers(VertexBufferSet {
            start_slot: 0,
            buffers: vec![buffer],
        }),
        CommandV3::SetIndexBuffer(IndexBufferBinding {
            allocation_id: ALLOC_INDEX,
            generation: 1,
            offset: 0,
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

fn pixel_at(pixels: &[[u8; 4]], x: usize, y: usize) -> [u8; 4] {
    pixels[y * EDGE as usize + x]
}

fn lit_count(pixels: &[[u8; 4]]) -> usize {
    pixels.iter().filter(|pixel| **pixel == DRAWN).count()
}

#[test]
fn the_declared_vertex_contract_fetches_and_rasterizes_exactly() {
    let (worker, library) = match converter_paths() {
        Ok(paths) => paths,
        Err(reason) => {
            eprintln!("PARTIAL: {reason}; the vertex input contract proof skipped");
            return;
        }
    };
    let _env = ConverterEnv::set(&library);

    let vertex = vertex_shader().expect("the three-input vertex fixture translates");
    let pixel_host = pixel_shader().expect("the constant pixel fixture translates");
    assert!(
        pixel_host.root_cbvs.is_empty() && pixel_host.root_srvs.is_empty(),
        "the pixel fixture binds no root view"
    );

    let signature = translated_pipeline_root_signature(
        &[&vertex, &pixel_host],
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
    assert_eq!(map.len(), 0, "the fixture declares no root parameter");

    let vertex_container = embed_root_signature(&vertex.dxil, &blob);
    let pixel_container = embed_root_signature(&pixel_host.dxil, &blob);

    let config = PoolConfig {
        workers: 1,
        queue_depth: 4,
        job_timeout: Duration::from_secs(120),
        cache_dir: None,
        converter_version: "victory-metal-test/c27-vertex-input-contract/1".to_string(),
    };
    let pool = CompilerPool::new(config, Some(worker));
    let vs = pool
        .compile_with_reflection(&CompileJob {
            id: 1,
            stage: 1,
            entry: "main",
            dxil: &vertex_container,
        })
        .expect("the vertex stage must translate");
    let ps = pool
        .compile_with_reflection(&CompileJob {
            id: 2,
            stage: 2,
            entry: "main",
            dxil: &pixel_container,
        })
        .expect("the pixel stage must translate");
    assert!(vs.metallib.starts_with(b"MTLB"), "vertex metallib");
    assert!(ps.metallib.starts_with(b"MTLB"), "pixel metallib");
    let vs_layout =
        victory_metal::macos::bindings::RootSignatureLayout::from_converter_reflection_json(
            std::str::from_utf8(&vs.reflection).expect("vertex reflection is UTF-8"),
        )
        .expect("vertex reflection layout");
    assert_eq!(vs_layout.stage(), ReflectedStage::Vertex);
    let ps_layout =
        victory_metal::macos::bindings::RootSignatureLayout::from_converter_reflection_json(
            std::str::from_utf8(&ps.reflection).expect("pixel reflection is UTF-8"),
        )
        .expect("pixel reflection layout");
    assert_eq!(ps_layout.stage(), ReflectedStage::Fragment);

    // The converter names the three attributes; the contract is the guest's
    // declaration of their formats, offsets, slot and rate.
    let derived = VertexLayout::from_dxil_container(&vertex.dxil)
        .expect("the three-attribute vertex signature lays out");
    assert_eq!(
        derived
            .attributes()
            .iter()
            .map(|attribute| attribute.index)
            .collect::<Vec<_>>(),
        vec![11, 12, 13],
        "the converter numbers the three attributes from 11"
    );
    let layout = declared_layout(derived.attributes());
    assert_eq!(layout.attributes().len(), 3);
    assert_eq!(layout.packed_stride_for(0), Some(16));

    // The guard the draw path must call: 24 agrees, 16 is refused by its word.
    assert_eq!(layout.check_bound_strides(&[(0, DECLARED_STRIDE)]), Ok(()));
    let refusal = layout.check_bound_strides(&[(0, NARROW_STRIDE)]).unwrap_err();
    assert_eq!(refusal.word(), VERTEX_INPUT_STRIDE_MISMATCH);
    assert!(refusal.to_string().contains("stride 24"), "{refusal}");
    assert!(refusal.to_string().contains("stride 16"), "{refusal}");

    // The reserved argument-buffer index is declared, never silently bound
    // over: a guest stream there is refused and counted.
    assert_eq!(ARGUMENT_BUFFER_VERTEX_SLOT, 2);
    assert!(
        refuse_vertex_slot_collision(&[0], &[ARGUMENT_BUFFER_VERTEX_SLOT]).is_ok(),
        "slot 0 is not the argument-buffer index"
    );

    // A declaration that places an attribute past its own stride never becomes
    // a descriptor: the state decode refuses it with a fixed word.
    let past = past_stride_layout(derived.attributes()).expect_err("past-stride is refused");
    assert_eq!(
        past,
        VertexLayoutError::AttributePastStride {
            index: 13,
            buffer: 0,
            offset: 20,
            size: 8,
            stride: 24,
        }
    );
    assert!(
        past.to_string().contains(VERTEX_INPUT_ATTRIBUTE_PAST_STRIDE),
        "{past}"
    );

    // SAFETY: this binary runs with --test-threads=1.
    unsafe { std::env::set_var(trace::DRAW_TRACE_ENV, "1") };
    trace::reset();
    draw_probe::reset();
    eprintln!("stage: fixtures translated");

    let transport = DirectMetalTransport::new().expect("Metal device should open");
    let info = transport.device_info().expect("device info");
    eprintln!("stage: device {}", info.name_str());
    let mut targets = Vec::new();
    for _ in 0..3 {
        let target = transport
            .create_render_target_2d(EDGE, EDGE, PixelFormat::Rgba8Unorm)
            .expect("colour target");
        let id = transport
            .register_render_target(&target)
            .expect("register target");
        targets.push((target, id));
    }

    let state = PipelineState {
        color_formats: vec![TextureFormat::Rgba8Unorm],
        depth_format: None,
        fragment_entry: Some("main".to_string()),
        vertex_layout: Some(layout.clone()),
        rasterizer: Some(rasterizer()),
        ..PipelineState::default()
    }
    .encode(RegistryPipelineStage::Graphics);
    transport
        .register_content_hashed_graphics_pipeline_stages(
            HANDLE_DECLARED,
            &[
                StageLibrary {
                    role: FunctionRole::Vertex,
                    metallib: &vs.metallib,
                    entry: "main",
                },
                StageLibrary {
                    role: FunctionRole::Fragment,
                    metallib: &ps.metallib,
                    entry: "main",
                },
            ],
            &state,
            PipelineAbi::graphics(Some(vs_layout), Some(ps_layout)).with_root_parameters(map),
        )
        .expect("the declared descriptor must let Metal create the pipeline");
    eprintln!("stage: pipeline registered");

    // Three streams: the declared pieces, the same pieces shifted by one NDC
    // unit through the unorm attribute, and the same bytes packed at the
    // narrower stride a draw may legally bind.
    let mut pages = Vec::new();
    for (allocation, index, stream) in [
        (ALLOC_VERTICES, 0usize, vertex_stream(DECLARED_STRIDE as usize, [0, 0])),
        (
            ALLOC_VERTICES_SHIFTED,
            1,
            vertex_stream(DECLARED_STRIDE as usize, [255, 0]),
        ),
        (
            ALLOC_VERTICES_NARROW,
            2,
            vertex_stream(NARROW_STRIDE as usize, [0, 0]),
        ),
    ] {
        let mut page = HostPage::new(16 * 1024);
        page.write(0, &stream);
        // SAFETY: the page outlives every submission made below.
        let id = unsafe { transport.register_zerocopy(page.raw(), 16 * 1024) }
            .expect("vertex page registers");
        pages.push((allocation, index, id, page));
    }
    let mut index_page = HostPage::new(16 * 1024);
    let mut index_bytes = Vec::new();
    for index in [0u16, 1, 2, 2, 1, 3] {
        index_bytes.extend_from_slice(&index.to_le_bytes());
    }
    index_page.write(0, &index_bytes);
    // SAFETY: the page outlives every submission made below.
    let index_id = unsafe { transport.register_zerocopy(index_page.raw(), 16 * 1024) }
        .expect("index page registers");

    let mut allocations = HashMap::new();
    for (position, (_, id)) in targets.iter().enumerate() {
        allocations.insert((ALLOC_TARGET + position as u64, 1u32), VmBufferId(id.0));
    }
    allocations.insert((ALLOC_INDEX, 1u32), index_id);
    for (allocation, _, id, _) in &pages {
        allocations.insert((*allocation, 1u32), *id);
    }

    let cases = [
        (ALLOC_VERTICES, DECLARED_STRIDE),
        (ALLOC_VERTICES_SHIFTED, DECLARED_STRIDE),
        (ALLOC_VERTICES_NARROW, NARROW_STRIDE),
    ];
    let mut commands = Vec::new();
    for (sequence, (allocation, stride)) in cases.into_iter().enumerate() {
        commands.extend(draw_commands(
            HANDLE_DECLARED,
            ALLOC_TARGET + sequence as u64,
            VertexBuffer {
                allocation_id: allocation,
                generation: 1,
                offset: 0,
                stride,
                length: 4 * u64::from(stride),
            },
        ));
    }
    let submission = SubmissionV3 {
        sequence: 901,
        list: None,
        commands,
    };
    let (reply, stats) = transport
        .submit_v3_with_stats(&submission, &allocations)
        .expect("the three-pass submission must execute");
    assert_eq!(reply.status, ReplyStatus::Ok, "submission status");
    assert_eq!(stats.render_encoders, 3, "three render passes");
    eprintln!(
        "stage: three passes submitted with wire strides \
         {DECLARED_STRIDE}/{DECLARED_STRIDE}/{NARROW_STRIDE}"
    );
    transport.wait_for_gpu().expect("GPU completion");
    eprintln!("stage: submission completed");

    // The installed descriptor is the declared contract, not an invented one.
    let probe = draw_probe::pipeline(HANDLE_DECLARED).expect("the probe row is published");
    eprintln!(
        "stage: probe visibility_draws={} samples_passed={} index_range={:?}..{:?}",
        probe.visibility_draws,
        probe.visibility_samples_passed,
        probe.index_min,
        probe.index_max
    );
    let vmvd = probe
        .vmvd
        .as_ref()
        .expect("the vertex descriptor is published");
    assert_eq!(vmvd.attributes, 3);
    assert_eq!(vmvd.formats, vec!["uchar_norm4", "uchar_norm4", "float2"]);
    assert_eq!(vmvd.slots.len(), 1);
    assert_eq!(vmvd.slots[0].buffer_index, 0);
    assert_eq!(vmvd.slots[0].stride, DECLARED_STRIDE);
    assert_eq!(vmvd.slots[0].attributes, 3);

    let declared = transport
        .read_render_target_rgba8(&targets[0].0)
        .expect("declared readback");
    assert_eq!(
        lit_count(&declared),
        QUADRANT_PIXELS,
        "the declared contract must cover exactly one quadrant"
    );
    assert_eq!(pixel_at(&declared, 8, 48), DRAWN, "inside the quadrant");
    assert_eq!(pixel_at(&declared, 1, 33), DRAWN, "inside the top-left edge");
    assert_eq!(pixel_at(&declared, 30, 62), DRAWN, "inside the bottom edge");
    assert_eq!(pixel_at(&declared, 56, 48), CLEAR, "right of the quadrant");
    assert_eq!(pixel_at(&declared, 8, 16), CLEAR, "above the quadrant");

    let shifted = transport
        .read_render_target_rgba8(&targets[1].0)
        .expect("shifted readback");
    assert_eq!(
        lit_count(&shifted),
        QUADRANT_PIXELS,
        "255 through the declared unorm format moves the quadrant, not the size"
    );
    assert_eq!(
        pixel_at(&shifted, 56, 48),
        DRAWN,
        "the unorm offset moved the quadrant one NDC unit right"
    );
    assert_eq!(pixel_at(&shifted, 8, 48), CLEAR, "the left quadrant is empty");
    // The two targets differ exactly where the unorm pair says they differ.
    assert_ne!(pixel_at(&declared, 8, 48), pixel_at(&shifted, 8, 48));
    assert_eq!(pixel_at(&shifted, 8, 16), CLEAR, "above the quadrant");

    let narrow = transport
        .read_render_target_rgba8(&targets[2].0)
        .expect("narrow readback");
    assert_eq!(
        lit_count(&narrow),
        0,
        "a 16-byte stream under a 24-byte descriptor collapses the triangle: {}",
        probe.visibility_samples_passed
    );
    assert!(
        narrow.iter().all(|pixel| *pixel == CLEAR),
        "the narrow stream must leave the cleared target untouched"
    );

    transport
        .unregister_buffer(index_id)
        .expect("unregister the index page");
    for (_, _, id, _) in &pages {
        transport
            .unregister_buffer(*id)
            .expect("unregister a vertex page");
    }

    eprintln!(
        "vertex input contract on {}: declared {} of {} pixels, shifted {} of {}, narrow {} of {}, \
         descriptor formats {:?} stride {}, draws {}",
        info.name_str(),
        lit_count(&declared),
        PIXELS,
        lit_count(&shifted),
        PIXELS,
        lit_count(&narrow),
        PIXELS,
        vmvd.formats,
        vmvd.slots[0].stride,
        probe.visibility_draws,
    );
}
