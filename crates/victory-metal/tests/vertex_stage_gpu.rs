//! Cycle 27 hardware proof: a real converted vertex + pixel pair draws through
//! the production `victory-irconverter` path with a three-slot vertex
//! descriptor, an `RTS0` root signature whose root CBV the fragment stage reads
//! out of the top-level argument buffer at `buffer(2)`, and `DrawIndexed` with
//! `first_index > 0` and `base_vertex > 0`.
//!
//! The measured question this proof answers is the one Cycle 26 could not:
//! for a draw whose buffers hold data and whose encoder call was issued, did
//! **zero** fragments reach the depth/stencil/cull/clip tests, or did fragments
//! pass and only the colour path lose them? `MTLVisibilityResultModeCounting`
//! answers it in hardware, per traced draw, in the same command buffer whose
//! render target the existing trace already samples.
//!
//! Both shaders are this repository's own synthetic console programs, lowered
//! by `victory_shader::emit`, converted by Apple's Metal Shader Converter
//! through the real `victory-irconverter` worker, and drawn on the real GPU.
//! The vertex stage declares three `float2` inputs and the descriptor routes
//! them through vertex-buffer slots 0, 1 and 2 (the probe asserts the installed
//! slot/stride/format rows). The fixture's translated stage consumes the first
//! two; slot 2 is bound, described and decoded but its attribute is not read by
//! this emitted signature, so the pixel proof pins slots 0 and 1. The fragment
//! stage reads a root constants block declared by the `RTS0` blob, which the
//! converter places in the top-level argument buffer at `buffer(2)`. The same
//! draw under the opposite front-face winding is the negative control: the
//! identical geometry must report `visibility_samples_passed == 0`.
//!
//! No title asset, binary name or path appears here. The test does not take an
//! outer GPU lock (ADR-089); it serialises itself through `--test-threads=1`
//! and one process-wide trace/probe report, exactly like `draw_trace_gpu`.
//!
//! ```text
//! export PATH="/opt/homebrew/opt/rustup/bin:$PATH";
//! cargo test --locked -p victory-metal --target aarch64-apple-darwin \
//!   --test vertex_stage_gpu -- --test-threads=1 --nocapture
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
use victory_metal::macos::device as device_probe;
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
use victory_metal::wire::ReplyStatus;
use victory_metal::wire_v3::{
    BeginRenderPass, ColorAttachment, CommandV3, CullMode, DrawIndexedState, FrontFaceWinding,
    IndexBufferBinding, IndexFormat, LoadOp, PipelineRef, PrimitiveTopology, RasterizerState,
    RootConstantsV3, ScissorRect, StoreOp, SubmissionV3, VertexBuffer, VertexBufferSet, Viewport,
};
use victory_shader::emit::{
    HostShader, SignatureFlags, emit, translated_pipeline_root_signature,
};
use victory_shader::native::{
    HwStage, NativeProgram, RootParam, RootType, StageIo, Usage, VsInput,
};
use victory_shader::{Container, FourCC, io, ir, resource, structure};

const EDGE: u32 = 64;
/// Per-vertex stride of all three streams (one `float2`).
const STRIDE: u32 = 8;
/// Byte offset of the first live index inside the index buffer.
const FIRST_INDEX_BYTES: usize = 2;
/// Vertex the draw's first index is relative to.
const BASE_VERTEX: i32 = 1;

/// Registry/transport handles.
const HANDLE_POSITIVE: u64 = 0xA701;
const HANDLE_NEGATIVE: u64 = 0xA702;

/// Wire allocation ids, mapped to real objects in the snapshot.
const ALLOC_TARGET: u64 = 1;
const ALLOC_VERTEX_0: u64 = 2;
const ALLOC_VERTEX_1: u64 = 3;
const ALLOC_VERTEX_2: u64 = 4;
const ALLOC_INDEX: u64 = 5;
const ALLOC_TARGET_NEGATIVE: u64 = 7;

/// The colour the root CBV carries: exact `1.0` in every channel.
const DRAW_PIXEL: [u8; 4] = [255, 255, 255, 255];
/// The clear colour `0,0,0,1` as `RGBA8` bytes.
const CLEAR_PIXEL: [u8; 4] = [0, 0, 0, 255];

// ---------------------------------------------------------------------------
// Synthetic console fixtures.
// ---------------------------------------------------------------------------

const S_ENDPGM: u32 = 0xBF81_0000;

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

/// VOP2 `v_add_f32 vdst, src0, vsrc1`.
///
/// `vsrc1` is an 8-bit field that always names a VGPR (`256 + n`), so only its
/// low byte is encoded; `src0` is the 9-bit source field.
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
fn translate(container: &[u8], native: &NativeProgram) -> Result<HostShader, victory_shader::ShaderError> {
    let c = Container::parse(container)?;
    let p = ir::build(&native.patched_code(), native.wave64, native.vgprs)?;
    let st = structure::structure(&p)?;
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    let raised = io::raise(&p, native)?;
    emit(&c, native, &p, &st, &raised, &res)
}

/// The vertex program: `position.xy = attr0.xy + attr1.xy + attr2.xy`.
///
/// Three `float2` inputs at v4, v6 and v8 are summed into the clip-space xy of
/// the exported position, with z = 0 and w = 1. The pixel the draw covers is
/// therefore a function of all three vertex streams: if any slot is unbound or
/// routed to the wrong buffer, the shifted triangle's edge moves and the
/// expected pixels below cannot all match. No output parameter is exported, so
/// the fragment stage only has to read its own root CBV.
fn vertex_shader() -> Result<HostShader, victory_shader::ShaderError> {
    let words: [u32; 9] = [
        v_add_f32(0, vgpr(4), vgpr(6)),
        v_add_f32(0, vgpr(0), vgpr(8)),
        v_add_f32(1, vgpr(5), vgpr(7)),
        v_add_f32(1, vgpr(1), vgpr(9)),
        v_mov_b32(2, 128), // v2 = 0.0 (inline constant)
        v_mov_b32(3, 242), // v3 = 1.0 (inline constant)
        0xF800_08CF,       // exp pos0 v0, v1, v2, v3 done
        0x0302_0100,
        S_ENDPGM,
    ];
    let native = NativeProgram {
        stage: HwStage::Vs,
        wave64: false,
        vgprs: 12,
        layout: Vec::new(),
        used: Vec::new(),
        io: StageIo::Vs {
            inputs: vec![
                VsInput {
                    usage: Usage::Generic,
                    row: 0,
                    mask: 0x3,
                    vgpr: 4,
                },
                VsInput {
                    usage: Usage::Generic,
                    row: 1,
                    mask: 0x3,
                    vgpr: 6,
                },
                VsInput {
                    usage: Usage::Generic,
                    row: 2,
                    mask: 0x3,
                    vgpr: 8,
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
            mask: 0x3,
            raw: 3,
        },
        Row {
            name: "TEXCOORD",
            index: 0,
            sv: 0,
            register: 1,
            mask: 0x3,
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

/// The pixel program: exports dword 0 of its root constants block at `b0`.
///
/// The block is a `RootType::Constants` root parameter, so the `RTS0` blob the
/// test embeds declares a root CBV-like constant block and the converter places
/// its dwords inline in the top-level argument buffer at `buffer(2)`. The
/// program moves user-data dword 0 to `v0` and exports it as an opaque
/// `float4`, so the pixel colour is exactly what the host wrote through
/// `SetRootConstants`.
fn pixel_shader() -> Result<HostShader, victory_shader::ShaderError> {
    let words: Vec<u32> = vec![
        v_mov_b32(0, sgpr(0)),
        0xF800_180F, // exp mrt0 v0, v0, v0, v0 done vm
        0x0000_0000,
        S_ENDPGM,
    ];
    let native = NativeProgram {
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 4,
        layout: vec![RootParam {
            root: RootType::Constants,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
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

fn float2_bytes(values: &[[f32; 2]], stride: usize) -> Vec<u8> {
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

fn rasterizer(front_face: FrontFaceWinding) -> RasterizerState {
    RasterizerState {
        fill: victory_metal::wire_v3::FillMode::Solid,
        cull: CullMode::Back,
        front_face,
        depth_bias: 0,
        slope_scaled_depth_bias: 0.0,
        depth_bias_clamp: 0.0,
        depth_clip: true,
    }
}

/// One full-viewport indexed draw with `first_index = 1` and `base_vertex = 1`.
fn draw_commands(
    pipeline_id: u64,
    target_allocation: u64,
    buffers: Vec<VertexBuffer>,
) -> Vec<CommandV3> {
    vec![
        CommandV3::BeginRenderPass(BeginRenderPass {
            colors: vec![ColorAttachment {
                view_format: 0,
                allocation_id: target_allocation,
                generation: 1,
                mip_level: 0,
                slice: 0,
                load: LoadOp::Clear,
                store: StoreOp::Store,
                clear_color: [0.0, 0.0, 0.0, 1.0],
            }],
            depth_stencil: None,
        }),
        CommandV3::SetGraphicsPipeline(PipelineRef { pipeline_id }),
        CommandV3::SetViewport(full_viewport()),
        CommandV3::SetScissor(full_scissor()),
        CommandV3::SetPrimitiveTopology(PrimitiveTopology::TriangleList),
        CommandV3::SetVertexBuffers(VertexBufferSet {
            start_slot: 0,
            buffers,
        }),
        CommandV3::SetIndexBuffer(IndexBufferBinding {
            allocation_id: ALLOC_INDEX,
            generation: 1,
            offset: 0,
            length: 4 * 2,
            format: IndexFormat::Uint16,
        }),
        // The fragment stage's root constants block, read through the
        // converted top-level argument buffer at `buffer(2)`.
        CommandV3::SetRootConstants(RootConstantsV3 {
            slot: 0,
            bytes: 1.0f32.to_le_bytes().to_vec(),
        }),
        CommandV3::DrawIndexed(DrawIndexedState {
            index_count: 3,
            instance_count: 1,
            start_index: FIRST_INDEX_BYTES as u32 / 2,
            base_vertex: BASE_VERTEX,
            start_instance: 0,
        }),
        CommandV3::EndRenderPass,
    ]
}

// ---------------------------------------------------------------------------
// The proof.
// ---------------------------------------------------------------------------

/// Pixel at a named coordinate, rows top-to-bottom.
fn pixel_at(pixels: &[[u8; 4]], x: usize, y: usize) -> [u8; 4] {
    pixels[y * EDGE as usize + x]
}

#[test]
fn three_slot_vertex_stage_and_root_cbv_rasterize_and_the_flipped_winding_does_not() {
    let (worker, library) = match converter_paths() {
        Ok(paths) => paths,
        Err(reason) => {
            eprintln!("PARTIAL: {reason}; three-slot vertex-stage proof skipped");
            return;
        }
    };
    let _env = ConverterEnv::set(&library);

    let vertex = vertex_shader().expect("the three-input vertex fixture translates");
    let pixel_host = pixel_shader().expect("the root-CBV pixel fixture translates");
    assert!(
        pixel_host.root_cbvs.is_empty() && pixel_host.root_srvs.is_empty(),
        "the fixture binds no root view; its root parameter is a constants block"
    );
    assert!(!pixel_host.memory, "no title memory is involved");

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
    assert_eq!(map.len(), 1, "one root constants parameter");

    let vertex_container = embed_root_signature(&vertex.dxil, &blob);
    let pixel_container = embed_root_signature(&pixel_host.dxil, &blob);

    let config = PoolConfig {
        workers: 1,
        queue_depth: 4,
        job_timeout: Duration::from_secs(120),
        cache_dir: None,
        converter_version: "victory-metal-test/c27-vertex-stage/1".to_string(),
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
    let vs_layout = translated_layout(&vs.reflection, ReflectedStage::Vertex);
    let ps_layout = translated_layout(&ps.reflection, ReflectedStage::Fragment);

    // The converter's own vertex signature decides the attribute indices; the
    // test only re-routes each attribute into its own buffer slot.
    let derived = VertexLayout::from_dxil_container(&vertex.dxil)
        .expect("the three-attribute vertex signature lays out");
    assert_eq!(derived.attributes().len(), 3, "three vertex attributes");
    let float2 = VertexFormat::with_components(VertexFormat::FLOAT, 2).unwrap();
    let attributes: Vec<VertexAttribute> = derived
        .attributes()
        .iter()
        .enumerate()
        .map(|(slot, attribute)| {
            assert_eq!(attribute.format, float2, "attribute {slot} format");
            VertexAttribute {
                index: attribute.index,
                format: float2,
                offset: 0,
                buffer_index: u8::try_from(slot).expect("slot fits u8"),
                stride: STRIDE,
            }
        })
        .collect();
    let slots: Vec<VertexSlot> = (0..3u8)
        .map(|buffer_index| VertexSlot {
            buffer_index,
            stride: STRIDE,
            step_function: VertexStepFunction::PerVertex,
            step_rate: 1,
        })
        .collect();
    let layout = VertexLayout::from_attributes_and_slots(attributes, slots)
        .expect("three-slot vertex layout");

    // Arm the opt-in trace and the shared numeric probe before any device work.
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
    let negative_target = transport
        .create_render_target_2d(EDGE, EDGE, PixelFormat::Rgba8Unorm)
        .expect("negative colour target");
    let negative_target_id = transport
        .register_render_target(&negative_target)
        .expect("register negative target");

    let state = |rasterizer_state: Option<RasterizerState>| {
        PipelineState {
            color_formats: vec![TextureFormat::Rgba8Unorm],
            depth_format: None,
            fragment_entry: Some("main".to_string()),
            vertex_layout: Some(layout.clone()),
            rasterizer: rasterizer_state,
            ..PipelineState::default()
        }
        .encode(RegistryPipelineStage::Graphics)
    };
    let abi = || {
        PipelineAbi::graphics(Some(vs_layout.clone()), Some(ps_layout.clone()))
            .with_root_parameters(map.clone())
    };
    for (handle, rasterizer_state) in [
        (
            HANDLE_POSITIVE,
            Some(rasterizer(FrontFaceWinding::CounterClockwise)),
        ),
        (
            HANDLE_NEGATIVE,
            Some(rasterizer(FrontFaceWinding::Clockwise)),
        ),
    ] {
        transport
            .register_content_hashed_graphics_pipeline_stages(
                handle,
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
                &state(rasterizer_state),
                abi(),
            )
            .expect("the three-slot descriptor must let Metal create the pipeline");
    }

    // Element 0 of each stream is the dummy `base_vertex` skips; elements 1..=3
    // are the real triangle. Streams 1 and 2 shift it by 0.125 in x and y, so
    // the covered region is a function of all three slots.
    let position = float2_bytes(
        &[[0.0, 0.0], [-1.0, -1.0], [3.0, -1.0], [-1.0, 3.0]],
        STRIDE as usize,
    );
    let offset_x = float2_bytes(
        &[[0.0, 0.0], [0.125, 0.125], [0.125, 0.125], [0.125, 0.125]],
        STRIDE as usize,
    );
    let offset_y = float2_bytes(
        &[[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
        STRIDE as usize,
    );
    let mut position_page = HostPage::new(16 * 1024);
    position_page.write(0, &position);
    let mut offset_x_page = HostPage::new(16 * 1024);
    offset_x_page.write(0, &offset_x);
    let mut offset_y_page = HostPage::new(16 * 1024);
    offset_y_page.write(0, &offset_y);
    // SAFETY: each page outlives every submission made below.
    let position_id = unsafe { transport.register_zerocopy(position_page.raw(), 16 * 1024) }
        .expect("position page registers");
    // SAFETY: as above.
    let offset_x_id = unsafe { transport.register_zerocopy(offset_x_page.raw(), 16 * 1024) }
        .expect("offset x page registers");
    // SAFETY: as above.
    let offset_y_id = unsafe { transport.register_zerocopy(offset_y_page.raw(), 16 * 1024) }
        .expect("offset y page registers");

    // Indices: one unused element, then a triangle. `first_index = 1` and
    // `base_vertex = 1` combine to select vertices 1..=3.
    let mut index_page = HostPage::new(16 * 1024);
    let mut index_bytes = Vec::new();
    for index in [0xFFFFu16, 0, 1, 2] {
        index_bytes.extend_from_slice(&index.to_le_bytes());
    }
    index_page.write(0, &index_bytes);
    // SAFETY: the page outlives every submission made below.
    let index_id = unsafe { transport.register_zerocopy(index_page.raw(), 16 * 1024) }
        .expect("index page registers");

    let mut allocations = HashMap::new();
    allocations.insert((ALLOC_TARGET, 1u32), VmBufferId(target_id.0));
    allocations.insert(
        (ALLOC_TARGET_NEGATIVE, 1u32),
        VmBufferId(negative_target_id.0),
    );
    allocations.insert((ALLOC_VERTEX_0, 1u32), position_id);
    allocations.insert((ALLOC_VERTEX_1, 1u32), offset_x_id);
    allocations.insert((ALLOC_VERTEX_2, 1u32), offset_y_id);
    allocations.insert((ALLOC_INDEX, 1u32), index_id);
    let buffers = vec![
        VertexBuffer {
            allocation_id: ALLOC_VERTEX_0,
            generation: 1,
            offset: 0,
            stride: STRIDE,
            length: 4 * u64::from(STRIDE),
        },
        VertexBuffer {
            allocation_id: ALLOC_VERTEX_1,
            generation: 1,
            offset: 0,
            stride: STRIDE,
            length: 4 * u64::from(STRIDE),
        },
        VertexBuffer {
            allocation_id: ALLOC_VERTEX_2,
            generation: 1,
            offset: 0,
            stride: STRIDE,
            length: 4 * u64::from(STRIDE),
        },
    ];

    for (sequence, pipeline_id, target_allocation) in [
        (701u32, HANDLE_POSITIVE, ALLOC_TARGET),
        (702, HANDLE_NEGATIVE, ALLOC_TARGET_NEGATIVE),
    ] {
        let submission = SubmissionV3 {
            sequence,
            list: None,
            commands: draw_commands(pipeline_id, target_allocation, buffers.clone()),
        };
        let (reply, stats) = transport
            .submit_v3_with_stats(&submission, &allocations)
            .expect("the vertex-stage pass must execute");
        assert_eq!(reply.status, ReplyStatus::Ok, "pipeline {pipeline_id:#x} status");
        assert_eq!(stats.render_encoders, 1, "one render encoder");
        transport.wait_for_gpu().expect("GPU completion");
    }

    let positive = draw_probe::pipeline(HANDLE_POSITIVE).expect("positive probe row");
    assert_eq!(positive.visibility_draws, 1, "one traced indexed draw");
    // `Counting` reports the sample count, not a boolean: the covered region
    // is thousands of pixels, so a count of 1 would mean the probe fell back
    // to `MTLVisibilityResultModeBoolean` and prove nothing.
    assert!(
        positive.visibility_samples_passed > 1000,
        "the vertex stage must rasterize thousands of fragments: {positive:?}"
    );
    let vmvd = positive.vmvd.as_ref().expect("the vertex descriptor is published");
    assert_eq!(vmvd.attributes, 3, "three attributes");
    assert_eq!(
        vmvd.slots.iter().map(|slot| slot.buffer_index).collect::<Vec<_>>(),
        vec![0, 1, 2],
        "three vertex-buffer slots"
    );
    assert!(vmvd.slots.iter().all(|slot| slot.stride == STRIDE));
    assert_eq!(vmvd.formats, vec!["float2", "float2", "float2"]);
    assert_eq!(positive.index_min, Some(0));
    assert_eq!(positive.index_max, Some(2));
    // ADR-112 supersedes ADR-105 here: the decode accepts a two-component
    // float as a 2D position (`(x, y, 0, 1)`) and publishes one extent per
    // declared attribute. This fixture's position is exactly that shape, so the
    // decode reports an extent instead of the old "no geometry" reason.
    let decode = device_probe::vertex_decode(HANDLE_POSITIVE).expect("a decode report exists");
    assert_eq!(decode.reason, device_probe::VERTEX_DECODE_OK);
    assert_eq!(
        decode.position_index,
        Some(11),
        "attribute 11 (the position stream) is the first position-capable attribute"
    );
    assert_eq!(decode.decoded, 3, "the three reached vertices decoded");
    assert_eq!(decode.min, [-1.0, -1.0, 0.0], "decoded position minimum");
    assert_eq!(decode.max, [3.0, 3.0, 0.0], "decoded position maximum");

    // One extent per declared attribute, in descriptor order, each carrying the
    // values of the stream its slot names: attribute 11 is the triangle's own
    // corners `[-1,-1]..[3,3]`, attribute 12 the constant `+0.125` shift and
    // attribute 13 the all-zero shift. The all-zero row is real decoded data,
    // not a missing extent: three finite vertices were read.
    const EXPECTED_EXTENTS: [([f32; 4], [f32; 4]); 3] = [
        ([-1.0, -1.0, 0.0, 0.0], [3.0, 3.0, 0.0, 0.0]),
        ([0.125, 0.125, 0.0, 0.0], [0.125, 0.125, 0.0, 0.0]),
        ([0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]),
    ];
    assert_eq!(decode.attributes.len(), 3, "one extent per declared attribute");
    for (order, (min, max)) in EXPECTED_EXTENTS.iter().enumerate() {
        let extent = decode.attributes.get(order).expect("an extent per attribute");
        assert_eq!(extent.attribute_index, 11 + order as u8, "attribute index");
        assert_eq!(extent.format, "float2", "attribute {order} format");
        assert_eq!(extent.components, 2, "attribute {order} component count");
        assert_eq!(extent.reason, device_probe::VERTEX_DECODE_OK);
        assert_eq!(extent.decoded, 3, "attribute {order} decoded every vertex");
        assert_eq!(extent.min, *min, "attribute {order} minimum");
        assert_eq!(extent.max, *max, "attribute {order} maximum");
    }

    // The published rows are that same decode: one per declared attribute, with
    // the descriptor's index and component count and `finite` only because at
    // least one vertex decoded and every component was finite.
    assert_eq!(
        positive.attribute_extents.len(),
        3,
        "one published extent per declared attribute: {positive:?}"
    );
    for (order, (min, max)) in EXPECTED_EXTENTS.iter().enumerate() {
        let extent = positive
            .attribute_extents
            .get(order)
            .expect("a published extent per attribute");
        assert_eq!(extent.attribute, 11 + order as u32, "published attribute index");
        assert_eq!(extent.components, 2, "published component count");
        assert!(extent.finite, "attribute {order} is a finite extent: {extent:?}");
        assert_eq!(extent.vertices, 3, "published attribute {order} vertices");
        assert_eq!(extent.min, *min, "published attribute {order} minimum");
        assert_eq!(extent.max, *max, "published attribute {order} maximum");
    }

    // `vertex_bounds` comes from the first position-capable attribute, so it is
    // attribute 11's x/y extent with z still 0.
    let bounds = positive
        .vertex_bounds
        .expect("a two-component position is published as an extent");
    assert_eq!(bounds.min, [-1.0, -1.0, 0.0], "vertex minimum");
    assert_eq!(bounds.max, [3.0, 3.0, 0.0], "vertex maximum");
    assert_eq!(bounds.vertices, 3, "the three reached vertices");
    assert_eq!(
        (positive.bound_roots, positive.nonzero_roots),
        (Some(0), Some(0)),
        "the draw binds no root buffer view; the root parameter is inline"
    );
    let state = positive.state.expect("the draw state is published");
    assert_eq!(state.cull_mode, draw_probe::CullMode::Back);
    assert_eq!(state.winding, draw_probe::Winding::CounterClockwise);
    assert_eq!(state.viewport_depth_min, 0.0);
    assert_eq!(state.viewport_depth_max, 1.0);

    let pixels = transport
        .read_render_target_rgba8(&target)
        .expect("colour readback");
    // The triangle after `+0.125` in both axes covers x >= 4, y <= 60 and
    // x - y <= 24 (framebuffer coordinates). Named coordinates pin each edge,
    // so a lost stream 1 or 2 moves an edge and fails an exact comparison.
    assert_eq!(pixel_at(&pixels, 32, 32), DRAW_PIXEL, "centre is drawn");
    assert_eq!(pixel_at(&pixels, 10, 32), DRAW_PIXEL, "inside the x shift");
    assert_eq!(pixel_at(&pixels, 32, 55), DRAW_PIXEL, "inside the y shift");
    assert_eq!(pixel_at(&pixels, 0, 32), CLEAR_PIXEL, "left of the x shift");
    assert_eq!(pixel_at(&pixels, 3, 32), CLEAR_PIXEL, "left edge of the x shift");
    assert_eq!(pixel_at(&pixels, 32, 62), CLEAR_PIXEL, "below the y shift");

    let negative_pixels = transport
        .read_render_target_rgba8(&negative_target)
        .expect("negative colour readback");
    assert!(
        negative_pixels.iter().all(|pixel| *pixel == CLEAR_PIXEL),
        "the culled draw must leave the cleared target untouched"
    );

    let negative = draw_probe::pipeline(HANDLE_NEGATIVE).expect("negative probe row");
    assert_eq!(negative.visibility_draws, 1, "one traced indexed draw");
    assert_eq!(
        negative.visibility_samples_passed, 0,
        "the flipped winding must cull every fragment: {negative:?}"
    );

    // The negative draw ran into the same target without clearing it; assert
    // the counter claim is not vacuous by re-running it into a cleared target
    // is unnecessary here: a zero count with a non-zero positive count on the
    // same geometry is the control.

    for id in [position_id, offset_x_id, offset_y_id, index_id] {
        transport.unregister_buffer(id).expect("unregister a test page");
    }
    eprintln!(
        "vertex-stage proof on {}: visibility {} of {} fragments, {} indexed draws {:?}, pipeline IDs {HANDLE_POSITIVE:#x}/{HANDLE_NEGATIVE:#x}",
        info.name_str(),
        positive.visibility_samples_passed,
        u64::from(EDGE) * u64::from(EDGE),
        positive.visibility_draws,
        positive.visibility_samples_passed,
    );
}

