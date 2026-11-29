//! Hardware proof that one Wire v3 list mixes D3D12 compute and graphics work
//! without a single refusal.
//!
//! Boot #41 (16,779 frames) measured 4,166 compute refusals out of 4,166
//! compute attempts, every one with the class `{"pipeline": 4166}` and the
//! opaque reason "command is not valid in a compute segment": the old planner
//! swept graphics-only state (`SetViewport`, `SetScissor`, `SetVertexBuffers`,
//! `SetIndexBuffer`, ...) into the compute encoder's range, and the compute
//! preparer rejected it. Zero dispatches, indexed draws or clears were encoded
//! and the swapchain stayed black.
//!
//! This test is the end-to-end counterexample on the real ARM64 Metal device.
//! One submission records, in this order:
//!
//! 1. `SetDescriptorHeaps` (list-wide, never a refusal) and the graphics state
//!    (`SetGraphicsPipeline`, viewport, scissor, topology, vertex and index
//!    buffers) *before* any pass, so it must be carried to the render encoder;
//! 2. a `Dispatch3d` writing exact words into a UAV buffer and exact texels
//!    into a UAV texture;
//! 3. a render pass with an explicit `Clear` and a `DrawIndexed` whose fragment
//!    reads the compute buffer: the drawn pixels can only be exact if the
//!    dispatch ran first;
//! 4. a second `Dispatch3d` writing a later region of the same buffer.
//!
//! The draw reads word 63 (written by dispatch 1) and word 64 (which must still
//! be zero when the draw runs, because dispatch 2 has not executed yet), so the
//! asserted pixel `[196, 0, 128, 255]` proves both ordering and the absence of
//! a reorder. After the GPU drains, both buffer regions and the UAV texture are
//! asserted exactly.
//!
//! Run serialised with the GPU lock:
//! ```text
//! export PATH="/opt/homebrew/opt/rustup/bin:$PATH";
//! /Users/ismadev/developer/compatibility/.swarm/bin/gpu-lock --wait 1800 -- \
//!   cargo test --locked -p victory-metal --target aarch64-apple-darwin \
//!   --test mixed_segment_gpu -- --test-threads=1 --nocapture
//! ```

#![cfg(target_os = "macos")]

use std::collections::HashMap;
use std::ffi::c_void;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::ptr::null_mut;
use std::time::{SystemTime, UNIX_EPOCH};

use victory_metal::MetalTransport;
use victory_metal::VmBufferId;
use victory_metal::macos::bindings::{
    DescriptorTableKind, ReflectedStage, RootParameterKind, RootParameterSpec, RootSignatureLayout,
};
use victory_metal::macos::device::{DirectMetalTransport, PipelineAbi};
use victory_metal::macos::registry::{
    FunctionRole, PipelineStage, PipelineState, StageLibrary, TextureDesc, TextureDimension,
    TextureFormat, TextureUsage, encode_compute_threadgroup_state,
};
use victory_metal::wire::{BufferBinding, Dispatch1d, Dispatch3d, ReplyStatus};
use victory_metal::wire_v3::{
    BeginRenderPass, ClearRenderTargetView, ColorAttachment, CommandV3, DescriptorHeapsV3,
    DescriptorKind, DescriptorTableEntryV3, DescriptorTableV3, DrawIndexedState,
    IndexBufferBinding, IndexFormat, LoadOp, PipelineRef, PrimitiveTopology, RootConstantsV3,
    ScissorRect, StoreOp, SubmissionV3, VertexBuffer, VertexBufferSet, Viewport,
};

/// Edge of the colour target in texels.
const EDGE: u32 = 64;
/// Pixels the colour target holds.
const PIXELS: usize = (EDGE * EDGE) as usize;
/// Edge of the compute-written UAV texture.
const UAV_EDGE: u32 = 4;
/// Texels the UAV texture holds.
const UAV_TEXELS: usize = (UAV_EDGE * UAV_EDGE) as usize;
/// Threads of one dispatch: one group of 64.
const THREADS: u32 = 64;
/// Words dispatch 1 writes at buffer offset 0.
const WORDS: usize = THREADS as usize;
/// Byte offset dispatch 2 binds and writes (word 64).
const SECOND_OFFSET: u64 = (WORDS * 4) as u64;
/// Page size of the zero-copy allocations.
const PAGE: usize = 16 * 1024;

/// Allocation identities.
const ALLOC_TARGET: u64 = 1;
const ALLOC_VERTICES: u64 = 2;
const ALLOC_VALUES: u64 = 3;
const ALLOC_UAV_TEXTURE: u64 = 4;

/// Registry/transport handles.
const UAV_TEXTURE_HANDLE: u64 = 0xA101;
const GRAPHICS_PIPELINE: u64 = 0xA200;
const COMPUTE_UAV_PIPELINE: u64 = 0xA201;
const COMPUTE_WORDS_PIPELINE: u64 = 0xA202;
/// Root-argument domain proof handles.
const GRAPHICS_DOMAIN_PIPELINE: u64 = 0xB300;
const COMPUTE_NOOP_PIPELINE: u64 = 0xB301;
const COMPUTE_BIAS_PIPELINE: u64 = 0xB302;

/// Exact graphics root constants: `uint4` [40, 80, 0, 0].
const DOMAIN_TINT: [u32; 4] = [40, 80, 0, 0];
/// First word of the buffer the fragment reads through the SRV table.
const DOMAIN_TABLE_WORD: u32 = 128;
/// Exact compute root constant added to every dispatched thread id.
const DOMAIN_BIAS: u32 = 200;
/// Exact pixel of the domain draw: the tint bytes and the table word.
const DOMAIN_PIXEL: [u8; 4] = [40, 80, 128, 255];

/// Exact fragment bytes: buffer word 63 (196), unwritten word 64 (0), 128, 1.
const EXACT_PIXEL: [u8; 4] = [196, 0, 128, 255];
/// Exact UAV texel bytes the compute kernel writes.
const EXACT_TEXEL: [u8; 4] = [64, 128, 192, 255];

/// Compute kernels: `write_values` writes 64 words, the UAV texture texels and
/// takes the converted root-signature argument buffer; `write_more` writes the
/// same word pattern to a later binding offset.
const COMPUTE_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct TextureDescriptor {
    texture2d<float, access::write> primary;
    texture2d<float, access::write> duplicate;
    long reserved;
};

struct KernelAbi {
    device TextureDescriptor *uavs [[id(0)]];
};

kernel void write_values(device uint *out [[buffer(0)]],
                         constant KernelAbi &abi [[buffer(2)]],
                         uint2 gid [[thread_position_in_grid]]) {
    out[gid.x] = gid.x * 3u + 7u;
    if (gid.x < 16u) {
        abi.uavs[0].primary.write(float4(64.0, 128.0, 192.0, 255.0) / 255.0,
                                  uint2(gid.x % 4u, gid.x / 4u));
    }
}

kernel void write_more(device uint *out [[buffer(0)]],
                       uint tid [[thread_position_in_grid]]) {
    out[tid] = tid * 3u + 7u;
}
"#;

/// Graphics shaders: a fullscreen triangle from the carried vertex buffer and a
/// fragment that reads the compute buffer through the converted table.
const GRAPHICS_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct BufferEntry {
    device const uint *data;
    long reserved0;
    long reserved1;
};

struct FragmentAbi {
    device BufferEntry *values [[id(0)]];
};

struct VOut {
    float4 position [[position]];
};

vertex VOut mixed_vertex(uint vid [[vertex_id]],
                         constant float4 *positions [[buffer(0)]]) {
    VOut out;
    out.position = positions[vid];
    return out;
}

fragment float4 mixed_fragment(constant FragmentAbi &abi [[buffer(2)]]) {
    uint first = abi.values[0].data[63];
    uint second = abi.values[0].data[64];
    return float4(float(first), float(second), 128.0, 255.0) / 255.0;
}
"#;

/// Graphics shaders for the root-argument domain proof.
///
/// The fragment reads a 16-byte root-constants block at root parameter 0 and a
/// bound SRV table at parameter 1, both through the translated top-level
/// argument buffer at `buffer(2)`. The block's colour and the table's first
/// word are the exact expected pixels, so the draw can only be right when the
/// graphics root constant recorded *before* an intervening dispatch reached
/// the render encoder.
const DOMAIN_GRAPHICS_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct BufferEntry {
    device const uint *data;
    long reserved0;
    long reserved1;
};

struct DomainAbi {
    uint4 tint;
    device BufferEntry *values [[id(16)]];
};

struct VOut {
    float4 position [[position]];
};

vertex VOut domain_vertex(uint vid [[vertex_id]],
                          constant float4 *positions [[buffer(0)]]) {
    VOut out;
    out.position = positions[vid];
    return out;
}

fragment float4 domain_fragment(constant DomainAbi &abi [[buffer(2)]]) {
    uint table_first = abi.values[0].data[0];
    return float4(float(abi.tint.x), float(abi.tint.y), float(table_first), 255.0) / 255.0;
}
"#;

/// Compute kernels for the root-argument domain proof.
///
/// `noop` declares a texture table at root parameter 0 and reads nothing, so a
/// leaked graphics root constant would be refused as a non-constant parameter.
/// `bias_values` reads a 4-byte root-constants block at root parameter 1: the
/// exact output proves the compute constant recorded *before* an intervening
/// render pass was carried to the compute encoder.
const DOMAIN_COMPUTE_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct BiasAbi {
    device const uint *table [[id(0)]];
    uint bias [[id(8)]];
};

kernel void noop(uint tid [[thread_position_in_grid]]) {
    (void)tid;
}

kernel void bias_values(constant BiasAbi &abi [[buffer(2)]],
                        device uint *out [[buffer(0)]],
                        uint tid [[thread_position_in_grid]]) {
    out[tid] = tid + abi.bias;
}
"#;

/// Clip-space fullscreen triangle.
const TRIANGLE: [[f32; 4]; 3] = [
    [-1.0, -1.0, 0.0, 1.0],
    [3.0, -1.0, 0.0, 1.0],
    [-1.0, 3.0, 0.0, 1.0],
];
/// Uint32 indices of the triangle.
const INDICES: [u32; 3] = [0, 1, 2];
/// Byte offset of the index buffer inside the vertex page.
const INDEX_OFFSET: u64 = 64;

fn tool_path(name: &str) -> Option<PathBuf> {
    let output = Command::new("xcrun").args(["-f", name]).output().ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8(output.stdout).ok()?;
    let text = text.trim();
    (!text.is_empty()).then(|| PathBuf::from(text))
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(label: &str) -> Self {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |duration| duration.as_nanos());
        let path =
            std::env::temp_dir().join(format!("victory-{label}-{}-{stamp}", std::process::id()));
        fs::create_dir_all(&path).expect("create temp dir");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Compiles `source` into a real `.metallib`, or `None` without Xcode tools.
fn compile_metallib(dir: &Path, stem: &str, source_text: &str) -> Option<Vec<u8>> {
    let metal = tool_path("metal")?;
    let metallib = tool_path("metallib")?;
    let source = dir.join(format!("{stem}.metal"));
    let air = dir.join(format!("{stem}.air"));
    let library = dir.join(format!("{stem}.metallib"));
    fs::write(&source, source_text).expect("write MSL source");
    let compiled = Command::new(metal)
        .args(["-c", "-o"])
        .arg(&air)
        .arg(&source)
        .output()
        .expect("spawn metal");
    assert!(
        compiled.status.success(),
        "metal -c failed: {}",
        String::from_utf8_lossy(&compiled.stderr)
    );
    let linked = Command::new(metallib)
        .args(["-o"])
        .arg(&library)
        .arg(&air)
        .output()
        .expect("spawn metallib");
    assert!(
        linked.status.success(),
        "metallib failed: {}",
        String::from_utf8_lossy(&linked.stderr)
    );
    Some(fs::read(&library).expect("read compiled metallib"))
}

/// A 16 KiB-aligned page whose bytes are visible to Metal zero-copy.
struct HostPage {
    ptr: *mut c_void,
    len: usize,
}

impl HostPage {
    fn zeroed(len: usize) -> Self {
        unsafe extern "C" {
            fn posix_memalign(memptr: *mut *mut c_void, alignment: usize, size: usize) -> i32;
        }
        let mut raw: *mut c_void = null_mut();
        // SAFETY: `posix_memalign` writes a valid 16 KiB-aligned allocation.
        let rc = unsafe { posix_memalign(&mut raw, PAGE, len) };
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

    fn words(&self) -> &[u32] {
        // SAFETY: `ptr` is a live allocation of `len` bytes, a multiple of 4.
        unsafe { std::slice::from_raw_parts(self.ptr.cast::<u32>(), self.len / 4) }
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
        // SAFETY: `self.ptr` came from `posix_memalign` and is freed once.
        unsafe { free(self.ptr) };
    }
}

fn rgba8_desc(width: u32, height: u32, usage: TextureUsage, label: &str) -> TextureDesc {
    TextureDesc {
        width,
        height,
        depth: 1,
        mip_levels: 1,
        sample_count: 1,
        array_layers: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8Unorm,
        usage,
        label: Some(label.to_string()),
    }
}

fn vertex_page_bytes() -> Vec<u8> {
    let mut page = vec![0u8; PAGE];
    for (index, position) in TRIANGLE.iter().enumerate() {
        for (lane, value) in position.iter().enumerate() {
            let at = index * 16 + lane * 4;
            page[at..at + 4].copy_from_slice(&value.to_le_bytes());
        }
    }
    for (index, value) in INDICES.iter().enumerate() {
        let at = INDEX_OFFSET as usize + index * 4;
        page[at..at + 4].copy_from_slice(&value.to_le_bytes());
    }
    page
}

/// One `Dispatch3d` over the shared page at `offset`.
fn dispatch(handle: u64, offset: u64) -> CommandV3 {
    CommandV3::Dispatch3d(Dispatch3d {
        pipeline_id: handle,
        group_counts: [1, 1, 1],
        threads_per_group: [THREADS, 1, 1],
        bindings: vec![BufferBinding {
            allocation_id: ALLOC_VALUES,
            generation: 1,
            offset,
            length: (WORDS * 4) as u64,
        }],
    })
}

#[test]
fn a_mixed_compute_graphics_list_executes_without_a_refusal() {
    let Ok(transport) = DirectMetalTransport::new() else {
        eprintln!("skipping: no Metal device on this host");
        return;
    };
    let dir = TempDir::new("mixed-segment");
    let Some(compute_library) = compile_metallib(dir.path(), "mixed_compute", COMPUTE_MSL) else {
        eprintln!("skipping: the Metal shader toolchain is unavailable");
        return;
    };
    let Some(graphics_library) = compile_metallib(dir.path(), "mixed_graphics", GRAPHICS_MSL)
    else {
        eprintln!("skipping: the Metal shader toolchain is unavailable");
        return;
    };

    // --- Pipelines ---------------------------------------------------------
    let compute_layout = RootSignatureLayout::from_parameters(
        ReflectedStage::Compute,
        &[RootParameterSpec {
            kind: RootParameterKind::DescriptorTable(DescriptorTableKind::Texture),
            size: 8,
            register: 0,
            space: 0,
        }],
    )
    .expect("one compute texture table must build");
    let uav_stages = [StageLibrary {
        role: FunctionRole::Kernel,
        metallib: compute_library.as_slice(),
        entry: "write_values",
    }];
    transport
        .register_content_hashed_compute_pipeline_stages(
            COMPUTE_UAV_PIPELINE,
            &uav_stages,
            &encode_compute_threadgroup_state([THREADS, 1, 1]),
            PipelineAbi::compute(compute_layout),
        )
        .expect("the UAV compute pipeline registers");
    let words_stages = [StageLibrary {
        role: FunctionRole::Kernel,
        metallib: compute_library.as_slice(),
        entry: "write_more",
    }];
    transport
        .register_content_hashed_compute_pipeline_stages(
            COMPUTE_WORDS_PIPELINE,
            &words_stages,
            &encode_compute_threadgroup_state([THREADS, 1, 1]),
            PipelineAbi::default(),
        )
        .expect("the word compute pipeline registers");

    let fragment = RootSignatureLayout::from_parameters(
        ReflectedStage::Fragment,
        &[RootParameterSpec {
            kind: RootParameterKind::DescriptorTable(DescriptorTableKind::ShaderResourceView),
            size: 8,
            register: 0,
            space: 0,
        }],
    )
    .expect("one fragment SRV table must build");
    transport
        .register_content_hashed_graphics_pipeline(
            GRAPHICS_PIPELINE,
            &graphics_library,
            "mixed_vertex",
            &PipelineState {
                color_formats: vec![TextureFormat::Rgba8Unorm],
                depth_format: None,
                fragment_entry: Some("mixed_fragment".to_string()),
                ..PipelineState::default()
            }
            .encode(PipelineStage::Graphics),
            PipelineAbi::graphics(None, Some(fragment)),
        )
        .expect("the graphics pipeline registers");

    // --- Resources ---------------------------------------------------------
    let target = transport
        .create_render_target_2d(
            EDGE,
            EDGE,
            victory_metal::macos::render::PixelFormat::Rgba8Unorm,
        )
        .expect("colour target");
    let target_handle = transport
        .register_render_target(&target)
        .expect("colour target registers");
    transport
        .register_registry_texture(
            UAV_TEXTURE_HANDLE,
            rgba8_desc(
                UAV_EDGE,
                UAV_EDGE,
                TextureUsage {
                    shader_read: true,
                    shader_write: true,
                    ..TextureUsage::sampled()
                },
                "mixed-uav-texture",
            ),
        )
        .expect("the UAV texture registers");

    let mut vertex_page = HostPage::zeroed(PAGE);
    vertex_page.write(0, &vertex_page_bytes());
    let value_page = HostPage::zeroed(PAGE);
    // SAFETY: both pages are 16 KiB aligned and outlive every submission and the
    // transport's use of the registered buffers.
    let vertex_buffer = unsafe { transport.register_zerocopy(vertex_page.raw(), PAGE) }
        .expect("vertex page registers");
    // SAFETY: same zero-copy contract as the vertex page.
    let value_buffer = unsafe { transport.register_zerocopy(value_page.raw(), PAGE) }
        .expect("value page registers");

    let mut allocations = HashMap::new();
    allocations.insert((ALLOC_TARGET, 1), VmBufferId(target_handle.0));
    allocations.insert((ALLOC_VERTICES, 1), vertex_buffer);
    allocations.insert((ALLOC_VALUES, 1), value_buffer);
    allocations.insert((ALLOC_UAV_TEXTURE, 1), VmBufferId(UAV_TEXTURE_HANDLE));

    // --- One list, both domains -------------------------------------------
    let commands = vec![
        CommandV3::SetDescriptorHeaps(DescriptorHeapsV3 {
            cbv_srv_uav: None,
            sampler: None,
        }),
        // Graphics setup recorded before any pass: it must be carried to the
        // render encoder, never encoded by the compute encoder.
        CommandV3::SetGraphicsPipeline(PipelineRef {
            pipeline_id: GRAPHICS_PIPELINE,
        }),
        CommandV3::SetViewport(Viewport {
            x: 0.0,
            y: 0.0,
            width: f64::from(EDGE),
            height: f64::from(EDGE),
            near: 0.0,
            far: 1.0,
        }),
        CommandV3::SetScissor(ScissorRect {
            x: 0,
            y: 0,
            width: EDGE,
            height: EDGE,
        }),
        CommandV3::SetPrimitiveTopology(PrimitiveTopology::TriangleList),
        CommandV3::SetVertexBuffers(VertexBufferSet {
            start_slot: 0,
            buffers: vec![VertexBuffer {
                allocation_id: ALLOC_VERTICES,
                generation: 1,
                offset: 0,
                stride: 16,
                length: 3 * 16,
            }],
        }),
        CommandV3::SetIndexBuffer(IndexBufferBinding {
            allocation_id: ALLOC_VERTICES,
            generation: 1,
            offset: INDEX_OFFSET,
            length: 3 * 4,
            format: IndexFormat::Uint32,
        }),
        // Compute state: pipeline plus the converted UAV texture table.
        CommandV3::SetComputePipeline(PipelineRef {
            pipeline_id: COMPUTE_UAV_PIPELINE,
        }),
        CommandV3::SetDescriptorTable(DescriptorTableV3 {
            set: 0,
            base_register: 0,
            kind: DescriptorKind::Uav,
            bindings: vec![DescriptorTableEntryV3::Texture(UAV_TEXTURE_HANDLE)],
        }),
        // Dispatch 1: words 0..64 and every UAV texel.
        dispatch(COMPUTE_UAV_PIPELINE, 0),
        CommandV3::BeginRenderPass(BeginRenderPass {
            colors: vec![ColorAttachment {
                view_format: 0,
                allocation_id: ALLOC_TARGET,
                generation: 1,
                mip_level: 0,
                slice: 0,
                load: LoadOp::Load,
                store: StoreOp::Store,
                clear_color: [0.0, 0.0, 0.0, 0.0],
            }],
            depth_stencil: None,
        }),
        CommandV3::ClearRenderTargetView(ClearRenderTargetView {
            slot: 0,
            rect: None,
            color: [0.0, 0.0, 0.0, 1.0],
        }),
        CommandV3::SetDescriptorTable(DescriptorTableV3 {
            set: 0,
            base_register: 0,
            kind: DescriptorKind::Srv,
            bindings: vec![DescriptorTableEntryV3::Buffer(BufferBinding {
                allocation_id: ALLOC_VALUES,
                generation: 1,
                offset: 0,
                length: 1024,
            })],
        }),
        CommandV3::DrawIndexed(DrawIndexedState {
            index_count: 3,
            instance_count: 1,
            start_index: 0,
            base_vertex: 0,
            start_instance: 0,
        }),
        CommandV3::EndRenderPass,
        // Dispatch 2: words 64..128, after the draw.
        dispatch(COMPUTE_WORDS_PIPELINE, SECOND_OFFSET),
    ];

    let counters_before = transport.encode_counters();
    let (reply, stats) = transport
        .submit_v3_with_stats(
            &SubmissionV3 {
                sequence: 1,
                list: None,
                commands,
            },
            &allocations,
        )
        .expect("the mixed submission must execute, not refuse");
    assert_eq!(reply.status, ReplyStatus::Ok, "the list is not refused");
    transport.wait_for_gpu().expect("the GPU drains");

    let counters = transport.encode_counters();
    // Logged separately because the counters are process-wide and every number
    // below is a delta from the snapshot taken before the submission.
    eprintln!(
        "mixed segment counters: dispatches {}=>{} draws_indexed {}=>{} clear_ops {}=>{}",
        counters_before.dispatches,
        counters.dispatches,
        counters_before.draws_indexed,
        counters.draws_indexed,
        counters_before.clear_ops,
        counters.clear_ops
    );
    assert_eq!(
        counters.dispatches - counters_before.dispatches,
        2,
        "both dispatches encoded"
    );
    assert_eq!(
        counters.draws_indexed - counters_before.draws_indexed,
        1,
        "the indexed draw encoded"
    );
    assert_eq!(
        counters.clear_ops - counters_before.clear_ops,
        1,
        "the explicit clear encoded"
    );
    assert_eq!(stats.command_buffers, 1, "one command buffer");
    assert_eq!(
        stats.compute_encoders, 2,
        "one compute encoder before and one after the render pass"
    );
    assert_eq!(
        stats.render_encoders, 2,
        "the in-pass clear starts a continuation render encoder"
    );
    assert_eq!(transport.abi_refusal_count(), 0, "no root argument refused");

    // --- Exact compute output ---------------------------------------------
    let words = value_page.words();
    for index in 0..WORDS {
        assert_eq!(
            words[index],
            index as u32 * 3 + 7,
            "dispatch 1 word {index}"
        );
    }
    for index in 0..WORDS {
        assert_eq!(
            words[WORDS + index],
            index as u32 * 3 + 7,
            "dispatch 2 word {index} (second region)"
        );
    }
    assert!(
        words[2 * WORDS..].iter().all(|word| *word == 0),
        "neither dispatch wrote past its two regions"
    );

    let texels = transport
        .read_registered_texture_rgba8(UAV_TEXTURE_HANDLE)
        .expect("the UAV texture reads back");
    assert_eq!(texels.len(), UAV_TEXELS, "every UAV texel is written");
    for (index, texel) in texels.iter().enumerate() {
        assert_eq!(*texel, EXACT_TEXEL, "UAV texel {index}");
    }

    // --- Exact draw output (compute-before-draw ordering) ------------------
    let pixels = transport
        .read_render_target_rgba8(&target)
        .expect("the colour target reads back");
    assert_eq!(pixels.len(), PIXELS, "readback size");
    for (index, pixel) in pixels.iter().enumerate() {
        assert_eq!(
            *pixel, EXACT_PIXEL,
            "pixel {index}: word 63 from dispatch 1 and word 64 still zero at draw time"
        );
    }

    eprintln!(
        "mixed segment proof: dispatches={} draws_indexed={} clears={} \
         compute_encoders={} render_encoders={} pixels={PIXELS} texels={UAV_TEXELS}",
        counters.dispatches - counters_before.dispatches,
        counters.draws_indexed - counters_before.draws_indexed,
        counters.clear_ops - counters_before.clear_ops,
        stats.compute_encoders,
        stats.render_encoders
    );
}

/// Both directions of the root-argument domain rule, proven on the M4 Max.
///
/// One Wire v3 list records, in order:
///
/// 1. a graphics pipeline selection and a 16-byte **graphics root constant**
///    before any pass;
/// 2. a dispatch whose compute signature declares a texture table at slot 0
///    and no constants: a graphics constant swept into its segment would be
///    refused as a non-constant parameter;
/// 3. a render pass that draws with the constant (its exact pixels prove the
///    value survived the intervening compute encoder) and a bound SRV table;
/// 4. a compute pipeline selection and a 4-byte **compute root constant**
///    before another render pass;
/// 5. that pass (no draws: a leaked compute constant would be applied by the
///    render encoder and never reach the dispatch);
/// 6. a dispatch that adds the constant to every thread id.
///
/// Zero refusals, exact pixels and exact buffer words prove each argument was
/// applied only by the encoder of its own domain.
#[test]
fn root_arguments_are_applied_only_by_their_own_domain() {
    let Ok(transport) = DirectMetalTransport::new() else {
        eprintln!("skipping: no Metal device on this host");
        return;
    };
    let dir = TempDir::new("root-domain");
    let Some(compute_library) = compile_metallib(dir.path(), "domain_compute", DOMAIN_COMPUTE_MSL)
    else {
        eprintln!("skipping: the Metal shader toolchain is unavailable");
        return;
    };
    let Some(graphics_library) =
        compile_metallib(dir.path(), "domain_graphics", DOMAIN_GRAPHICS_MSL)
    else {
        eprintln!("skipping: the Metal shader toolchain is unavailable");
        return;
    };

    // --- Pipelines ---------------------------------------------------------
    let texture_table = |space: u32, register: u32| RootParameterSpec {
        kind: RootParameterKind::DescriptorTable(DescriptorTableKind::Texture),
        size: 8,
        register,
        space,
    };

    // Compute signature: a texture table at slot 0, constants at slot 1.
    let noop_layout =
        RootSignatureLayout::from_parameters(ReflectedStage::Compute, &[texture_table(0, 0)])
            .expect("the noop root signature must build");
    transport
        .register_content_hashed_compute_pipeline_stages(
            COMPUTE_NOOP_PIPELINE,
            &[StageLibrary {
                role: FunctionRole::Kernel,
                metallib: compute_library.as_slice(),
                entry: "noop",
            }],
            &encode_compute_threadgroup_state([THREADS, 1, 1]),
            PipelineAbi::compute(noop_layout),
        )
        .expect("the noop compute pipeline registers");
    let bias_layout = RootSignatureLayout::from_parameters(
        ReflectedStage::Compute,
        &[
            texture_table(0, 0),
            RootParameterSpec {
                kind: RootParameterKind::Constants,
                size: 4,
                register: 0,
                space: 0,
            },
        ],
    )
    .expect("the bias root signature must build");
    transport
        .register_content_hashed_compute_pipeline_stages(
            COMPUTE_BIAS_PIPELINE,
            &[StageLibrary {
                role: FunctionRole::Kernel,
                metallib: compute_library.as_slice(),
                entry: "bias_values",
            }],
            &encode_compute_threadgroup_state([THREADS, 1, 1]),
            PipelineAbi::compute(bias_layout),
        )
        .expect("the bias compute pipeline registers");

    // Graphics signature: root constants at slot 0, an SRV table at slot 1.
    let domain_fragment = RootSignatureLayout::from_parameters(
        ReflectedStage::Fragment,
        &[
            RootParameterSpec {
                kind: RootParameterKind::Constants,
                size: 16,
                register: 0,
                space: 0,
            },
            RootParameterSpec {
                kind: RootParameterKind::DescriptorTable(DescriptorTableKind::ShaderResourceView),
                size: 8,
                register: 0,
                space: 0,
            },
        ],
    )
    .expect("the domain fragment root signature must build");
    transport
        .register_content_hashed_graphics_pipeline(
            GRAPHICS_DOMAIN_PIPELINE,
            &graphics_library,
            "domain_vertex",
            &PipelineState {
                color_formats: vec![TextureFormat::Rgba8Unorm],
                depth_format: None,
                fragment_entry: Some("domain_fragment".to_string()),
                ..PipelineState::default()
            }
            .encode(PipelineStage::Graphics),
            PipelineAbi::graphics(None, Some(domain_fragment)),
        )
        .expect("the domain graphics pipeline registers");

    // --- Resources ---------------------------------------------------------
    let target = transport
        .create_render_target_2d(
            EDGE,
            EDGE,
            victory_metal::macos::render::PixelFormat::Rgba8Unorm,
        )
        .expect("colour target");
    let target_handle = transport
        .register_render_target(&target)
        .expect("colour target registers");
    let mut vertex_page = HostPage::zeroed(PAGE);
    vertex_page.write(0, &vertex_page_bytes());
    let mut value_page = HostPage::zeroed(PAGE);
    value_page.write(0, &DOMAIN_TABLE_WORD.to_le_bytes());
    // SAFETY: both pages are 16 KiB aligned and outlive every submission and the
    // transport's use of the registered buffers.
    let vertex_buffer = unsafe { transport.register_zerocopy(vertex_page.raw(), PAGE) }
        .expect("vertex page registers");
    // SAFETY: same zero-copy contract as the vertex page.
    let value_buffer = unsafe { transport.register_zerocopy(value_page.raw(), PAGE) }
        .expect("value page registers");

    let mut allocations = HashMap::new();
    allocations.insert((ALLOC_TARGET, 1), VmBufferId(target_handle.0));
    allocations.insert((ALLOC_VERTICES, 1), vertex_buffer);
    allocations.insert((ALLOC_VALUES, 1), value_buffer);

    let tint_bytes: Vec<u8> = DOMAIN_TINT
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect();
    let commands = vec![
        // (1) Graphics domain: pipeline and root constant before any pass.
        CommandV3::SetGraphicsPipeline(PipelineRef {
            pipeline_id: GRAPHICS_DOMAIN_PIPELINE,
        }),
        CommandV3::SetRootConstants(RootConstantsV3 {
            slot: 0,
            bytes: tint_bytes,
        }),
        CommandV3::SetViewport(Viewport {
            x: 0.0,
            y: 0.0,
            width: f64::from(EDGE),
            height: f64::from(EDGE),
            near: 0.0,
            far: 1.0,
        }),
        CommandV3::SetScissor(ScissorRect {
            x: 0,
            y: 0,
            width: EDGE,
            height: EDGE,
        }),
        CommandV3::SetPrimitiveTopology(PrimitiveTopology::TriangleList),
        CommandV3::SetVertexBuffers(VertexBufferSet {
            start_slot: 0,
            buffers: vec![VertexBuffer {
                allocation_id: ALLOC_VERTICES,
                generation: 1,
                offset: 0,
                stride: 16,
                length: 3 * 16,
            }],
        }),
        CommandV3::SetIndexBuffer(IndexBufferBinding {
            allocation_id: ALLOC_VERTICES,
            generation: 1,
            offset: INDEX_OFFSET,
            length: 3 * 4,
            format: IndexFormat::Uint32,
        }),
        // (2) Compute domain: a dispatch that must not receive the graphics
        // root constant (its signature has no constants parameter).
        CommandV3::Dispatch1d(Dispatch1d {
            pipeline_id: COMPUTE_NOOP_PIPELINE,
            threads: THREADS,
            threads_per_group: THREADS,
            bindings: Vec::new(),
        }),
        // (3) Graphics pass: the draw reads the constant and the table.
        CommandV3::BeginRenderPass(BeginRenderPass {
            colors: vec![ColorAttachment {
                view_format: 0,
                allocation_id: ALLOC_TARGET,
                generation: 1,
                mip_level: 0,
                slice: 0,
                load: LoadOp::Load,
                store: StoreOp::Store,
                clear_color: [0.0, 0.0, 0.0, 0.0],
            }],
            depth_stencil: None,
        }),
        CommandV3::SetDescriptorTable(DescriptorTableV3 {
            set: 0,
            base_register: 0,
            kind: DescriptorKind::Srv,
            bindings: vec![DescriptorTableEntryV3::Buffer(BufferBinding {
                allocation_id: ALLOC_VALUES,
                generation: 1,
                offset: 0,
                length: 1024,
            })],
        }),
        CommandV3::DrawIndexed(DrawIndexedState {
            index_count: 3,
            instance_count: 1,
            start_index: 0,
            base_vertex: 0,
            start_instance: 0,
        }),
        CommandV3::EndRenderPass,
        // (4) Compute domain: a root constant before a render pass.
        CommandV3::SetComputePipeline(PipelineRef {
            pipeline_id: COMPUTE_BIAS_PIPELINE,
        }),
        CommandV3::SetRootConstants(RootConstantsV3 {
            slot: 1,
            bytes: DOMAIN_BIAS.to_le_bytes().to_vec(),
        }),
        // (5) A render pass with no draws: a leaked compute constant would be
        // applied here and never reach the dispatch.
        CommandV3::BeginRenderPass(BeginRenderPass {
            colors: vec![ColorAttachment {
                view_format: 0,
                allocation_id: ALLOC_TARGET,
                generation: 1,
                mip_level: 0,
                slice: 0,
                load: LoadOp::Load,
                store: StoreOp::Store,
                clear_color: [0.0, 0.0, 0.0, 0.0],
            }],
            depth_stencil: None,
        }),
        CommandV3::EndRenderPass,
        // (6) The dispatch that must read the compute root constant.
        CommandV3::Dispatch1d(Dispatch1d {
            pipeline_id: COMPUTE_BIAS_PIPELINE,
            threads: THREADS,
            threads_per_group: THREADS,
            bindings: vec![BufferBinding {
                allocation_id: ALLOC_VALUES,
                generation: 1,
                offset: SECOND_OFFSET,
                length: (WORDS * 4) as u64,
            }],
        }),
    ];

    let refusals_before = transport.abi_refusal_count();
    let root_refusals_before = victory_metal::macos::device::root_argument_refusals();
    let counters_before = transport.encode_counters();
    let (reply, stats) = transport
        .submit_v3_with_stats(
            &SubmissionV3 {
                sequence: 1,
                list: None,
                commands,
            },
            &allocations,
        )
        .expect("the domain submission must execute, not refuse");
    assert_eq!(reply.status, ReplyStatus::Ok, "the list is not refused");
    transport.wait_for_gpu().expect("the GPU drains");

    let counters = transport.encode_counters();
    assert_eq!(
        counters.dispatches - counters_before.dispatches,
        2,
        "both dispatches encoded"
    );
    assert_eq!(
        counters.draws_indexed - counters_before.draws_indexed,
        1,
        "the indexed draw encoded"
    );
    assert_eq!(
        counters.clear_ops - counters_before.clear_ops,
        0,
        "no clear was recorded"
    );
    assert_eq!(
        counters.render_passes - counters_before.render_passes,
        2,
        "one encoder per pass"
    );
    assert_eq!(
        stats.compute_encoders, 2,
        "one compute encoder per dispatch"
    );
    assert_eq!(stats.render_encoders, 2, "one render encoder per pass");
    assert_eq!(
        transport.abi_refusal_count() - refusals_before,
        0,
        "no root argument was refused"
    );
    assert_eq!(
        victory_metal::macos::device::root_argument_refusals(),
        root_refusals_before,
        "no root argument reached the other domain's encoder"
    );

    // --- Exact graphics output --------------------------------------------
    let pixels = transport
        .read_render_target_rgba8(&target)
        .expect("the colour target reads back");
    assert_eq!(pixels.len(), PIXELS, "readback size");
    for (index, pixel) in pixels.iter().enumerate() {
        assert_eq!(
            *pixel, DOMAIN_PIXEL,
            "pixel {index}: the graphics root constant recorded before the dispatch was applied"
        );
    }

    // --- Exact compute output ---------------------------------------------
    let words = value_page.words();
    assert_eq!(words[0], DOMAIN_TABLE_WORD, "the table word is untouched");
    assert!(
        words[1..WORDS].iter().all(|word| *word == 0),
        "the dispatch wrote only its binding window"
    );
    for index in 0..WORDS {
        assert_eq!(
            words[WORDS + index],
            index as u32 + DOMAIN_BIAS,
            "dispatch word {index}: the compute root constant recorded before the pass was applied"
        );
    }
    assert!(
        words[2 * WORDS..].iter().all(|word| *word == 0),
        "the dispatch wrote past its binding window"
    );

    eprintln!(
        "root domain proof: dispatches={} draws_indexed={} compute_encoders={} \
         render_encoders={} pixels={PIXELS} biased_words={WORDS}",
        counters.dispatches - counters_before.dispatches,
        counters.draws_indexed - counters_before.draws_indexed,
        stats.compute_encoders,
        stats.render_encoders
    );
}
