//! Hardware proof that the draw probe publishes trustworthy numbers.
//!
//! Boot #50 exposed two independent probe defects that made every published
//! number ambiguous:
//!
//! 1. The visibility counter was armed on the first *sampled* drawn pass and
//!    the one allowed probe was spent even when that pass encoded no
//!    `DrawIndexed`, so `visibility_draws` stayed `0` and `0` samples meant
//!    nothing.
//! 2. The decoded vertex extent guessed a component width (`f32`/`half`),
//!    ignored the wire binding's stride and read `uchar_norm4` colours as four
//!    floats, publishing extents like `-2.29e38`.
//!
//! This proof drives the production encoder path (`submit_v3_with_stats` with
//! `VICTORY_METAL_DRAW_TRACE=1`) with one pass that encodes two indexed draws
//! over a synthetic 16-byte-stride stream (`float3` position + `uchar_norm4`
//! colour):
//!
//! 1. the counter arms: `visibility_draws == 2`, the covering draw reports a
//!    non-zero count and the off-screen draw reports exactly `0`;
//! 2. the decoded extent is finite and equals a CPU-computed min/max of the
//!    same stream, not a constant;
//! 3. a deliberately mismatched descriptor (slot stride 24 against the wire's
//!    16) publishes `stride_mismatch = true` with `decoded = 0` and no extent,
//!    instead of mixing the two strides.
//!
//! Cycle 28D adds the arming proof: one counter buffer per submission counts
//! every draw of every pass, indexed or not, at that draw's own offset. The
//! multi-pass test publishes four independent rows for one submission, the
//! two-submission test shows no aliasing, a vertexless `Draw` arms, and a
//! drawless submission reads nothing back.
//!
//! The per-draw numbers live in the producer ledgers
//! [`victory_metal::macos::device::draw_visibility`] and
//! [`victory_metal::macos::device::vertex_decode`]; the pipeline aggregate is
//! also asserted through the shared `draw_probe` contract. Run with:
//! ```text
//! export PATH="/opt/homebrew/opt/rustup/bin:$PATH";
//! cargo test --locked -p victory-metal --target aarch64-apple-darwin \
//!   --test draw_probe_truth_gpu -- --test-threads=1 --nocapture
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
use victory_metal::macos::device::{
    self, DirectMetalTransport, PipelineAbi, ProbeDrawVisibility, ProbeVertexDecode,
};
use victory_metal::macos::draw_probe;
use victory_metal::macos::registry::{PipelineStage, PipelineState, TextureFormat};
use victory_metal::macos::render::PixelFormat;
use victory_metal::macos::trace;
use victory_metal::macos::vertex_layout::{
    VertexAttribute, VertexFormat, VertexLayout, VertexSlot, VertexStepFunction,
};
use victory_metal::wire::{ListIdentity, ReplyStatus};
use victory_metal::wire_v3::{
    BeginRenderPass, ColorAttachment, CommandV3, DrawIndexedState, DrawState, IndexBufferBinding,
    IndexFormat, LoadOp, PipelineRef, PrimitiveTopology, ScissorRect, StoreOp, SubmissionV3,
    VertexBuffer, VertexBufferSet, Viewport,
};

/// Attachment edge in texels. One sample per pixel is enough to separate a
/// covering triangle from an off-screen one.
const EDGE: u32 = 64;

/// Allocation identity/generation of the colour attachment.
const ALLOC_COLOUR: u64 = 1;
/// Allocation identity/generation of the vertex/index page.
const ALLOC_STREAM: u64 = 10;

/// Byte offset of the first index inside the shared stream page.
const INDEX_OFFSET: usize = 1024;
/// Wire stride of the synthetic interleaved stream.
const WIRE_STRIDE: u32 = 16;
/// Slot stride of the deliberately mismatched descriptor.
const MISMATCH_STRIDE: u32 = 24;
/// Vertices in the stream: two disjoint triangles.
const VERTICES: usize = 6;
/// Indices in the stream: two three-vertex draws.
const INDICES: usize = 6;

const HANDLE_CORRECT: u64 = 0x7A00;
const HANDLE_MISMATCH: u64 = 0x7A01;
/// A pipeline whose vertex function synthesizes its triangle from
/// `[[vertex_id]]`, so a draw can be encoded with no vertex buffer bound.
const HANDLE_VERTEXLESS: u64 = 0x7A02;

/// `float3` clip-space position + `uchar_norm4` colour, one fragment output.
const PROBE_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct VIn {
    float3 position [[attribute(0)]];
    float4 color [[attribute(1)]];
};

struct VOut {
    float4 position [[position]];
    float4 color;
};

vertex VOut probe_vertex(VIn in [[stage_in]]) {
    VOut out;
    out.position = float4(in.position, 1.0);
    out.color = in.color;
    return out;
}

// No vertex buffer and no attributes: the clip-space triangle comes from
// `vertex_id`, which is what Boot #53's vertexless draws look like.
vertex VOut probe_vertexless(uint vertex_id [[vertex_id]]) {
    float2 positions[3] = { float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0) };
    VOut out;
    out.position = float4(positions[vertex_id], 0.0, 1.0);
    out.color = float4(1.0);
    return out;
}

fragment float4 probe_fragment(VOut in [[stage_in]]) {
    return in.color;
}
"#;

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
        .arg("-c")
        .arg(&source)
        .arg("-o")
        .arg(&air)
        .output()
        .expect("spawn metal");
    assert!(
        compiled.status.success(),
        "metal -c failed: {}",
        String::from_utf8_lossy(&compiled.stderr)
    );
    let linked = Command::new(metallib)
        .arg(&air)
        .arg("-o")
        .arg(&library)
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

/// The six positions the synthetic stream carries.
const POSITIONS: [[f32; 3]; VERTICES] = [
    // Draw 1: the fullscreen triangle `(-1,-1) (3,-1) (-1,3)`.
    [-1.0, -1.0, 0.0],
    [3.0, -1.0, 0.0],
    [-1.0, 3.0, 0.0],
    // Draw 2: the same triangle shifted off the clip volume.
    [10.0, 10.0, 0.0],
    [12.0, 10.0, 0.0],
    [10.0, 12.0, 0.0],
];

/// `float3` position + `uchar_norm4` colour at the declared 16-byte stride.
fn synthetic_stream() -> Vec<u8> {
    let mut bytes = Vec::with_capacity(VERTICES * WIRE_STRIDE as usize);
    for (vertex, position) in POSITIONS.iter().enumerate() {
        for value in position {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        // Alternating red/green so a wrong format would publish obvious
        // nonsense rather than a plausible-looking extent.
        let colour = if vertex % 2 == 0 {
            [255u8, 0, 0, 255]
        } else {
            [0, 255, 0, 255]
        };
        bytes.extend_from_slice(&colour);
    }
    bytes
}

/// Index pairs for the two draws: `[0,1,2]` and `[3,4,5]`.
fn synthetic_indices() -> Vec<u8> {
    let mut bytes = Vec::with_capacity(INDICES * 2);
    for index in 0..INDICES as u16 {
        bytes.extend_from_slice(&index.to_le_bytes());
    }
    bytes
}

/// CPU expectation over the same vertices the probe decodes.
fn cpu_extent(indices: &[u16]) -> ([f32; 3], [f32; 3]) {
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    for index in indices {
        let position = POSITIONS[usize::from(*index)];
        for axis in 0..3 {
            min[axis] = min[axis].min(position[axis]);
            max[axis] = max[axis].max(position[axis]);
        }
    }
    (min, max)
}

/// The layout the synthetic stream declares: `float3` at 0, `uchar_norm4` at
/// 12, one per-vertex slot at `stride`.
fn stream_layout(stride: u32) -> VertexLayout {
    VertexLayout::from_attributes_and_slots(
        vec![
            VertexAttribute {
                index: 0,
                format: VertexFormat::with_components(VertexFormat::FLOAT, 3).expect("float3"),
                offset: 0,
                buffer_index: 0,
                stride,
            },
            VertexAttribute {
                index: 1,
                format: VertexFormat::with_components(VertexFormat::UNORM8, 4).expect("unorm8x4"),
                offset: 12,
                buffer_index: 0,
                stride,
            },
        ],
        vec![VertexSlot {
            buffer_index: 0,
            stride,
            step_function: VertexStepFunction::PerVertex,
            step_rate: 1,
        }],
    )
    .expect("the synthetic descriptor is valid")
}

/// Registers one content-hashed pipeline carrying `layout`.
fn register_pipeline(
    transport: &DirectMetalTransport,
    library: &[u8],
    handle: u64,
    layout: VertexLayout,
) {
    register_pipeline_entry(transport, library, handle, "probe_vertex", Some(layout));
}

/// Registers one content-hashed pipeline with `vertex_entry` and an optional
/// vertex descriptor; `None` is a vertex function that reads no attribute.
fn register_pipeline_entry(
    transport: &DirectMetalTransport,
    library: &[u8],
    handle: u64,
    vertex_entry: &str,
    layout: Option<VertexLayout>,
) {
    let state = PipelineState {
        color_formats: vec![TextureFormat::Rgba8Unorm],
        depth_format: None,
        fragment_entry: Some("probe_fragment".to_string()),
        vertex_layout: layout,
        ..PipelineState::default()
    }
    .encode(PipelineStage::Graphics);
    transport
        .register_content_hashed_graphics_pipeline(
            handle,
            library,
            vertex_entry,
            &state,
            PipelineAbi::default(),
        )
        .expect("the probe pipeline registers");
}

fn list(list_id: u64) -> ListIdentity {
    ListIdentity {
        list_id,
        list_generation: 1,
    }
}

/// One pass that clears, binds the stream and encodes two indexed draws. The
/// scissor is the full attachment, so the covering draw passes one sample per
/// texel and the off-screen draw passes none.
fn two_draw_commands(handle: u64) -> Vec<CommandV3> {
    indexed_pass_commands(handle, EDGE)
}

/// One pass whose two indexed draws are confined to a `scissor`-sized corner.
fn indexed_pass_commands(handle: u64, scissor: u32) -> Vec<CommandV3> {
    indexed_pass_with(handle, scissor, &[0, 3])
}

/// One pass whose indexed draws start at `starts`, confined to a `scissor`
/// square. An empty `starts` encodes the pass with no draw.
fn indexed_pass_with(handle: u64, scissor: u32, starts: &[u32]) -> Vec<CommandV3> {
    let mut commands = vec![
        CommandV3::BeginRenderPass(BeginRenderPass {
            colors: vec![ColorAttachment {
                view_format: 0,
                allocation_id: ALLOC_COLOUR,
                generation: 1,
                mip_level: 0,
                slice: 0,
                load: LoadOp::Clear,
                store: StoreOp::Store,
                clear_color: [0.0, 0.0, 0.0, 0.0],
            }],
            depth_stencil: None,
        }),
        CommandV3::SetGraphicsPipeline(PipelineRef {
            pipeline_id: handle,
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
            width: scissor,
            height: scissor,
        }),
        CommandV3::SetPrimitiveTopology(PrimitiveTopology::TriangleList),
        CommandV3::SetVertexBuffers(VertexBufferSet {
            start_slot: 0,
            buffers: vec![VertexBuffer {
                allocation_id: ALLOC_STREAM,
                generation: 1,
                offset: 0,
                stride: WIRE_STRIDE,
                length: (VERTICES * WIRE_STRIDE as usize) as u64,
            }],
        }),
        CommandV3::SetIndexBuffer(IndexBufferBinding {
            allocation_id: ALLOC_STREAM,
            generation: 1,
            offset: INDEX_OFFSET as u64,
            length: (INDICES * 2) as u64,
            format: IndexFormat::Uint16,
        }),
    ];
    for start in starts {
        commands.push(CommandV3::DrawIndexed(DrawIndexedState {
            index_count: 3,
            instance_count: 1,
            start_index: *start,
            base_vertex: 0,
            start_instance: 0,
        }));
    }
    commands.push(CommandV3::EndRenderPass);
    commands
}

/// One pass that clears and encodes a single non-indexed draw with no vertex
/// buffer bound: the pipeline builds its triangle from `vertex_id`. Boot #50
/// sampled a pass shaped like this one, and Boot #53 left such draws unmeasured.
fn draw_only_commands(handle: u64) -> Vec<CommandV3> {
    vec![
        CommandV3::BeginRenderPass(BeginRenderPass {
            colors: vec![ColorAttachment {
                view_format: 0,
                allocation_id: ALLOC_COLOUR,
                generation: 1,
                mip_level: 0,
                slice: 0,
                load: LoadOp::Clear,
                store: StoreOp::Store,
                clear_color: [0.0, 0.0, 0.0, 0.0],
            }],
            depth_stencil: None,
        }),
        CommandV3::SetGraphicsPipeline(PipelineRef {
            pipeline_id: handle,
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
        CommandV3::Draw(DrawState {
            vertex_count: 3,
            instance_count: 1,
            start_vertex: 0,
            start_instance: 0,
        }),
        CommandV3::EndRenderPass,
    ]
}

/// One pass that clears and encodes no draw at all.
fn no_draw_commands(handle: u64) -> Vec<CommandV3> {
    vec![
        CommandV3::BeginRenderPass(BeginRenderPass {
            colors: vec![ColorAttachment {
                view_format: 0,
                allocation_id: ALLOC_COLOUR,
                generation: 1,
                mip_level: 0,
                slice: 0,
                load: LoadOp::Clear,
                store: StoreOp::Store,
                clear_color: [0.0, 0.0, 0.0, 0.0],
            }],
            depth_stencil: None,
        }),
        CommandV3::SetGraphicsPipeline(PipelineRef {
            pipeline_id: handle,
        }),
        CommandV3::EndRenderPass,
    ]
}

/// One pass with a single indexed draw, for the mismatch case.
fn one_draw_commands(handle: u64, start_index: u32) -> Vec<CommandV3> {
    let mut commands = two_draw_commands(handle);
    commands.retain(|command| !matches!(command, CommandV3::DrawIndexed(_)));
    commands.insert(
        commands.len() - 1,
        CommandV3::DrawIndexed(DrawIndexedState {
            index_count: 3,
            instance_count: 1,
            start_index,
            base_vertex: 0,
            start_instance: 0,
        }),
    );
    commands
}

fn submit(
    transport: &DirectMetalTransport,
    allocations: &HashMap<(u64, u32), VmBufferId>,
    sequence: u32,
    list_id: u64,
    commands: Vec<CommandV3>,
) {
    let (reply, _) = transport
        .submit_v3_with_stats(
            &SubmissionV3 {
                sequence,
                list: Some(list(list_id)),
                commands,
            },
            allocations,
        )
        .expect("the probe submission executes");
    assert_eq!(reply.status, ReplyStatus::Ok, "submission {sequence}");
    transport.wait_for_gpu().expect("the probe submission completes");
}

/// Arms the tracer, opens the device, and registers the stream page.
fn open_armed() -> Option<(DirectMetalTransport, VmBufferId, VmBufferId)> {
    // SAFETY: this test binary runs one test at a time; the flag is read once.
    unsafe {
        std::env::set_var(trace::DRAW_TRACE_ENV, "1");
    }
    trace::reset();
    let transport = match DirectMetalTransport::new() {
        Ok(transport) => transport,
        Err(error) => {
            eprintln!("PARTIAL: no Metal device ({error}); proof skipped");
            return None;
        }
    };
    let target = transport
        .create_render_target_2d(EDGE, EDGE, PixelFormat::Rgba8Unorm)
        .expect("colour target");
    let colour = transport
        .register_render_target(&target)
        .expect("colour target registers");
    let colour = VmBufferId(colour.0);
    let mut page = HostPage::new(16 * 1024);
    page.write(0, &synthetic_stream());
    page.write(INDEX_OFFSET, &synthetic_indices());
    // SAFETY: the page is 16 KiB aligned and outlives every submission.
    let stream = unsafe { transport.register_zerocopy(page.raw(), 16 * 1024) }
        .expect("stream page registers");
    // The page is owned by this function; leak it past the returned handle so
    // the zero-copy buffer stays valid for the transport's lifetime.
    std::mem::forget(page);
    Some((transport, colour, stream))
}

fn assert_extent(actual: [f32; 3], expected: [f32; 3], label: &str) {
    for axis in 0..3 {
        assert!(
            actual[axis].is_finite(),
            "{label}: axis {axis} is not finite: {actual:?}"
        );
        assert!(
            (actual[axis] - expected[axis]).abs() < 1.0e-6,
            "{label}: axis {axis} is {} but the stream holds {}",
            actual[axis],
            expected[axis]
        );
    }
}

#[test]
fn the_probe_arms_per_indexed_draw_and_decodes_by_declared_format() {
    let dir = TempDir::new("draw-probe-truth");
    let Some(library) = compile_metallib(dir.path(), "draw_probe_truth", PROBE_MSL) else {
        eprintln!("PARTIAL: Apple Metal toolchain (metal/metallib) not found; proof skipped");
        return;
    };
    let Some((transport, colour, stream)) = open_armed() else {
        return;
    };
    let mut allocations = HashMap::new();
    allocations.insert((ALLOC_COLOUR, 1), colour);
    allocations.insert((ALLOC_STREAM, 1), stream);

    draw_probe::reset();
    device::reset_draw_visibility();
    device::reset_vertex_decode();
    register_pipeline(
        &transport,
        &library,
        HANDLE_CORRECT,
        stream_layout(WIRE_STRIDE),
    );
    // Both pipelines are registered before the submission: a translation that
    // starts after a submission has completed stalls the converter pool, which
    // is a separate finding (ADR-100) and must not decide this proof.
    register_pipeline(
        &transport,
        &library,
        HANDLE_MISMATCH,
        stream_layout(MISMATCH_STRIDE),
    );
    let mut commands = two_draw_commands(HANDLE_CORRECT);
    commands.extend(one_draw_commands(HANDLE_MISMATCH, 0));
    submit(&transport, &allocations, 501, 81, commands);

    // 1. The counter armed on the pass that actually encodes indexed draws.
    let row = draw_probe::pipeline(HANDLE_CORRECT).expect("the probe row exists");
    assert_eq!(row.visibility_draws, 2, "two indexed draws were armed");
    assert!(
        row.visibility_samples_passed > 0,
        "the counter reported samples: {row:?}"
    );

    // 2. Per draw: the covering triangle passes, the off-screen one does not,
    //    and the following pass's own draw is measured too — the counter is
    //    armed per draw in every pass, not rotated onto one pass per submission.
    let per_draw: Vec<ProbeDrawVisibility> = device::draw_visibility();
    assert_eq!(per_draw.len(), 3, "one count per armed draw: {per_draw:?}");
    assert_eq!(per_draw[0].pipeline_id, HANDLE_CORRECT);
    assert!(
        per_draw[0].samples_passed > 0,
        "the covering draw passes samples: {per_draw:?}"
    );
    assert_eq!(
        per_draw[1].samples_passed, 0,
        "the off-screen draw passes none: {per_draw:?}"
    );
    assert_eq!(per_draw[2].pipeline_id, HANDLE_MISMATCH);
    let mismatch_draws = draw_probe::pipeline(HANDLE_MISMATCH)
        .expect("the mismatch row exists")
        .visibility_draws;
    assert_eq!(
        mismatch_draws, 1,
        "the second pass's own draw is armed: {per_draw:?}"
    );

    // 3. The decoded extent is the stream's real extent, not a constant.
    let bounds = row.vertex_bounds.expect("the pipeline published an extent");
    assert_eq!(bounds.vertices, VERTICES as u32, "every referenced vertex");
    let all: Vec<u16> = (0..INDICES as u16).collect();
    let (min, max) = cpu_extent(&all);
    assert_extent(bounds.min, min, "merged minimum");
    assert_extent(bounds.max, max, "merged maximum");

    // The producer report for the last draw carries one stride and no flag.
    let decode: ProbeVertexDecode =
        device::vertex_decode(HANDLE_CORRECT).expect("a decode report exists");
    assert!(!decode.stride_mismatch, "16 == 16 is not a mismatch: {decode:?}");
    assert_eq!(decode.declared_stride, WIRE_STRIDE);
    assert_eq!(decode.wire_stride, WIRE_STRIDE);
    let second: Vec<u16> = vec![3, 4, 5];
    let (second_min, second_max) = cpu_extent(&second);
    assert_extent(decode.min, second_min, "last draw minimum");
    assert_extent(decode.max, second_max, "last draw maximum");
    assert_eq!(decode.reason, device::VERTEX_DECODE_OK);
    assert!(
        decode
            .attributes
            .iter()
            .any(|attribute| attribute.format == "float3"
                && attribute.reason == device::VERTEX_DECODE_OK),
        "the float3 position decoded: {decode:?}"
    );
    assert!(
        decode
            .attributes
            .iter()
            .any(|attribute| attribute.format == "uchar_norm4"
                && attribute.reason == device::VERTEX_DECODE_OK),
        "the uchar_norm4 colour decoded by its own format: {decode:?}"
    );

    // 4. A descriptor whose slot stride contradicts the wire binding publishes
    //    the mismatch and no extent, rather than a fabricated one. The mismatch
    //    pass travelled in the same submission, so no second translation and no
    //    second submission is involved.
    let mismatch = device::vertex_decode(HANDLE_MISMATCH).expect("a mismatch report exists");
    assert!(
        mismatch.stride_mismatch,
        "24 against 16 is a mismatch: {mismatch:?}"
    );
    assert_eq!(mismatch.decoded, 0, "no extent is fabricated: {mismatch:?}");
    assert_eq!(
        mismatch.reason,
        device::VERTEX_DECODE_STRIDE_MISMATCH,
        "{mismatch:?}"
    );
    let mismatch_row = draw_probe::pipeline(HANDLE_MISMATCH).expect("the row exists");
    assert!(
        mismatch_row.vertex_bounds.is_none(),
        "a mismatched descriptor publishes no extent: {mismatch_row:?}"
    );

    eprintln!(
        "draw probe truth on {}: visibility_draws=2 per_draw=[{},0] \
         decoded_min={:?} decoded_max={:?} stride_mismatch={} decoded={}",
        transport
            .device_info()
            .map_or_else(|_| "Metal device".to_string(), |info| info.name_str()),
        per_draw[0].samples_passed,
        bounds.min,
        bounds.max,
        mismatch.stride_mismatch,
        mismatch.decoded
    );
}

/// Cycle 28D: one counter buffer serves every draw of every pass of a
/// submission, so the per-draw rows must cover a multi-pass submission, two
/// submissions back to back, a non-indexed draw-only submission, and nothing at
/// all for a submission that encodes no draw.
///
/// The multi-pass submission's two passes draw the same two triangles under
/// different scissors. A rotation that measured only one pass would publish two
/// rows, or the same pair twice; the only way to see four rows
/// `[4096, 0, 1024, 0]` is both passes arming each of their draws.
#[test]
fn per_draw_counters_cover_every_pass_and_submission() {
    let dir = TempDir::new("draw-probe-per-draw");
    let Some(library) = compile_metallib(dir.path(), "draw_probe_truth", PROBE_MSL) else {
        eprintln!("PARTIAL: Apple Metal toolchain (metal/metallib) not found; proof skipped");
        return;
    };
    let Some((transport, colour, stream)) = open_armed() else {
        return;
    };
    let mut allocations = HashMap::new();
    allocations.insert((ALLOC_COLOUR, 1), colour);
    allocations.insert((ALLOC_STREAM, 1), stream);

    draw_probe::reset();
    device::reset_draw_visibility();
    device::reset_vertex_decode();
    device::reset_visibility_draws_omitted();
    register_pipeline(
        &transport,
        &library,
        HANDLE_CORRECT,
        stream_layout(WIRE_STRIDE),
    );
    register_pipeline_entry(
        &transport,
        &library,
        HANDLE_VERTEXLESS,
        "probe_vertexless",
        None,
    );

    let full = u64::from(EDGE) * u64::from(EDGE);
    let quarter = u64::from(EDGE / 2) * u64::from(EDGE / 2);

    // 1. A non-indexed, vertexless `Draw` arms its own slot. Boot #53's
    //    vertexless draws published no sample because only an indexed op armed.
    submit(
        &transport,
        &allocations,
        601,
        91,
        draw_only_commands(HANDLE_VERTEXLESS),
    );
    let rows = device::draw_visibility();
    assert_eq!(rows.len(), 1, "the draw-only pass armed one slot: {rows:?}");
    assert_eq!(rows[0].pipeline_id, HANDLE_VERTEXLESS);
    assert_eq!(
        rows[0].samples_passed, full,
        "the vertexless full-screen triangle covers every texel: {rows:?}"
    );
    let nonindexed = 1u64;

    // 2. One submission with two drawing passes, two indexed draws each. The
    //    second pass is scissored to a quarter of the target, so its counts
    //    cannot be the first pass's counts read twice.
    let mut commands = indexed_pass_commands(HANDLE_CORRECT, EDGE);
    commands.extend(indexed_pass_commands(HANDLE_CORRECT, EDGE / 2));
    submit(&transport, &allocations, 602, 92, commands);
    let per_draw = device::draw_visibility();
    assert_eq!(
        per_draw.len(),
        5,
        "one count per draw of every pass: {per_draw:?}"
    );
    let multi: Vec<u64> = per_draw[1..5]
        .iter()
        .map(|row| row.samples_passed)
        .collect();
    assert_eq!(
        multi,
        vec![full, 0, quarter, 0],
        "both passes, each draw's own coverage: {per_draw:?}"
    );
    assert!(
        per_draw[1..5]
            .iter()
            .all(|row| row.pipeline_id == HANDLE_CORRECT),
        "{per_draw:?}"
    );

    // 3. Two submissions back to back: each pays its own counter, so neither
    //    overwrites the other's rows.
    submit(
        &transport,
        &allocations,
        603,
        93,
        two_draw_commands(HANDLE_CORRECT),
    );
    submit(
        &transport,
        &allocations,
        604,
        94,
        two_draw_commands(HANDLE_CORRECT),
    );
    let per_draw = device::draw_visibility();
    assert_eq!(per_draw.len(), 9, "two more pairs of rows: {per_draw:?}");
    let back_to_back: Vec<u64> = per_draw[5..9]
        .iter()
        .map(|row| row.samples_passed)
        .collect();
    assert_eq!(
        back_to_back,
        vec![full, 0, full, 0],
        "both submissions measured, no aliasing: {per_draw:?}"
    );
    let row = draw_probe::pipeline(HANDLE_CORRECT).expect("the probe row exists");
    assert_eq!(
        row.visibility_draws, 8,
        "four draws from the two-pass submission and four from the two later ones: {row:?}"
    );

    // 4. A submission with no draw arms no slot, publishes no row and performs
    //    no readback.
    let rows_before = device::draw_visibility().len();
    let draws_before = draw_probe::pipeline(HANDLE_CORRECT)
        .expect("the probe row exists")
        .visibility_draws;
    submit(
        &transport,
        &allocations,
        605,
        95,
        no_draw_commands(HANDLE_CORRECT),
    );
    assert_eq!(
        device::draw_visibility().len(),
        rows_before,
        "a drawless submission publishes no per-draw row"
    );
    let row = draw_probe::pipeline(HANDLE_CORRECT).expect("the probe row exists");
    assert_eq!(
        row.visibility_draws, draws_before,
        "a drawless submission arms no counter: {row:?}"
    );

    let omitted = device::visibility_draws_omitted();
    assert_eq!(omitted, 0, "every draw fit the submission's window");
    eprintln!(
        "per-draw visibility: rows={} pass_draws=[2,2] nonindexed={} omitted={omitted}",
        per_draw.len(),
        nonindexed
    );
}

/// The per-submission window is bounded: a pass with more draws than slots arms
/// the first [`device::VISIBILITY_SLOTS_PER_SUBMISSION`] and counts the rest as
/// omitted, so a long submission can neither grow the counter without a bound
/// nor publish one draw's count under another draw's slot.
#[test]
fn the_submission_window_counts_draws_it_cannot_arm() {
    const DRAWS: usize = 300;
    let dir = TempDir::new("draw-probe-window");
    let Some(library) = compile_metallib(dir.path(), "draw_probe_truth", PROBE_MSL) else {
        eprintln!("PARTIAL: Apple Metal toolchain (metal/metallib) not found; proof skipped");
        return;
    };
    let Some((transport, colour, stream)) = open_armed() else {
        return;
    };
    let mut allocations = HashMap::new();
    allocations.insert((ALLOC_COLOUR, 1), colour);
    allocations.insert((ALLOC_STREAM, 1), stream);

    draw_probe::reset();
    device::reset_draw_visibility();
    device::reset_vertex_decode();
    device::reset_visibility_draws_omitted();
    register_pipeline(
        &transport,
        &library,
        HANDLE_CORRECT,
        stream_layout(WIRE_STRIDE),
    );
    let starts = vec![0u32; DRAWS];
    submit(
        &transport,
        &allocations,
        606,
        96,
        indexed_pass_with(HANDLE_CORRECT, EDGE, &starts),
    );

    let rows = device::draw_visibility();
    assert_eq!(
        rows.len(),
        device::VISIBILITY_SLOTS_PER_SUBMISSION,
        "one row per armed draw, no more"
    );
    assert!(
        rows.iter()
            .all(|row| row.samples_passed == u64::from(EDGE) * u64::from(EDGE)),
        "every armed draw keeps its own coverage"
    );
    let omitted = device::visibility_draws_omitted();
    assert_eq!(
        omitted,
        (DRAWS - device::VISIBILITY_SLOTS_PER_SUBMISSION) as u64,
        "draws past the window are counted, not silently dropped"
    );
    let row = draw_probe::pipeline(HANDLE_CORRECT).expect("the probe row exists");
    assert_eq!(
        row.visibility_draws,
        device::VISIBILITY_SLOTS_PER_SUBMISSION as u64,
        "the pipeline aggregate counts only the armed draws: {row:?}"
    );
    eprintln!(
        "visibility window on {}: armed={} omitted={omitted} of {DRAWS} draws",
        transport
            .device_info()
            .map_or_else(|_| "Metal device".to_string(), |info| info.name_str()),
        rows.len()
    );
}
