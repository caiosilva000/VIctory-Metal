//! Cycle 30 hardware proof: the vertex stage's own `buffer(2)` words are what
//! the probe says they are, and zero words really do collapse the draw.
//!
//! The producer now publishes, per pipeline, a bounded word census of the
//! top-level argument buffer the vertex stage sets (`argbuf_total_bytes`,
//! `argbuf_nonzero_u32_words`, `argbuf_nonzero_u64_words`, the first/last
//! non-zero offsets, the bound/unbound slot word split, the descriptor-pointer
//! flag and the stage's `useResource` view counts). A census is only evidence if
//! its two extreme answers are observable on hardware, so this file draws the
//! same hand-written MSL vertex program twice:
//!
//! 1. **Non-zero words.** The program reads `args[0]` out of `buffer(2)` — the
//!    inline root-constants block the host reflects at offset 0 — and scales a
//!    full-screen triangle by it. With `1.0` bound the triangle covers every
//!    pixel, the exact `RGBA8` bytes land, the hardware visibility counter
//!    reports one sample per pixel, and the published census must report a
//!    non-zero word at offset 0 with a non-zero total byte length.
//! 2. **All-zero words.** The same pipeline shape registered under its own
//!    handle, drawn with no root constants at all: the host still sets the
//!    stage's zero-filled `buffer(2)`, the program multiplies the corners by
//!    `0.0`, the triangle collapses, and the counter reports `0` samples with
//!    every pixel still at the clear colour. The published census for that
//!    handle must report `argbuf_nonzero_u32_words = 0` with a non-zero total
//!    byte length, i.e. "the stage set a buffer and every word was zero".
//!
//! Together those two say the census is neither vacuous (it sees non-zero words)
//! nor blind (it sees an all-zero buffer), which is the question Cycle 29 left
//! open for the five drawing pipelines.
//!
//! Both cases use the exact shape `p1` draws: three vertices, one instance,
//! `vertex_count = 3`, no vertex buffer bound, clip position from
//! `[[vertex_id]]` only.
//!
//! No title asset, binary name or path appears here. The test does **not** take
//! `/tmp/victory-gpu.lock` itself: like every other suite in this tree it is run
//! under `.swarm/bin/gpu-lock`, and taking the same lock from inside would
//! deadlock against the outer holder (ADR-089).
//!
//! ```text
//! export PATH="/opt/homebrew/opt/rustup/bin:$PATH";
//! /Users/ismadev/developer/compatibility/.swarm/bin/gpu-lock \
//!   --lock /tmp/victory-gpu.lock --wait 2400 -- \
//!   cargo test --locked -p victory-metal --target aarch64-apple-darwin \
//!   --test vertex_argbuf_probe_gpu -- --test-threads=1 --nocapture
//! ```

#![cfg(target_os = "macos")]

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use victory_metal::MetalTransport;
use victory_metal::macos::bindings::{
    ReflectedStage, RootParameterKind, RootParameterSpec, RootSignatureLayout,
};
use victory_metal::macos::device::{DirectMetalTransport, PipelineAbi};
use victory_metal::macos::draw_probe;
use victory_metal::macos::registry::{PipelineStage, PipelineState, TextureFormat};
use victory_metal::macos::render::PixelFormat;
use victory_metal::macos::trace;
use victory_metal::wire::ReplyStatus;
use victory_metal::wire_v3::{
    BeginRenderPass, ColorAttachment, CommandV3, DrawState, LoadOp, PipelineRef, PrimitiveTopology,
    RootConstantsV3, ScissorRect, StoreOp, SubmissionV3, Viewport,
};

/// Attachment edge in texels. Coverage is the measurement, not extent.
const EDGE: u32 = 8;
/// Pixels in one attachment.
const PIXELS: usize = (EDGE * EDGE) as usize;

/// Handles for the two cases: same program and shape, separate probe rows.
const HANDLE_NONZERO: u64 = 0xB101;
const HANDLE_ZERO: u64 = 0xB102;

/// Wire allocation identity of the colour attachment.
const ALLOC_TARGET: u64 = 1;

/// Exact fragment bytes of `(1.0, 0.25, 0.75, 1.0)`: no component lands on a
/// unorm8 rounding tie, so the value is exact.
const EXACT_PIXEL: [u8; 4] = [255, 64, 191, 255];
/// The pass clear colour `0,0,0,0`.
const CLEAR: [u8; 4] = [0, 0, 0, 0];

/// The one MSL program both cases share.
///
/// `buffer(2)` is the host's top-level argument buffer. The vertex stage's
/// reflected parameters live inline in it, so the inline root-constants block
/// the wire writes is `args[0]`: `x` scales the full-screen triangle's corners.
/// With `x = 1` the triangle covers the whole target; with every word zero the
/// three corners coincide at the origin and no fragment can be rasterized.
const ARGBUF_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct ArgBufOut {
    float4 position [[position]];
    float4 colour;
};

vertex ArgBufOut argbuf_vertex(uint vid [[vertex_id]],
                               constant float4 *args [[buffer(2)]]) {
    float4 scale = args[0];
    float2 corner = float2(vid == 1u ? 3.0 : -1.0, vid == 2u ? 3.0 : -1.0);
    ArgBufOut out;
    out.position = float4(corner * scale.x, 0.0, 1.0);
    out.colour = float4(1.0, 0.25, 0.75, 1.0);
    return out;
}

fragment float4 argbuf_fragment(ArgBufOut in [[stage_in]]) {
    return in.colour;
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

/// Compiles [`ARGBUF_MSL`] into a real `.metallib`, or `None` without Xcode
/// command-line tools.
fn compile_metallib(dir: &Path, stem: &str) -> Option<Vec<u8>> {
    let metal = tool_path("metal")?;
    let metallib = tool_path("metallib")?;
    let source = dir.join(format!("{stem}.metal"));
    let air = dir.join(format!("{stem}.air"));
    let library = dir.join(format!("{stem}.metallib"));
    fs::write(&source, ARGBUF_MSL).expect("write MSL source");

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

/// The vertex stage's reflected shape: one 16-byte inline root-constants block
/// at `(space 0, register 0)`, which lands at argument offset 0 of `buffer(2)`.
fn vertex_constants_layout() -> RootSignatureLayout {
    RootSignatureLayout::from_parameters(
        ReflectedStage::Vertex,
        &[RootParameterSpec {
            kind: RootParameterKind::Constants,
            size: 16,
            register: 0,
            space: 0,
        }],
    )
    .expect("one vertex constants parameter")
}

fn register_pipeline(transport: &DirectMetalTransport, library: &[u8], handle: u64) {
    let state = PipelineState {
        color_formats: vec![TextureFormat::Rgba8Unorm],
        depth_format: None,
        fragment_entry: Some("argbuf_fragment".to_string()),
        // `p1`'s shape: no vertex descriptor, the position comes from
        // `[[vertex_id]]` alone.
        vertex_layout: None,
        ..PipelineState::default()
    }
    .encode(PipelineStage::Graphics);
    transport
        .register_content_hashed_graphics_pipeline(
            handle,
            library,
            "argbuf_vertex",
            &state,
            PipelineAbi::graphics(Some(vertex_constants_layout()), None),
        )
        .expect("the argument-buffer pipeline registers");
}

/// One pass that clears `target`, selects `pipeline`, optionally writes the
/// vertex stage's inline root-constants block, and encodes one three-vertex
/// non-indexed draw.
fn draw_commands(
    target: u64,
    pipeline: u64,
    scale: Option<[f32; 4]>,
    topology: PrimitiveTopology,
) -> Vec<CommandV3> {
    let mut commands = vec![
        CommandV3::BeginRenderPass(BeginRenderPass {
            colors: vec![ColorAttachment {
                view_format: 0,
                allocation_id: target,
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
            pipeline_id: pipeline,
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
        CommandV3::SetPrimitiveTopology(topology),
    ];
    if let Some(scale) = scale {
        let mut bytes = Vec::with_capacity(16);
        for value in scale {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        commands.push(CommandV3::SetRootConstants(RootConstantsV3 {
            slot: 0,
            bytes,
        }));
    }
    commands.push(CommandV3::Draw(DrawState {
        vertex_count: 3,
        instance_count: 1,
        start_vertex: 0,
        start_instance: 0,
    }));
    commands.push(CommandV3::EndRenderPass);
    commands
}

/// Submits one command list and returns the armed visibility rows for it.
fn submit_one(
    transport: &DirectMetalTransport,
    allocations: &HashMap<(u64, u32), VmBufferId>,
    sequence: u32,
    commands: Vec<CommandV3>,
    label: &str,
) -> Vec<victory_metal::macos::device::ProbeDrawVisibility> {
    victory_metal::macos::device::reset_draw_visibility();
    let (reply, stats) = transport
        .submit_v3_with_stats(
            &SubmissionV3 {
                sequence,
                list: None,
                commands,
            },
            allocations,
        )
        .expect("the argument-buffer submission must execute");
    assert_eq!(reply.status, ReplyStatus::Ok, "{label}: submission status");
    assert_eq!(stats.render_encoders, 1, "{label}: render pass count");
    transport.wait_for_gpu().expect("GPU completion");
    // The completion handler publishes after it marks the fence complete, so
    // poll the ledger briefly instead of racing it.
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        let rows = victory_metal::macos::device::draw_visibility();
        if !rows.is_empty() || Instant::now() >= deadline {
            return rows;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// Enables the opt-in draw trace the probe and the visibility counter need.
fn arm_the_trace() {
    // SAFETY: this binary runs with `--test-threads=1`, so no other test reads
    // or writes the flag concurrently.
    unsafe { std::env::set_var(trace::DRAW_TRACE_ENV, "1") };
    trace::reset();
    draw_probe::reset();
    victory_metal::macos::device::reset_draw_visibility();
    victory_metal::macos::device::reset_vertex_decode();
}

use victory_metal::VmBufferId;

#[test]
fn the_vertex_argument_buffer_census_sees_nonzero_and_zero_words() {
    let started = Instant::now();
    let dir = TempDir::new("vertex-argbuf");
    let Some(library) = compile_metallib(dir.path(), "vertex_argbuf") else {
        eprintln!("PARTIAL: Apple Metal toolchain (metal/metallib) not found; proof skipped");
        return;
    };
    arm_the_trace();
    let transport = match DirectMetalTransport::new() {
        Ok(transport) => transport,
        Err(error) => {
            eprintln!("PARTIAL: no Metal device ({error}); proof skipped");
            return;
        }
    };
    let info = transport.device_info().expect("device info");
    eprintln!("stage: device {}", info.name_str());

    register_pipeline(&transport, &library, HANDLE_NONZERO);
    register_pipeline(&transport, &library, HANDLE_ZERO);

    let target = transport
        .create_render_target_2d(EDGE, EDGE, PixelFormat::Rgba8Unorm)
        .expect("colour target");
    let target_id = transport
        .register_render_target(&target)
        .expect("colour target registers");
    let mut allocations = HashMap::new();
    allocations.insert((ALLOC_TARGET, 1u32), VmBufferId(target_id.0));

    // Case 1: the vertex stage's argument buffer carries a non-zero word.
    let rows = submit_one(
        &transport,
        &allocations,
        901,
        draw_commands(
            ALLOC_TARGET,
            HANDLE_NONZERO,
            Some([1.0, 0.0, 0.0, 0.0]),
            PrimitiveTopology::TriangleList,
        ),
        "non-zero argument buffer",
    );
    assert_eq!(rows.len(), 1, "one armed draw per submission: {rows:?}");
    assert_eq!(rows[0].pipeline_id, HANDLE_NONZERO, "{rows:?}");
    assert_eq!(
        rows[0].samples_passed, PIXELS as u64,
        "the scaled full-screen triangle must pass one sample per pixel: {rows:?}"
    );
    let pixels = transport
        .read_render_target_rgba8(&target)
        .expect("non-zero readback");
    assert_eq!(pixels.len(), PIXELS);
    for (index, pixel) in pixels.iter().enumerate() {
        assert_eq!(
            *pixel, EXACT_PIXEL,
            "non-zero case: pixel {index} must carry the exact fragment bytes"
        );
    }
    let row = draw_probe::pipeline(HANDLE_NONZERO).expect("a probe row for the non-zero pipeline");
    let argbuf = row.argbuf.expect("the vertex argument buffer was observed");
    assert!(
        argbuf.total_bytes >= 16,
        "the stage sets a 16-byte reflected block: {argbuf:?}"
    );
    assert_eq!(
        argbuf.nonzero_u32_words, 1,
        "exactly the bound scale word is non-zero: {argbuf:?}"
    );
    assert_eq!(
        argbuf.first_nonzero_offset,
        Some(0),
        "the scale word is the block's first word: {argbuf:?}"
    );
    assert_eq!(
        argbuf.last_nonzero_offset,
        Some(0),
        "nothing else in the block is written: {argbuf:?}"
    );
    assert_eq!(
        argbuf.binding_words, 4,
        "the 16-byte bound block is four scanned words: {argbuf:?}"
    );
    assert_eq!(
        argbuf.zero_binding_words, 0,
        "the only declared slot was bound: {argbuf:?}"
    );
    assert!(
        !argbuf.descriptor_pointer_nonzero,
        "no pointer is bound: {argbuf:?}"
    );
    assert_eq!(row.argbuf_draws, 1);
    assert_eq!(row.draw_args_draws, 1);
    let args = row.draw_args.expect("the draw arguments were observed");
    assert_eq!(args.vertex_count, 3);
    assert_eq!(args.instance_count, 1);
    assert_eq!(args.first_vertex, 0);
    assert_eq!(args.base_instance, 0);
    assert_eq!(args.topology, "triangle_list");
    assert_eq!(args.primitive_type, "triangle");
    eprintln!(
        "argbuf verdict: nonzero case words={} scan={} nonzero_u32={} first={:?} bound_words={} zero_words={} samples={} cover={}/{}",
        argbuf.total_bytes,
        argbuf.scan_words,
        argbuf.nonzero_u32_words,
        argbuf.first_nonzero_offset,
        argbuf.binding_words,
        argbuf.zero_binding_words,
        rows[0].samples_passed,
        pixels.iter().filter(|pixel| **pixel != CLEAR).count(),
        PIXELS
    );

    // Case 2: the same shape and program, no root constants written. The host
    // still sets the stage's zero-filled argument buffer.
    let rows = submit_one(
        &transport,
        &allocations,
        902,
        draw_commands(
            ALLOC_TARGET,
            HANDLE_ZERO,
            None,
            PrimitiveTopology::TriangleList,
        ),
        "all-zero argument buffer",
    );
    assert_eq!(rows.len(), 1, "one armed draw per submission: {rows:?}");
    assert_eq!(rows[0].pipeline_id, HANDLE_ZERO, "{rows:?}");
    assert_eq!(
        rows[0].samples_passed, 0,
        "a vertex program that scales by zero cannot cover a pixel: {rows:?}"
    );
    let pixels = transport
        .read_render_target_rgba8(&target)
        .expect("zero readback");
    let covered = pixels.iter().filter(|pixel| **pixel != CLEAR).count();
    assert_eq!(covered, 0, "the collapsed triangle writes no pixel");
    let row = draw_probe::pipeline(HANDLE_ZERO).expect("a probe row for the zero pipeline");
    let argbuf = row.argbuf.expect("the vertex argument buffer was observed");
    assert!(
        argbuf.total_bytes >= 16,
        "a declared parameter is always set, so the byte length is real: {argbuf:?}"
    );
    assert_eq!(
        argbuf.nonzero_u32_words, 0,
        "every word of the zero default is zero: {argbuf:?}"
    );
    assert_eq!(argbuf.nonzero_u64_words, 0, "{argbuf:?}");
    assert_eq!(argbuf.first_nonzero_offset, None, "{argbuf:?}");
    assert_eq!(argbuf.last_nonzero_offset, None, "{argbuf:?}");
    assert_eq!(
        argbuf.binding_words, 0,
        "no slot was bound by the guest: {argbuf:?}"
    );
    assert_eq!(
        argbuf.zero_binding_words, 4,
        "the declared 16-byte slot stayed at the zero default: {argbuf:?}"
    );
    assert!(!argbuf.descriptor_pointer_nonzero, "{argbuf:?}");
    eprintln!(
        "argbuf verdict: zero case words={} scan={} nonzero_u32={} first={:?} bound_words={} zero_words={} samples={} cover={}/{}",
        argbuf.total_bytes,
        argbuf.scan_words,
        argbuf.nonzero_u32_words,
        argbuf.first_nonzero_offset,
        argbuf.binding_words,
        argbuf.zero_binding_words,
        rows[0].samples_passed,
        covered,
        PIXELS
    );

    // The published member carries both rows under their pipeline ids.
    let member = draw_probe::json_value();
    assert!(
        member.contains(&format!("\"pipeline\":{HANDLE_NONZERO}")),
        "the non-zero pipeline is published: {member}"
    );
    assert!(
        member.contains(&format!("\"pipeline\":{HANDLE_ZERO}")),
        "the zero pipeline is published: {member}"
    );
    eprintln!(
        "argbuf verdict: published rows={} elapsed_ms={}",
        draw_probe::snapshot().len(),
        started.elapsed().as_millis()
    );
}
