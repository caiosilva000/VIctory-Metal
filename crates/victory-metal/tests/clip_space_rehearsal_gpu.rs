//! Cycle 28 clip-space rehearsal: two measured questions, answered on the GPU.
//!
//! Boot #53 armed the hardware visibility counter on every indexed draw and got
//! `visibility_samples_passed = 0` for both indexed pipelines while the probe
//! decoded their attributes as varying, finite numbers (a constant first
//! attribute, a varying second one and a two-component `R32G32_FLOAT` position
//! spanning about `±32765`). Two explanations fit that evidence and nothing
//! distinguished them: **H1**, the positions reach clip space far outside the
//! NDC cube, or **H2**, the vertex stage is fine and the rasterization path is
//! not. The same boot also drew 1,759 non-indexed draws that were never armed,
//! so the rasterization path had no non-indexed measurement at all.
//!
//! This file measures both:
//!
//! 1. **The harness is exact.** A debug pixel program writes the rasterizer
//!    position it was handed into an `RGBA8Unorm` target with one documented
//!    encoding (`R = round(x_window * 16)`, `G = round(y_window * 16)`,
//!    `B = round(z * 255)`, `A = round(w * 255)`). Every covered pixel then
//!    carries its own exact coordinate, so a triangle whose clip corners are
//!    chosen at pixel boundaries must produce the exact pixel set with the
//!    exact bytes per pixel, and a triangle entirely outside NDC must produce
//!    zero covered pixels.
//! 2. **The one vertex function is shared.** The converted pipeline (registered
//!    through the guest path, with the measured version 3 descriptor installed:
//!    three attributes on one 16-byte dynamic stream) and the debug pipeline
//!    (the same vertex entry compiled at runtime through
//!    `newLibraryWithSource:`) use the **same** MSL entry, which reads the guest
//!    stream at exactly the offsets and formats the descriptor names. The
//!    debug readback therefore observes what the converted stage would emit.
//!    The entry reads the stream explicitly instead of through `[[stage_in]]`
//!    only because the runtime-compiled debug pipeline has no vertex descriptor
//!    of its own; descriptor fetch is proven by
//!    `dynamic_stride_gpu::one_pipeline_fetches_two_wire_strides`.
//! 3. **The measured shape is replayed.** With the Boot #53 numbers as fixture
//!    bytes the vertex stage emits `float4(position_attribute, 0, 1)`, prints
//!    that position, and covers nothing; the same pipeline with in-range bytes
//!    covers exactly the expected pixels. That separates H1 from H2.
//! 4. **A vertexless, non-indexed draw covers.** A converted pipeline whose
//!    vertex entry builds a full-screen triangle from `[[vertex_id]]` with no
//!    vertex buffer bound must cover the whole target and publish its own
//!    armed sample count. If the live title's non-indexed draws then still read
//!    zero while this fixture covers, the defect is in the guest's programs,
//!    not the host path.
//!
//! No title asset, binary name or path appears here. The test does not take an
//! outer GPU lock (ADR-089); it serialises itself through `--test-threads=1`.
//!
//! ```text
//! export PATH="/opt/homebrew/opt/rustup/bin:$PATH";
//! cargo test --locked -p victory-metal --target aarch64-apple-darwin \
//!   --test clip_space_rehearsal_gpu -- --test-threads=1 --nocapture
//! ```

#![cfg(target_os = "macos")]

use std::collections::HashMap;
use std::ffi::c_void;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::ptr::null_mut;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use victory_metal::MetalTransport;
use victory_metal::VmBufferId;
use victory_metal::macos::device::{self, DirectMetalTransport, PipelineAbi, ProbeDrawVisibility};
use victory_metal::macos::draw_probe;
use victory_metal::macos::registry::{PipelineStage, PipelineState, TextureFormat};
use victory_metal::macos::render::{GraphicsPipeline, PixelFormat};
use victory_metal::macos::trace;
use victory_metal::macos::vertex_layout::{
    VERTEX_ATTRIBUTE_LEN, VERTEX_LAYOUT_HEADER_LEN, VERTEX_LAYOUT_MAGIC, VERTEX_LAYOUT_VERSION_3,
    VertexFormat, VertexStepFunction,
};
use victory_metal::wire::ReplyStatus;
use victory_metal::wire_v3::{
    BeginRenderPass, ColorAttachment, CommandV3, DrawState, LoadOp, PipelineRef, PrimitiveTopology,
    ScissorRect, StoreOp, SubmissionV3, VertexBuffer, VertexBufferSet, Viewport,
};

/// Attachment edge in texels. Coverage, not extent, is the measurement; an
/// 8-texel edge keeps the window coordinate inside the 1/16-texel encoding.
const EDGE: u32 = 8;
/// Pixels in one attachment.
const PIXELS: usize = (EDGE * EDGE) as usize;
/// The measured one-slot, per-vertex 16-byte stride.
const STRIDE: u32 = 16;

/// Allocation identity of the colour attachment.
const ALLOC_TARGET: u64 = 1;
/// Allocation identity of the 16-byte vertex stream.
const ALLOC_STREAM: u64 = 20;

/// Registry/transport handles. The converted and the debug pipeline are
/// separate handles so a per-pipeline row can only be attributed one way.
const HANDLE_CONVERTED: u64 = 0xD280;
const HANDLE_SCREEN: u64 = 0xD281;
const HANDLE_SCREEN_B: u64 = 0xD282;

/// Byte offsets inside the one vertex page: one three-vertex case each.
const CASE_FULLSCREEN: usize = 0;
const CASE_CHOSEN: usize = 3 * STRIDE as usize;
const CASE_OFFSCREEN: usize = 6 * STRIDE as usize;
const CASE_MEASURED: usize = 9 * STRIDE as usize;
const CASE_CONTROL: usize = 12 * STRIDE as usize;
/// Vertices in the page.
const PAGE_VERTICES: usize = 15;

/// The guest tint the converted vertex entry routes through the first
/// attribute: `(192, 64, 32, 255)` as `R8G8B8A8_UNORM`.
const TINT: [u8; 4] = [192, 64, 32, 255];
/// The tint exactly as `RGBA8` bytes after the fragment stage.
const TINT_BYTES: [u8; 4] = [192, 64, 32, 255];
/// The clear colour `0, 0, 0, 0`.
const CLEAR: [u8; 4] = [0, 0, 0, 0];
/// The vertexless fixture's colour: `0.2`, `0.4`, `0.6`, `1` as exact bytes.
const SCREEN_BYTES: [u8; 4] = [51, 102, 153, 255];

/// The measured `R32G32_FLOAT` position extent of the traced indexed
/// pipelines: `[28199, -3329]` to `[32764, 9399]`.
const MEASURED_POSITION_MIN: [f32; 2] = [28199.0, -3329.0];
const MEASURED_POSITION_MAX: [f32; 2] = [32764.0, 9399.0];

/// Every pipeline in this file uses this one MSL source. The converted
/// pipeline takes its vertex entry from a compiled library; the debug pipeline
/// takes the **same** vertex entry from the same source compiled at runtime
/// through `newLibraryWithSource:`, and pairs it with a pixel program that
/// writes the rasterizer position it was handed.
///
/// The vertex entry reads the guest stream at the byte offsets and in the
/// formats the measured version 3 descriptor names (`uchar_norm4` at 0,
/// `uchar_norm4` at 4, `R32G32_FLOAT` at 8, 16 bytes per vertex). It reads that
/// stream explicitly rather than through `[[stage_in]]` so the identical entry
/// can also be paired with the runtime-compiled debug pixel program, which has
/// no vertex descriptor of its own. Attribute fetch *through* the descriptor is
/// proven separately by `dynamic_stride_gpu::one_pipeline_fetches_two_wire_strides`.
const REHEARSAL_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct RehearsalStream {
    uchar4 colour_a;
    uchar4 colour_b;
    float2 position;
};

struct RehearsalOut {
    float4 position [[position]];
    float4 colour;
};

// The vertex entry every pipeline here shares. The declared position attribute
// is the clip-space position: this is the identity mapping a converted vertex
// stage performs, so the emitted clip position is a pure function of the guest
// bytes.
vertex RehearsalOut rehearsal_vertex(uint vid [[vertex_id]],
                                     constant RehearsalStream *stream [[buffer(0)]]) {
    RehearsalStream element = stream[vid];
    RehearsalOut out;
    out.position = float4(element.position, 0.0, 1.0);
    out.colour = float4(element.colour_a) / 255.0;
    return out;
}

// Guest-shaped pixel program: the tint the vertex stage carried.
fragment float4 guest_fragment(RehearsalOut in [[stage_in]]) {
    return in.colour;
}

// Debug pixel program, compiled at runtime. It reads no guest constant and no
// guest buffer; the documented encoding is `R = x*16`, `G = y*16`,
// `B = z*255`, `A = w*255` in window coordinates, so every covered pixel
// carries its own exact coordinate.
fragment float4 debug_position_fragment(float4 position [[position]]) {
    return float4(position.x * 16.0, position.y * 16.0,
                  position.z * 255.0, position.w * 255.0) / 255.0;
}

// The Cycle 28 non-indexed shape: no vertex buffer, no vertex input, three
// corners from [[vertex_id]] alone. It covers the whole viewport.
vertex RehearsalOut screen_vertex(uint vid [[vertex_id]]) {
    float2 corner = float2(vid == 1u ? 3.0 : -1.0, vid == 2u ? 3.0 : -1.0);
    RehearsalOut out;
    out.position = float4(corner, 0.0, 1.0);
    out.colour = float4(0.2, 0.4, 0.6, 1.0);
    return out;
}

fragment float4 screen_fragment(RehearsalOut in [[stage_in]]) {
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

/// Compiles [`REHEARSAL_MSL`] into a real `.metallib`, or `None` without Xcode
/// command-line tools.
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

/// One 16-byte vertex of the measured stream: `uchar_norm4` at 0,
/// `uchar_norm4` at 4 and `R32G32_FLOAT` at 8.
fn encode_vertex(
    colour_a: [u8; 4],
    colour_b: [u8; 4],
    position: [f32; 2],
) -> [u8; STRIDE as usize] {
    let mut vertex = [0u8; STRIDE as usize];
    vertex[0..4].copy_from_slice(&colour_a);
    vertex[4..8].copy_from_slice(&colour_b);
    vertex[8..12].copy_from_slice(&position[0].to_le_bytes());
    vertex[12..16].copy_from_slice(&position[1].to_le_bytes());
    vertex
}

/// The version 3 `VMVD` chunk the measured indexed pipelines carry: three
/// attributes on one dynamic slot, `uchar_norm4` at 0, `uchar_norm4` at 4 and
/// `R32G32_FLOAT` at 8, packed into 16 bytes and supplied per vertex.
fn measured_vmvd_chunk() -> Vec<u8> {
    let unorm8x4 = VertexFormat::with_components(VertexFormat::UNORM8, 4).expect("unorm8x4");
    let float2 = VertexFormat::with_components(VertexFormat::FLOAT, 2).expect("float2");
    let mut out = Vec::new();
    out.extend_from_slice(&VERTEX_LAYOUT_MAGIC);
    out.push(VERTEX_LAYOUT_VERSION_3);
    out.push(3);
    for (index, format, offset) in [
        (11u8, unorm8x4, 0u32),
        (12u8, unorm8x4, 4u32),
        (13u8, float2, 8u32),
    ] {
        out.push(index);
        out.push(format.code());
        out.extend_from_slice(&offset.to_le_bytes());
        out.push(0);
        // A version 3 guest-derived stride is zero: the draw supplies it.
        out.extend_from_slice(&0u32.to_le_bytes());
    }
    assert_eq!(
        out.len(),
        VERTEX_LAYOUT_HEADER_LEN + VERTEX_ATTRIBUTE_LEN * 3
    );
    out.push(1);
    out.push(0);
    out.extend_from_slice(&0u32.to_le_bytes());
    out.push(VertexStepFunction::PerVertex.code());
    out.extend_from_slice(&1u32.to_le_bytes());
    out
}

/// The documented encoding of [`REHEARSAL_MSL`]'s debug pixel program, applied
/// on the CPU: window `x`/`y` in sixteenths, `z`/`w` in 255ths.
fn encoded_window(x: f32, y: f32, z: f32, w: f32) -> [u8; 4] {
    let quantise = |value: f32, scale: f32| -> u8 {
        let scaled = value * scale;
        let rounded = scaled.round();
        assert!(
            (scaled - rounded).abs() < 1e-3,
            "the fixture must land on an exact encoding step: {value} * {scale} = {scaled}"
        );
        assert!(
            (0.0..=255.0).contains(&rounded),
            "{value} * {scale} is out of range"
        );
        rounded as u8
    };
    [
        quantise(x, 16.0),
        quantise(y, 16.0),
        quantise(z, 255.0),
        quantise(w, 255.0),
    ]
}

/// Whether `(x, y)` is covered by the chosen triangle, in a model of the
/// window-space triangle `(1,1) (6,1) (1,5)`.
///
/// The hypotenuse is `4x + 5y = 29`; no pixel centre `(x + 0.5, y + 0.5)` lies
/// on it (`4x + 5y` would have to be `24.5`, which is not an integer), so the
/// half-open rasterization rule cannot change the answer.
fn chosen_triangle_covers(x: usize, y: usize) -> bool {
    let (cx, cy) = (x as f32 + 0.5, y as f32 + 0.5);
    cx >= 1.0 && cy >= 1.0 && 4.0 * cx + 5.0 * cy <= 29.0
}

fn pixel_at(pixels: &[[u8; 4]], x: usize, y: usize) -> [u8; 4] {
    pixels[y * EDGE as usize + x]
}

/// Asserts the exact pixel set: every expected pixel carries its own encoding,
/// every other pixel is the clear colour, and no third value exists.
fn assert_exact_pixels(pixels: &[[u8; 4]], expected: &[(usize, usize)], label: &str) {
    assert_eq!(pixels.len(), PIXELS, "{label}: readback size");
    for (x, y) in expected.iter().copied() {
        assert_eq!(
            pixel_at(pixels, x, y),
            encoded_window(x as f32 + 0.5, y as f32 + 0.5, 0.0, 1.0),
            "{label}: pixel ({x},{y}) must carry its own exact window position"
        );
    }
    let mut outside = 0;
    for y in 0..EDGE as usize {
        for x in 0..EDGE as usize {
            if expected.contains(&(x, y)) {
                continue;
            }
            assert_eq!(pixel_at(pixels, x, y), CLEAR, "{label}: pixel ({x},{y})");
            outside += 1;
        }
    }
    assert_eq!(
        outside,
        PIXELS - expected.len(),
        "{label}: covered set size"
    );
}

/// One pass that clears `target`, selects `pipeline`, optionally binds the
/// 16-byte stream at `vertex_offset`, and encodes one three-vertex draw.
fn draw_commands(
    target: u64,
    pipeline: u64,
    bind_stream: bool,
    vertex_offset: u64,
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
    if bind_stream {
        commands.push(CommandV3::SetVertexBuffers(VertexBufferSet {
            start_slot: 0,
            buffers: vec![VertexBuffer {
                allocation_id: ALLOC_STREAM,
                generation: 1,
                offset: vertex_offset,
                // The draw's own `StrideInBytes`: the dynamic slot's pitch.
                stride: STRIDE,
                length: 3 * u64::from(STRIDE),
            }],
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

/// Submits one command list and returns the armed visibility rows the
/// completion handler published for it.
fn submit_one(
    transport: &DirectMetalTransport,
    allocations: &HashMap<(u64, u32), VmBufferId>,
    sequence: u32,
    commands: Vec<CommandV3>,
    expected_encoders: u32,
    label: &str,
) -> Vec<ProbeDrawVisibility> {
    device::reset_draw_visibility();
    let (reply, stats) = transport
        .submit_v3_with_stats(
            &SubmissionV3 {
                sequence,
                list: None,
                commands,
            },
            allocations,
        )
        .expect("the rehearsal submission must execute");
    assert_eq!(reply.status, ReplyStatus::Ok, "{label}: submission status");
    assert_eq!(
        stats.render_encoders, expected_encoders,
        "{label}: render pass count"
    );
    transport.wait_for_gpu().expect("GPU completion");
    // The completion handler publishes after it marks the fence complete, so
    // poll the ledger briefly instead of racing it.
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        let rows = device::draw_visibility();
        if !rows.is_empty() || Instant::now() >= deadline {
            return rows;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// Enables the opt-in draw trace the visibility probe is armed by.
fn arm_the_trace() {
    // SAFETY: this binary runs with `--test-threads=1`, so no other test reads
    // or writes the flag concurrently.
    unsafe { std::env::set_var(trace::DRAW_TRACE_ENV, "1") };
    trace::reset();
    draw_probe::reset();
    device::reset_draw_visibility();
    device::reset_vertex_decode();
}

/// `-0.0` and `0.0` print differently; the rehearsal fixture only ever emits
/// positive zero.
fn clip_word(position: [f32; 4]) -> String {
    let parts: Vec<String> = position
        .iter()
        .map(|value| {
            if *value == 0.0 {
                "0".to_string()
            } else {
                format!("{value}")
            }
        })
        .collect();
    format!("[{}]", parts.join(","))
}

/// Twice the signed area of the triangle in clip space; `0` means degenerate.
fn double_area(a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> f32 {
    (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
}

fn new_transport() -> Option<DirectMetalTransport> {
    match DirectMetalTransport::new() {
        Ok(transport) => Some(transport),
        Err(error) => {
            eprintln!("PARTIAL: no Metal device ({error}); rehearsal skipped");
            None
        }
    }
}

fn new_target(
    transport: &DirectMetalTransport,
) -> (
    victory_metal::macos::render::RenderTarget,
    victory_metal::macos::texture::VmTextureId,
) {
    let target = transport
        .create_render_target_2d(EDGE, EDGE, PixelFormat::Rgba8Unorm)
        .expect("colour target");
    let id = transport
        .register_render_target(&target)
        .expect("colour target registers");
    (target, id)
}

/// The vertexless converted pipeline: no `[[attribute]]` input, no vertex
/// descriptor, no vertex buffer. `handle` is the wire handle it is registered
/// under, so two handles can share one pipeline object and still be attributed
/// separately.
fn register_vertexless(transport: &DirectMetalTransport, library: &[u8], handle: u64) {
    let state = PipelineState {
        color_formats: vec![TextureFormat::Rgba8Unorm],
        depth_format: None,
        fragment_entry: Some("screen_fragment".to_string()),
        // No vertex input: the entry reads [[vertex_id]] only.
        vertex_layout: None,
        ..PipelineState::default()
    }
    .encode(PipelineStage::Graphics);
    transport
        .register_content_hashed_graphics_pipeline(
            handle,
            library,
            "screen_vertex",
            &state,
            PipelineAbi::default(),
        )
        .expect("the vertexless converted pipeline registers");
}

#[test]
fn clip_space_rehearsal_measures_the_traced_shape() {
    let started = Instant::now();
    let dir = TempDir::new("clip-rehearsal");
    let Some(library) = compile_metallib(dir.path(), "clip_space_rehearsal", REHEARSAL_MSL) else {
        eprintln!("PARTIAL: Apple Metal toolchain (metal/metallib) not found; rehearsal skipped");
        return;
    };
    arm_the_trace();
    let Some(transport) = new_transport() else {
        return;
    };
    let info = transport.device_info().expect("device info");
    eprintln!("stage: device {}", info.name_str());

    // The debug pipeline: the shared vertex entry, compiled at runtime through
    // `newLibraryWithSource:` and paired with the position-writing pixel
    // program.
    let debug = GraphicsPipeline::compile_mrt_with_state(
        &transport,
        REHEARSAL_MSL,
        "rehearsal_vertex",
        "debug_position_fragment",
        &[PixelFormat::Rgba8Unorm],
        None,
        None,
        None,
    )
    .expect("the runtime-compiled debug pipeline must compile");
    let debug_handle = transport
        .register_graphics_pipeline_state(debug)
        .expect("the debug pipeline registers")
        .0;
    eprintln!("stage: the runtime debug pipeline is registered");

    // The converted pipeline: the same vertex entry from the compiled library,
    // registered through the guest path with the measured descriptor.
    let layout = victory_metal::macos::vertex_layout::VertexLayout::decode(&measured_vmvd_chunk())
        .expect("the measured v3 chunk decodes");
    assert!(layout.is_dynamic_slot(0), "the measured slot is dynamic");
    assert_eq!(layout.dynamic_buffers(), &[0], "exactly one dynamic slot");
    assert_eq!(layout.attributes().len(), 3, "three measured attributes");
    let state = PipelineState {
        color_formats: vec![TextureFormat::Rgba8Unorm],
        depth_format: None,
        fragment_entry: Some("guest_fragment".to_string()),
        vertex_layout: Some(layout),
        ..PipelineState::default()
    }
    .encode(PipelineStage::Graphics);
    transport
        .register_content_hashed_graphics_pipeline(
            HANDLE_CONVERTED,
            &library,
            "rehearsal_vertex",
            &state,
            PipelineAbi::default(),
        )
        .expect("the converted rehearsal pipeline registers");
    eprintln!("stage: the converted pipeline is registered");

    // One page carries every case: the harness triangles, the off-screen
    // negative control, the measured shape and the in-range control.
    let mut vertices = Vec::with_capacity(PAGE_VERTICES * STRIDE as usize);
    for position in [[-1.0, -1.0], [3.0, -1.0], [-1.0, 3.0]] {
        vertices.extend_from_slice(&encode_vertex(TINT, [0, 0, 0, 255], position));
    }
    for position in [[-0.75, 0.75], [0.5, 0.75], [-0.75, -0.25]] {
        vertices.extend_from_slice(&encode_vertex(TINT, [0, 0, 0, 255], position));
    }
    for position in [[2.0, 0.0], [2.5, 0.0], [2.0, 0.5]] {
        vertices.extend_from_slice(&encode_vertex(TINT, [0, 0, 0, 255], position));
    }
    // The measured shape: the two measured extremes, plus the corner they
    // share (`x` of the first with `y` of the second) so the triangle has area.
    let measured = [
        MEASURED_POSITION_MIN,
        MEASURED_POSITION_MAX,
        [MEASURED_POSITION_MIN[0], MEASURED_POSITION_MAX[1]],
    ];
    for position in measured {
        vertices.extend_from_slice(&encode_vertex([0, 0, 0, 255], [0, 255, 0, 255], position));
    }
    for position in [[-1.0, -1.0], [3.0, -1.0], [-1.0, 3.0]] {
        vertices.extend_from_slice(&encode_vertex(TINT, [0, 0, 0, 255], position));
    }
    assert_eq!(vertices.len(), PAGE_VERTICES * STRIDE as usize);
    let mut page = HostPage::new(16 * 1024);
    page.write(0, &vertices);
    // SAFETY: the page is 16 KiB aligned and outlives every submission.
    let stream = unsafe { transport.register_zerocopy(page.raw(), 16 * 1024) }
        .expect("vertex page registers");

    let (target_full, id_full) = new_target(&transport);
    let (target_chosen, id_chosen) = new_target(&transport);
    let (target_offscreen, id_offscreen) = new_target(&transport);
    let (target_measured, id_measured) = new_target(&transport);
    let (target_control, id_control) = new_target(&transport);
    let mut allocations = HashMap::new();
    allocations.insert((ALLOC_TARGET, 1u32), VmBufferId(id_full.0));
    allocations.insert((ALLOC_TARGET + 1, 1u32), VmBufferId(id_chosen.0));
    allocations.insert((ALLOC_TARGET + 2, 1u32), VmBufferId(id_offscreen.0));
    allocations.insert((ALLOC_TARGET + 3, 1u32), VmBufferId(id_measured.0));
    allocations.insert((ALLOC_TARGET + 4, 1u32), VmBufferId(id_control.0));
    allocations.insert((ALLOC_STREAM, 1u32), stream);

    // Case 1: the known full-screen triangle, through the debug pipeline. The
    // harness is only trustworthy if every one of the 64 pixels carries its own
    // exact window position.
    let rows = submit_one(
        &transport,
        &allocations,
        900,
        draw_commands(
            ALLOC_TARGET,
            debug_handle,
            true,
            CASE_FULLSCREEN as u64,
            PrimitiveTopology::TriangleList,
        ),
        1,
        "full-screen harness",
    );
    assert_eq!(rows.len(), 1, "one armed draw per submission: {rows:?}");
    assert_eq!(rows[0].pipeline_id, debug_handle, "{rows:?}");
    assert_eq!(
        rows[0].samples_passed, PIXELS as u64,
        "the full-screen triangle must pass one sample per pixel: {rows:?}"
    );
    let pixels = transport
        .read_render_target_rgba8(&target_full)
        .expect("full-screen readback");
    let every_pixel: Vec<(usize, usize)> = (0..EDGE as usize)
        .flat_map(|y| (0..EDGE as usize).map(move |x| (x, y)))
        .collect();
    assert_exact_pixels(&pixels, &every_pixel, "full-screen");

    // Case 2: chosen clip corners whose window edges fall on pixel boundaries.
    // Exactly ten pixels, each with its own exact coordinate.
    let rows = submit_one(
        &transport,
        &allocations,
        901,
        draw_commands(
            ALLOC_TARGET + 1,
            debug_handle,
            true,
            CASE_CHOSEN as u64,
            PrimitiveTopology::TriangleList,
        ),
        1,
        "chosen corners",
    );
    assert_eq!(rows.len(), 1, "{rows:?}");
    let chosen: Vec<(usize, usize)> = (0..EDGE as usize)
        .flat_map(|y| (0..EDGE as usize).map(move |x| (x, y)))
        .filter(|(x, y)| chosen_triangle_covers(*x, *y))
        .collect();
    assert_eq!(chosen.len(), 10, "the chosen triangle covers ten pixels");
    assert_eq!(
        rows[0].samples_passed,
        chosen.len() as u64,
        "the armed count must equal the exact covered set: {rows:?}"
    );
    let pixels = transport
        .read_render_target_rgba8(&target_chosen)
        .expect("chosen-corners readback");
    assert_exact_pixels(&pixels, &chosen, "chosen corners");

    // Case 3: a triangle entirely outside NDC covers nothing.
    let rows = submit_one(
        &transport,
        &allocations,
        902,
        draw_commands(
            ALLOC_TARGET + 2,
            debug_handle,
            true,
            CASE_OFFSCREEN as u64,
            PrimitiveTopology::TriangleList,
        ),
        1,
        "off-screen",
    );
    assert_eq!(rows.len(), 1, "{rows:?}");
    assert_eq!(
        rows[0].samples_passed, 0,
        "an off-screen triangle must pass no sample: {rows:?}"
    );
    let pixels = transport
        .read_render_target_rgba8(&target_offscreen)
        .expect("off-screen readback");
    assert_exact_pixels(&pixels, &[], "off-screen");

    // Case 4: the measured shape. The same pipeline, the same descriptor and
    // the same 16-byte stream, carrying the Boot #53 numbers. The vertex stage
    // emits the position attribute as clip space, so the emitted corner is
    // printed and the covered count is the hardware answer.
    let emitted = [measured[0][0], measured[0][1], 0.0, 1.0];
    let areas = [double_area(measured[0], measured[1], measured[2])];
    let degenerate = areas.iter().filter(|area| **area == 0.0).count();
    let rows = submit_one(
        &transport,
        &allocations,
        903,
        draw_commands(
            ALLOC_TARGET + 3,
            debug_handle,
            true,
            CASE_MEASURED as u64,
            PrimitiveTopology::TriangleList,
        ),
        1,
        "measured shape",
    );
    assert_eq!(rows.len(), 1, "{rows:?}");
    assert_eq!(rows[0].pipeline_id, debug_handle, "{rows:?}");
    let pixels = transport
        .read_render_target_rgba8(&target_measured)
        .expect("measured-shape readback");
    let covered = pixels.iter().filter(|pixel| **pixel != CLEAR).count();
    assert_exact_pixels(&pixels, &[], "measured shape");
    assert_eq!(
        rows[0].samples_passed, covered as u64,
        "the armed count and the readback must agree: {rows:?}"
    );
    // The published row for this pipeline is a *measured* zero, not an absent
    // one, which is exactly what Boot #53 could not distinguish.
    let probe = draw_probe::pipeline(debug_handle).expect("the debug pipeline publishes a row");
    assert_eq!(probe.visibility_draws, 4, "four armed draws: {probe:?}");
    assert_eq!(
        probe.visibility_samples_passed,
        (PIXELS + chosen.len()) as u64,
        "two covering draws plus two empty ones: {probe:?}"
    );
    eprintln!(
        "clip rehearsal: emitted={} covered={} degenerate={}",
        clip_word(emitted),
        covered,
        degenerate
    );
    assert_eq!(covered, 0, "the measured shape must cover no pixel");
    assert_eq!(degenerate, 0, "the measured triangle has area");

    // Case 5: the same measured descriptor and stream through the *converted*
    // pipeline, with the position bytes chosen inside NDC. This is the control
    // that proves the converted path itself covers, so case 4's zero cannot be
    // blamed on the descriptor, the stride or the host draw path.
    let rows = submit_one(
        &transport,
        &allocations,
        904,
        draw_commands(
            ALLOC_TARGET + 4,
            HANDLE_CONVERTED,
            true,
            CASE_CONTROL as u64,
            PrimitiveTopology::TriangleList,
        ),
        1,
        "converted control",
    );
    assert_eq!(rows.len(), 1, "{rows:?}");
    assert_eq!(rows[0].pipeline_id, HANDLE_CONVERTED, "{rows:?}");
    assert_eq!(
        rows[0].samples_passed, PIXELS as u64,
        "the converted control must cover every pixel: {rows:?}"
    );
    let pixels = transport
        .read_render_target_rgba8(&target_control)
        .expect("converted-control readback");
    for (index, pixel) in pixels.iter().enumerate() {
        assert_eq!(*pixel, TINT_BYTES, "converted control pixel {index}");
    }

    transport
        .unregister_buffer(stream)
        .expect("unregister the vertex page");
    drop(page);

    let elapsed = started.elapsed();
    eprintln!(
        "clip rehearsal on {}: harness exact at 64 and {} pixels, off-screen 0, \
         measured 0 covered ({} degenerate), converted control {} exact, elapsed {:?}",
        info.name_str(),
        chosen.len(),
        degenerate,
        PIXELS,
        elapsed
    );
    assert_eq!(covered, 0);
    assert!(
        elapsed < Duration::from_secs(30),
        "the rehearsal must finish in under 30 s, took {elapsed:?}"
    );
}

/// The `p1` shape: a converted pipeline whose vertex entry builds a full-screen
/// triangle from `[[vertex_id]]` with **no** vertex buffer bound at all. It
/// must cover every pixel and publish its own armed sample count.
///
/// This is the measurement Boot #53 lacked: 1,759 non-indexed draws were never
/// armed. If a live title's non-indexed draws still read zero while this
/// fixture covers, the defect is in the guest's programs, not the host path.
#[test]
fn non_indexed_draw_without_a_vertex_buffer_arms_and_covers() {
    let started = Instant::now();
    let dir = TempDir::new("clip-rehearsal-screen");
    let Some(library) = compile_metallib(dir.path(), "clip_space_rehearsal", REHEARSAL_MSL) else {
        eprintln!("PARTIAL: Apple Metal toolchain (metal/metallib) not found; proof skipped");
        return;
    };
    arm_the_trace();
    let Some(transport) = new_transport() else {
        return;
    };
    let info = transport.device_info().expect("device info");

    register_vertexless(&transport, &library, HANDLE_SCREEN);

    let (target, id) = new_target(&transport);
    let mut allocations = HashMap::new();
    allocations.insert((ALLOC_TARGET, 1u32), VmBufferId(id.0));

    // No `SetVertexBuffers` at all: nothing is bound to slot 0.
    let rows = submit_one(
        &transport,
        &allocations,
        910,
        draw_commands(
            ALLOC_TARGET,
            HANDLE_SCREEN,
            false,
            0,
            PrimitiveTopology::TriangleList,
        ),
        1,
        "vertexless full-screen",
    );
    assert_eq!(
        rows.len(),
        1,
        "a non-indexed draw must arm its own slot: {rows:?}"
    );
    assert_eq!(rows[0].pipeline_id, HANDLE_SCREEN, "{rows:?}");
    assert_eq!(
        rows[0].samples_passed, PIXELS as u64,
        "the vertexless full-screen triangle must pass one sample per pixel: {rows:?}"
    );

    let pixels = transport
        .read_render_target_rgba8(&target)
        .expect("vertexless readback");
    assert_eq!(pixels.len(), PIXELS);
    for (index, pixel) in pixels.iter().enumerate() {
        assert_eq!(*pixel, SCREEN_BYTES, "vertexless pixel {index}");
    }

    // The published per-pipeline row is what `pipeline_census` reads: a
    // non-indexed pipeline now carries a real armed count and a real sample
    // count instead of an unmeasured zero.
    let probe =
        draw_probe::pipeline(HANDLE_SCREEN).expect("the vertexless pipeline publishes a row");
    assert_eq!(probe.visibility_draws, 1, "{probe:?}");
    assert_eq!(probe.visibility_samples_passed, PIXELS as u64, "{probe:?}");
    assert_eq!(probe.visibility_samples_max, PIXELS as u64, "{probe:?}");
    let json = draw_probe::json_fields();
    assert!(
        json.contains(&format!("\"pipeline\":{HANDLE_SCREEN}")),
        "{json}"
    );
    assert!(
        json.contains(&format!("\"visibility_samples_passed\":{}", PIXELS)),
        "{json}"
    );

    let elapsed = started.elapsed();
    eprintln!(
        "clip rehearsal non-indexed on {}: armed 1 draw, {} of {} pixels exact, elapsed {:?}",
        info.name_str(),
        PIXELS,
        PIXELS,
        elapsed
    );
    assert!(
        elapsed < Duration::from_secs(30),
        "the non-indexed proof must finish in under 30 s, took {elapsed:?}"
    );
}

/// Boot #53's frame encoded several drawing passes in one submission, and 1,759
/// non-indexed draws were never armed. Every draw now takes its own slot in the
/// submission's results buffer, so a two-pass command list arms both passes in
/// the same submission.
///
/// Four submissions of the same two-pass command list must therefore publish two
/// rows each — one per pass, each carrying its own draw's count — and each pass
/// must be measured four times. A submission that measured only its first
/// drawing pass would publish one row per round, which is the defect this
/// measures (ADR-109).
#[test]
fn every_drawing_pass_of_a_submission_is_measured() {
    let started = Instant::now();
    let dir = TempDir::new("clip-rehearsal-multipass");
    let Some(library) = compile_metallib(dir.path(), "clip_space_rehearsal", REHEARSAL_MSL) else {
        eprintln!("PARTIAL: Apple Metal toolchain (metal/metallib) not found; proof skipped");
        return;
    };
    arm_the_trace();
    let Some(transport) = new_transport() else {
        return;
    };
    let info = transport.device_info().expect("device info");

    register_vertexless(&transport, &library, HANDLE_SCREEN);
    register_vertexless(&transport, &library, HANDLE_SCREEN_B);

    let (target_a, id_a) = new_target(&transport);
    let (target_b, id_b) = new_target(&transport);
    let mut allocations = HashMap::new();
    allocations.insert((ALLOC_TARGET, 1u32), VmBufferId(id_a.0));
    allocations.insert((ALLOC_TARGET + 1, 1u32), VmBufferId(id_b.0));

    let mut commanded = draw_commands(
        ALLOC_TARGET,
        HANDLE_SCREEN,
        false,
        0,
        PrimitiveTopology::TriangleList,
    );
    commanded.extend(draw_commands(
        ALLOC_TARGET + 1,
        HANDLE_SCREEN_B,
        false,
        0,
        PrimitiveTopology::TriangleList,
    ));

    let mut armed = [0usize; 2];
    for round in 0..4u32 {
        let rows = submit_one(
            &transport,
            &allocations,
            920 + round,
            commanded.clone(),
            2,
            "two passes",
        );
        // Two drawing passes, two draws, two measured slots in one submission.
        assert_eq!(
            rows.len(),
            2,
            "round {round}: both drawing passes are measured: {rows:?}"
        );
        for row in &rows {
            assert_eq!(
                row.samples_passed, PIXELS as u64,
                "round {round}: each measured draw covers every pixel: {rows:?}"
            );
            let slot = match row.pipeline_id {
                HANDLE_SCREEN => 0,
                HANDLE_SCREEN_B => 1,
                other => panic!("round {round}: unexpected armed pipeline {other}"),
            };
            armed[slot] += 1;
        }
    }
    assert_eq!(
        armed,
        [4, 4],
        "every submission measures both of its drawing passes"
    );

    for (target, label) in [(&target_a, "pass 1"), (&target_b, "pass 2")] {
        let pixels = transport
            .read_render_target_rgba8(target)
            .expect("multi-pass readback");
        for (index, pixel) in pixels.iter().enumerate() {
            assert_eq!(*pixel, SCREEN_BYTES, "{label}: pixel {index}");
        }
    }

    let elapsed = started.elapsed();
    eprintln!(
        "clip rehearsal multi-pass on {}: 4 submissions x 2 passes, armed {:?}, per-draw slots, \
         elapsed {:?}",
        info.name_str(),
        armed,
        elapsed
    );
    assert!(
        elapsed < Duration::from_secs(30),
        "the multi-pass proof must finish in under 30 s, took {elapsed:?}"
    );
}
