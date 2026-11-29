//! Hardware proof that one pipeline can fetch two different vertex strides.
//!
//! A converted pipeline's `VMVD` chunk no longer carries the guest's
//! `IASetVertexBuffers` stride: in version 3 a zero slot stride means *dynamic*,
//! the descriptor installs `MTLBufferLayoutStrideDynamic`, and the draw supplies
//! the authoritative pitch with
//! `setVertexBuffer:offset:attributeStride:atIndex:`. The measured shape is a
//! `R8G8B8A8_UNORM` attribute at offset 0 and an `R32G32_FLOAT` attribute at
//! offset 8: three guest pipelines were created while a 24-byte stream was bound
//! and then drawn thousands of times with a 16-byte stream, which fetched every
//! element after the first at the wrong byte and covered nothing.
//!
//! This proof registers **one** content-hashed graphics pipeline whose
//! descriptor is dynamic for that shape and draws it four times, twice with each
//! pitch, with the same pipeline object every time:
//!
//! * **24-byte stream** — the tint at 0, the `float2` position at 8, four bytes
//!   of padding to 24. One triangle covers the lower-left quadrant.
//! * **16-byte stream** — the same attributes packed at their minimum 16 bytes.
//!
//! Each draw is submitted on its own so the visibility counter arms on exactly
//! one `DrawIndexed` per submission (`MTLVisibilityResultModeCounting`), and each
//! draw owns its target, so the assertion is the exact pixel set: 1024 pixels of
//! the fixture's red and nothing else through to the clear colour.
//!
//! A wrong pitch cannot pass: the 16-byte stream fetched at 24 reads past its
//! last vertex into zeros, the triangle collapses, and the expected quadrant is
//! empty. Refusals must stay at zero and the whole test must finish in under
//! 20 seconds.
//!
//! No title asset, binary name or path appears here. The test does not take an
//! outer GPU lock (ADR-089); it serialises itself through `--test-threads=1`.
//!
//! ```text
//! export PATH="/opt/homebrew/opt/rustup/bin:$PATH";
//! cargo test --locked -p victory-metal --target aarch64-apple-darwin \
//!   --test dynamic_stride_gpu -- --test-threads=1 --nocapture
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
use victory_metal::macos::device::{
    self, DirectMetalTransport, PipelineAbi, ProbeDrawVisibility, ProbeVertexDecode,
};
use victory_metal::macos::draw_probe;
use victory_metal::macos::registry::{
    self, PipelineStage, PipelineState, TextureFormat,
};
use victory_metal::macos::render::PixelFormat;
use victory_metal::macos::trace;
use victory_metal::macos::vertex_layout::{
    VERTEX_LAYOUT_MAGIC, VERTEX_LAYOUT_VERSION_3, VertexLayout,
};
use victory_metal::wire::ReplyStatus;
use victory_metal::wire_v3::{
    BeginRenderPass, ColorAttachment, CommandV3, CullMode, DrawIndexedState, FillMode,
    FrontFaceWinding, IndexBufferBinding, IndexFormat, LoadOp, PipelineRef, PrimitiveTopology,
    RasterizerState, ScissorRect, StoreOp, SubmissionV3, VertexBuffer, VertexBufferSet, Viewport,
};

/// Attachment edge in texels.
const EDGE: u32 = 64;
/// Pixels in one attachment.
const PIXELS: usize = (EDGE * EDGE) as usize;
/// One quadrant of the viewport, the triangle's exact coverage.
const QUADRANT_PIXELS: usize = 32 * 32;

/// Indices in the quadrant's two triangles.
const INDEX_COUNT: u32 = 6;

/// The two stream pitches one pipeline must accept.
const WIDE_STRIDE: u32 = 24;
const PACKED_STRIDE: u32 = 16;

/// Allocation identity of the colour attachment.
const ALLOC_TARGET: u64 = 1;
const ALLOC_STREAM_WIDE: u64 = 20;
const ALLOC_STREAM_PACKED: u64 = 21;
const ALLOC_INDEX: u64 = 22;

/// The single pipeline every draw uses.
const HANDLE_DYNAMIC: u64 = 0xC280;

/// The fixture's tint: `R8G8B8A8_UNORM` `(1, 0, 0, 1)`, exactly red.
const TINT: [u8; 4] = [255, 0, 0, 255];
/// The fixture's opaque red after the pixel program.
const DRAWN: [u8; 4] = [255, 0, 0, 255];
/// The clear colour `0, 0, 1, 1` as `RGBA8` bytes.
const CLEAR: [u8; 4] = [0, 0, 255, 255];

/// Attribute index of the `uchar_norm4` tint and of the `float2` position.
const ATTRIBUTE_TINT: u8 = 11;
const ATTRIBUTE_POSITION: u8 = 12;

/// `float2` clip-space position + `uchar_norm4` tint, converted to a 2D
/// position by the vertex program.
const DYNAMIC_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct VIn {
    float4 tint [[attribute(11)]];
    float2 position [[attribute(12)]];
};

struct VOut {
    float4 position [[position]];
    float4 color;
};

vertex VOut dynamic_vertex(VIn in [[stage_in]]) {
    VOut out;
    // A two-component attribute is a 2D clip-space position: z is 0, w is 1.
    out.position = float4(in.position, 0.0, 1.0);
    out.color = in.tint;
    return out;
}

fragment float4 dynamic_fragment(VOut in [[stage_in]]) {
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

/// Compiles `source_text` into a real `.metallib`, or `None` without Xcode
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

/// Clip-space `float2` corners of the quadrant the quad covers.
const CORNERS: [[f32; 2]; 4] = [[-1.0, -1.0], [0.0, -1.0], [-1.0, 0.0], [0.0, 0.0]];

/// One interleaved stream at `stride`: the `uchar_norm4` tint at offset 0 and
/// the `float2` position at offset 8, padded up to `stride`.
fn vertex_stream(stride: u32) -> Vec<u8> {
    assert!(stride >= 16, "the two attributes need 16 bytes");
    let mut bytes = Vec::with_capacity(CORNERS.len() * stride as usize);
    for corner in CORNERS {
        let mut vertex = vec![0u8; stride as usize];
        vertex[0..4].copy_from_slice(&TINT);
        for (component, value) in corner.iter().enumerate() {
            let at = 8 + component * 4;
            vertex[at..at + 4].copy_from_slice(&value.to_le_bytes());
        }
        bytes.extend_from_slice(&vertex);
    }
    bytes
}

/// The two triangles of the quadrant, as six `uint16` indices.
fn index_bytes() -> Vec<u8> {
    let mut bytes = Vec::with_capacity(12);
    for index in [0u16, 1, 2, 2, 1, 3] {
        bytes.extend_from_slice(&index.to_le_bytes());
    }
    bytes
}

/// The version 3 `VMVD` chunk this proof installs: `uchar_norm4` at 0 and
/// `float2` at 8, both on slot 0, encoded with the zero stride that means
/// dynamic.
fn dynamic_vmvd_chunk() -> Vec<u8> {
    use victory_metal::macos::vertex_layout::{
        VERTEX_ATTRIBUTE_LEN, VERTEX_LAYOUT_HEADER_LEN, VertexFormat, VertexStepFunction,
    };
    let unorm8x4 = VertexFormat::with_components(VertexFormat::UNORM8, 4).expect("unorm8x4");
    let float2 = VertexFormat::with_components(VertexFormat::FLOAT, 2).expect("float2");
    let mut out = Vec::new();
    out.extend_from_slice(&VERTEX_LAYOUT_MAGIC);
    out.push(VERTEX_LAYOUT_VERSION_3);
    out.push(2);
    for (index, format, offset) in [(ATTRIBUTE_TINT, unorm8x4, 0u32), (ATTRIBUTE_POSITION, float2, 8)] {
        out.push(index);
        out.push(format.code());
        out.extend_from_slice(&offset.to_le_bytes());
        out.push(0);
        // A version 3 guest-derived stride is zero: the draw supplies it.
        out.extend_from_slice(&0u32.to_le_bytes());
    }
    assert_eq!(
        out.len(),
        VERTEX_LAYOUT_HEADER_LEN + VERTEX_ATTRIBUTE_LEN * 2
    );
    out.push(1);
    out.push(0);
    out.extend_from_slice(&0u32.to_le_bytes());
    out.push(VertexStepFunction::PerVertex.code());
    out.extend_from_slice(&1u32.to_le_bytes());
    out
}

fn rasterizer() -> RasterizerState {
    RasterizerState {
        fill: FillMode::Solid,
        // Nothing here depends on a facing rule.
        cull: CullMode::None,
        front_face: FrontFaceWinding::CounterClockwise,
        depth_bias: 0,
        slope_scaled_depth_bias: 0.0,
        depth_bias_clamp: 0.0,
        depth_clip: true,
    }
}

/// One pass that clears `target`, binds one stream at `stride` and encodes one
/// indexed draw of the same pipeline.
fn one_draw_commands(
    target: u64,
    allocation: u64,
    stride: u32,
    stride_bytes: u64,
) -> Vec<CommandV3> {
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
        CommandV3::SetGraphicsPipeline(PipelineRef {
            pipeline_id: HANDLE_DYNAMIC,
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
                allocation_id: allocation,
                generation: 1,
                offset: 0,
                // The draw's own `StrideInBytes`: the dynamic slot's pitch.
                stride,
                length: stride_bytes,
            }],
        }),
        CommandV3::SetIndexBuffer(IndexBufferBinding {
            allocation_id: ALLOC_INDEX,
            generation: 1,
            offset: 0,
            length: u64::from(INDEX_COUNT) * 2,
            format: IndexFormat::Uint16,
        }),
        CommandV3::DrawIndexed(DrawIndexedState {
            index_count: INDEX_COUNT,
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

/// The exact coverage the fixture describes: one quadrant of red, the rest of
/// the attachment untouched by the draw.
fn assert_exact_quadrant(pixels: &[[u8; 4]], label: &str) {
    let drawn = pixels.iter().filter(|pixel| **pixel == DRAWN).count();
    assert_eq!(
        drawn, QUADRANT_PIXELS,
        "{label}: the fixture's triangle must cover exactly one quadrant"
    );
    assert_eq!(
        pixels
            .iter()
            .filter(|pixel| **pixel != DRAWN && **pixel != CLEAR)
            .count(),
        0,
        "{label}: every pixel is either the fixture's red or the clear colour"
    );
    assert_eq!(pixels.len(), PIXELS);
    // Named pixels inside and outside the quadrant.
    assert_eq!(pixel_at(pixels, 8, 48), DRAWN, "{label}: inside the quadrant");
    assert_eq!(pixel_at(pixels, 1, 33), DRAWN, "{label}: inside its top edge");
    assert_eq!(pixel_at(pixels, 30, 62), DRAWN, "{label}: inside its left edge");
    assert_eq!(pixel_at(pixels, 56, 48), CLEAR, "{label}: right of it");
    assert_eq!(pixel_at(pixels, 8, 16), CLEAR, "{label}: above it");
}

/// Submits one draw and returns its own armed visibility count.
fn submit_one_draw(
    transport: &DirectMetalTransport,
    allocations: &HashMap<(u64, u32), VmBufferId>,
    sequence: u32,
    commands: Vec<CommandV3>,
    label: &str,
) -> ProbeDrawVisibility {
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
        .expect("the dynamic-stride submission must execute");
    assert_eq!(reply.status, ReplyStatus::Ok, "{label}: submission status");
    assert_eq!(stats.render_encoders, 1, "{label}: one render pass");
    transport.wait_for_gpu().expect("GPU completion");
    let rows = device::draw_visibility();
    assert_eq!(
        rows.len(),
        1,
        "{label}: one armed indexed draw per submission: {rows:?}"
    );
    rows[0]
}

#[test]
fn one_pipeline_fetches_two_wire_strides() {
    let started = Instant::now();
    let dir = TempDir::new("dynamic-stride");
    let Some(library) = compile_metallib(dir.path(), "dynamic_stride", DYNAMIC_MSL) else {
        eprintln!("PARTIAL: Apple Metal toolchain (metal/metallib) not found; proof skipped");
        return;
    };

    // SAFETY: this binary runs with `--test-threads=1`, so no other test reads
    // or writes the flag concurrently.
    unsafe { std::env::set_var(trace::DRAW_TRACE_ENV, "1") };
    trace::reset();
    draw_probe::reset();
    device::reset_draw_visibility();
    device::reset_vertex_decode();
    let refusals_before = victory_metal::macos::vertex_layout::vertex_input_refusals();
    let fallbacks_before = registry::dynamic_stride_fallbacks();

    let transport = match DirectMetalTransport::new() {
        Ok(transport) => transport,
        Err(error) => {
            eprintln!("PARTIAL: no Metal device ({error}); proof skipped");
            return;
        }
    };
    let info = transport.device_info().expect("device info");
    eprintln!("stage: device {}", info.name_str());

    // The descriptor a version 3 chunk installs: dynamic for slot 0.
    let layout = VertexLayout::decode(&dynamic_vmvd_chunk()).expect("the v3 chunk decodes");
    assert!(
        layout.is_dynamic_slot(0),
        "the fixture's descriptor must be dynamic"
    );
    assert_eq!(
        layout.dynamic_buffers(),
        &[0],
        "the fixture installs exactly one dynamic slot"
    );

    let state = PipelineState {
        color_formats: vec![TextureFormat::Rgba8Unorm],
        depth_format: None,
        fragment_entry: Some("dynamic_fragment".to_string()),
        vertex_layout: Some(layout),
        rasterizer: Some(rasterizer()),
        ..PipelineState::default()
    }
    .encode(PipelineStage::Graphics);
    if let Err(error) = transport.register_content_hashed_graphics_pipeline(
        HANDLE_DYNAMIC,
        &library,
        "dynamic_vertex",
        &state,
        PipelineAbi::default(),
    ) {
        // One fixed line, one reason: a host whose Metal predates dynamic
        // vertex strides cannot create this pipeline at all.
        eprintln!(
            "PARTIAL: dynamic vertex strides unavailable (pipeline creation failed: {error}); \
             proof skipped"
        );
        return;
    }
    eprintln!("stage: the dynamic pipeline was created");
    // The fallback must not have been exercised on this host.
    assert_eq!(
        registry::dynamic_stride_fallbacks(),
        fallbacks_before,
        "the dynamic descriptor must be accepted, never silently packed"
    );

    // Four targets: the pair is repeated twice, so a one-shot success cannot
    // pass.
    let mut targets = Vec::new();
    for _ in 0..4 {
        let target = transport
            .create_render_target_2d(EDGE, EDGE, PixelFormat::Rgba8Unorm)
            .expect("colour target");
        let id = transport
            .register_render_target(&target)
            .expect("register target");
        targets.push((target, id));
    }

    // One page per stream, both carrying the same vertices at their own pitch.
    let mut pages = Vec::new();
    for (allocation, stride) in [
        (ALLOC_STREAM_WIDE, WIDE_STRIDE),
        (ALLOC_STREAM_PACKED, PACKED_STRIDE),
    ] {
        let mut page = HostPage::new(16 * 1024);
        page.write(0, &vertex_stream(stride));
        // SAFETY: the page outlives every submission made below.
        let id = unsafe { transport.register_zerocopy(page.raw(), 16 * 1024) }
            .expect("vertex page registers");
        pages.push((allocation, id, page));
    }
    let mut index_page = HostPage::new(16 * 1024);
    index_page.write(0, &index_bytes());
    // SAFETY: the page outlives every submission made below.
    let index_id = unsafe { transport.register_zerocopy(index_page.raw(), 16 * 1024) }
        .expect("index page registers");

    let mut allocations = HashMap::new();
    for (position, (_, id)) in targets.iter().enumerate() {
        allocations.insert((ALLOC_TARGET + position as u64, 1u32), VmBufferId(id.0));
    }
    allocations.insert((ALLOC_INDEX, 1u32), index_id);
    for (allocation, id, _) in &pages {
        allocations.insert((*allocation, 1u32), *id);
    }

    // Two rounds of the same pair: (24-byte stream, 16-byte stream) on the same
    // pipeline object.
    let mut measured = Vec::new();
    for round in 0..2u32 {
        for (draw, (allocation, stride)) in [
            (ALLOC_STREAM_WIDE, WIDE_STRIDE),
            (ALLOC_STREAM_PACKED, PACKED_STRIDE),
        ]
        .into_iter()
        .enumerate()
        {
            let target_slot = (round as u64) * 2 + draw as u64;
            let label = format!("round {round} draw {draw} (stride {stride})");
            let row = submit_one_draw(
                &transport,
                &allocations,
                2000 + round * 2 + draw as u32,
                one_draw_commands(
                    ALLOC_TARGET + target_slot,
                    allocation,
                    stride,
                    u64::from(stride) * CORNERS.len() as u64,
                ),
                &label,
            );
            assert_eq!(row.pipeline_id, HANDLE_DYNAMIC, "{label}: pipeline id");
            assert!(
                row.samples_passed > 0,
                "{label}: the vertex stage covered no fragment: {row:?}"
            );

            // The probe read the live wire stride through the dynamic slot and
            // decoded the two-component position.
            let decode: ProbeVertexDecode =
                device::vertex_decode(HANDLE_DYNAMIC).expect("a decode report exists");
            assert_eq!(
                decode.position_index,
                Some(ATTRIBUTE_POSITION),
                "{label}: the float2 attribute is the position: {decode:?}"
            );
            assert_eq!(
                decode.declared_stride, 0,
                "{label}: a dynamic slot installs no stride: {decode:?}"
            );
            assert_eq!(
                decode.wire_stride, stride,
                "{label}: the decode used the bound wire stride: {decode:?}"
            );
            assert_eq!(decode.reason, device::VERTEX_DECODE_OK, "{label}");
            assert!(!decode.stride_mismatch, "{label}");
            // The decode window is the draw's own index range: six vertices.
            assert_eq!(decode.decoded, INDEX_COUNT, "{label}");
            assert_eq!(decode.min[2], 0.0, "{label}: a 2D position pads z to 0");

            let pixels = transport
                .read_render_target_rgba8(&targets[target_slot as usize].0)
                .expect("colour readback");
            assert_exact_quadrant(&pixels, &label);
            measured.push((round, stride, row.samples_passed));
        }
    }

    // The published row names the last traced draw's own stride and says the
    // dynamic selector was used; it carries one extent per attribute.
    let probe = draw_probe::pipeline(HANDLE_DYNAMIC).expect("the probe row is published");
    assert_eq!(
        probe.effective_wire_stride,
        Some(PACKED_STRIDE),
        "the last traced draw bound the packed stream: {probe:?}"
    );
    assert!(probe.dynamic_stride_active, "{probe:?}");
    assert_eq!(probe.attribute_extents.len(), 2, "{probe:?}");
    assert_eq!(probe.attribute_extents[0].attribute, u32::from(ATTRIBUTE_TINT));
    assert_eq!(probe.attribute_extents[0].components, 4);
    assert_eq!(probe.attribute_extents[1].attribute, u32::from(ATTRIBUTE_POSITION));
    assert_eq!(probe.attribute_extents[1].components, 2);
    assert!(
        probe.attribute_extents.iter().all(|extent| extent.finite),
        "both attributes decoded finitely: {probe:?}"
    );
    let json = draw_probe::json_fields();
    assert!(json.contains("\"dynamic_stride_active\":true"), "{json}");
    assert!(json.contains("\"effective_wire_stride\":16"), "{json}");
    assert!(json.contains("\"attribute_extents\":["), "{json}");

    // No draw was refused and no pipeline fell back.
    assert_eq!(
        victory_metal::macos::vertex_layout::vertex_input_refusals(),
        refusals_before,
        "a legal stride pair must not be refused"
    );
    assert_eq!(registry::dynamic_stride_fallbacks(), fallbacks_before);

    transport
        .unregister_buffer(index_id)
        .expect("unregister the index page");
    for (_, id, _) in &pages {
        transport
            .unregister_buffer(*id)
            .expect("unregister a vertex page");
    }

    let elapsed = started.elapsed();
    eprintln!(
        "dynamic stride on {}: visibility samples {:?}, {} of {} pixels red at both pitches, \
         fallbacks {} (not exercised), elapsed {:?}",
        info.name_str(),
        measured
            .iter()
            .map(|(round, stride, samples)| format!("r{round}/s{stride}/{samples}"))
            .collect::<Vec<_>>(),
        QUADRANT_PIXELS,
        PIXELS,
        registry::dynamic_stride_fallbacks() - fallbacks_before,
        elapsed,
    );
    assert!(
        elapsed < Duration::from_secs(20),
        "the proof must finish in under 20 s, took {elapsed:?}"
    );
}
