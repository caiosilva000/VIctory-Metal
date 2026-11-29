//! Hardware proof that the `w` a position program exports decides coverage.
//!
//! Boot #54 armed every drawing pipeline and every one passed **0** visibility
//! samples, including a pipeline with no vertex input at all. The Cycle 28B
//! audit's verdict is `position-w-is-degenerate`: when a position export leaves
//! its 4th channel unwritten, or a two-component format supplies no `w`, the
//! exported `w` is `0.0`, and `w = 0` clips every triangle before rasterization.
//!
//! This proof measures the three shapes on the real GPU with exact pixels and
//! the hardware visibility counter:
//!
//! 1. **`two_component`** — a converted graphics pipeline whose vertex
//!    descriptor declares one `float2` position at offset 0 on a 16-byte-stride
//!    stream. The vertex function returns `(x, y, 0, 1)`: the two components
//!    come from the stream, `w` is the literal a defaulted input must become.
//!    A 64x64 RGBA8 target is covered exactly, 4096 samples pass.
//! 2. **`w_zero`** — the same descriptor, stream and geometry, with the vertex
//!    function returning `w = 0.0`. The target keeps its exact clear colour and
//!    exactly 0 samples pass. This is the measurement that says `w = 0` alone
//!    reproduces Boot #54's number.
//! 3. **`w_stream`** — a four-component position whose `w` is a real stream
//!    value (`0.5`). The stored `float4` positions are `(+-0.5, +-0.5, 0, 0.5)`,
//!    so applying `w` doubles the quad's extent per axis to the full target;
//!    read as `w = 1` the same stream would cover only the centre 32x32 square.
//!    Every pixel is covered and 4096 samples pass, so the fill rule cannot be
//!    "w is always 1".
//!
//! Each draw is submitted on its own so the counter arms on exactly one
//! `DrawIndexed` per submission. The proof prints one fixed line:
//! `input defaults proof: two_component=<n>/4096 w_zero=<n>/4096 w_stream=<n>/4096`.
//!
//! No title asset, binary or path appears here: one small MSL program, three
//! synthetic vertex streams, one index page and one constant colour.
//!
//! Run serialised (the harness takes the GPU lock):
//! ```text
//! export PATH="/opt/homebrew/opt/rustup/bin:$PATH";
//! cargo test --locked -p victory-metal --target aarch64-apple-darwin \
//!   --test input_defaults_gpu -- --test-threads=1 --nocapture
//! ```

#![cfg(target_os = "macos")]

use std::collections::HashMap;
use std::ffi::c_void;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::ptr::null_mut;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use victory_metal::macos::device::{self, DirectMetalTransport, PipelineAbi, ProbeDrawVisibility};
use victory_metal::macos::draw_probe;
use victory_metal::macos::registry::{
    PipelineStage, PipelineState, TextureDesc, TextureDimension, TextureFormat, TextureUsage,
};
use victory_metal::macos::trace;
use victory_metal::macos::vertex_layout::{
    VertexAttribute, VertexFormat, VertexLayout, VertexSlot, VertexStepFunction,
};
use victory_metal::wire::ReplyStatus;
use victory_metal::wire_v3::{
    BeginRenderPass, ColorAttachment, CommandV3, DrawIndexedState, IndexBufferBinding, IndexFormat,
    LoadOp, PipelineRef, PrimitiveTopology, ScissorRect, StoreOp, SubmissionV3, VertexBuffer,
    VertexBufferSet, Viewport,
};
use victory_metal::MetalTransport;
use victory_metal::VmBufferId;

/// Attachment edge in texels.
const EDGE: u32 = 64;
/// Pixels in the attachment: the sample count a full-target draw must pass.
const PIXELS: usize = (EDGE * EDGE) as usize;

/// The stream pitch every fixture declares and binds.
const STRIDE: u32 = 16;
/// Vertices in the indexed quad.
const VERTICES: usize = 4;
/// Indices in the quad's two triangles.
const INDEX_COUNT: u32 = 6;

/// Wire handles for the two render targets. The `w_zero` control re-uses the
/// target the first case covered, so it proves the complement on those bytes.
const TARGET_A: u64 = 0x7C01;
const TARGET_B: u64 = 0x7C02;
/// Wire allocation ids for the targets, index page and three vertex streams.
const ALLOC_TARGET_A: u64 = 1;
const ALLOC_TARGET_B: u64 = 2;
const ALLOC_INDICES: u64 = 3;
const ALLOC_STREAM_TWO_COMPONENT: u64 = 4;
const ALLOC_STREAM_W_STREAM: u64 = 5;

/// One pipeline per case: the vertex entry is the only difference between the
/// two-component draw and its `w = 0` control.
const HANDLE_TWO_COMPONENT: u64 = 0xC28C1;
const HANDLE_W_ZERO: u64 = 0xC28C2;
const HANDLE_W_STREAM: u64 = 0xC28C3;

/// Fill colour `float4(0.0, 1.0, 0.25, 1.0)`; `0.25` is an exact unorm8 value.
const COVER_COLOR: [u8; 4] = [0, 255, 64, 255];
/// The pass-load clear colour, `0, 0, 0, 1`.
const CLEAR_COLOR: [u8; 4] = [0, 0, 0, 255];

/// The whole proof (device, three submissions and readbacks) must finish well
/// inside this bound.
const BUDGET: Duration = Duration::from_secs(20);

/// Three vertex functions over one library: a two-component position with a
/// literal `w = 1`, the same fetch with `w = 0`, and a four-component position
/// whose `w` comes from the stream.
const DEFAULTS_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct VOut {
    float4 position [[position]];
};

struct VIn2 {
    float2 position [[attribute(0)]];
};

struct VIn4 {
    float4 position [[attribute(0)]];
};

// A two-component position supplies no w. The exported w is the literal a
// defaulted input must become for the triangle to be visible.
vertex VOut defaults_w_one(VIn2 in [[stage_in]], uint vertex_id [[vertex_id]]) {
    // The quad's four vertices are named by the index page; the position
    // itself is the stream's float2.
    (void)vertex_id;
    VOut out;
    out.position = float4(in.position, 0.0, 1.0);
    return out;
}

// The control: the same two-component fetch and geometry, but w is 0.
vertex VOut defaults_w_zero(VIn2 in [[stage_in]]) {
    VOut out;
    out.position = float4(in.position, 0.0, 0.0);
    return out;
}

// A four-component position keeps the w its own stream carries.
vertex VOut defaults_w_stream(VIn4 in [[stage_in]]) {
    VOut out;
    out.position = in.position;
    return out;
}

fragment float4 defaults_fragment() {
    return float4(0.0, 1.0, 0.25, 1.0);
}
"#;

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

fn tool_path(name: &str) -> Option<PathBuf> {
    let output = Command::new("xcrun").args(["-f", name]).output().ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8(output.stdout).ok()?;
    let text = text.trim();
    (!text.is_empty()).then(|| PathBuf::from(text))
}

/// Compiles the MSL above into a real `.metallib`, or `None` without Xcode.
fn compile_metallib(dir: &Path) -> Option<Vec<u8>> {
    let metal = tool_path("metal")?;
    let metallib = tool_path("metallib")?;
    let source = dir.join("input_defaults.metal");
    let air = dir.join("input_defaults.air");
    let library = dir.join("input_defaults.metallib");
    fs::write(&source, DEFAULTS_MSL).expect("write MSL source");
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

/// A 2D RGBA8 colour attachment with readable back-storage.
fn rgba8_desc(label: &str) -> TextureDesc {
    TextureDesc {
        width: EDGE,
        height: EDGE,
        depth: 1,
        mip_levels: 1,
        sample_count: 1,
        array_layers: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsage::color_attachment(),
        label: Some(label.to_string()),
    }
}

/// The four corners of one quad, as two clip-space components.
const CORNERS: [[f32; 2]; VERTICES] = [[-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0], [1.0, 1.0]];

/// A two-component position at offset 0, padded to the declared 16-byte stride.
fn two_component_stream() -> Vec<u8> {
    let mut bytes = vec![0u8; VERTICES * STRIDE as usize];
    for (vertex, corner) in CORNERS.iter().enumerate() {
        let at = vertex * STRIDE as usize;
        bytes[at..at + 4].copy_from_slice(&corner[0].to_le_bytes());
        bytes[at + 4..at + 8].copy_from_slice(&corner[1].to_le_bytes());
    }
    bytes
}

/// A four-component position at offset 0 whose w is `0.5`. The stored x/y are
/// half the clip-space extent, so applying w doubles the quad to the full
/// target; read as `w = 1` the same stream covers only the centre 32x32 square.
fn four_component_stream() -> Vec<u8> {
    let mut bytes = vec![0u8; VERTICES * STRIDE as usize];
    for (vertex, corner) in CORNERS.iter().enumerate() {
        let at = vertex * STRIDE as usize;
        let values = [corner[0] * 0.5, corner[1] * 0.5, 0.0, 0.5];
        for (component, value) in values.iter().enumerate() {
            let at = at + component * 4;
            bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
        }
    }
    bytes
}

/// The quad's two triangles, as six `uint16` indices.
fn index_bytes() -> Vec<u8> {
    [0u16, 1, 2, 2, 1, 3]
        .iter()
        .flat_map(|index| index.to_le_bytes())
        .collect()
}

fn float_layout(components: u8) -> VertexLayout {
    let format = VertexFormat::with_components(VertexFormat::FLOAT, components)
        .expect("a float attribute needs 1..=4 components");
    let attribute = VertexAttribute {
        index: 0,
        format,
        offset: 0,
        buffer_index: 0,
        stride: STRIDE,
    };
    let slot = VertexSlot {
        buffer_index: 0,
        stride: STRIDE,
        step_function: VertexStepFunction::PerVertex,
        step_rate: 1,
    };
    VertexLayout::from_attributes_and_slots(vec![attribute], vec![slot])
        .expect("a float position inside a 16-byte stride is a legal layout")
}

/// Opens a Metal device, or reports a clean skip on a host without one.
fn open_transport() -> Option<DirectMetalTransport> {
    match DirectMetalTransport::new() {
        Ok(transport) => Some(transport),
        Err(error) => {
            eprintln!("PARTIAL: no Metal device available ({error}); proof skipped");
            None
        }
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
        clear_color: [0.0, 0.0, 0.0, 1.0],
    }
}

/// One pass that clears `target`, binds the 16-byte stream and draws the quad.
fn one_draw_commands(target: u64, stream: u64) -> Vec<CommandV3> {
    vec![
        CommandV3::BeginRenderPass(BeginRenderPass {
            colors: vec![colour_attachment(target)],
            depth_stencil: None,
        }),
        CommandV3::SetGraphicsPipeline(PipelineRef {
            pipeline_id: 0, // replaced by the caller through `set_pipeline`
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
                allocation_id: stream,
                generation: 1,
                offset: 0,
                stride: STRIDE,
                length: u64::from(STRIDE) * VERTICES as u64,
            }],
        }),
        CommandV3::SetIndexBuffer(IndexBufferBinding {
            allocation_id: ALLOC_INDICES,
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

/// Replaces the placeholder pipeline reference with the case's own handle.
fn with_pipeline(commands: &mut [CommandV3], pipeline_id: u64) {
    for command in commands {
        if let CommandV3::SetGraphicsPipeline(reference) = command {
            reference.pipeline_id = pipeline_id;
        }
    }
}

/// Registers one content-hashed graphics pipeline over the shared library.
fn register_pipeline(
    transport: &DirectMetalTransport,
    handle: u64,
    library: &[u8],
    vertex_entry: &str,
    layout: VertexLayout,
) {
    let state = PipelineState {
        color_formats: vec![TextureFormat::Rgba8Unorm],
        depth_format: None,
        fragment_entry: Some("defaults_fragment".to_string()),
        vertex_layout: Some(layout),
        ..PipelineState::default()
    }
    .encode(PipelineStage::Graphics);
    transport
        .register_content_hashed_graphics_pipeline(
            handle,
            library,
            vertex_entry,
            &state,
            PipelineAbi::graphics(None, None),
        )
        .unwrap_or_else(|error| panic!("pipeline {handle:#x} registers: {error}"));
}

/// Submits one draw, waits for it and returns its own armed counter row.
fn submit_one_draw(
    transport: &DirectMetalTransport,
    allocations: &HashMap<(u64, u32), VmBufferId>,
    sequence: u32,
    commands: Vec<CommandV3>,
    label: &str,
) -> ProbeDrawVisibility {
    // The armed row is read per submission, so the log holds exactly this draw.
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
        .unwrap_or_else(|error| panic!("{label}: submission must execute: {error}"));
    assert_eq!(reply.status, ReplyStatus::Ok, "{label}: submission status");
    assert_eq!(stats.render_encoders, 1, "{label}: one render pass");
    transport
        .wait_for_gpu()
        .unwrap_or_else(|error| panic!("{label}: GPU completion: {error}"));
    let rows = device::draw_visibility();
    assert_eq!(
        rows.len(),
        1,
        "{label}: exactly one armed draw per submission: {rows:?}"
    );
    rows[0]
}

/// Counts the pixels exactly equal to `expected`.
fn count_exact(pixels: &[[u8; 4]], expected: [u8; 4]) -> usize {
    pixels.iter().filter(|pixel| **pixel == expected).count()
}

/// Asserts every pixel is exactly `expected` and returns the count.
fn assert_uniform(pixels: &[[u8; 4]], expected: [u8; 4], label: &str) -> usize {
    assert_eq!(pixels.len(), PIXELS, "{label}: pixel count");
    let covered = count_exact(pixels, expected);
    assert_eq!(
        covered,
        PIXELS,
        "{label}: every pixel must be exactly {expected:?}; \
         {} of {} match, first mismatch is {:?}",
        covered,
        PIXELS,
        pixels
            .iter()
            .position(|pixel| *pixel != expected)
            .map(|index| (index, pixels[index]))
    );
    covered
}

fn pixel_at(pixels: &[[u8; 4]], x: usize, y: usize) -> [u8; 4] {
    pixels[y * EDGE as usize + x]
}

/// Asserts the pipeline's published row names exactly `samples` for one draw.
fn assert_pipeline_samples(handle: u64, samples: u64) {
    let row = draw_probe::pipeline(handle)
        .unwrap_or_else(|| panic!("pipeline {handle:#x} must publish a probe row"));
    assert_eq!(
        row.visibility_draws, 1,
        "pipeline {handle:#x} armed exactly one draw: {row:?}"
    );
    assert_eq!(
        row.visibility_samples_passed, samples,
        "pipeline {handle:#x} published visibility_samples_passed: {row:?}"
    );
}

#[test]
fn a_defaulted_two_component_w_covers_and_a_zero_w_does_not() {
    let started = Instant::now();
    let dir = TempDir::new("input-defaults");
    let Some(library) = compile_metallib(dir.path()) else {
        eprintln!("PARTIAL: Apple Metal toolchain (metal/metallib) not found; proof skipped");
        return;
    };

    // Arm the production tracer before the first submission so the hardware
    // visibility counter is available. `trace::reset` returns the cached flag to
    // unread, as in `draw_probe_truth_gpu`.
    // SAFETY: this test binary runs one test at a time and the flag is read once,
    // after `reset`.
    unsafe {
        std::env::set_var(trace::DRAW_TRACE_ENV, "1");
    }
    trace::reset();

    // The zero-copy pages are declared before the transport so they outlive
    // every submission the transport drains.
    let mut index_page = HostPage::new(16 * 1024);
    index_page.write(0, &index_bytes());
    let mut two_component_page = HostPage::new(16 * 1024);
    two_component_page.write(0, &two_component_stream());
    let mut w_stream_page = HostPage::new(16 * 1024);
    w_stream_page.write(0, &four_component_stream());

    let Some(transport) = open_transport() else {
        return;
    };

    register_pipeline(
        &transport,
        HANDLE_TWO_COMPONENT,
        &library,
        "defaults_w_one",
        float_layout(2),
    );
    register_pipeline(
        &transport,
        HANDLE_W_ZERO,
        &library,
        "defaults_w_zero",
        float_layout(2),
    );
    register_pipeline(
        &transport,
        HANDLE_W_STREAM,
        &library,
        "defaults_w_stream",
        float_layout(4),
    );

    let mut allocations = HashMap::new();
    for (handle, allocation_id, label) in [
        (TARGET_A, ALLOC_TARGET_A, "defaults-a"),
        (TARGET_B, ALLOC_TARGET_B, "defaults-b"),
    ] {
        transport
            .register_registry_texture(handle, rgba8_desc(label))
            .expect("the proof target must create");
        allocations.insert((allocation_id, 1), VmBufferId(handle));
    }
    // SAFETY: each page is a live, 16 KiB-aligned allocation that outlives the
    // transport.
    let index_id = unsafe { transport.register_zerocopy(index_page.raw(), 16 * 1024) }
        .expect("index page must register");
    let two_component_id =
        unsafe { transport.register_zerocopy(two_component_page.raw(), 16 * 1024) }
            .expect("two-component stream must register");
    let w_stream_id = unsafe { transport.register_zerocopy(w_stream_page.raw(), 16 * 1024) }
        .expect("four-component stream must register");
    allocations.insert((ALLOC_INDICES, 1), index_id);
    allocations.insert((ALLOC_STREAM_TWO_COMPONENT, 1), two_component_id);
    allocations.insert((ALLOC_STREAM_W_STREAM, 1), w_stream_id);

    // Case 1: the two-component position with a literal w = 1 covers every
    // pixel exactly and passes every sample.
    draw_probe::reset();
    let mut commands = one_draw_commands(ALLOC_TARGET_A, ALLOC_STREAM_TWO_COMPONENT);
    with_pipeline(&mut commands, HANDLE_TWO_COMPONENT);
    let two_component_row = submit_one_draw(&transport, &allocations, 1, commands, "two_component");
    assert_eq!(
        two_component_row.pipeline_id, HANDLE_TWO_COMPONENT,
        "the armed row names the two-component pipeline: {two_component_row:?}"
    );
    let two_component_pixels = transport
        .read_registered_texture_rgba8(TARGET_A)
        .expect("two-component target readback");
    let two_component = assert_uniform(&two_component_pixels, COVER_COLOR, "two_component");
    assert_eq!(
        two_component_row.samples_passed, PIXELS as u64,
        "a full-target draw passes one sample per pixel: {two_component_row:?}"
    );
    assert_pipeline_samples(HANDLE_TWO_COMPONENT, PIXELS as u64);

    // Case 2: the same descriptor, stream and geometry, with the vertex
    // function exporting w = 0. The clear pass runs, then nothing is written and
    // no sample passes. The target is the one case 1 covered, so this is the
    // exact complement on those bytes.
    draw_probe::reset();
    let mut commands = one_draw_commands(ALLOC_TARGET_A, ALLOC_STREAM_TWO_COMPONENT);
    with_pipeline(&mut commands, HANDLE_W_ZERO);
    let w_zero_row = submit_one_draw(&transport, &allocations, 2, commands, "w_zero");
    assert_eq!(
        w_zero_row.pipeline_id, HANDLE_W_ZERO,
        "the armed row names the w = 0 pipeline: {w_zero_row:?}"
    );
    let w_zero_pixels = transport
        .read_registered_texture_rgba8(TARGET_A)
        .expect("w_zero target readback");
    // The draw wrote nothing: every pixel is the clear colour, and no pixel is
    // the fill colour.
    let w_zero = count_exact(&w_zero_pixels, COVER_COLOR);
    assert_eq!(w_zero, 0, "w = 0 must not write any pixel");
    assert_uniform(&w_zero_pixels, CLEAR_COLOR, "w_zero");
    assert_eq!(
        w_zero_row.samples_passed, 0,
        "w = 0 clips every triangle, so no sample passes: {w_zero_row:?}"
    );
    assert_pipeline_samples(HANDLE_W_ZERO, 0);

    // Case 3: a four-component position whose w is 0.5 from the stream. The
    // stored extent is half the target, so applying w doubles it per axis to
    // the full target. Read as w = 1 the same stream would cover only the
    // centre 32x32 square, which the named-pixel checks below exclude.
    draw_probe::reset();
    let mut commands = one_draw_commands(ALLOC_TARGET_B, ALLOC_STREAM_W_STREAM);
    with_pipeline(&mut commands, HANDLE_W_STREAM);
    let w_stream_row = submit_one_draw(&transport, &allocations, 3, commands, "w_stream");
    assert_eq!(
        w_stream_row.pipeline_id, HANDLE_W_STREAM,
        "the armed row names the w-stream pipeline: {w_stream_row:?}"
    );
    let w_stream_pixels = transport
        .read_registered_texture_rgba8(TARGET_B)
        .expect("w_stream target readback");
    let w_stream = assert_uniform(&w_stream_pixels, COVER_COLOR, "w_stream");
    assert_eq!(
        w_stream, PIXELS,
        "a w of 0.5 doubles the stored quad to the full target"
    );
    for (x, y) in [(8usize, 8usize), (55, 55), (8, 55), (55, 8)] {
        assert_eq!(
            pixel_at(&w_stream_pixels, x, y),
            COVER_COLOR,
            "w_stream: pixel ({x}, {y}) is outside a w = 1 reading of this stream"
        );
    }
    assert_eq!(
        w_stream_row.samples_passed, PIXELS as u64,
        "the doubled quad passes one sample per pixel: {w_stream_row:?}"
    );
    assert_pipeline_samples(HANDLE_W_STREAM, PIXELS as u64);

    transport
        .wait_for_gpu()
        .expect("GPU idle before the proof ends");
    for (label, id) in [
        ("index page", index_id),
        ("two-component stream", two_component_id),
        ("four-component stream", w_stream_id),
    ] {
        transport
            .unregister_buffer(id)
            .unwrap_or_else(|error| panic!("unregister the {label}: {error}"));
    }

    // One fixed line, then a bounded elapsed check.
    let elapsed = started.elapsed();
    eprintln!(
        "input defaults proof: two_component={two_component}/{PIXELS} \
         w_zero={w_zero}/{PIXELS} w_stream={w_stream}/{PIXELS}"
    );
    assert!(
        elapsed < BUDGET,
        "the input-defaults proof took {} ms, budget {} ms",
        elapsed.as_millis(),
        BUDGET.as_millis()
    );
}
