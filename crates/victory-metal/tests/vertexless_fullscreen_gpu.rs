//! Hardware proof that a vertexless converted pipeline can cover a render
//! target on this host, and that a clipped viewport excludes it exactly.
//!
//! Boot #53 reported a pipeline (`p1`) that draws 587 times with no vertex
//! input at all, and two indexed pipelines (`p5`/`p6`) that submit 8,490 draws
//! and pass zero visibility samples. Both shapes publish the same counts, so the
//! probe could not tell "a vertexless full-screen pass was rasterized" from "a
//! broken vertex stream drew nothing". This proof pins the first half on the
//! real GPU with exact pixels:
//!
//! 1. a converted graphics pipeline whose vertex function synthesises the
//!    full-screen triangle `(-1,-1) (3,-1) (-1,3)` from `[[vertex_id]]`, with no
//!    vertex buffer bound and no vertex descriptor installed, covers **every**
//!    pixel of a 64x64 RGBA8 target with one exact constant colour, and the
//!    hardware visibility counter reports `> 0` samples for the draw;
//! 2. the same pipeline with a viewport the triangle cannot reach leaves
//!    **every** pixel exactly the clear colour, and the armed counter reports
//!    exactly `0` samples, so visibility `0` is meaningful once the draw size
//!    and the vertexless flag are published;
//! 3. a non-indexed `Draw` of the same pipeline (the shape Boot #53's `p1`
//!    encodes) also covers every pixel, and since Cycle 28B that `Draw`-only
//!    pass arms its own visibility slot too, so it reports one sample per
//!    covered pixel instead of going unmeasured.
//!
//! The visibility counter is armed through the production device path with
//! `VICTORY_METAL_DRAW_TRACE=1`, exactly as `draw_probe_truth_gpu` does. The
//! device arms it on the first pass that encodes an indexed *or* non-indexed
//! draw, which is why cases 1 and 2 use an index buffer that names only vertex
//! ids: the pipeline still reads no vertex buffer, and the counter gets a slot.
//! Case 3 arms the counter on a `Draw`-only pass, which Cycle 28B made armable
//! so a vertexless draw could be measured at all.
//!
//! No title asset, path or payload appears here: one small MSL program, one
//! synthetic index buffer and one constant colour.
//!
//! Run serialised (the harness takes the GPU lock):
//! ```text
//! export PATH="/opt/homebrew/opt/rustup/bin:$PATH";
//! cargo test --locked -p victory-metal --target aarch64-apple-darwin \
//!   --test vertexless_fullscreen_gpu -- --test-threads=1 --nocapture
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
use victory_metal::macos::device::{self, DirectMetalTransport, PipelineAbi};
use victory_metal::macos::draw_probe;
use victory_metal::macos::registry::{
    PipelineStage, PipelineState, TextureDesc, TextureDimension, TextureFormat, TextureUsage,
};
use victory_metal::macos::trace;
use victory_metal::wire::ReplyStatus;
use victory_metal::wire_v3::{
    BeginRenderPass, ColorAttachment, CommandV3, DrawIndexedState, DrawState, IndexBufferBinding,
    IndexFormat, LoadOp, PipelineRef, PrimitiveTopology, ScissorRect, StoreOp, SubmissionV3,
    Viewport,
};

/// Attachment edge in texels.
const EDGE: u32 = 64;
/// Pixels in the attachment.
const PIXELS: usize = (EDGE * EDGE) as usize;

/// The fragment's constant colour: `float4(0.0, 1.0, 0.25, 1.0)`. `0.25` is an
/// exact unorm8 value (64), so the readback is compared exactly, never by an
/// average or a "non-zero byte" test.
const COVER_COLOR: [u8; 4] = [0, 255, 64, 255];
/// The pass-load clear colour the triangle must overwrite, and the only colour
/// left when the viewport excludes the triangle.
const CLEAR_COLOR: [u8; 4] = [0, 0, 0, 255];
const CLEAR_FLOAT: [f64; 4] = [0.0, 0.0, 0.0, 1.0];

/// Wire handles for the render targets. The exclusion case re-uses the covered
/// target, so it proves the complement on the exact bytes the first draw wrote.
const TARGET_COVERED: u64 = 0x7B01;
const TARGET_DRAW_CONTROL: u64 = 0x7B02;
/// Wire allocation ids for the three render targets and the index page.
const ALLOC_COVERED: u64 = 1;
const ALLOC_DRAW_CONTROL: u64 = 2;
const ALLOC_INDICES: u64 = 3;

const PIPELINE: u64 = 0x7B10;

/// The whole proof (device, three submissions and readbacks) must finish well
/// inside this bound.
const BUDGET: Duration = Duration::from_secs(20);

/// A vertex function that reads only `[[vertex_id]]` and a fragment that writes
/// one constant colour. There is no `[[stage_in]]` on either stage, so the
/// pipeline needs no vertex descriptor and no vertex buffer.
const VERTEXLESS_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct VOut {
    float4 position [[position]];
};

vertex VOut vertexless_vertex(uint vertex_id [[vertex_id]]) {
    // Full-screen triangle: (-1,-1), (3,-1), (-1,3).
    float2 corners[3] = {
        float2(-1.0, -1.0),
        float2( 3.0, -1.0),
        float2(-1.0,  3.0)
    };
    VOut out;
    out.position = float4(corners[vertex_id], 0.0, 1.0);
    return out;
}

fragment float4 vertexless_fragment() {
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
    let source = dir.join("vertexless.metal");
    let air = dir.join("vertexless.air");
    let library = dir.join("vertexless.metallib");
    fs::write(&source, VERTEXLESS_MSL).expect("write MSL source");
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

/// A 2D RGBA8 colour attachment with readable back-storage.
fn rgba8_desc(width: u32, height: u32) -> TextureDesc {
    TextureDesc {
        width,
        height,
        depth: 1,
        mip_levels: 1,
        sample_count: 1,
        array_layers: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsage::color_attachment(),
        label: Some("vertexless-proof".to_string()),
    }
}

/// The three indices name vertex ids only; no vertex buffer exists to fetch.
fn index_bytes() -> Vec<u8> {
    [0u16, 1, 2]
        .iter()
        .flat_map(|index| index.to_le_bytes())
        .collect()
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
        clear_color: CLEAR_FLOAT,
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

fn viewport_in_target() -> Viewport {
    Viewport {
        x: 0.0,
        y: 0.0,
        width: f64::from(EDGE),
        height: f64::from(EDGE),
        near: 0.0,
        far: 1.0,
    }
}

/// A viewport that excludes the triangle while staying inside the attachment.
///
/// The host refuses a translated viewport that leaves the attachment
/// (`device.rs`: "viewport exceeds the render pass attachment extent"), so the
/// exclusion is expressed the only in-contract way left: a 64 x 0.24 viewport at
/// the origin. The triangle is `(-1,-1) (3,-1) (-1,3)` in NDC, so its
/// window-space y is `[0, 0.48]`; a single-sample target samples at pixel
/// centres (`0.5, 1.5, ...`), so no sample is inside the triangle and nothing is
/// rasterized. The armed counter reporting exactly `0` is what proves that
/// reading, rather than assuming it.
fn viewport_excludes_triangle() -> Viewport {
    Viewport {
        x: 0.0,
        y: 0.0,
        width: f64::from(EDGE),
        height: 0.24,
        near: 0.0,
        far: 1.0,
    }
}

/// The registered index page named by the two indexed cases.
fn indexed_commands(target: u64, viewport: Viewport) -> Vec<CommandV3> {
    vec![
        CommandV3::BeginRenderPass(BeginRenderPass {
            colors: vec![colour_attachment(target)],
            depth_stencil: None,
        }),
        CommandV3::SetGraphicsPipeline(PipelineRef {
            pipeline_id: PIPELINE,
        }),
        CommandV3::SetViewport(viewport),
        CommandV3::SetScissor(full_scissor()),
        CommandV3::SetPrimitiveTopology(PrimitiveTopology::TriangleList),
        // No `SetVertexBuffers`: the pipeline installs no vertex descriptor and
        // the vertex function reads only `[[vertex_id]]`.
        CommandV3::SetIndexBuffer(IndexBufferBinding {
            allocation_id: ALLOC_INDICES,
            generation: 1,
            offset: 0,
            length: index_bytes().len() as u64,
            format: IndexFormat::Uint16,
        }),
        CommandV3::DrawIndexed(DrawIndexedState {
            index_count: 3,
            instance_count: 1,
            start_index: 0,
            base_vertex: 0,
            start_instance: 0,
        }),
        CommandV3::EndRenderPass,
    ]
}

/// The non-indexed control: Boot #53's `p1` shape, three vertices and no
/// vertex buffer.
fn draw_commands(target: u64) -> Vec<CommandV3> {
    vec![
        CommandV3::BeginRenderPass(BeginRenderPass {
            colors: vec![colour_attachment(target)],
            depth_stencil: None,
        }),
        CommandV3::SetGraphicsPipeline(PipelineRef {
            pipeline_id: PIPELINE,
        }),
        CommandV3::SetViewport(viewport_in_target()),
        CommandV3::SetScissor(full_scissor()),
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

/// A command list never binds a vertex buffer: that is the property under test.
fn assert_no_vertex_buffers(commands: &[CommandV3]) {
    assert!(
        !commands
            .iter()
            .any(|command| matches!(command, CommandV3::SetVertexBuffers(_))),
        "the vertexless proof must not bind a vertex buffer"
    );
}

/// Registers the converted graphics pipeline. `vertex_layout: None` means the
/// registry installs no `MTLVertexDescriptor` at all.
fn register_pipeline(transport: &DirectMetalTransport, library: &[u8]) {
    let state = PipelineState {
        color_formats: vec![TextureFormat::Rgba8Unorm],
        depth_format: None,
        fragment_entry: Some("vertexless_fragment".to_string()),
        vertex_layout: None,
        ..PipelineState::default()
    }
    .encode(PipelineStage::Graphics);
    transport
        .register_content_hashed_graphics_pipeline(
            PIPELINE,
            library,
            "vertexless_vertex",
            &state,
            PipelineAbi::graphics(None, None),
        )
        .expect("the vertexless pipeline registers");
}

/// Submits one list and waits for the GPU.
fn submit(
    transport: &DirectMetalTransport,
    allocations: &HashMap<(u64, u32), VmBufferId>,
    commands: Vec<CommandV3>,
    sequence: u32,
) {
    let submission = SubmissionV3 {
        sequence,
        list: None,
        commands,
    };
    let (reply, _stats) = transport
        .submit_v3_with_stats(&submission, allocations)
        .unwrap_or_else(|error| panic!("submission {sequence} executes: {error}"));
    assert_eq!(
        reply.status,
        ReplyStatus::Ok,
        "submission {sequence} status"
    );
    transport
        .wait_for_gpu()
        .unwrap_or_else(|error| panic!("submission {sequence} completes: {error}"));
}

/// Asserts every pixel is exactly `expected`; returns the match count.
fn assert_uniform(pixels: &[[u8; 4]], expected: [u8; 4], label: &str) -> usize {
    assert_eq!(pixels.len(), PIXELS, "{label}: pixel count");
    let mut covered = 0usize;
    for (index, actual) in pixels.iter().enumerate() {
        assert_eq!(
            *actual, expected,
            "{label}: pixel {index} is {actual:?}, expected {expected:?}"
        );
        if *actual == expected {
            covered += 1;
        }
    }
    covered
}

/// The per-draw hardware visibility counts recorded for the last submission.
fn armed_samples() -> Vec<u64> {
    device::draw_visibility()
        .into_iter()
        .map(|row| row.samples_passed)
        .collect()
}

#[test]
fn a_vertexless_converted_pipeline_covers_every_pixel_and_a_clipped_viewport_covers_none() {
    let started = Instant::now();
    let dir = TempDir::new("vertexless-fullscreen");
    let Some(library) = compile_metallib(dir.path()) else {
        eprintln!("PARTIAL: Apple Metal toolchain (metal/metallib) not found; proof skipped");
        return;
    };

    // Arm the production tracer before the first submission so the hardware
    // visibility counter is available. `trace::reset` returns the cached flag
    // to unread, as in `draw_probe_truth_gpu`.
    // SAFETY: this test binary runs one test at a time and the flag is read
    // once, after `reset`.
    unsafe {
        std::env::set_var(trace::DRAW_TRACE_ENV, "1");
    }
    trace::reset();

    // The zero-copy index page is declared before the transport so it outlives
    // every submission the transport drains.
    let indices = index_bytes();
    let mut index_page = HostPage::new(16 * 1024);
    index_page.write(0, &indices);

    let Some(transport) = open_transport() else {
        return;
    };
    register_pipeline(&transport, &library);

    let mut allocations = HashMap::new();
    for (handle, allocation_id) in [
        (TARGET_COVERED, ALLOC_COVERED),
        (TARGET_DRAW_CONTROL, ALLOC_DRAW_CONTROL),
    ] {
        transport
            .register_registry_texture(handle, rgba8_desc(EDGE, EDGE))
            .expect("the vertexless target must create");
        allocations.insert((allocation_id, 1), VmBufferId(handle));
    }
    // SAFETY: the page is a live, 16 KiB-aligned allocation that outlives the
    // transport.
    let index_id = unsafe { transport.register_zerocopy(index_page.raw(), 16 * 1024) }
        .expect("index page must register");
    allocations.insert((ALLOC_INDICES, 1), index_id);

    // Case 1: full-viewport vertexless draw. Every pixel is the constant colour
    // and the armed counter sees samples.
    draw_probe::reset();
    device::reset_draw_visibility();
    let covered_commands = indexed_commands(ALLOC_COVERED, viewport_in_target());
    assert_no_vertex_buffers(&covered_commands);
    submit(&transport, &allocations, covered_commands, 1);
    let covered_pixels = transport
        .read_registered_texture_rgba8(TARGET_COVERED)
        .expect("covered target readback");
    let covered = assert_uniform(&covered_pixels, COVER_COLOR, "covered");
    let covered_row = draw_probe::pipeline(PIPELINE).expect("the covered draw publishes a row");
    assert_eq!(
        covered_row.visibility_draws, 1,
        "one indexed draw was armed: {covered_row:?}"
    );
    let covered_samples = covered_row.visibility_samples_passed;
    assert!(
        covered_samples > 0,
        "a vertexless full-screen draw passes visibility samples: {covered_row:?}"
    );
    let covered_per_draw = armed_samples();
    assert_eq!(covered_per_draw.len(), 1, "{covered_per_draw:?}");
    assert_eq!(covered_per_draw[0], covered_samples);

    // Case 2: the same pipeline, index buffer and target with a viewport the
    // triangle cannot reach (see `viewport_excludes_triangle`). Every pixel is
    // back to the exact clear colour and the armed counter reports exactly zero.
    draw_probe::reset();
    device::reset_draw_visibility();
    let excluded_commands = indexed_commands(ALLOC_COVERED, viewport_excludes_triangle());
    assert_no_vertex_buffers(&excluded_commands);
    submit(&transport, &allocations, excluded_commands, 2);
    let excluded_pixels = transport
        .read_registered_texture_rgba8(TARGET_COVERED)
        .expect("excluded target readback");
    let excluded_covered = assert_uniform(&excluded_pixels, CLEAR_COLOR, "excluded");
    let excluded_row = draw_probe::pipeline(PIPELINE).expect("the excluded draw publishes a row");
    assert_eq!(
        excluded_row.visibility_draws, 1,
        "the excluded indexed draw was still armed: {excluded_row:?}"
    );
    assert_eq!(
        excluded_row.visibility_samples_passed, 0,
        "a viewport the triangle cannot reach passes no samples: {excluded_row:?}"
    );
    assert_eq!(
        armed_samples(),
        vec![0],
        "the per-draw count is exactly zero"
    );

    // Case 3: Boot #53's `p1` shape, a non-indexed `Draw` with no vertex
    // buffer. It must also cover every pixel, and since Cycle 28B the device
    // arms a visibility slot for a `Draw`-only pass exactly as it does for an
    // indexed one, so this vertexless draw is measured instead of skipped.
    draw_probe::reset();
    device::reset_draw_visibility();
    let control_commands = draw_commands(ALLOC_DRAW_CONTROL);
    assert_no_vertex_buffers(&control_commands);
    submit(&transport, &allocations, control_commands, 3);
    let control_pixels = transport
        .read_registered_texture_rgba8(TARGET_DRAW_CONTROL)
        .expect("draw control target readback");
    let control_covered = assert_uniform(&control_pixels, COVER_COLOR, "draw control");
    let control_row =
        draw_probe::pipeline(PIPELINE).expect("the Draw-only pass publishes a row");
    assert_eq!(
        control_row.visibility_draws, 1,
        "one non-indexed draw was armed: {control_row:?}"
    );
    // The full-screen triangle covers every pixel, so the armed counter must
    // report exactly one sample per pixel. A pass that armed no slot would
    // publish zero draws, and a boolean `MTLVisibilityResultMode` would publish
    // a count unrelated to the target size.
    let control_samples = control_row.visibility_samples_passed;
    assert_eq!(
        control_samples, PIXELS as u64,
        "a Draw-only pass passes one visibility sample per covered pixel: {control_row:?}"
    );
    assert_eq!(
        armed_samples(),
        vec![PIXELS as u64],
        "the per-draw count for the Draw-only pass is the pixel count"
    );

    transport
        .wait_for_gpu()
        .expect("GPU idle before the proof ends");
    transport
        .unregister_buffer(index_id)
        .expect("unregister the index page");

    // One fixed line, then a bounded elapsed check.
    let elapsed = started.elapsed();
    eprintln!("vertexless proof: covered={covered} of {PIXELS} armed_samples={covered_samples}");
    eprintln!(
        "vertexless proof detail: excluded_clear={excluded_covered} of {PIXELS} \
         excluded_samples=0 draw_control_covered={control_covered} of {PIXELS} \
         draw_control_samples={control_samples} elapsed_ms={}",
        elapsed.as_millis()
    );
    assert!(
        elapsed < BUDGET,
        "the vertexless proof took {} ms, budget {} ms",
        elapsed.as_millis(),
        BUDGET.as_millis()
    );
}
