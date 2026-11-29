//! Cycle 22 hardware proof: indexed draws and clears execute on the real GPU
//! with exact pixels.
//!
//! Boot #41 reported `draw_indexed_encoded = 0`, `clear_ops_encoded = 0` and a
//! black swapchain, so nothing in that boot proved an indexed draw or a clear
//! ever reached Metal. These four cases pin the behaviour on an offscreen 64x64
//! RGBA8 target (and one `Depth32Float` attachment) with exact per-pixel
//! readback, never an average:
//!
//! * a 16-bit `DrawIndexed` with a non-zero `start_index` (a junk prefix in the
//!   index buffer) and a non-zero `base_vertex` (decoy vertices before the real
//!   ones), drawing four coloured quads into four quadrants;
//! * the same for 32-bit indices with different decoys and offsets, so the
//!   element width and both offsets are exercised independently;
//! * the documented standalone clear contract (a render pass whose colour load
//!   action is `Clear`) with the exact expected colour and alpha;
//! * a mid-pass `ClearRenderTargetView` folded into a continuation pass, where
//!   the post-clear area is exactly the clear colour and a draw after the clear
//!   survives;
//! * `ClearDepthStencilView` to an exact `0.25` depth, proved by a following
//!   `Equal` depth test at `0.25` that draws and a control at `0.75` that must
//!   not.
//!
//! The test also feeds the same command lists to `trace::note_submission_work`,
//! so the bounded indexed/dispatch/clear detail is proved against commands the
//! GPU actually executed. It arms the work-detail log only
//! (`trace::set_work_details_only`), never the device-side tracer: the device's
//! traced path makes `commit_async` wait synchronously in `waitUntilCompleted`,
//! and that wait is what stalled Boot #42's multi-case run. Each case runs on
//! its own device and transport, under a bounded watchdog that names the case
//! and stage if a submission ever fails to complete instead of spinning.
//!
//! No title asset, path or payload appears here: synthetic buffers and one
//! small MSL program only.
//!
//! Run serialised (the harness takes the GPU lock):
//! ```text
//! export PATH="/opt/homebrew/opt/rustup/bin:$PATH";
//! cargo test --locked -p victory-metal --target aarch64-apple-darwin \
//!   --test indexed_clear_gpu -- --test-threads=1 --nocapture
//! ```

#![cfg(target_os = "macos")]

use std::collections::HashMap;
use std::ffi::c_void;
use std::fs;
use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::ptr::null_mut;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use victory_metal::MetalTransport;
use victory_metal::VmBufferId;
use victory_metal::macos::device::{DirectMetalTransport, PipelineAbi};
use victory_metal::macos::registry::{
    PipelineStage, PipelineState, TextureDesc, TextureDimension, TextureFormat, TextureUsage,
};
use victory_metal::macos::trace;
use victory_metal::macos::vertex_layout::{
    VertexAttribute, VertexFormat, VertexLayout, VertexSlot, VertexStepFunction,
};
use victory_metal::wire::ReplyStatus;
use victory_metal::wire_v3::{
    BeginRenderPass, ClearDepthStencilView, ClearRenderTargetView, ColorAttachment, CommandV3,
    CompareFunction, DepthStencilAttachment, DepthStencilState, DrawIndexedState, DrawState,
    IndexBufferBinding, IndexFormat, LoadOp, PipelineRef, PrimitiveTopology, ScissorRect,
    StencilFaceState, StencilOperation, StoreOp, SubmissionV3, VertexBuffer, VertexBufferSet,
    Viewport,
};

const EDGE: u32 = 64;
const PIXELS: usize = (EDGE * EDGE) as usize;

/// `float2` position + `float4` colour, interleaved.
const VERTEX_STRIDE: u32 = 24;
/// `float2` position + `float` depth + `float4` colour.
const DEPTH_VERTEX_STRIDE: u32 = 28;

const INDEXED_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct VIn {
    float2 position [[attribute(0)]];
    float4 color [[attribute(1)]];
};

struct VOut {
    float4 position [[position]];
    float4 color [[flat]];
};

vertex VOut indexed_vertex(VIn in [[stage_in]]) {
    VOut out;
    out.position = float4(in.position, 0.0, 1.0);
    out.color = in.color;
    return out;
}

fragment float4 indexed_fragment(VOut in [[stage_in]]) {
    return float4(in.color.rgb, 1.0);
}

struct DIn {
    float2 position [[attribute(0)]];
    float depth [[attribute(1)]];
    float4 color [[attribute(2)]];
};

struct DOut {
    float4 position [[position]];
    float4 color [[flat]];
};

vertex DOut depth_vertex(DIn in [[stage_in]]) {
    DOut out;
    out.position = float4(in.position, in.depth, 1.0);
    out.color = in.color;
    return out;
}

fragment float4 depth_fragment(DOut in [[stage_in]]) {
    return float4(in.color.rgb, 1.0);
}
"#;

// Exact unorm8 values: 0.25 -> 64, 0.75 -> 191, 1.0 -> 255. The values avoid
// the 127.5/63.75/191.25 rounding ties that would make the assertion
// implementation-defined.
const QUARTER: u8 = 64;
const THREE_QUARTERS: u8 = 191;

const RED: [u8; 4] = [255, 0, 0, 255];
const GREEN: [u8; 4] = [0, 255, 0, 255];
const BLUE: [u8; 4] = [0, 0, 255, 255];
const YELLOW: [u8; 4] = [255, 255, 0, 255];
const MAGENTA: [u8; 4] = [255, 0, 255, 255];
const CYAN: [u8; 4] = [0, 255, 255, 255];
const ORANGE: [u8; 4] = [255, 128, 0, 255];
const WHITE: [u8; 4] = [255, 255, 255, 255];
const BLACK: [u8; 4] = [0, 0, 0, 255];

const HANDLE_INDEXED: u64 = 0x7301;
const HANDLE_DEPTH: u64 = 0x7302;

// Wire allocation ids, mapped to real objects in each test's snapshot.
const ALLOC_TARGET_U16: u64 = 1;
const ALLOC_VERTEX_U16: u64 = 2;
const ALLOC_INDEX_U16: u64 = 3;
const ALLOC_TARGET_U32: u64 = 4;
const ALLOC_VERTEX_U32: u64 = 5;
const ALLOC_INDEX_U32: u64 = 6;
const ALLOC_TARGET_CLEAR: u64 = 7;
const ALLOC_TARGET_CONTINUATION: u64 = 8;
const ALLOC_TARGET_DEPTH: u64 = 9;
const ALLOC_DEPTH: u64 = 10;
const ALLOC_DEPTH_VERTEX: u64 = 11;
const ALLOC_DEPTH_VERTEX_FAR: u64 = 12;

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
    let source = dir.join("indexed_clear.metal");
    let air = dir.join("indexed_clear.air");
    let library = dir.join("indexed_clear.metallib");
    fs::write(&source, INDEXED_MSL).expect("write MSL source");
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
        // SAFETY: `self.ptr` came from `posix_memalign` and is unregistered
        // before this guard drops.
        unsafe { free(self.ptr) };
    }
}

/// A 2D RGBA8 storage texture with a colour-attachment usage.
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
        label: Some("indexed-clear-proof".to_string()),
    }
}

/// A 2D `Depth32Float` attachment that a shader may also read.
fn depth_desc(width: u32, height: u32) -> TextureDesc {
    TextureDesc {
        width,
        height,
        depth: 1,
        mip_levels: 1,
        sample_count: 1,
        array_layers: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Depth32Float,
        usage: TextureUsage::depth_attachment(),
        label: Some("indexed-clear-depth".to_string()),
    }
}

fn float_format(components: u8) -> VertexFormat {
    VertexFormat::with_components(VertexFormat::FLOAT, components).unwrap()
}

/// The interleaved `float2` position + `float4` colour layout.
fn colour_layout() -> VertexLayout {
    VertexLayout::from_attributes_and_slots(
        vec![
            VertexAttribute {
                index: 0,
                format: float_format(2),
                offset: 0,
                buffer_index: 0,
                stride: VERTEX_STRIDE,
            },
            VertexAttribute {
                index: 1,
                format: float_format(4),
                offset: 8,
                buffer_index: 0,
                stride: VERTEX_STRIDE,
            },
        ],
        vec![VertexSlot {
            buffer_index: 0,
            stride: VERTEX_STRIDE,
            step_function: VertexStepFunction::PerVertex,
            step_rate: 1,
        }],
    )
    .expect("colour layout")
}

/// The `float2` position + `float` depth + `float4` colour layout.
fn depth_layout() -> VertexLayout {
    VertexLayout::from_attributes_and_slots(
        vec![
            VertexAttribute {
                index: 0,
                format: float_format(2),
                offset: 0,
                buffer_index: 0,
                stride: DEPTH_VERTEX_STRIDE,
            },
            VertexAttribute {
                index: 1,
                format: float_format(1),
                offset: 8,
                buffer_index: 0,
                stride: DEPTH_VERTEX_STRIDE,
            },
            VertexAttribute {
                index: 2,
                format: float_format(4),
                offset: 12,
                buffer_index: 0,
                stride: DEPTH_VERTEX_STRIDE,
            },
        ],
        vec![VertexSlot {
            buffer_index: 0,
            stride: DEPTH_VERTEX_STRIDE,
            step_function: VertexStepFunction::PerVertex,
            step_rate: 1,
        }],
    )
    .expect("depth layout")
}

fn encoded_state(
    layout: &VertexLayout,
    fragment_entry: &str,
    depth_format: Option<TextureFormat>,
) -> Vec<u8> {
    let mut state = PipelineState {
        color_formats: vec![TextureFormat::Rgba8Unorm],
        depth_format,
        fragment_entry: Some(fragment_entry.to_string()),
        ..PipelineState::default()
    }
    .encode(PipelineStage::Graphics);
    layout.append_to(&mut state);
    state
}

fn bytes_of(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// Builds `count` interleaved vertices from `(position, colour)` pairs.
fn colour_vertices(vertices: &[([f32; 2], [f32; 4])]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(vertices.len() * VERTEX_STRIDE as usize);
    for (position, color) in vertices {
        bytes.extend_from_slice(&bytes_of(&[position[0], position[1]]));
        bytes.extend_from_slice(&bytes_of(color));
    }
    bytes
}

fn depth_vertices(vertices: &[([f32; 2], f32, [f32; 4])]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(vertices.len() * DEPTH_VERTEX_STRIDE as usize);
    for (position, depth, color) in vertices {
        bytes.extend_from_slice(&bytes_of(&[position[0], position[1]]));
        bytes.extend_from_slice(&bytes_of(&[*depth]));
        bytes.extend_from_slice(&bytes_of(color));
    }
    bytes
}

fn colour_attachment(allocation_id: u64, load: LoadOp, clear: [f64; 4]) -> ColorAttachment {
    ColorAttachment {
        view_format: 0,
        allocation_id,
        generation: 1,
        mip_level: 0,
        slice: 0,
        load,
        store: StoreOp::Store,
        clear_color: clear,
    }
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

fn stencil_keep() -> StencilFaceState {
    StencilFaceState {
        fail: StencilOperation::Keep,
        depth_fail: StencilOperation::Keep,
        pass: StencilOperation::Keep,
        func: CompareFunction::Always,
        read_mask: 0xff,
        write_mask: 0xff,
    }
}

fn depth_state(func: CompareFunction, write: bool) -> DepthStencilState {
    DepthStencilState {
        depth_enable: true,
        depth_write: write,
        depth_func: func,
        stencil_enable: false,
        front: stencil_keep(),
        back: stencil_keep(),
    }
}

fn pixel(pixels: &[[u8; 4]], x: u32, y: u32) -> [u8; 4] {
    pixels[(y * EDGE + x) as usize]
}

fn assert_pixel(pixels: &[[u8; 4]], x: u32, y: u32, expected: [u8; 4], label: &str) {
    let actual = pixel(pixels, x, y);
    assert_eq!(actual, expected, "{label} pixel ({x},{y})");
}

/// Asserts an 8x8 interior block is exactly one colour.
fn assert_block(pixels: &[[u8; 4]], x: u32, y: u32, expected: [u8; 4], label: &str) {
    for row in y..y + 8 {
        for column in x..x + 8 {
            assert_pixel(pixels, column, row, expected, label);
        }
    }
}

fn assert_uniform(pixels: &[[u8; 4]], expected: [u8; 4], label: &str) {
    assert_eq!(pixels.len(), PIXELS, "{label} pixel count");
    for (index, actual) in pixels.iter().enumerate() {
        assert_eq!(*actual, expected, "{label} pixel {index}");
    }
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

// ---------------------------------------------------------------------------
// Bounded run and teardown discipline.
//
// Boot #42's proof could spin forever inside the device's `waitUntilCompleted`
// (`commit_async`, device.rs) or `wait_for_gpu`; a killed process left the GPU
// driver wedged for the next case. Every case now:
//
// * runs under a watchdog that aborts after [`CASE_TIMEOUT`] with a named case
//   and stage, so a stalled submission fails bounded instead of hanging the
//   whole test binary;
// * declares its zero-copy [`HostPage`]s *before* the transport, so on the
//   normal path and on an unwinding panic the transport is dropped (and drains
//   the GPU) before the host memory is freed;
// * waits for the GPU before unregistering a page, never the other way round.
// ---------------------------------------------------------------------------

/// Hard bound for one case. A submission that has not completed by then is a
/// device-side stall, not a test teardown.
const CASE_TIMEOUT: Duration = Duration::from_secs(60);

const STAGE_SETUP: u8 = 0;
const STAGE_REGISTER: u8 = 1;
const STAGE_SUBMIT: u8 = 2;
const STAGE_READBACK: u8 = 3;
const STAGE_ASSERT: u8 = 4;
const STAGE_TEARDOWN: u8 = 5;

fn stage_name(stage: u8) -> &'static str {
    match stage {
        STAGE_SETUP => "setup",
        STAGE_REGISTER => "register",
        STAGE_SUBMIT => "submit",
        STAGE_READBACK => "readback",
        STAGE_ASSERT => "assert",
        STAGE_TEARDOWN => "teardown",
        _ => "unknown",
    }
}

/// Per-case watchdog: turns an unbounded GPU wait into a bounded, named abort.
///
/// The device blocks in `-[MTLCommandBuffer waitUntilCompleted]` from
/// `commit_async` (trace readback) or from `wait_for_gpu`; neither is a test
/// bug, so no test-side teardown can break the wait. Aborting the test process
/// after [`CASE_TIMEOUT`] keeps `cargo test` from spinning at 100% CPU and
/// names the case and stage that stalled.
struct Watchdog {
    case: &'static str,
    stage: Arc<AtomicU8>,
    done: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl Watchdog {
    fn start(case: &'static str) -> Self {
        let stage = Arc::new(AtomicU8::new(STAGE_SETUP));
        let done = Arc::new(AtomicBool::new(false));
        let watch_stage = Arc::clone(&stage);
        let watch_done = Arc::clone(&done);
        let handle = std::thread::spawn(move || {
            let deadline = Instant::now() + CASE_TIMEOUT;
            loop {
                if watch_done.load(Ordering::Relaxed) {
                    return;
                }
                if Instant::now() >= deadline {
                    eprintln!(
                        "indexed_clear_gpu: FAIL case={case} stage={} \
                         reason=watchdog-timeout-{}s: the submission never \
                         completed; the wait is in the device \
                         (waitUntilCompleted/wait_for_gpu), not in test teardown",
                        stage_name(watch_stage.load(Ordering::Relaxed)),
                        CASE_TIMEOUT.as_secs()
                    );
                    std::process::abort();
                }
                std::thread::sleep(Duration::from_millis(100));
            }
        });
        Self {
            case,
            stage,
            done,
            handle: Some(handle),
        }
    }

    fn stage(&self, stage: u8) {
        self.stage.store(stage, Ordering::Relaxed);
    }

    fn case(&self) -> &'static str {
        self.case
    }
}

impl Drop for Watchdog {
    fn drop(&mut self) {
        self.done.store(true, Ordering::Relaxed);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// Owns one case's device so the teardown order is explicit and testable.
///
/// The inner transport's own `Drop` drains the GPU; this wrapper exists so the
/// intent is visible in the case and the watchdog can mark the teardown stage.
/// Host pages must be declared *before* this value, so they are freed after the
/// drain on both the normal and the panic path.
struct CaseTransport(Option<DirectMetalTransport>);

impl CaseTransport {
    fn lift(transport: DirectMetalTransport) -> Self {
        Self(Some(transport))
    }

    fn inner(&self) -> &DirectMetalTransport {
        self.0.as_ref().expect("transport is installed")
    }
}

impl Deref for CaseTransport {
    type Target = DirectMetalTransport;

    fn deref(&self) -> &Self::Target {
        self.inner()
    }
}

impl Drop for CaseTransport {
    fn drop(&mut self) {
        if let Some(transport) = self.0.as_ref() {
            // Drain before the zero-copy pages (declared before this value)
            // are freed. This is the documented teardown: the proof never
            // drops a transport with a committed buffer still in flight.
            let _ = transport.wait_for_gpu();
        }
    }
}

/// Resets every process-wide trace structure the proof asserts over, so a case
/// that follows another starts from a clean report. `trace::reset` alone leaves
/// the ABI, depth and descriptor-table telemetry of an earlier case behind.
///
/// The proof records the wire parameters through `note_submission_work` only:
/// arming the device tracer would make `commit_async` wait synchronously for a
/// readback, coupling this hardware proof to the device's traced wait path.
fn reset_case_trace() {
    trace::reset();
    trace::reset_draw_depth();
    trace::reset_stage_abi_telemetry();
    trace::reset_abi_binding_telemetry();
    trace::reset_descriptor_table_refusal_census();
    trace::set_work_details_only(true);
}

/// Submits one command list and waits for the GPU.
fn submit(
    transport: &DirectMetalTransport,
    allocations: &HashMap<(u64, u32), VmBufferId>,
    commands: Vec<CommandV3>,
    sequence: u32,
    watchdog: &Watchdog,
) {
    let submission = SubmissionV3 {
        sequence,
        list: None,
        commands,
    };
    watchdog.stage(STAGE_SUBMIT);
    let (reply, _stats) = transport
        .submit_v3_with_stats(&submission, allocations)
        .unwrap_or_else(|error| panic!("{}: submission executes: {error}", watchdog.case()));
    assert_eq!(
        reply.status,
        ReplyStatus::Ok,
        "{}: submission status",
        watchdog.case()
    );
    transport
        .wait_for_gpu()
        .unwrap_or_else(|error| panic!("{}: GPU completes: {error}", watchdog.case()));
}

/// Registers a texture and maps the wire allocation id to it.
fn register_target(
    transport: &DirectMetalTransport,
    handle: u64,
    allocation_id: u64,
    desc: TextureDesc,
    allocations: &mut HashMap<(u64, u32), VmBufferId>,
) {
    transport
        .register_registry_texture(handle, desc)
        .expect("registry texture must create");
    allocations.insert((allocation_id, 1), VmBufferId(handle));
}

/// 16-bit and 32-bit index data with a junk prefix, plus the exact draw state.
struct IndexedCase {
    index_bytes: Vec<u8>,
    format: IndexFormat,
    element_bytes: u64,
    prefix_indices: u32,
    index_count: u32,
    base_vertex: i32,
    decoys: usize,
    vertices: Vec<([f32; 2], [f32; 4])>,
}

/// Four axis-aligned quads, one per quadrant, each with a flat colour.
///
/// The quadrants leave a cross-shaped gap so a pixel in the gap proves no
/// extra geometry (a junk prefix triangle) was drawn when `first_index` is
/// honoured.
fn quadrant_vertices(colors: [[f32; 4]; 4]) -> Vec<([f32; 2], [f32; 4])> {
    let quadrants = [
        // bottom-left, bottom-right, top-left, top-right (Metal NDC, y up).
        ([-0.9f32, -0.9], [-0.1f32, -0.1]),
        ([0.1f32, -0.9], [0.9f32, -0.1]),
        ([-0.9f32, 0.1], [-0.1f32, 0.9]),
        ([0.1f32, 0.1], [0.9f32, 0.9]),
    ];
    let mut vertices = Vec::with_capacity(16);
    for (index, (minimum, maximum)) in quadrants.iter().enumerate() {
        let color = colors[index];
        for (x, y) in [
            (minimum[0], minimum[1]),
            (maximum[0], minimum[1]),
            (maximum[0], maximum[1]),
            (minimum[0], maximum[1]),
        ] {
            vertices.push(([x, y], color));
        }
    }
    vertices
}

/// The 24 indices (four quads, two triangles each) appended to a junk prefix.
fn quadrant_indices_u16(prefix: &[u16]) -> Vec<u8> {
    let mut indices = prefix.to_vec();
    for quad in 0..4u16 {
        let base = quad * 4;
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    indices
        .iter()
        .flat_map(|index| index.to_le_bytes())
        .collect()
}

fn quadrant_indices_u32(prefix: &[u32]) -> Vec<u8> {
    let mut indices = prefix.to_vec();
    for quad in 0..4u32 {
        let base = quad * 4;
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    indices
        .iter()
        .flat_map(|index| index.to_le_bytes())
        .collect()
}

fn indexed_case(format: IndexFormat) -> IndexedCase {
    match format {
        IndexFormat::Uint16 => {
            // Two decoys before the real vertices, a three-index junk prefix,
            // and a non-zero base vertex. A host that ignored either offset
            // would fetch the decoys or draw the prefix triangle.
            let mut vertices = vec![
                ([5.0f32, 5.0], [1.0f32, 0.0, 1.0, 1.0]),
                ([5.0f32, 5.0], [1.0f32, 0.0, 1.0, 1.0]),
            ];
            vertices.extend(quadrant_vertices([
                [1.0, 0.0, 0.0, 1.0], // red
                [0.0, 1.0, 0.0, 1.0], // green
                [0.0, 0.0, 1.0, 1.0], // blue
                [1.0, 1.0, 0.0, 1.0], // yellow
            ]));
            IndexedCase {
                index_bytes: quadrant_indices_u16(&[0, 5, 10]),
                format,
                element_bytes: 2,
                prefix_indices: 3,
                index_count: 24,
                base_vertex: 2,
                decoys: 2,
                vertices,
            }
        }
        IndexFormat::Uint32 => {
            // A different decoy count, prefix length and base vertex, so the
            // 32-bit case is not a copy of the 16-bit one.
            let mut vertices = vec![([5.0f32, 5.0], [1.0f32, 1.0, 1.0, 1.0])];
            vertices.extend(quadrant_vertices([
                [1.0, 0.0, 1.0, 1.0], // magenta
                [0.0, 1.0, 1.0, 1.0], // cyan
                [1.0, 0.5, 0.0, 1.0], // orange
                [1.0, 1.0, 1.0, 1.0], // white
            ]));
            IndexedCase {
                index_bytes: quadrant_indices_u32(&[0]),
                format,
                element_bytes: 4,
                prefix_indices: 1,
                index_count: 24,
                base_vertex: 1,
                decoys: 1,
                vertices,
            }
        }
    }
}

/// Builds the single `DrawIndexed` command list for one indexed case.
#[allow(clippy::too_many_arguments)]
fn indexed_commands(
    pipeline_id: u64,
    target_allocation: u64,
    vertex_allocation: u64,
    vertex_bytes: u64,
    index_allocation: u64,
    index_bytes: u64,
    case: &IndexedCase,
) -> Vec<CommandV3> {
    vec![
        CommandV3::BeginRenderPass(BeginRenderPass {
            colors: vec![colour_attachment(
                target_allocation,
                LoadOp::Clear,
                [0.0, 0.0, 0.0, 1.0],
            )],
            depth_stencil: None,
        }),
        CommandV3::SetGraphicsPipeline(PipelineRef { pipeline_id }),
        CommandV3::SetViewport(full_viewport()),
        CommandV3::SetScissor(full_scissor()),
        CommandV3::SetPrimitiveTopology(PrimitiveTopology::TriangleList),
        CommandV3::SetVertexBuffers(VertexBufferSet {
            start_slot: 0,
            buffers: vec![VertexBuffer {
                allocation_id: vertex_allocation,
                generation: 1,
                offset: 0,
                stride: VERTEX_STRIDE,
                length: vertex_bytes,
            }],
        }),
        CommandV3::SetIndexBuffer(IndexBufferBinding {
            allocation_id: index_allocation,
            generation: 1,
            offset: 0,
            length: index_bytes,
            format: case.format,
        }),
        CommandV3::DrawIndexed(DrawIndexedState {
            index_count: case.index_count,
            instance_count: 1,
            start_index: case.prefix_indices,
            base_vertex: case.base_vertex,
            start_instance: 0,
        }),
        CommandV3::EndRenderPass,
    ]
}

/// Asserts the four quadrant colours and the untouched cross-shaped gap.
fn assert_quadrants(pixels: &[[u8; 4]], colors: [&[u8; 4]; 4], label: &str) {
    // Interior blocks: bottom-left, bottom-right, top-left, top-right.
    assert_block(pixels, 12, 44, *colors[0], &format!("{label} bottom-left"));
    assert_block(pixels, 44, 44, *colors[1], &format!("{label} bottom-right"));
    assert_block(pixels, 12, 12, *colors[2], &format!("{label} top-left"));
    assert_block(pixels, 44, 12, *colors[3], &format!("{label} top-right"));
    // The gap between the quads stays the opaque black clear: a junk-prefix
    // triangle drawn because `first_index` was ignored would cover it.
    for (x, y) in [(32, 32), (32, 8), (8, 32)] {
        assert_pixel(pixels, x, y, BLACK, &format!("{label} gap"));
    }
}

fn install_pipelines(transport: &DirectMetalTransport, metallib: &[u8]) {
    transport
        .register_content_hashed_graphics_pipeline(
            HANDLE_INDEXED,
            metallib,
            "indexed_vertex",
            &encoded_state(&colour_layout(), "indexed_fragment", None),
            PipelineAbi::graphics(None, None),
        )
        .expect("indexed pipeline must register");
    transport
        .register_content_hashed_graphics_pipeline(
            HANDLE_DEPTH,
            metallib,
            "depth_vertex",
            &encoded_state(
                &depth_layout(),
                "depth_fragment",
                Some(TextureFormat::Depth32Float),
            ),
            PipelineAbi::graphics(None, None),
        )
        .expect("depth pipeline must register");
}

/// `DrawIndexed` with 16-bit indices, a junk prefix and a non-zero
/// `base_vertex` draws four exact quadrants.
#[test]
fn a_16bit_indexed_draw_with_base_vertex_and_first_index_draws_exact_quadrants() {
    reset_case_trace();
    let watchdog = Watchdog::start("u16-indexed");
    let dir = TempDir::new("indexed-u16");
    let Some(metallib) = compile_metallib(dir.path()) else {
        eprintln!("PARTIAL: Apple Metal toolchain (metal/metallib) not found; proof skipped");
        return;
    };

    // The zero-copy pages are declared before the transport so the transport
    // (which drains the GPU in its own `Drop`) is destroyed first on both the
    // normal and the unwinding-panic path. Freeing a page the GPU still reads
    // is the one use-after-free this proof must never risk.
    let case = indexed_case(IndexFormat::Uint16);
    let vertex_bytes = colour_vertices(&case.vertices);
    let mut vertex_page = HostPage::new(16 * 1024);
    vertex_page.write(0, &vertex_bytes);
    let mut index_page = HostPage::new(16 * 1024);
    index_page.write(0, &case.index_bytes);

    let Some(transport) = open_transport() else {
        return;
    };
    let transport = CaseTransport::lift(transport);
    install_pipelines(&transport, &metallib);

    watchdog.stage(STAGE_REGISTER);
    let mut allocations = HashMap::new();
    register_target(
        &transport,
        0x7401,
        ALLOC_TARGET_U16,
        rgba8_desc(EDGE, EDGE),
        &mut allocations,
    );

    // SAFETY: the pages are live, 16 KiB-aligned allocations that outlive the
    // transport (declared above it).
    let vertex_id = unsafe { transport.register_zerocopy(vertex_page.raw(), 16 * 1024) }
        .expect("vertex page must register");
    // SAFETY: same as above.
    let index_id = unsafe { transport.register_zerocopy(index_page.raw(), 16 * 1024) }
        .expect("index page must register");
    allocations.insert((ALLOC_VERTEX_U16, 1), vertex_id);
    allocations.insert((ALLOC_INDEX_U16, 1), index_id);

    let commands = indexed_commands(
        HANDLE_INDEXED,
        ALLOC_TARGET_U16,
        ALLOC_VERTEX_U16,
        vertex_bytes.len() as u64,
        ALLOC_INDEX_U16,
        case.index_bytes.len() as u64,
        &case,
    );
    trace::note_submission_work(&commands);

    let before = transport.encode_counters();
    submit(&transport, &allocations, commands, 1, &watchdog);
    let after = transport.encode_counters();
    assert_eq!(
        after.draws_indexed,
        before.draws_indexed + 1,
        "one indexed draw reached Metal"
    );
    assert_eq!(
        after.draws, before.draws,
        "the indexed draw did not masquerade as a non-indexed draw"
    );

    watchdog.stage(STAGE_READBACK);
    let pixels = transport
        .read_registered_texture_rgba8(0x7401)
        .expect("16-bit indexed target readback");
    watchdog.stage(STAGE_ASSERT);
    assert_quadrants(&pixels, [&RED, &GREEN, &BLUE, &YELLOW], "u16");

    // The wire detail names the exact parameters of the draw the GPU executed.
    let evidence = trace::work_trace_evidence();
    assert_eq!(evidence.indexed_traced, 1, "{evidence:?}");
    let detail = evidence.indexed_draws[0];
    assert_eq!(detail.ordinal, 1);
    assert_eq!(detail.index_count, 24);
    assert_eq!(detail.instance_count, 1);
    assert_eq!(detail.first_index, 3);
    assert_eq!(detail.base_vertex, 2);
    assert_eq!(detail.index_format, trace::INDEX_FORMAT_UINT16);
    assert_eq!(u64::from(detail.index_element_bytes), case.element_bytes);
    eprintln!(
        "indexed_clear_gpu: u16 {} decoys={} drew_indexed={}",
        detail.line(),
        case.decoys,
        after.draws_indexed
    );

    // Unregister only after the GPU is idle: the submit above already waited,
    // and the explicit barrier documents the contract.
    watchdog.stage(STAGE_TEARDOWN);
    transport
        .wait_for_gpu()
        .expect("GPU idle before unregistering a page");
    for id in [vertex_id, index_id] {
        transport
            .unregister_buffer(id)
            .expect("unregister a test page");
    }
}

/// `DrawIndexed` with 32-bit indices uses a different prefix, base vertex and
/// decoy count, so neither offset can be ignored.
#[test]
fn a_32bit_indexed_draw_with_base_vertex_and_first_index_draws_exact_quadrants() {
    reset_case_trace();
    let watchdog = Watchdog::start("u32-indexed");
    let dir = TempDir::new("indexed-u32");
    let Some(metallib) = compile_metallib(dir.path()) else {
        eprintln!("PARTIAL: Apple Metal toolchain (metal/metallib) not found; proof skipped");
        return;
    };

    let case = indexed_case(IndexFormat::Uint32);
    let vertex_bytes = colour_vertices(&case.vertices);
    let mut vertex_page = HostPage::new(16 * 1024);
    vertex_page.write(0, &vertex_bytes);
    let mut index_page = HostPage::new(16 * 1024);
    index_page.write(0, &case.index_bytes);

    let Some(transport) = open_transport() else {
        return;
    };
    let transport = CaseTransport::lift(transport);
    install_pipelines(&transport, &metallib);

    watchdog.stage(STAGE_REGISTER);
    let mut allocations = HashMap::new();
    register_target(
        &transport,
        0x7402,
        ALLOC_TARGET_U32,
        rgba8_desc(EDGE, EDGE),
        &mut allocations,
    );

    // SAFETY: see the 16-bit case: the pages outlive the transport.
    let vertex_id = unsafe { transport.register_zerocopy(vertex_page.raw(), 16 * 1024) }
        .expect("vertex page must register");
    // SAFETY: same as above.
    let index_id = unsafe { transport.register_zerocopy(index_page.raw(), 16 * 1024) }
        .expect("index page must register");
    allocations.insert((ALLOC_VERTEX_U32, 1), vertex_id);
    allocations.insert((ALLOC_INDEX_U32, 1), index_id);

    let commands = indexed_commands(
        HANDLE_INDEXED,
        ALLOC_TARGET_U32,
        ALLOC_VERTEX_U32,
        vertex_bytes.len() as u64,
        ALLOC_INDEX_U32,
        case.index_bytes.len() as u64,
        &case,
    );
    trace::note_submission_work(&commands);
    submit(&transport, &allocations, commands, 2, &watchdog);

    watchdog.stage(STAGE_READBACK);
    let pixels = transport
        .read_registered_texture_rgba8(0x7402)
        .expect("32-bit indexed target readback");
    watchdog.stage(STAGE_ASSERT);
    assert_quadrants(&pixels, [&MAGENTA, &CYAN, &ORANGE, &WHITE], "u32");

    let evidence = trace::work_trace_evidence();
    let detail = evidence.indexed_draws[0];
    assert_eq!(detail.index_count, 24);
    assert_eq!(detail.first_index, 1);
    assert_eq!(detail.base_vertex, 1);
    assert_eq!(detail.index_format, trace::INDEX_FORMAT_UINT32);
    assert_eq!(u64::from(detail.index_element_bytes), case.element_bytes);
    eprintln!(
        "indexed_clear_gpu: u32 {} decoys={}",
        detail.line(),
        case.decoys
    );

    watchdog.stage(STAGE_TEARDOWN);
    transport
        .wait_for_gpu()
        .expect("GPU idle before unregistering a page");
    for id in [vertex_id, index_id] {
        transport
            .unregister_buffer(id)
            .expect("unregister a test page");
    }
}

/// The standalone clear contract: a pass whose colour load action is `Clear`
/// and no draw writes the exact clear colour, including alpha.
#[test]
fn a_standalone_pass_load_clear_writes_the_exact_colour_and_alpha() {
    reset_case_trace();
    let watchdog = Watchdog::start("standalone-pass-load-clear");
    let Some(transport) = open_transport() else {
        return;
    };
    let transport = CaseTransport::lift(transport);
    watchdog.stage(STAGE_REGISTER);
    let mut allocations = HashMap::new();
    register_target(
        &transport,
        0x7403,
        ALLOC_TARGET_CLEAR,
        rgba8_desc(EDGE, EDGE),
        &mut allocations,
    );

    // 0.25/0.75/1.0/0.75 map to 64/191/255/191 exactly.
    let commands = vec![
        CommandV3::BeginRenderPass(BeginRenderPass {
            colors: vec![colour_attachment(
                ALLOC_TARGET_CLEAR,
                LoadOp::Clear,
                [0.25, 0.75, 1.0, 0.75],
            )],
            depth_stencil: None,
        }),
        CommandV3::EndRenderPass,
    ];
    trace::note_submission_work(&commands);

    let before = transport.encode_counters();
    submit(&transport, &allocations, commands, 3, &watchdog);
    let after = transport.encode_counters();
    assert_eq!(
        after.clear_ops, before.clear_ops,
        "a pass-load clear is not an explicit clear command"
    );
    assert!(
        after.render_passes > before.render_passes,
        "the clear pass opened a render pass"
    );

    watchdog.stage(STAGE_READBACK);
    let pixels = transport
        .read_registered_texture_rgba8(0x7403)
        .expect("standalone clear readback");
    watchdog.stage(STAGE_ASSERT);
    assert_uniform(
        &pixels,
        [QUARTER, THREE_QUARTERS, 255, THREE_QUARTERS],
        "standalone clear",
    );

    let evidence = trace::work_trace_evidence();
    assert_eq!(evidence.clears_traced, 1, "{evidence:?}");
    // A pass-load clear executes with the pass; it is not an explicit clear
    // folded into a continuation. The trace publishes both counts so a boot can
    // tell the two apart.
    assert_eq!(evidence.clears_pass_load, 1, "{evidence:?}");
    assert_eq!(evidence.clears_folded, 0, "{evidence:?}");
    let clear = evidence.clears[0];
    assert_eq!(clear.plane, trace::CLEAR_PLANE_COLOR);
    assert_eq!(clear.folded, trace::CLEAR_FOLD_PASS_LOAD);
    assert_eq!(clear.slot, 0);
    assert!(clear.full);
    assert_eq!(clear.color, [0.25, 0.75, 1.0, 0.75]);
    eprintln!("indexed_clear_gpu: standalone {}", clear.line());
}

/// A mid-pass `ClearRenderTargetView` is folded into a continuation pass: the
/// attachment becomes exactly the clear colour, the earlier draw is erased, and
/// a draw after the clear survives.
#[test]
fn a_mid_pass_continuation_clear_writes_exact_pixels_and_keeps_the_following_draw() {
    reset_case_trace();
    let watchdog = Watchdog::start("continuation-clear");
    let dir = TempDir::new("continuation-clear");
    let Some(metallib) = compile_metallib(dir.path()) else {
        eprintln!("PARTIAL: Apple Metal toolchain (metal/metallib) not found; proof skipped");
        return;
    };

    // One vertex buffer with two quads: bottom-left green, top-right yellow.
    let mut vertices = quadrant_vertices([[0.0; 4]; 4]);
    // Replace colours: keep the 16 real vertices, only 0..4 and 12..16 used.
    let greens = [[0.0f32, 1.0, 0.0, 1.0]; 4];
    let yellows = [[1.0f32, 1.0, 0.0, 1.0]; 4];
    for (slot, color) in vertices.iter_mut().take(4).zip(greens) {
        slot.1 = color;
    }
    for (slot, color) in vertices.iter_mut().skip(12).take(4).zip(yellows) {
        slot.1 = color;
    }
    let vertex_bytes = colour_vertices(&vertices);
    let mut vertex_page = HostPage::new(16 * 1024);
    vertex_page.write(0, &vertex_bytes);
    let mut index_page = HostPage::new(16 * 1024);
    // 0..6 draws the bottom-left quad; 12..18 draws the top-right quad.
    let indices: [u16; 12] = [0, 1, 2, 0, 2, 3, 12, 13, 14, 12, 14, 15];
    let mut index_bytes = Vec::new();
    for index in indices {
        index_bytes.extend_from_slice(&index.to_le_bytes());
    }
    index_page.write(0, &index_bytes);

    // Pages before transport: the transport drains the GPU before they free.
    let Some(transport) = open_transport() else {
        return;
    };
    let transport = CaseTransport::lift(transport);
    install_pipelines(&transport, &metallib);

    watchdog.stage(STAGE_REGISTER);
    let mut allocations = HashMap::new();
    register_target(
        &transport,
        0x7404,
        ALLOC_TARGET_CONTINUATION,
        rgba8_desc(EDGE, EDGE),
        &mut allocations,
    );

    // SAFETY: the pages outlive the transport (declared before it).
    let vertex_id = unsafe { transport.register_zerocopy(vertex_page.raw(), 16 * 1024) }
        .expect("vertex page must register");
    // SAFETY: same as above.
    let index_id = unsafe { transport.register_zerocopy(index_page.raw(), 16 * 1024) }
        .expect("index page must register");
    allocations.insert((ALLOC_VERTEX_U16, 1), vertex_id);
    allocations.insert((ALLOC_INDEX_U16, 1), index_id);

    let commands = vec![
        CommandV3::BeginRenderPass(BeginRenderPass {
            colors: vec![colour_attachment(
                ALLOC_TARGET_CONTINUATION,
                LoadOp::Clear,
                [1.0, 0.0, 0.0, 1.0],
            )],
            depth_stencil: None,
        }),
        CommandV3::SetGraphicsPipeline(PipelineRef {
            pipeline_id: HANDLE_INDEXED,
        }),
        CommandV3::SetViewport(full_viewport()),
        CommandV3::SetScissor(full_scissor()),
        CommandV3::SetPrimitiveTopology(PrimitiveTopology::TriangleList),
        CommandV3::SetVertexBuffers(VertexBufferSet {
            start_slot: 0,
            buffers: vec![VertexBuffer {
                allocation_id: ALLOC_VERTEX_U16,
                generation: 1,
                offset: 0,
                stride: VERTEX_STRIDE,
                length: vertex_bytes.len() as u64,
            }],
        }),
        CommandV3::SetIndexBuffer(IndexBufferBinding {
            allocation_id: ALLOC_INDEX_U16,
            generation: 1,
            offset: 0,
            length: index_bytes.len() as u64,
            format: IndexFormat::Uint16,
        }),
        CommandV3::DrawIndexed(DrawIndexedState {
            index_count: 6,
            instance_count: 1,
            start_index: 0,
            base_vertex: 0,
            start_instance: 0,
        }),
        CommandV3::ClearRenderTargetView(ClearRenderTargetView {
            slot: 0,
            rect: None,
            color: [0.0, 0.0, 1.0, 1.0],
        }),
        CommandV3::DrawIndexed(DrawIndexedState {
            index_count: 6,
            instance_count: 1,
            start_index: 6,
            base_vertex: 0,
            start_instance: 0,
        }),
        CommandV3::EndRenderPass,
    ];
    trace::note_submission_work(&commands);

    let before = transport.encode_counters();
    submit(&transport, &allocations, commands, 4, &watchdog);
    let after = transport.encode_counters();
    assert_eq!(
        after.clear_ops,
        before.clear_ops + 1,
        "one explicit clear was folded"
    );
    assert_eq!(
        after.draws_indexed,
        before.draws_indexed + 2,
        "both indexed draws reached Metal"
    );
    assert!(
        after.render_passes >= before.render_passes + 2,
        "the clear opened a continuation pass: {} -> {}",
        before.render_passes,
        after.render_passes
    );

    watchdog.stage(STAGE_READBACK);
    let pixels = transport
        .read_registered_texture_rgba8(0x7404)
        .expect("continuation clear readback");
    watchdog.stage(STAGE_ASSERT);

    // The draw before the clear is erased by it: the bottom-left quadrant is
    // the exact opaque blue clear, not green.
    assert_block(&pixels, 12, 44, BLUE, "erased bottom-left");
    assert_pixel(&pixels, 16, 48, BLUE, "erased bottom-left centre");
    // The draw after the clear survives: the top-right quadrant is yellow.
    assert_block(&pixels, 44, 12, YELLOW, "post-clear top-right");
    assert_pixel(&pixels, 48, 16, YELLOW, "post-clear top-right centre");
    // The rest of the attachment is the exact clear colour and alpha.
    for (x, y) in [(8, 8), (48, 48), (32, 32), (16, 8), (8, 48)] {
        assert_pixel(&pixels, x, y, BLUE, "post-clear field");
    }

    let evidence = trace::work_trace_evidence();
    assert_eq!(evidence.clears_pass_load, 1, "{evidence:?}");
    assert_eq!(evidence.clears_folded, 1, "{evidence:?}");
    let clear = evidence
        .clears
        .iter()
        .find(|clear| clear.folded == trace::CLEAR_FOLD_CONTINUATION)
        .expect("the explicit clear is traced as a continuation");
    assert_eq!(clear.plane, trace::CLEAR_PLANE_COLOR);
    assert!(clear.full);
    assert_eq!(clear.color, [0.0, 0.0, 1.0, 1.0]);
    assert_eq!(clear.slot, 0);
    assert_eq!(evidence.indexed_traced, 2, "{evidence:?}");
    eprintln!(
        "indexed_clear_gpu: continuation {} index={}",
        clear.line(),
        evidence.indexed_draws[0].line()
    );

    watchdog.stage(STAGE_TEARDOWN);
    transport
        .wait_for_gpu()
        .expect("GPU idle before unregistering a page");
    for id in [vertex_id, index_id] {
        transport
            .unregister_buffer(id)
            .expect("unregister a test page");
    }
}

/// `ClearDepthStencilView` stores exactly `0.25`: a following `Equal` depth
/// test at `0.25` draws, and the `0.75` control does not.
#[test]
fn a_depth_clear_stores_the_exact_depth_value() {
    reset_case_trace();
    let watchdog = Watchdog::start("depth-clear");
    let dir = TempDir::new("depth-clear");
    let Some(metallib) = compile_metallib(dir.path()) else {
        eprintln!("PARTIAL: Apple Metal toolchain (metal/metallib) not found; proof skipped");
        return;
    };

    // Two full-viewport triangles on separate pages at offset 0: green at
    // z = 0.25 and red at z = 0.75. Green is drawn first, so a disabled or
    // wrong depth test would let the later red draw overwrite it.
    let near_bytes = depth_vertices(&[
        ([-1.0f32, -1.0], 0.25, [0.0, 1.0, 0.0, 1.0]),
        ([3.0f32, -1.0], 0.25, [0.0, 1.0, 0.0, 1.0]),
        ([-1.0f32, 3.0], 0.25, [0.0, 1.0, 0.0, 1.0]),
    ]);
    let far_bytes = depth_vertices(&[
        ([-1.0f32, -1.0], 0.75, [1.0, 0.0, 0.0, 1.0]),
        ([3.0f32, -1.0], 0.75, [1.0, 0.0, 0.0, 1.0]),
        ([-1.0f32, 3.0], 0.75, [1.0, 0.0, 0.0, 1.0]),
    ]);
    let mut near_page = HostPage::new(16 * 1024);
    near_page.write(0, &near_bytes);
    let mut far_page = HostPage::new(16 * 1024);
    far_page.write(0, &far_bytes);

    // Pages before transport: the transport drains the GPU before they free.
    let Some(transport) = open_transport() else {
        return;
    };
    let transport = CaseTransport::lift(transport);
    install_pipelines(&transport, &metallib);

    watchdog.stage(STAGE_REGISTER);
    let mut allocations = HashMap::new();
    register_target(
        &transport,
        0x7405,
        ALLOC_TARGET_DEPTH,
        rgba8_desc(EDGE, EDGE),
        &mut allocations,
    );
    transport
        .register_registry_texture(0x7406, depth_desc(EDGE, EDGE))
        .expect("depth texture must create");
    allocations.insert((ALLOC_DEPTH, 1), VmBufferId(0x7406));

    // SAFETY: the pages outlive the transport (declared before it).
    let vertex_id = unsafe { transport.register_zerocopy(near_page.raw(), 16 * 1024) }
        .expect("near depth vertex page must register");
    allocations.insert((ALLOC_DEPTH_VERTEX, 1), vertex_id);
    // SAFETY: same as above.
    let far_vertex_id = unsafe { transport.register_zerocopy(far_page.raw(), 16 * 1024) }
        .expect("far depth vertex page must register");
    allocations.insert((ALLOC_DEPTH_VERTEX_FAR, 1), far_vertex_id);

    let vertex_buffer = |allocation_id: u64, length: u64| {
        CommandV3::SetVertexBuffers(VertexBufferSet {
            start_slot: 0,
            buffers: vec![VertexBuffer {
                allocation_id,
                generation: 1,
                offset: 0,
                stride: DEPTH_VERTEX_STRIDE,
                length,
            }],
        })
    };

    // One submission: the explicit depth clear is folded into a continuation
    // pass, then the two `Equal` draws run in the pass that follows it.
    let commands = vec![
        CommandV3::BeginRenderPass(BeginRenderPass {
            colors: vec![colour_attachment(
                ALLOC_TARGET_DEPTH,
                LoadOp::Clear,
                [0.0, 0.0, 0.0, 1.0],
            )],
            depth_stencil: Some(DepthStencilAttachment {
                allocation_id: ALLOC_DEPTH,
                generation: 1,
                mip_level: 0,
                slice: 0,
                depth_load: LoadOp::Load,
                depth_store: StoreOp::Store,
                clear_depth: 1.0,
                stencil_load: LoadOp::DontCare,
                stencil_store: StoreOp::DontCare,
                clear_stencil: 0,
            }),
        }),
        CommandV3::ClearDepthStencilView(ClearDepthStencilView {
            depth: Some(0.25),
            stencil: None,
            rect: None,
        }),
        CommandV3::SetDepthStencilState(depth_state(CompareFunction::Equal, false)),
        CommandV3::SetGraphicsPipeline(PipelineRef {
            pipeline_id: HANDLE_DEPTH,
        }),
        CommandV3::SetViewport(full_viewport()),
        CommandV3::SetScissor(full_scissor()),
        CommandV3::SetPrimitiveTopology(PrimitiveTopology::TriangleList),
        vertex_buffer(ALLOC_DEPTH_VERTEX, near_bytes.len() as u64),
        CommandV3::Draw(DrawState {
            vertex_count: 3,
            instance_count: 1,
            start_vertex: 0,
            start_instance: 0,
        }),
        vertex_buffer(ALLOC_DEPTH_VERTEX_FAR, far_bytes.len() as u64),
        CommandV3::Draw(DrawState {
            vertex_count: 3,
            instance_count: 1,
            start_vertex: 0,
            start_instance: 0,
        }),
        CommandV3::EndRenderPass,
    ];
    trace::note_submission_work(&commands);

    let before = transport.encode_counters();
    submit(&transport, &allocations, commands, 5, &watchdog);
    let after = transport.encode_counters();
    assert_eq!(
        after.clear_ops,
        before.clear_ops + 1,
        "the depth clear is one explicit clear"
    );
    assert_eq!(
        after.draws,
        before.draws + 2,
        "both depth-tested draws were encoded"
    );

    let evidence = trace::work_trace_evidence();
    assert_eq!(evidence.clears_pass_load, 1, "{evidence:?}");
    assert_eq!(evidence.clears_folded, 1, "{evidence:?}");
    let clear = evidence
        .clears
        .iter()
        .find(|clear| clear.plane == trace::CLEAR_PLANE_DEPTH)
        .expect("the depth clear is traced");
    assert_eq!(clear.kind, trace::CLEAR_KIND_DEPTH_STENCIL);
    assert_eq!(clear.depth, Some(0.25));
    assert!(clear.full);
    assert_eq!(clear.folded, trace::CLEAR_FOLD_CONTINUATION);

    watchdog.stage(STAGE_READBACK);
    let pixels = transport
        .read_registered_texture_rgba8(0x7405)
        .expect("depth test target readback");
    watchdog.stage(STAGE_ASSERT);
    // Green at z = 0.25 passed `Equal`; red at z = 0.75 was rejected. If the
    // clear stored anything but exactly 0.25, or depth testing were disabled,
    // the frame would be red or black.
    assert_uniform(&pixels, GREEN, "equal 0.25 depth clear");
    eprintln!(
        "indexed_clear_gpu: depth clear 0.25 exact; equal-0.75 control rejected; {}",
        clear.line()
    );

    watchdog.stage(STAGE_TEARDOWN);
    transport
        .wait_for_gpu()
        .expect("GPU idle before unregistering a page");
    for id in [vertex_id, far_vertex_id] {
        transport
            .unregister_buffer(id)
            .expect("unregister a depth vertex page");
    }
}
