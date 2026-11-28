//! Cycle 23 hardware proof: two title root-parameter slots feed one translated
//! user-data block, and one `DrawIndexed` reads both.
//!
//! Boot #43 reported 4,071 refusals of the shape
//! `domain=graphics slot=1 ... graphics root constants name no declared
//! parameter in the render root signature`: the host looked the title's slot 1
//! up as a translated root-parameter index in a signature that declares the
//! user-data block once, so a title root constant that legitimately feeds that
//! block never reached the render encoder and the swapchain stayed black.
//!
//! This test is the end-to-end counterexample on the real ARM64 Metal device.
//! The translated render signature declares **one** constants parameter per
//! stage at `(space 0, register 0)`: the vertex stage declares 8 bytes (the
//! geometry offset) and the fragment stage 24 bytes (the same block plus the
//! colour and scale). Two title slots feed that one parameter at different
//! dword offsets, exactly the packing contract the guest records in the plan:
//!
//! * title slot `0` -> `(space 0, register 0)`, plan `offset = 0`, 8 bytes;
//! * title slot `1` -> `(space 0, register 0)`, plan `offset = 2`, 16 bytes.
//!
//! One `DrawIndexed` then draws a quad whose clip position is the vertex
//! buffer plus the vertex stage's offset, coloured and alpha-scaled by the
//! fragment stage's block. Exact non-zero RGBA pixels in the shifted half and
//! the exact clear colour in the other half can only both hold when the two
//! writes merged into one block at their own dwords. A second submission
//! writes only dword 4 of the same block (`offset = 4`, 4 bytes): the pixels
//! must read `[0, 0, b, 0]`, so the partial update changed only its own word.
//!
//! Every submission asserts `0` ABI refusals and an unchanged per-domain root
//! refusal census. No title asset, path or payload appears here: synthetic
//! buffers and one small MSL program only.
//!
//! Run serialised (the harness takes the GPU lock):
//! ```text
//! export PATH="/opt/homebrew/opt/rustup/bin:$PATH";
//! /Users/ismadev/developer/compatibility/.swarm/bin/gpu-lock --lock \
//!   /tmp/victory-gpu.lock --wait 1800 -- \
//!   cargo test --locked -p victory-metal --target aarch64-apple-darwin \
//!   --test root_constants_gpu -- --test-threads=1 --nocapture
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
use victory_metal::macos::bindings::{
    ReflectedStage, RootParameterKind, RootParameterSpec, RootSignatureLayout,
};
use victory_metal::macos::device::DirectMetalTransport;
use victory_metal::macos::device::PipelineAbi;
use victory_metal::macos::registry::{
    PipelineStage, PipelineState, TextureDesc, TextureDimension, TextureFormat, TextureUsage,
};
use victory_metal::macos::vertex_layout::{
    VertexAttribute, VertexFormat, VertexLayout, VertexSlot, VertexStepFunction,
};
use victory_metal::root_arguments::{PlanArgumentKind, RootParameterPlan, RootPlanEntry};
use victory_metal::wire::ReplyStatus;
use victory_metal::wire_v3::{
    BeginRenderPass, ColorAttachment, CommandV3, DrawIndexedState, IndexBufferBinding, IndexFormat,
    LoadOp, PipelineRef, PrimitiveTopology, RootConstantsV3, ScissorRect, StoreOp, SubmissionV3,
    VertexBuffer, VertexBufferSet, Viewport,
};

/// Edge of the colour target in texels.
const EDGE: u32 = 64;
/// Pixels the colour target holds.
const PIXELS: usize = (EDGE * EDGE) as usize;
/// `float2` position, interleaved.
const VERTEX_STRIDE: u32 = 8;

/// Registry/transport handles.
const HANDLE_PIPELINE: u64 = 0x7A01;
const HANDLE_TARGET: u64 = 0x7A02;

/// Wire allocation ids, mapped to real objects in the snapshot.
const ALLOC_TARGET: u64 = 1;
const ALLOC_VERTICES: u64 = 2;

/// Exact fragment bytes: `0.25/0.6/0.75/1.0` map to `64/153/191/255` unorm8.
/// No component lands on a 127.5-style rounding tie, so the value is exact.
const EXACT_PIXEL: [u8; 4] = [64, 153, 191, 255];
/// The exact clear colour written by the pass load action.
const CLEAR: [u8; 4] = [0, 0, 0, 255];

/// Root-constants shaders.
///
/// The vertex stage reads its 8-byte declared block as the geometry offset; the
/// fragment stage reads the same argument buffer as `float2` offset plus the
/// colour/scale the title wrote at dword 2. Both stages bind the translated
/// top-level argument buffer at `buffer(2)`, which is what the converter emits
/// and what the host uploads.
const MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct UserData {
    float2 offset;
    float r;
    float g;
    float b;
    float scale;
};

struct VOut {
    float4 position [[position]];
};

vertex VOut root_vertex(uint vid [[vertex_id]],
                        constant float2 *positions [[buffer(0)]],
                        constant float2 &offset [[buffer(2)]]) {
    VOut out;
    out.position = float4(positions[vid] + offset, 0.0, 1.0);
    return out;
}

fragment float4 root_fragment(constant UserData &user [[buffer(2)]]) {
    return float4(user.r, user.g, user.b, user.scale);
}
"#;

/// The quad, in clip space, centred on the origin.
const QUAD: [[f32; 2]; 4] = [
    [-0.25, -0.25],
    [0.25, -0.25],
    [0.25, 0.25],
    [-0.25, 0.25],
];

/// Uint16 indices of the quad's two triangles.
const INDICES: [u16; 6] = [0, 1, 2, 0, 2, 3];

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
    let source = dir.join("root_constants.metal");
    let air = dir.join("root_constants.air");
    let library = dir.join("root_constants.metallib");
    fs::write(&source, MSL).expect("write MSL source");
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
        // SAFETY: `self.ptr` came from `posix_memalign`; every page is
        // unregistered after the GPU is idle and before this guard drops.
        unsafe { free(self.ptr) };
    }
}

/// Hard bound for the case. A submission that has not completed by then is a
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

/// Bounded run: turns an unbounded GPU wait into a bounded, named abort.
struct Watchdog {
    stage: Arc<AtomicU8>,
    done: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl Watchdog {
    fn start() -> Self {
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
                        "root_constants_gpu: FAIL stage={} reason=watchdog-timeout-{}s: the \
                         submission never completed; the wait is in the device \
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
            stage,
            done,
            handle: Some(handle),
        }
    }

    fn stage(&self, stage: u8) {
        self.stage.store(stage, Ordering::Relaxed);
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

/// Owns the transport so the teardown order is explicit: the zero-copy pages
/// are declared before it, so the GPU drains before they are freed.
struct CaseTransport(Option<DirectMetalTransport>);

impl CaseTransport {
    fn lift(transport: DirectMetalTransport) -> Self {
        Self(Some(transport))
    }
}

impl Deref for CaseTransport {
    type Target = DirectMetalTransport;

    fn deref(&self) -> &Self::Target {
        self.0.as_ref().expect("transport is installed")
    }
}

impl Drop for CaseTransport {
    fn drop(&mut self) {
        if let Some(transport) = self.0.as_ref() {
            let _ = transport.wait_for_gpu();
        }
    }
}

fn open_transport() -> Option<DirectMetalTransport> {
    match DirectMetalTransport::new() {
        Ok(transport) => Some(transport),
        Err(error) => {
            eprintln!("PARTIAL: no Metal device available ({error}); proof skipped");
            None
        }
    }
}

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
        label: Some("root-constants-proof".to_string()),
    }
}

fn float_format(components: u8) -> VertexFormat {
    VertexFormat::with_components(VertexFormat::FLOAT, components).unwrap()
}

/// The `float2` position attribute the vertex stream carries.
fn position_layout() -> VertexLayout {
    VertexLayout::from_attributes_and_slots(
        vec![VertexAttribute {
            index: 0,
            format: float_format(2),
            offset: 0,
            buffer_index: 0,
            stride: VERTEX_STRIDE,
        }],
        vec![VertexSlot {
            buffer_index: 0,
            stride: VERTEX_STRIDE,
            step_function: VertexStepFunction::PerVertex,
            step_rate: 1,
        }],
    )
    .expect("position layout")
}

fn encoded_state(layout: &VertexLayout) -> Vec<u8> {
    let mut state = PipelineState {
        color_formats: vec![TextureFormat::Rgba8Unorm],
        depth_format: None,
        fragment_entry: Some("root_fragment".to_string()),
        ..PipelineState::default()
    }
    .encode(PipelineStage::Graphics);
    layout.append_to(&mut state);
    state
}

fn float_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|value| value.to_le_bytes()).collect()
}

fn vertex_bytes() -> Vec<u8> {
    QUAD.iter()
        .flat_map(|position| float_bytes(position))
        .collect()
}

fn index_bytes() -> Vec<u8> {
    INDICES.iter().flat_map(|index| index.to_le_bytes()).collect()
}

/// One constants block of a translated signature.
fn constants_layout(stage: ReflectedStage, size: usize) -> RootSignatureLayout {
    RootSignatureLayout::from_parameters(
        stage,
        &[RootParameterSpec {
            kind: RootParameterKind::Constants,
            size,
            register: 0,
            space: 0,
        }],
    )
    .expect("one constants parameter")
}

/// The packed plan: title slot `0` writes dwords 0..1 (the vertex offset) and
/// title slot `1` writes dwords 2..6 (colour and scale) of the **same**
/// translated parameter.
fn packed_plan() -> RootParameterPlan {
    RootParameterPlan::from_entries(vec![
        RootPlanEntry {
            root_parameter: 0,
            space: 0,
            kind: PlanArgumentKind::Constants,
            register: 0,
            offset: 0,
            size: 8,
        },
        RootPlanEntry {
            root_parameter: 1,
            space: 0,
            kind: PlanArgumentKind::Constants,
            register: 0,
            offset: 2,
            size: 16,
        },
    ])
    .expect("the packed plan is valid")
}

/// The partial plan: title slot `1` writes only dword 4 (the blue word) of the
/// same parameter, leaving dwords 0..4 at their zero default.
fn partial_plan() -> RootParameterPlan {
    RootParameterPlan::from_entries(vec![RootPlanEntry {
        root_parameter: 1,
        space: 0,
        kind: PlanArgumentKind::Constants,
        register: 0,
        offset: 4,
        size: 4,
    }])
    .expect("the partial plan is valid")
}

/// Submits, waits, and asserts the reply is `Ok` with no ABI refusal.
fn submit(
    transport: &DirectMetalTransport,
    allocations: &HashMap<(u64, u32), VmBufferId>,
    commands: Vec<CommandV3>,
    plan: Option<&RootParameterPlan>,
    sequence: u32,
    watchdog: &Watchdog,
) {
    let refusals_before = transport.abi_refusal_count();
    let census_before = victory_metal::macos::device::root_argument_refusals();
    let counters_before = transport.encode_counters();
    watchdog.stage(STAGE_SUBMIT);
    let (reply, _stats) = transport
        .submit_v3_with_stats_and_plan(
            &SubmissionV3 {
                sequence,
                list: None,
                commands,
            },
            allocations,
            plan,
        )
        .expect("the submission executes, not refuses");
    assert_eq!(reply.status, ReplyStatus::Ok, "the list is not refused");
    transport.wait_for_gpu().expect("the GPU drains");
    assert_eq!(
        transport.abi_refusal_count() - refusals_before,
        0,
        "no root argument was refused"
    );
    assert_eq!(
        victory_metal::macos::device::root_argument_refusals(),
        census_before,
        "no root argument reached the per-domain refusal census"
    );
    let counters = transport.encode_counters();
    assert_eq!(
        counters.draws_indexed - counters_before.draws_indexed,
        1,
        "the indexed draw reached Metal"
    );
}

fn pixel(pixels: &[[u8; 4]], x: u32, y: u32) -> [u8; 4] {
    pixels[(y * EDGE + x) as usize]
}

fn assert_pixel(pixels: &[[u8; 4]], x: u32, y: u32, expected: [u8; 4], label: &str) {
    let actual = pixel(pixels, x, y);
    assert_eq!(actual, expected, "{label} pixel ({x},{y})");
}

/// The command list shared by both submissions, minus the root constants.
fn draw_commands() -> Vec<CommandV3> {
    vec![
        CommandV3::BeginRenderPass(BeginRenderPass {
            colors: vec![ColorAttachment {
                allocation_id: ALLOC_TARGET,
                generation: 1,
                mip_level: 0,
                slice: 0,
                load: LoadOp::Clear,
                store: StoreOp::Store,
                clear_color: [0.0, 0.0, 0.0, 1.0],
            }],
            depth_stencil: None,
        }),
        CommandV3::SetGraphicsPipeline(PipelineRef {
            pipeline_id: HANDLE_PIPELINE,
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
                stride: VERTEX_STRIDE,
                length: (QUAD.len() * VERTEX_STRIDE as usize) as u64,
            }],
        }),
        CommandV3::SetIndexBuffer(IndexBufferBinding {
            allocation_id: ALLOC_VERTICES,
            generation: 1,
            offset: 64,
            length: (INDICES.len() * 2) as u64,
            format: IndexFormat::Uint16,
        }),
        CommandV3::DrawIndexed(DrawIndexedState {
            index_count: INDICES.len() as u32,
            instance_count: 1,
            start_index: 0,
            base_vertex: 0,
            start_instance: 0,
        }),
        CommandV3::EndRenderPass,
    ]
}

/// Insert the root-constants commands after the pipeline selection, so they are
/// recorded before the draw that reads them.
fn with_root_constants(mut commands: Vec<CommandV3>, writes: Vec<CommandV3>) -> Vec<CommandV3> {
    let at = commands
        .iter()
        .position(|command| matches!(command, CommandV3::SetGraphicsPipeline(_)))
        .expect("the list selects the pipeline")
        + 1;
    commands.splice(at..at, writes);
    commands
}

#[test]
fn two_title_root_constant_slots_feed_one_block_and_draw_exact_pixels() {
    let watchdog = Watchdog::start();
    let dir = TempDir::new("root-constants");
    let Some(metallib) = compile_metallib(dir.path()) else {
        eprintln!("PARTIAL: Apple Metal toolchain (metal/metallib) not found; proof skipped");
        return;
    };

    // Pages before the transport: the transport drains the GPU before they free.
    let mut vertex_page = HostPage::new(16 * 1024);
    vertex_page.write(0, &vertex_bytes());
    vertex_page.write(64, &index_bytes());

    let Some(transport) = open_transport() else {
        return;
    };
    let transport = CaseTransport::lift(transport);

    watchdog.stage(STAGE_REGISTER);
    // One translated parameter per stage, both at `(space 0, register 0)`, with
    // different declared sizes: the host must resolve the union (24 bytes) and
    // place each title slot's bytes at its own dword.
    let abi = PipelineAbi::graphics(
        Some(constants_layout(ReflectedStage::Vertex, 8)),
        Some(constants_layout(ReflectedStage::Fragment, 24)),
    );
    transport
        .register_content_hashed_graphics_pipeline(
            HANDLE_PIPELINE,
            &metallib,
            "root_vertex",
            &encoded_state(&position_layout()),
            abi,
        )
        .expect("the root-constants pipeline registers");
    transport
        .register_registry_texture(HANDLE_TARGET, rgba8_desc(EDGE, EDGE))
        .expect("the colour target creates");

    // SAFETY: the page is a live, 16 KiB-aligned allocation that outlives the
    // transport (declared above it).
    let vertex_id = unsafe { transport.register_zerocopy(vertex_page.raw(), 16 * 1024) }
        .expect("the vertex page registers");
    let mut allocations = HashMap::new();
    allocations.insert((ALLOC_TARGET, 1), VmBufferId(HANDLE_TARGET));
    allocations.insert((ALLOC_VERTICES, 1), vertex_id);

    // --- Submission 1: two title slots, one packed block --------------------
    let commands = with_root_constants(
        draw_commands(),
        vec![
            // Title slot 0 -> dwords 0..1: shift the quad into the left half.
            CommandV3::SetRootConstants(RootConstantsV3 {
                slot: 0,
                bytes: float_bytes(&[-0.5, 0.0]),
            }),
            // Title slot 1 -> dwords 2..6: exact colour and alpha scale.
            CommandV3::SetRootConstants(RootConstantsV3 {
                slot: 1,
                bytes: float_bytes(&[0.25, 0.6, 0.75, 1.0]),
            }),
        ],
    );
    submit(
        &transport,
        &allocations,
        commands,
        Some(&packed_plan()),
        1,
        &watchdog,
    );

    watchdog.stage(STAGE_READBACK);
    let pixels = transport
        .read_registered_texture_rgba8(HANDLE_TARGET)
        .expect("the colour target reads back");
    watchdog.stage(STAGE_ASSERT);
    assert_eq!(pixels.len(), PIXELS, "readback size");
    // The quad is shifted to x in [-0.75,-0.25] -> texel columns 8..24 with the
    // clip-space y flip; both triangles cover it, so two interior texels prove
    // the whole draw.
    assert_pixel(&pixels, 12, 28, EXACT_PIXEL, "shifted quad, first triangle");
    assert_pixel(&pixels, 20, 36, EXACT_PIXEL, "shifted quad, second triangle");
    // Without the slot-0 block the quad would sit in the centre; without the
    // slot-1 block it would be black. Neither happens.
    assert_pixel(&pixels, 32, 32, CLEAR, "centre is outside the shifted quad");
    assert_pixel(&pixels, 48, 32, CLEAR, "right half is outside the shifted quad");
    eprintln!(
        "root_constants_gpu: packed slots=0,1 exact={EXACT_PIXEL:?} \
         pixels={PIXELS} refusals=0"
    );

    // --- Submission 2: a partial write changes only its own word -----------
    // Only dword 4 (the blue word) is written; the vertex offset and the red,
    // green and scale words keep the block's zero default, so the centred quad
    // reads `[0, 0, 191, 0]`.
    let commands = with_root_constants(
        draw_commands(),
        vec![CommandV3::SetRootConstants(RootConstantsV3 {
            slot: 1,
            bytes: float_bytes(&[0.75]),
        })],
    );
    submit(
        &transport,
        &allocations,
        commands,
        Some(&partial_plan()),
        2,
        &watchdog,
    );

    watchdog.stage(STAGE_READBACK);
    let pixels = transport
        .read_registered_texture_rgba8(HANDLE_TARGET)
        .expect("the partial-update target reads back");
    watchdog.stage(STAGE_ASSERT);
    // Offset 0: the quad sits at x,y in [-0.25,0.25] -> texels 24..40.
    assert_pixel(&pixels, 32, 32, [0, 0, 191, 0], "partial blue word only");
    assert_pixel(&pixels, 26, 30, [0, 0, 191, 0], "partial blue fills the quad");
    assert_pixel(&pixels, 16, 32, CLEAR, "no vertex offset in the partial write");
    assert_pixel(&pixels, 48, 32, CLEAR, "the partial write moved no geometry");
    eprintln!(
        "root_constants_gpu: partial-offset word=4 exact=[0, 0, 191, 0] refusals=0"
    );

    watchdog.stage(STAGE_TEARDOWN);
    transport
        .wait_for_gpu()
        .expect("GPU idle before unregistering a page");
    transport
        .unregister_buffer(vertex_id)
        .expect("unregister the test page");
}

/// Cycle 23B hardware proof: a plan entry whose translated identity the bound
/// signature does not declare is rerouted through the deterministic ladder and
/// counted, instead of refusing the whole submission.
///
/// Boot #44b refused 633 submissions at `graphics root argument names a
/// parameter the render signature does not declare`: the plan named a root view
/// at `(space 1, register 0)`, but the translated render signature lowers title
/// root views to heap access and declares no parameter of that identity. Here
/// the render signature declares one root `SRV` at `(space 3, register 7)`; the
/// plan names an undeclared identity, so the unique-declared-view arm must bind
/// the declared SRV, count exactly one `plan_fallbacks`, leave `abi_refusals`
/// at zero, and let the draw encode with the constants block still exact.
#[test]
fn an_undeclared_planned_root_view_is_rerouted_and_counted() {
    let watchdog = Watchdog::start();
    let dir = TempDir::new("plan-fallback");
    let Some(metallib) = compile_metallib(dir.path()) else {
        eprintln!("PARTIAL: Apple Metal toolchain (metal/metallib) not found; proof skipped");
        return;
    };

    let mut vertex_page = HostPage::new(16 * 1024);
    vertex_page.write(0, &vertex_bytes());
    vertex_page.write(64, &index_bytes());

    let Some(transport) = open_transport() else {
        return;
    };
    let transport = CaseTransport::lift(transport);

    watchdog.stage(STAGE_REGISTER);
    // The fragment stage declares the same 24-byte constants block as the
    // packed-slot test plus one root SRV at an identity the plan will not name.
    let fragment = RootSignatureLayout::from_parameters(
        ReflectedStage::Fragment,
        &[
            RootParameterSpec {
                kind: RootParameterKind::Constants,
                size: 24,
                register: 0,
                space: 0,
            },
            RootParameterSpec {
                kind: RootParameterKind::ShaderResourceView,
                size: 8,
                register: 7,
                space: 3,
            },
        ],
    )
    .expect("a constants block and one root view");
    let abi = PipelineAbi::graphics(
        Some(constants_layout(ReflectedStage::Vertex, 8)),
        Some(fragment),
    );
    transport
        .register_content_hashed_graphics_pipeline(
            HANDLE_PIPELINE,
            &metallib,
            "root_vertex",
            &encoded_state(&position_layout()),
            abi,
        )
        .expect("the root-view pipeline registers");
    transport
        .register_registry_texture(HANDLE_TARGET, rgba8_desc(EDGE, EDGE))
        .expect("the colour target creates");

    // SAFETY: the page is a live, 16 KiB-aligned allocation that outlives the
    // transport (declared above it).
    let vertex_id = unsafe { transport.register_zerocopy(vertex_page.raw(), 16 * 1024) }
        .expect("the vertex page registers");
    let mut allocations = HashMap::new();
    allocations.insert((ALLOC_TARGET, 1), VmBufferId(HANDLE_TARGET));
    allocations.insert((ALLOC_VERTICES, 1), vertex_id);

    // The two constants entries resolve by their declared identity; title slot
    // 3 names a root view at `(space 1, register 0)`, which no parameter of the
    // signature declares.
    let plan = RootParameterPlan::from_entries(vec![
        RootPlanEntry {
            root_parameter: 0,
            space: 0,
            kind: PlanArgumentKind::Constants,
            register: 0,
            offset: 0,
            size: 8,
        },
        RootPlanEntry {
            root_parameter: 1,
            space: 0,
            kind: PlanArgumentKind::Constants,
            register: 0,
            offset: 2,
            size: 16,
        },
        RootPlanEntry {
            root_parameter: 3,
            space: 1,
            kind: PlanArgumentKind::RootView,
            register: 0,
            offset: 0,
            size: 8,
        },
    ])
    .expect("the fallback plan is valid");

    let commands = with_root_constants(
        draw_commands(),
        vec![
            CommandV3::SetRootConstants(RootConstantsV3 {
                slot: 0,
                bytes: float_bytes(&[-0.5, 0.0]),
            }),
            CommandV3::SetRootConstants(RootConstantsV3 {
                slot: 1,
                bytes: float_bytes(&[0.25, 0.6, 0.75, 1.0]),
            }),
            CommandV3::SetRootBufferView(victory_metal::wire_v3::RootBufferView {
                slot: 3,
                allocation_id: ALLOC_VERTICES,
                generation: 1,
                offset: 0,
                length: 16,
            }),
        ],
    );

    let refusals_before = transport.abi_refusal_count();
    let fallbacks_before = transport.plan_fallback_count();
    let counters_before = transport.encode_counters();
    watchdog.stage(STAGE_SUBMIT);
    let (reply, _stats) = transport
        .submit_v3_with_stats_and_plan(
            &SubmissionV3 {
                sequence: 1,
                list: None,
                commands,
            },
            &allocations,
            Some(&plan),
        )
        .expect("a rerouted plan entry must not refuse the submission");
    transport.wait_for_gpu().expect("the GPU drains");

    watchdog.stage(STAGE_ASSERT);
    assert_eq!(reply.status, ReplyStatus::Ok, "the list is not refused");
    assert_eq!(
        transport.abi_refusal_count(),
        refusals_before,
        "a reroute is never an ABI refusal"
    );
    assert_eq!(
        transport.plan_fallback_count() - fallbacks_before,
        1,
        "the undeclared view entry was rerouted and counted exactly once"
    );
    let counters = transport.encode_counters();
    assert_eq!(
        counters.draws_indexed - counters_before.draws_indexed,
        1,
        "the indexed draw reached Metal"
    );

    watchdog.stage(STAGE_READBACK);
    let pixels = transport
        .read_registered_texture_rgba8(HANDLE_TARGET)
        .expect("the colour target reads back");
    assert_eq!(pixels.len(), PIXELS, "readback size");
    // The constants still land exactly: the rerouted view did not displace the
    // packed block.
    assert_pixel(&pixels, 12, 28, EXACT_PIXEL, "shifted quad, first triangle");
    assert_pixel(&pixels, 32, 32, CLEAR, "centre is outside the shifted quad");
    eprintln!(
        "root_constants_gpu: plan-fallback view slot=3 plan=(1,0) bound=(3,7) \
         fallbacks=1 refusals=0"
    );

    watchdog.stage(STAGE_TEARDOWN);
    transport
        .wait_for_gpu()
        .expect("GPU idle before unregistering a page");
    transport
        .unregister_buffer(vertex_id)
        .expect("unregister the test page");
}
