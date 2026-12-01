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
//! Cycle 24 adds the inert-acceptance pairs of ADR-084/ADR-085. Boot #45b
//! measured 587 refused submissions (9,624 indexed draws, 0 encoded): 539 as
//! `graphics root constants plan names a non-constant root argument` and 48 as
//! `descriptor table plan names a non-table root argument`. Both are the same
//! defect class — the plan records one identity per wire slot for a whole list,
//! so a slot recorded as constants under one pipeline is replayed under a
//! pipeline whose translated signature declares no parameter of that kind at
//! all. The three tests after the cycle-23 proofs pair every acceptance with a
//! fail-closed refusal on a signature that *does* declare the kind, and assert
//! `inert_undeclared_constants`, `inert_undeclared_table_kind`, `abi_refusals`
//! and `plan_fallbacks` separately.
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
    DescriptorTableKind, ReflectedStage, RootParameterKind, RootParameterMap, RootParameterSlot,
    RootParameterSpec, RootSignatureLayout,
};
use victory_metal::macos::device::DirectMetalTransport;
use victory_metal::macos::device::PipelineAbi;
use victory_metal::macos::registry::{
    PipelineStage, PipelineState, TextureDesc, TextureDimension, TextureFormat, TextureUsage,
};
use victory_metal::macos::trace::{
    OUTCOME_INERT, OUTCOME_REFUSED, descriptor_table_refusal_census,
    reset_descriptor_table_refusal_census,
};
use victory_metal::macos::vertex_layout::{
    VertexAttribute, VertexFormat, VertexLayout, VertexSlot, VertexStepFunction,
};
use victory_metal::root_arguments::{PlanArgumentKind, RootParameterPlan, RootPlanEntry};
use victory_metal::wire::BufferBinding;
use victory_metal::wire::ReplyStatus;
use victory_metal::wire_v3::{
    BeginRenderPass, ColorAttachment, CommandV3, DescriptorKind, DescriptorTableEntryV3,
    DescriptorTableV3, DrawIndexedState, IndexBufferBinding, IndexFormat, LoadOp, PipelineRef,
    PrimitiveTopology, RootConstantsV3, ScissorRect, StoreOp, SubmissionV3, VertexBuffer,
    VertexBufferSet, Viewport,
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
const QUAD: [[f32; 2]; 4] = [[-0.25, -0.25], [0.25, -0.25], [0.25, 0.25], [-0.25, 0.25]];

/// Uint16 indices of the quad's two triangles.
const INDICES: [u16; 6] = [0, 1, 2, 0, 2, 3];

/// A pipeline whose translated signature carries **no** root argument at all in
/// use: the vertex stage reads only the vertex stream and the fragment stage
/// writes an exact constant colour. Neither stage declares (or can read) a
/// constants block or a table, so an inert acceptance on this pipeline can be
/// proven by pixels: the draw must be the centred quad in [`EXACT_PIXEL`].
const INERT_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct VOut {
    float4 position [[position]];
};

vertex VOut inert_vertex(uint vid [[vertex_id]],
                         constant float2 *positions [[buffer(0)]]) {
    VOut out;
    out.position = float4(positions[vid], 0.0, 1.0);
    return out;
}

fragment float4 inert_fragment() {
    return float4(0.25, 0.6, 0.75, 1.0);
}
"#;

/// A pipeline whose translated signature **does** declare constants parameters,
/// at two distinct identities: the vertex stage's 8-byte geometry offset and the
/// fragment stage's 16-byte tint. Each stage's block is the first argument of
/// its own argument buffer, so both stages read it at `buffer(2)`.
const DECLARED_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct VOut {
    float4 position [[position]];
};

vertex VOut declared_vertex(uint vid [[vertex_id]],
                            constant float2 *positions [[buffer(0)]],
                            constant float2 &offset [[buffer(2)]]) {
    VOut out;
    out.position = float4(positions[vid] + offset, 0.0, 1.0);
    return out;
}

fragment float4 declared_fragment(constant float4 &tint [[buffer(2)]]) {
    return tint;
}
"#;

/// Second graphics pipeline of the table proof: one declared texture table.
const HANDLE_DECLARED_TABLE_PIPELINE: u64 = 0x7A03;
/// Cycle 25's paired constants proof: a signature whose stage layout really
/// declares the constants parameter the map-only pipeline only names.
const HANDLE_DECLARING_CONSTANTS_PIPELINE: u64 = 0x7A04;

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
    compile_source(dir, "root_constants", MSL)
}

/// Compiles one synthetic MSL program into a real `.metallib`, or `None` without
/// the Apple Metal toolchain.
fn compile_source(dir: &Path, stem: &str, source_text: &str) -> Option<Vec<u8>> {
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
    encoded_state_with_fragment(layout, "root_fragment")
}

/// The encoded pipeline state for `fragment`, with the position layout appended.
fn encoded_state_with_fragment(layout: &VertexLayout, fragment: &str) -> Vec<u8> {
    let mut state = PipelineState {
        color_formats: vec![TextureFormat::Rgba8Unorm],
        depth_format: None,
        fragment_entry: Some(fragment.to_string()),
        ..PipelineState::default()
    }
    .encode(PipelineStage::Graphics);
    layout.append_to(&mut state);
    state
}

fn float_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn vertex_bytes() -> Vec<u8> {
    QUAD.iter()
        .flat_map(|position| float_bytes(position))
        .collect()
}

fn index_bytes() -> Vec<u8> {
    INDICES
        .iter()
        .flat_map(|index| index.to_le_bytes())
        .collect()
}

/// One constants block of a translated signature.
fn constants_layout(stage: ReflectedStage, size: usize) -> RootSignatureLayout {
    constants_layout_at(stage, size, 0)
}

/// One constants block of a translated signature at `(space 0, register)`.
fn constants_layout_at(stage: ReflectedStage, size: usize, register: u32) -> RootSignatureLayout {
    RootSignatureLayout::from_parameters(
        stage,
        &[RootParameterSpec {
            kind: RootParameterKind::Constants,
            size,
            register,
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
    draw_commands_for(HANDLE_PIPELINE)
}

/// The same list, selecting `pipeline_id`.
fn draw_commands_for(pipeline_id: u64) -> Vec<CommandV3> {
    vec![
        CommandV3::BeginRenderPass(BeginRenderPass {
            colors: vec![ColorAttachment {
                view_format: 0,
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
        CommandV3::SetGraphicsPipeline(PipelineRef { pipeline_id }),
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

/// The four counters ADR-084/ADR-085 turn on, so a case asserts each class
/// separately instead of one lumped `abi_refusals`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RootCounters {
    inert_undeclared_constants: u64,
    inert_undeclared_table_kind: u64,
    abi_refusals: u64,
    plan_fallbacks: u64,
}

impl RootCounters {
    fn of(transport: &DirectMetalTransport) -> Self {
        Self {
            inert_undeclared_constants: transport.inert_undeclared_constants_count(),
            inert_undeclared_table_kind: transport.inert_undeclared_table_kind_count(),
            abi_refusals: transport.abi_refusal_count(),
            plan_fallbacks: transport.plan_fallback_count(),
        }
    }

    /// The per-case delta: `self - earlier`.
    fn delta(self, earlier: Self) -> Self {
        Self {
            inert_undeclared_constants: self.inert_undeclared_constants
                - earlier.inert_undeclared_constants,
            inert_undeclared_table_kind: self.inert_undeclared_table_kind
                - earlier.inert_undeclared_table_kind,
            abi_refusals: self.abi_refusals - earlier.abi_refusals,
            plan_fallbacks: self.plan_fallbacks - earlier.plan_fallbacks,
        }
    }
}

/// One table set naming a buffer range, the wire shape a lowered title table
/// carries. It is never resolved by the inert cases, so no texture is needed.
fn buffer_table(set: u16) -> CommandV3 {
    CommandV3::SetDescriptorTable(DescriptorTableV3 {
        set,
        base_register: 0,
        kind: DescriptorKind::Srv,
        bindings: vec![DescriptorTableEntryV3::Buffer(BufferBinding {
            allocation_id: ALLOC_VERTICES,
            generation: 1,
            offset: 0,
            length: 16,
        })],
    })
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
    assert_pixel(
        &pixels,
        20,
        36,
        EXACT_PIXEL,
        "shifted quad, second triangle",
    );
    // Without the slot-0 block the quad would sit in the centre; without the
    // slot-1 block it would be black. Neither happens.
    assert_pixel(&pixels, 32, 32, CLEAR, "centre is outside the shifted quad");
    assert_pixel(
        &pixels,
        48,
        32,
        CLEAR,
        "right half is outside the shifted quad",
    );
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
    assert_pixel(
        &pixels,
        26,
        30,
        [0, 0, 191, 0],
        "partial blue fills the quad",
    );
    assert_pixel(
        &pixels,
        16,
        32,
        CLEAR,
        "no vertex offset in the partial write",
    );
    assert_pixel(
        &pixels,
        48,
        32,
        CLEAR,
        "the partial write moved no geometry",
    );
    eprintln!("root_constants_gpu: partial-offset word=4 exact=[0, 0, 191, 0] refusals=0");

    watchdog.stage(STAGE_TEARDOWN);
    transport
        .wait_for_gpu()
        .expect("GPU idle before unregistering a page");
    transport
        .unregister_buffer(vertex_id)
        .expect("unregister the test page");
}

/// Cycle 52 / D3D12 root state: an undeclared planned identity is held for a
/// pipeline that declares it, not refused. The exact identity still draws.
#[test]
fn an_undeclared_planned_root_view_waits_for_a_declaring_pipeline() {
    let watchdog = Watchdog::start();
    let dir = TempDir::new("strict-view-plan");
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
    let entries = vec![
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
    ];
    let plan = RootParameterPlan::from_entries(entries.clone()).expect("the plan is valid");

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
    let replayed_before = victory_metal::macos::device::deferred_root_views_replayed();
    watchdog.stage(STAGE_SUBMIT);
    let mut submission = SubmissionV3 {
        sequence: 1,
        list: None,
        commands,
    };
    // Cycle 52: a root argument is D3D12 root state that outlives the pipeline
    // that happens to be bound, so a planned view no stage of this pipeline
    // declares is held for a later declaring pipeline instead of aborting the
    // batch. Nothing declares it in this submission, so nothing replays it and
    // no ABI refusal is counted.
    let (undeclared, _stats) = transport
        .submit_v3_with_stats_and_plan(&submission, &allocations, Some(&plan))
        .expect("an undeclared planned view waits for a declaring pipeline");
    assert_eq!(undeclared.status, ReplyStatus::Ok);
    transport.wait_for_gpu().expect("the GPU drains");
    assert_eq!(transport.abi_refusal_count(), refusals_before);
    assert_eq!(
        victory_metal::macos::device::deferred_root_views_replayed(),
        replayed_before,
        "a view nothing declares is never replayed"
    );
    assert_eq!(transport.plan_fallback_count(), fallbacks_before);
    assert_eq!(
        transport.encode_counters().draws_indexed - counters_before.draws_indexed,
        1,
        "the draw still reaches Metal"
    );

    let mut entries = entries;
    entries[2].space = 3;
    entries[2].register = 7;
    let plan = RootParameterPlan::from_entries(entries).expect("the exact plan is valid");
    submission.sequence = 2;
    let (reply, _stats) = transport
        .submit_v3_with_stats_and_plan(&submission, &allocations, Some(&plan))
        .expect("the declared identity binds");
    transport.wait_for_gpu().expect("the GPU drains");

    watchdog.stage(STAGE_ASSERT);
    assert_eq!(reply.status, ReplyStatus::Ok);
    assert_eq!(
        transport.abi_refusal_count(),
        refusals_before,
        "the deferral never counts as an ABI refusal"
    );
    assert_eq!(transport.plan_fallback_count(), fallbacks_before);
    let counters = transport.encode_counters();
    assert_eq!(
        counters.draws_indexed - counters_before.draws_indexed,
        2,
        "both indexed draws reached Metal"
    );

    watchdog.stage(STAGE_READBACK);
    let pixels = transport
        .read_registered_texture_rgba8(HANDLE_TARGET)
        .expect("the colour target reads back");
    assert_eq!(pixels.len(), PIXELS, "readback size");
    // The exact view shares the argument buffer with the packed constants.
    assert_pixel(&pixels, 12, 28, EXACT_PIXEL, "shifted quad, first triangle");
    assert_pixel(&pixels, 32, 32, CLEAR, "centre is outside the shifted quad");
    eprintln!("root_constants_gpu: declared view accepted, undeclared view deferred, fallbacks=0");

    watchdog.stage(STAGE_TEARDOWN);
    transport
        .wait_for_gpu()
        .expect("GPU idle before unregistering a page");
    transport
        .unregister_buffer(vertex_id)
        .expect("unregister the test page");
}

// ----- Cycle 24 / ADR-084: inert acceptance when nothing of the kind exists ---

/// ADR-084 hardware proof, half 1: a planned `SetRootConstants` whose plan entry
/// names a root view is accepted **inertly** on a pipeline whose translated
/// signature declares no constants parameter at all.
///
/// Boot #45b measured 539 of 587 refusals as
/// `graphics root constants plan names a non-constant root argument`: the guest
/// records one identity per wire slot for a whole list, so a slot it bound as
/// constants under one pipeline is replayed under a pipeline whose translated
/// signature has no user-data block. That signature has no shader that can read
/// the write, yet every refusal aborted the batch and none of the 9,624 draws
/// encoded.
///
/// Here the fixture is exactly that shape: the fragment stage declares one root
/// SRV and **no** constants parameter, the plan names a root view at the
/// constant write's slot, and the draw behind it must encode and write exact
/// pixels. The counters must move by exactly one inert acceptance, no refusal
/// and no fallback, and the refusal census must not see the write.
#[test]
fn a_planned_constant_write_on_a_zero_constant_signature_is_inert() {
    let watchdog = Watchdog::start();
    let dir = TempDir::new("inert-constants");
    let Some(metallib) = compile_source(dir.path(), "inert_constants", INERT_MSL) else {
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
    // No constants parameter anywhere: one root SRV only. The INERT_MSL fragment
    // writes a constant colour and reads no root argument, so the pixels prove
    // the draw encoded without the write being read.
    let fragment = RootSignatureLayout::from_parameters(
        ReflectedStage::Fragment,
        &[RootParameterSpec {
            kind: RootParameterKind::ShaderResourceView,
            size: 8,
            register: 7,
            space: 3,
        }],
    )
    .expect("a root view and no constants parameter");
    assert!(
        fragment
            .parameters()
            .iter()
            .all(|parameter| parameter.kind() != RootParameterKind::Constants),
        "the fixture must declare no constants parameter"
    );
    let abi = PipelineAbi::graphics(None, Some(fragment));
    transport
        .register_content_hashed_graphics_pipeline(
            HANDLE_PIPELINE,
            &metallib,
            "inert_vertex",
            &encoded_state_with_fragment(&position_layout(), "inert_fragment"),
            abi,
        )
        .expect("the zero-constant pipeline registers");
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

    // The guest's plan entry for title slot 0 names a root view (it recorded that
    // identity in another pipeline's list); the command it is replayed against
    // is a constants write.
    let plan = RootParameterPlan::from_entries(vec![RootPlanEntry {
        root_parameter: 0,
        space: 1,
        kind: PlanArgumentKind::RootView,
        register: 0,
        offset: 0,
        size: 8,
    }])
    .expect("the mismatched plan is valid");
    let commands = with_root_constants(
        draw_commands(),
        vec![CommandV3::SetRootConstants(RootConstantsV3 {
            slot: 0,
            bytes: float_bytes(&[0.25, 0.6, 0.75, 1.0]),
        })],
    );

    let before = RootCounters::of(&transport);
    let census_before = victory_metal::macos::device::root_argument_refusals();
    let encode_before = transport.encode_counters();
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
        .expect("an inert constants write must not refuse the submission");
    transport.wait_for_gpu().expect("the GPU drains");

    watchdog.stage(STAGE_ASSERT);
    assert_eq!(reply.status, ReplyStatus::Ok, "the list encodes");
    assert_eq!(
        RootCounters::of(&transport).delta(before),
        RootCounters {
            inert_undeclared_constants: 1,
            inert_undeclared_table_kind: 0,
            abi_refusals: 0,
            plan_fallbacks: 0,
        },
        "exactly one named inert constants acceptance, no refusal, no reroute"
    );
    assert_eq!(
        victory_metal::macos::device::root_argument_refusals(),
        census_before,
        "an inert acceptance is not a refusal in the census"
    );
    let counters = transport.encode_counters();
    assert_eq!(
        counters.draws_indexed - encode_before.draws_indexed,
        1,
        "the indexed draw behind the inert write reached Metal"
    );

    watchdog.stage(STAGE_READBACK);
    let pixels = transport
        .read_registered_texture_rgba8(HANDLE_TARGET)
        .expect("the colour target reads back");
    assert_eq!(pixels.len(), PIXELS, "readback size");
    // The quad is centred (no geometry offset) and the fragment colour is exact.
    assert_pixel(&pixels, 32, 32, EXACT_PIXEL, "inert write, quad centre");
    assert_pixel(&pixels, 26, 30, EXACT_PIXEL, "inert write, quad interior");
    assert_pixel(&pixels, 12, 28, CLEAR, "the quad was not shifted");
    assert_pixel(&pixels, 48, 32, CLEAR, "the quad did not fill the target");
    eprintln!(
        "root_constants_gpu: inert-constants slot=0 plan=(1,0)/root-view \
         inert=1 refusals=0 exact={EXACT_PIXEL:?}"
    );

    watchdog.stage(STAGE_TEARDOWN);
    transport
        .wait_for_gpu()
        .expect("GPU idle before unregistering a page");
    transport
        .unregister_buffer(vertex_id)
        .expect("unregister the test page");
}

/// ADR-084 hardware proof, half 2: the same plan entry on a signature that **does**
/// declare constants parameters stays fail-closed, and a valid write on that
/// pipeline still produces exact pixels.
///
/// The signature declares two distinct constants identities (the vertex stage's
/// 8-byte offset block and the fragment stage's 16-byte tint), so no unique /
/// flattened ladder step can place the mismatched write: the named refusal must
/// stand, `abi_refusals` must move by one, and neither inert counter may move.
/// A write a shader can actually read is never accepted inertly.
#[test]
fn a_constant_write_on_a_declaring_signature_stays_fail_closed() {
    let watchdog = Watchdog::start();
    let dir = TempDir::new("declared-constants");
    let Some(metallib) = compile_source(dir.path(), "declared_constants", DECLARED_MSL) else {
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
    let abi = PipelineAbi::graphics(
        Some(constants_layout(ReflectedStage::Vertex, 8)),
        Some(constants_layout_at(ReflectedStage::Fragment, 16, 1)),
    );
    transport
        .register_content_hashed_graphics_pipeline(
            HANDLE_PIPELINE,
            &metallib,
            "declared_vertex",
            &encoded_state_with_fragment(&position_layout(), "declared_fragment"),
            abi,
        )
        .expect("the declaring pipeline registers");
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

    // --- The valid write: both declared identities, exact pixels ------------
    let valid_plan = RootParameterPlan::from_entries(vec![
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
            register: 1,
            offset: 0,
            size: 16,
        },
    ])
    .expect("the declaring plan is valid");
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
        ],
    );
    let before = RootCounters::of(&transport);
    let encode_before = transport.encode_counters();
    watchdog.stage(STAGE_SUBMIT);
    let (reply, _stats) = transport
        .submit_v3_with_stats_and_plan(
            &SubmissionV3 {
                sequence: 1,
                list: None,
                commands,
            },
            &allocations,
            Some(&valid_plan),
        )
        .expect("a declared constants write must bind");
    transport.wait_for_gpu().expect("the GPU drains");
    watchdog.stage(STAGE_ASSERT);
    assert_eq!(reply.status, ReplyStatus::Ok, "the valid list encodes");
    assert_eq!(
        RootCounters::of(&transport).delta(before),
        RootCounters {
            inert_undeclared_constants: 0,
            inert_undeclared_table_kind: 0,
            abi_refusals: 0,
            plan_fallbacks: 0,
        },
        "both writes resolved through the plan: no inert, no refusal, no reroute"
    );
    assert_eq!(
        transport.encode_counters().draws_indexed - encode_before.draws_indexed,
        1,
        "the valid indexed draw reached Metal"
    );

    watchdog.stage(STAGE_READBACK);
    let pixels = transport
        .read_registered_texture_rgba8(HANDLE_TARGET)
        .expect("the colour target reads back");
    assert_eq!(pixels.len(), PIXELS, "readback size");
    assert_pixel(
        &pixels,
        12,
        28,
        EXACT_PIXEL,
        "declared block shifts the quad",
    );
    assert_pixel(
        &pixels,
        20,
        36,
        EXACT_PIXEL,
        "declared block fills the quad",
    );
    assert_pixel(&pixels, 32, 32, CLEAR, "centre is outside the shifted quad");
    assert_pixel(
        &pixels,
        48,
        32,
        CLEAR,
        "right half is outside the shifted quad",
    );

    // --- The unresolvable write: named refusal, no inert counter ------------
    let mismatched_plan = RootParameterPlan::from_entries(vec![RootPlanEntry {
        root_parameter: 3,
        space: 1,
        kind: PlanArgumentKind::RootView,
        register: 0,
        offset: 0,
        size: 8,
    }])
    .expect("the mismatched plan is valid");
    let commands = with_root_constants(
        draw_commands(),
        vec![CommandV3::SetRootConstants(RootConstantsV3 {
            slot: 3,
            bytes: float_bytes(&[1.0, 2.0, 3.0, 4.0]),
        })],
    );
    let before = RootCounters::of(&transport);
    let encode_before = transport.encode_counters();
    watchdog.stage(STAGE_SUBMIT);
    let error = transport
        .submit_v3_with_stats_and_plan(
            &SubmissionV3 {
                sequence: 2,
                list: None,
                commands,
            },
            &allocations,
            Some(&mismatched_plan),
        )
        .expect_err("a declaring signature keeps the fail-closed refusal");
    watchdog.stage(STAGE_ASSERT);
    assert!(
        error
            .to_string()
            .contains("graphics root constants plan names a non-constant root argument"),
        "the refusal names the mismatched plan entry: {error}"
    );
    assert_eq!(
        RootCounters::of(&transport).delta(before),
        RootCounters {
            inert_undeclared_constants: 0,
            inert_undeclared_table_kind: 0,
            abi_refusals: 1,
            plan_fallbacks: 0,
        },
        "the declaring signature refuses by name and counts no inert acceptance"
    );
    assert_eq!(
        transport.encode_counters().draws_indexed - encode_before.draws_indexed,
        0,
        "the refused submission encoded no draw"
    );

    watchdog.stage(STAGE_READBACK);
    let pixels = transport
        .read_registered_texture_rgba8(HANDLE_TARGET)
        .expect("the refusing readback");
    assert_pixel(
        &pixels,
        12,
        28,
        EXACT_PIXEL,
        "the refused submission changed no pixel",
    );

    // --- A write past a declared block is still refused, never inert -------
    let commands = with_root_constants(
        draw_commands(),
        vec![CommandV3::SetRootConstants(RootConstantsV3 {
            slot: 0,
            bytes: float_bytes(&[1.0, 2.0, 3.0, 4.0]),
        })],
    );
    let before = RootCounters::of(&transport);
    watchdog.stage(STAGE_SUBMIT);
    let error = transport
        .submit_v3_with_stats_and_plan(
            &SubmissionV3 {
                sequence: 3,
                list: None,
                commands,
            },
            &allocations,
            Some(&valid_plan),
        )
        .expect_err("a write past a declared block must be refused");
    watchdog.stage(STAGE_ASSERT);
    assert!(
        error
            .to_string()
            .contains("graphics root constants exceed the declared parameter size"),
        "the refusal names the overrun: {error}"
    );
    assert_eq!(
        RootCounters::of(&transport).delta(before),
        RootCounters {
            inert_undeclared_constants: 0,
            inert_undeclared_table_kind: 0,
            abi_refusals: 1,
            plan_fallbacks: 0,
        },
        "an overrun of a declared block is refused, never accepted inertly"
    );
    eprintln!(
        "root_constants_gpu: declared-constants valid=(0,0),(0,1) refusals=0; \
         slot=3 refused by name refusals=1 inert=0; 16 bytes into the 8-byte block refused"
    );

    watchdog.stage(STAGE_TEARDOWN);
    transport
        .wait_for_gpu()
        .expect("GPU idle before unregistering a page");
    transport
        .unregister_buffer(vertex_id)
        .expect("unregister the test page");
}

/// Cycle 25 hardware proof: the map-only constants block, and the layout-declared
/// one, under the same mismatched plan entry.
///
/// Boot #46 measured 532 refusals as
/// `graphics root constants plan names a non-constant root argument`: the
/// translated root-parameter map declared a `(0,0)` constants block for the
/// stage's user data, converter reflection declared no constants parameter at
/// all, and the plan entry replayed at the written slot was a root view at
/// `(1,1)`. The map-only identity is not bindable: a constants write resolved to
/// it has no stage layout to land in, so no shader can read it through the
/// root-constants path. Its submission must encode, counted in
/// `inert_undeclared_constants`, not refuse.
///
/// The paired pipeline declares the constants parameter in a stage layout. The
/// same plan shape must never be inert there: the deterministic ladder reroutes
/// the write to the one declared block, and exact pixels prove the bytes landed.
#[test]
fn a_map_only_constants_block_is_inert_and_a_layout_declared_block_binds() {
    let watchdog = Watchdog::start();
    let dir = TempDir::new("map-only-constants");
    let Some(inert_metallib) = compile_source(dir.path(), "map_only_constants", INERT_MSL) else {
        eprintln!("PARTIAL: Apple Metal toolchain (metal/metallib) not found; proof skipped");
        return;
    };
    let Some(declaring_metallib) = compile_source(dir.path(), "layout_constants", MSL) else {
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
    // Case A: the map declares the user-data constants identity and the root
    // view the plan names; no stage layout declares a constants parameter.
    let map_only_view = RootSignatureLayout::from_parameters(
        ReflectedStage::Fragment,
        &[RootParameterSpec {
            kind: RootParameterKind::ConstantBufferView,
            size: 8,
            register: 1,
            space: 1,
        }],
    )
    .expect("one root view and no constants parameter");
    assert!(
        map_only_view
            .parameters()
            .iter()
            .all(|parameter| parameter.kind() != RootParameterKind::Constants),
        "no stage layout may declare the constants parameter in the map-only case"
    );
    let map_only_constants = RootParameterSlot::new(0, 0, RootParameterKind::Constants, 4);
    let map_only_root_view = RootParameterSlot::new(1, 1, RootParameterKind::ConstantBufferView, 8);
    let map_only_abi = PipelineAbi::graphics(None, Some(map_only_view)).with_root_parameters(
        RootParameterMap::from_slots(vec![map_only_constants, map_only_root_view]),
    );
    assert_eq!(
        map_only_abi
            .root_parameters
            .as_ref()
            .expect("the fixture carries a map")
            .slots()
            .iter()
            .filter(|slot| slot.kind() == RootParameterKind::Constants)
            .count(),
        1,
        "the map must declare exactly the user-data constants identity"
    );
    transport
        .register_content_hashed_graphics_pipeline(
            HANDLE_PIPELINE,
            &inert_metallib,
            "inert_vertex",
            &encoded_state_with_fragment(&position_layout(), "inert_fragment"),
            map_only_abi,
        )
        .expect("the map-only pipeline registers");

    // Case B: the same plan shape, but a stage layout declares the constants
    // block (the vertex offset and the fragment tint share `(0,0)`).
    let declaring_abi = PipelineAbi::graphics(
        Some(constants_layout(ReflectedStage::Vertex, 8)),
        Some(constants_layout(ReflectedStage::Fragment, 24)),
    )
    .with_root_parameters(RootParameterMap::from_slots(vec![RootParameterSlot::new(
        0,
        0,
        RootParameterKind::Constants,
        24,
    )]));
    transport
        .register_content_hashed_graphics_pipeline(
            HANDLE_DECLARING_CONSTANTS_PIPELINE,
            &declaring_metallib,
            "root_vertex",
            &encoded_state_with_fragment(&position_layout(), "root_fragment"),
            declaring_abi,
        )
        .expect("the declaring pipeline registers");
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

    // The same plan in both cases: title slot 1 names a root view at `(1,1)`,
    // while the command replayed at that slot is a constants write.
    let mismatched_plan = RootParameterPlan::from_entries(vec![RootPlanEntry {
        root_parameter: 1,
        space: 1,
        kind: PlanArgumentKind::RootView,
        register: 1,
        offset: 0,
        size: 8,
    }])
    .expect("the mismatched plan is valid");

    // --- Case A: the map-only identity is not bindable, so the write is inert -
    let commands = with_root_constants(
        draw_commands(),
        vec![CommandV3::SetRootConstants(RootConstantsV3 {
            slot: 1,
            bytes: float_bytes(&[0.25, 0.6, 0.75, 1.0]),
        })],
    );
    let before = RootCounters::of(&transport);
    submit(
        &transport,
        &allocations,
        commands,
        Some(&mismatched_plan),
        1,
        &watchdog,
    );
    watchdog.stage(STAGE_ASSERT);
    assert_eq!(
        RootCounters::of(&transport).delta(before),
        RootCounters {
            inert_undeclared_constants: 1,
            inert_undeclared_table_kind: 0,
            abi_refusals: 0,
            plan_fallbacks: 0,
        },
        "a map-only constants identity is accepted inertly, never bound or refused"
    );

    watchdog.stage(STAGE_READBACK);
    let pixels = transport
        .read_registered_texture_rgba8(HANDLE_TARGET)
        .expect("the inert map-only target reads back");
    assert_eq!(pixels.len(), PIXELS, "readback size");
    // The inert write reached no shader: the quad is centred and the constant
    // fragment colour is exact.
    assert_pixel(&pixels, 32, 32, EXACT_PIXEL, "map-only inert, quad centre");
    assert_pixel(
        &pixels,
        26,
        30,
        EXACT_PIXEL,
        "map-only inert, quad interior",
    );
    assert_pixel(
        &pixels,
        12,
        28,
        CLEAR,
        "map-only inert, the quad was not shifted",
    );
    assert_pixel(
        &pixels,
        48,
        32,
        CLEAR,
        "map-only inert, the quad did not move",
    );

    // --- Case B: the layout-declared block binds the same write, exact pixels --
    let commands = with_root_constants(
        draw_commands_for(HANDLE_DECLARING_CONSTANTS_PIPELINE),
        vec![CommandV3::SetRootConstants(RootConstantsV3 {
            slot: 1,
            bytes: float_bytes(&[-0.5, 0.0, 0.25, 0.6, 0.75, 1.0]),
        })],
    );
    let before = RootCounters::of(&transport);
    submit(
        &transport,
        &allocations,
        commands,
        Some(&mismatched_plan),
        2,
        &watchdog,
    );
    watchdog.stage(STAGE_ASSERT);
    assert_eq!(
        RootCounters::of(&transport).delta(before),
        RootCounters {
            inert_undeclared_constants: 0,
            inert_undeclared_table_kind: 0,
            abi_refusals: 0,
            plan_fallbacks: 1,
        },
        "a layout-declared constants block is rerouted, never accepted inertly"
    );

    watchdog.stage(STAGE_READBACK);
    let pixels = transport
        .read_registered_texture_rgba8(HANDLE_TARGET)
        .expect("the declaring target reads back");
    // The rerouted 24 bytes are the vertex offset (`[-0.5,0]`) plus the exact
    // fragment colour: the write a shader can read is delivered, not dropped.
    assert_pixel(
        &pixels,
        12,
        28,
        EXACT_PIXEL,
        "declared block shifts the quad",
    );
    assert_pixel(
        &pixels,
        20,
        36,
        EXACT_PIXEL,
        "declared block fills the quad",
    );
    assert_pixel(&pixels, 32, 32, CLEAR, "centre is outside the shifted quad");
    assert_pixel(
        &pixels,
        48,
        32,
        CLEAR,
        "right half is outside the shifted quad",
    );
    eprintln!(
        "root_constants_gpu: map-only constants slot=1 plan=(1,1)/root-view \
         inert=1 refusals=0 exact={EXACT_PIXEL:?}; layout-declared block bound \
         plan_fallbacks=1 inert=0 refusals=0"
    );

    watchdog.stage(STAGE_TEARDOWN);
    transport
        .wait_for_gpu()
        .expect("GPU idle before unregistering a page");
    transport
        .unregister_buffer(vertex_id)
        .expect("unregister the test page");
}

/// ADR-085 hardware proof, both halves of the table pair.
///
/// Boot #45b measured 48 refusals as
/// `descriptor table plan names a non-table root argument` on a pipeline whose
/// signature declared **no** table at all. A plan-less set on such a signature
/// was already the named inert acceptance; a plan entry of another kind must now
/// take the same ladder instead of refusing the batch, while a signature that
/// declares a table the set cannot name keeps its refusal.
#[test]
fn a_planned_table_on_a_zero_table_signature_is_inert_and_a_declared_table_refuses() {
    let watchdog = Watchdog::start();
    let dir = TempDir::new("inert-tables");
    let Some(metallib) = compile_source(dir.path(), "inert_tables", INERT_MSL) else {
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
    // Case A's pipeline: one root SRV, zero descriptor tables.
    let zero_table = RootSignatureLayout::from_parameters(
        ReflectedStage::Fragment,
        &[RootParameterSpec {
            kind: RootParameterKind::ShaderResourceView,
            size: 8,
            register: 7,
            space: 3,
        }],
    )
    .expect("a root view and no table");
    let zero_table_abi = PipelineAbi::graphics(None, Some(zero_table));
    assert_eq!(
        zero_table_abi.declared_descriptor_table_count(),
        0,
        "the fixture must declare no table"
    );
    transport
        .register_content_hashed_graphics_pipeline(
            HANDLE_PIPELINE,
            &metallib,
            "inert_vertex",
            &encoded_state_with_fragment(&position_layout(), "inert_fragment"),
            zero_table_abi,
        )
        .expect("the zero-table pipeline registers");

    // Case B's pipeline: one declared texture table the wire set cannot name.
    let declared_table = RootSignatureLayout::from_parameters(
        ReflectedStage::Fragment,
        &[RootParameterSpec {
            kind: RootParameterKind::DescriptorTable(DescriptorTableKind::Texture),
            size: 8,
            register: 0,
            space: 1,
        }],
    )
    .expect("one declared texture table");
    let declared_table_abi = PipelineAbi::graphics(None, Some(declared_table));
    assert_eq!(
        declared_table_abi.declared_descriptor_table_count(),
        1,
        "the refusing fixture must declare a table"
    );
    transport
        .register_content_hashed_graphics_pipeline(
            HANDLE_DECLARED_TABLE_PIPELINE,
            &metallib,
            "inert_vertex",
            &encoded_state_with_fragment(&position_layout(), "inert_fragment"),
            declared_table_abi,
        )
        .expect("the declaring table pipeline registers");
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

    // --- Case A: the plan entry names a constants block, signature has no table
    let inert_plan = RootParameterPlan::from_entries(vec![RootPlanEntry {
        root_parameter: 0,
        space: 0,
        kind: PlanArgumentKind::Constants,
        register: 0,
        offset: 0,
        size: 16,
    }])
    .expect("the mismatched table plan is valid");
    let commands = with_root_constants(draw_commands(), vec![buffer_table(0)]);
    reset_descriptor_table_refusal_census();
    let before = RootCounters::of(&transport);
    let encode_before = transport.encode_counters();
    watchdog.stage(STAGE_SUBMIT);
    let (reply, _stats) = transport
        .submit_v3_with_stats_and_plan(
            &SubmissionV3 {
                sequence: 1,
                list: None,
                commands,
            },
            &allocations,
            Some(&inert_plan),
        )
        .expect("an inert table-kind acceptance must not refuse the submission");
    transport.wait_for_gpu().expect("the GPU drains");
    watchdog.stage(STAGE_ASSERT);
    assert_eq!(
        reply.status,
        ReplyStatus::Ok,
        "the inert table list encodes"
    );
    assert_eq!(
        RootCounters::of(&transport).delta(before),
        RootCounters {
            inert_undeclared_constants: 0,
            inert_undeclared_table_kind: 1,
            abi_refusals: 0,
            plan_fallbacks: 0,
        },
        "exactly one named inert table-kind acceptance, no refusal, no reroute"
    );
    assert_eq!(
        transport.encode_counters().draws_indexed - encode_before.draws_indexed,
        1,
        "the indexed draw behind the inert set reached Metal"
    );
    let census = descriptor_table_refusal_census();
    assert_eq!(census.distinct_keys, 1, "one bounded census key");
    assert_eq!(census.omitted, 0);
    let entry = &census.entries[0];
    assert_eq!(entry.count, 1);
    assert_eq!(entry.key.pipeline_id, HANDLE_PIPELINE);
    assert_eq!(entry.key.wire_set, 0);
    assert_eq!(entry.key.declared_tables, 0);
    assert_eq!(entry.key.reflected_tables, 0);
    assert_eq!(entry.key.map_tables, 0);
    assert!(entry.key.had_plan, "the submission carried a plan section");
    assert_eq!(
        entry.key.plan_kind,
        PlanArgumentKind::Constants.name(),
        "the census names the plan's own kind"
    );
    assert_eq!(
        entry.key.outcome, OUTCOME_INERT,
        "the census word is inert, never refused"
    );

    watchdog.stage(STAGE_READBACK);
    let pixels = transport
        .read_registered_texture_rgba8(HANDLE_TARGET)
        .expect("the colour target reads back");
    assert_eq!(pixels.len(), PIXELS, "readback size");
    assert_pixel(&pixels, 32, 32, EXACT_PIXEL, "inert table, quad centre");
    assert_pixel(&pixels, 26, 30, EXACT_PIXEL, "inert table, quad interior");
    assert_pixel(&pixels, 12, 28, CLEAR, "the quad was not shifted");
    assert_pixel(&pixels, 48, 32, CLEAR, "the quad did not fill the target");

    // --- Case B: the signature declares a table, the set cannot name it ------
    let refused_plan = RootParameterPlan::from_entries(vec![RootPlanEntry {
        root_parameter: 7,
        space: 0,
        kind: PlanArgumentKind::Constants,
        register: 0,
        offset: 0,
        size: 16,
    }])
    .expect("the mismatched table plan is valid");
    let commands = with_root_constants(
        draw_commands_for(HANDLE_DECLARED_TABLE_PIPELINE),
        vec![buffer_table(7)],
    );
    reset_descriptor_table_refusal_census();
    let before = RootCounters::of(&transport);
    let encode_before = transport.encode_counters();
    watchdog.stage(STAGE_SUBMIT);
    let error = transport
        .submit_v3_with_stats_and_plan(
            &SubmissionV3 {
                sequence: 2,
                list: None,
                commands,
            },
            &allocations,
            Some(&refused_plan),
        )
        .expect_err("a declaring signature keeps the table refusal");
    watchdog.stage(STAGE_ASSERT);
    assert!(
        error
            .to_string()
            .contains("descriptor table plan names a non-table root argument"),
        "the refusal names the mismatched plan entry: {error}"
    );
    assert_eq!(
        RootCounters::of(&transport).delta(before),
        RootCounters {
            inert_undeclared_constants: 0,
            inert_undeclared_table_kind: 0,
            abi_refusals: 1,
            plan_fallbacks: 0,
        },
        "the declaring signature refuses and counts no inert acceptance"
    );
    assert_eq!(
        transport.encode_counters().draws_indexed - encode_before.draws_indexed,
        0,
        "the refused submission encoded no draw"
    );
    let census = descriptor_table_refusal_census();
    assert_eq!(census.distinct_keys, 1, "one bounded census key");
    assert_eq!(
        census.entries[0].key.pipeline_id,
        HANDLE_DECLARED_TABLE_PIPELINE
    );
    assert_eq!(census.entries[0].key.wire_set, 7);
    assert_eq!(census.entries[0].key.declared_tables, 1);
    assert_eq!(
        census.entries[0].key.outcome, OUTCOME_REFUSED,
        "a declaring signature keeps the refused outcome"
    );

    watchdog.stage(STAGE_READBACK);
    let pixels = transport
        .read_registered_texture_rgba8(HANDLE_TARGET)
        .expect("the refusing readback");
    assert_pixel(
        &pixels,
        32,
        32,
        EXACT_PIXEL,
        "the refused table submission changed no pixel",
    );
    eprintln!(
        "root_constants_gpu: inert-tables set=0 plan={} inert=1 refusals=0; \
         declared set=7 refused by name refusals=1 inert=0",
        PlanArgumentKind::Constants.name()
    );

    reset_descriptor_table_refusal_census();
    watchdog.stage(STAGE_TEARDOWN);
    transport
        .wait_for_gpu()
        .expect("GPU idle before unregistering a page");
    transport
        .unregister_buffer(vertex_id)
        .expect("unregister the test page");
}
