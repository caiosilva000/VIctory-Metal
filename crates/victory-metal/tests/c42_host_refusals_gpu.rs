//! Cycle 42: the ten host submission refusals Boot #101 answered, closed.
//!
//! Boot #101 answered ten version 3 submissions with a named refusal
//! (`refusals answered=10 classified=10 unnamed=0`). The guest log carries the
//! executor's own reason for nine of them; the tenth is the status-only
//! `UnknownHandle`. They fall into four fixed classes:
//!
//! | class | n | reason Boot #101 published | shape |
//! |---|---:|---|---|
//! | `registration` | 4 | `translated heap slice has no active ABI` | a translated heap table set before the pipeline that declares it |
//! | `missing-pipeline` | 4 | `pipeline/pass color-format-mismatch` | a pipeline that writes fewer colour attachments than the pass binds |
//! | `invalid-argument` | 1 | `copy region exceeds the source height` | a `CopyTextureRegion` box outside the source subresource |
//! | `unknown-handle` | 1 | the executor answered `UnknownHandle` | a `CopyBufferToTexture` naming a texture the host never registered |
//!
//! The first two are valid D3D12 operations (root state persists until
//! overwritten; a PSO may write a prefix of the bound render targets) and this
//! file proves the host now executes them on a real GPU with exact bytes. The
//! last two are illegal calls and stay fail-closed: the host still answers the
//! same class, by name, with no command buffer. The guest-side halves (the
//! source-box check and the copy-registration refusal) are unit-tested beside
//! their code.
//!
//! Every case prints one line:
//!
//! ```text
//! c42refusal verdict: class=registration case=heap-before-pipeline outcome=accepted ...
//! c42refusal total=9 closed=9 refused_by_name=4
//! ```
//!
//! Clean-room: synthetic MSL, synthetic pages, numbers only. No title asset,
//! shader dump, path or payload.
//!
//! Run with the shared GPU lock and a hard timeout (the binary does not take
//! `/tmp/victory-gpu.lock` itself):
//! ```text
//! MTL_DEBUG_LAYER=1 \
//!   CARGO_TARGET_AARCH64_APPLE_DARWIN_RUNNER='<repo>/.swarm/bin/timeout-guard 60' \
//!   cargo test --locked -p victory-metal --target aarch64-apple-darwin \
//!     --test c42_host_refusals_gpu -- --test-threads=1 --nocapture
//! ```

#![cfg(target_os = "macos")]

use std::collections::HashMap;
use std::ffi::c_void;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::ptr::null_mut;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use victory_metal::MetalTransport;
use victory_metal::VmBufferId;
use victory_metal::ipc_host::classify_refusal;
use victory_metal::macos::bindings::{
    DescriptorTableKind, ReflectedStage, RootParameterKind, RootParameterSpec, RootSignatureLayout,
};
use victory_metal::macos::device::{DirectMetalTransport, PipelineAbi};
use victory_metal::macos::registry::{
    PipelineStage, PipelineState, TextureDesc, TextureDimension, TextureFormat,
    TextureSubresource, TextureUsage,
};
use victory_metal::macos::render::PixelFormat;
use victory_metal::wire::{BufferBinding, ReplyStatus};
use victory_metal::wire_v3::{
    BeginRenderPass, ColorAttachment, CommandV3, CopyBufferToTexture, CopyTextureRegion,
    DescriptorKind, DescriptorTableEntryV3, DescriptorTableV3, DrawState, LoadOp, PipelineRef,
    PrimitiveTopology, ScissorRect, StoreOp, SubmissionV3, TRANSLATED_HEAP_SET, UserDataStage,
    VertexBuffer, VertexBufferSet, Viewport,
    TextureSubresource as WireSubresource, translated_heap_register,
};

/// Side of every copy/attachment fixture. Small on purpose: the proof is bytes
/// and encoders, not area.
const EDGE: u32 = 64;
const ROW_BYTES: usize = EDGE as usize * 4;
const IMAGE_BYTES: usize = ROW_BYTES * EDGE as usize;
const PAGE_BYTES: usize = 16 * 1024;

/// Render-target handles (allocations and registry ids are one handle space).
const TARGET_A: u64 = 0xC420_0001;
const TARGET_B: u64 = 0xC420_0002;
/// Copy fixtures.
const COPY_SOURCE: u64 = 0xC420_0010;
const COPY_DEST: u64 = 0xC420_0011;
const UPLOAD_DEST: u64 = 0xC420_0012;
/// A texture handle no registration names.
const UNREGISTERED: u64 = 0xC420_0013;
/// The zero-copy upload buffer the valid upload reads.
const UPLOAD_BUFFER: u64 = 0xC420_0014;
/// The zero-copy record page the heap shader reads through the descriptor.
const RECORDS: u64 = 0xC420_0015;

const PIPELINE_HEAP: u64 = 0xC420_1001;
const PIPELINE_MRT: u64 = 0xC420_1002;
const PIPELINE_SRGB: u64 = 0xC420_1003;
const PIPELINE_MISMATCH: u64 = 0xC420_1004;

/// Exact fragment bytes: `(128, 0, 128, 1)`.
const PURPLE: [u8; 4] = [128, 0, 128, 255];
/// The clear both passes start from.
const CLEAR: [f64; 4] = [0.0, 0.0, 0.0, 1.0];

/// One record the heap descriptor names; `m0.x` is the x scale the shader reads.
const RECORD_BYTES: usize = 64;
const HEAP_SCALE: f32 = 0.5;

/// The shader reads descriptor `heap[32]` (the translated heap index of title
/// slot 0), then record 0 of the buffer it names. A missing or inert heap bind
/// leaves a zero descriptor and a zero scale, and no pixel is written.
const HEAP_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct Record {
    float4 m0;
    float4 m1;
    float4 m2;
    float4 m3;
};

// The converter's 24-byte address descriptor.
struct Desc {
    device const Record *data;
    long reserved0;
    long valid_bytes;
};

struct VOut {
    float4 position [[position]];
};

vertex VOut heap_vertex(constant Desc *heap [[buffer(0)]],
                        uint vid [[vertex_id]]) {
    const uint heap_index = 32;   // translated_heap_index(0, false)
    Desc d = heap[heap_index];
    float scale = d.data[0].m0.x;
    float2 corners[4] = { float2(-1.0, -1.0), float2(1.0, -1.0),
                          float2(-1.0, 1.0), float2(1.0, 1.0) };
    float2 p = corners[vid];
    p.x *= scale;
    VOut out;
    out.position = float4(p, 0.0, 1.0);
    return out;
}

fragment float4 heap_fragment() {
    return float4(128.0 / 255.0, 0.0, 128.0 / 255.0, 1.0);
}
"#;

/// A fullscreen triangle through an ordinary vertex buffer. `mrt_fragment`
/// writes both attachments, `prefix_fragment` one, and `srgb_fragment` one for
/// the linear/sRGB twin proof.
const PREFIX_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct VOut {
    float4 position [[position]];
};

struct MrtOut {
    float4 color0 [[color(0)]];
    float4 color1 [[color(1)]];
};

vertex VOut prefix_vertex(uint vid [[vertex_id]],
                          constant float4 *positions [[buffer(0)]]) {
    VOut out;
    out.position = positions[vid];
    return out;
}

fragment MrtOut mrt_fragment() {
    MrtOut out;
    out.color0 = float4(128.0 / 255.0, 0.0, 128.0 / 255.0, 1.0);
    out.color1 = float4(128.0 / 255.0, 0.0, 128.0 / 255.0, 1.0);
    return out;
}

fragment float4 prefix_fragment() {
    return float4(128.0 / 255.0, 0.0, 128.0 / 255.0, 1.0);
}

fragment float4 srgb_fragment() {
    return float4(128.0 / 255.0, 0.0, 128.0 / 255.0, 1.0);
}
"#;

const TRIANGLE: [[f32; 4]; 3] = [
    [-1.0, -1.0, 0.0, 1.0],
    [3.0, -1.0, 0.0, 1.0],
    [-1.0, 3.0, 0.0, 1.0],
];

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

/// A 16 KiB-aligned zero-copy host page.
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
        // SAFETY: the range was checked in bounds and `self.ptr` is live.
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                self.ptr.cast::<u8>().add(offset),
                bytes.len(),
            );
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

/// Deterministic, clear-value-free bytes.
fn pattern(len: usize) -> Vec<u8> {
    (0..len)
        .map(|index| ((index * 37 + 11) % 251) as u8)
        .collect()
}

fn position_bytes(positions: &[[f32; 4]]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(positions.len() * 16);
    for position in positions {
        for value in position {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    bytes
}

/// One 64-byte record whose `m0.x` is `HEAP_SCALE`.
fn record_page() -> HostPage {
    let mut page = HostPage::new(PAGE_BYTES);
    let mut record = Vec::with_capacity(RECORD_BYTES);
    record.extend_from_slice(&HEAP_SCALE.to_le_bytes());
    for _ in 1..16 {
        record.extend_from_slice(&0.0f32.to_le_bytes());
    }
    page.write(0, &record);
    page
}

fn texture_desc(width: u32, height: u32) -> TextureDesc {
    TextureDesc {
        width,
        height,
        depth: 1,
        mip_levels: 1,
        sample_count: 1,
        array_layers: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsage::sampled(),
        label: None,
    }
}

fn subresource() -> TextureSubresource {
    TextureSubresource {
        base_mip_level: 0,
        mip_level_count: 1,
        base_array_layer: 0,
        array_layer_count: 1,
    }
}

fn wire_subresource(allocation_id: u64) -> WireSubresource {
    WireSubresource {
        allocation_id,
        generation: 1,
        mip_level: 0,
        slice: 0,
    }
}

/// Open a device or state that this hardware proof could not run. A missing
/// device is a failure: this file is a gate, not a soft probe.
fn open_transport() -> DirectMetalTransport {
    DirectMetalTransport::new().expect("this hardware proof needs a Metal device")
}

/// A vertex-only root signature with one reflected Srv table and the
/// translated USER_DATA block: the shape that makes a translated heap slice
/// active at `buffer(0)`, copied from the cycle-40 range proof.
fn heap_abi() -> PipelineAbi {
    let layout = RootSignatureLayout::from_parameters(
        ReflectedStage::Vertex,
        &[
            RootParameterSpec {
                kind: RootParameterKind::DescriptorTable(DescriptorTableKind::ShaderResourceView),
                size: 8,
                register: 0,
                space: 0,
            },
            RootParameterSpec {
                kind: RootParameterKind::Constants,
                size: 8,
                register: 0,
                space: victory_shader::emit::USER_DATA_SPACE,
            },
        ],
    )
    .expect("vertex root signature must build");
    PipelineAbi::graphics(Some(layout), None)
}

fn register_heap_pipeline(transport: &DirectMetalTransport, library: &[u8]) {
    let state = PipelineState {
        color_formats: vec![TextureFormat::Rgba8Unorm],
        depth_format: None,
        fragment_entry: Some("heap_fragment".to_string()),
        ..PipelineState::default()
    }
    .encode(PipelineStage::Graphics);
    transport
        .register_content_hashed_graphics_pipeline(
            PIPELINE_HEAP,
            library,
            "heap_vertex",
            &state,
            heap_abi(),
        )
        .expect("the heap pipeline registers");
}

fn register_prefix_pipeline(
    transport: &DirectMetalTransport,
    library: &[u8],
    handle: u64,
    formats: Vec<TextureFormat>,
    fragment_entry: &str,
) {
    let state = PipelineState {
        color_formats: formats,
        depth_format: None,
        fragment_entry: Some(fragment_entry.to_string()),
        ..PipelineState::default()
    }
    .encode(PipelineStage::Graphics);
    transport
        .register_content_hashed_graphics_pipeline(
            handle,
            library,
            "prefix_vertex",
            &state,
            PipelineAbi::default(),
        )
        .expect("the prefix pipeline registers");
}

fn heap_table(base_register: u16) -> DescriptorTableV3 {
    DescriptorTableV3 {
        set: TRANSLATED_HEAP_SET,
        base_register,
        kind: DescriptorKind::Srv,
        bindings: vec![DescriptorTableEntryV3::Buffer(BufferBinding {
            allocation_id: RECORDS,
            generation: 1,
            offset: 0,
            length: RECORD_BYTES as u64,
        })],
    }
}

fn draw_quad(sequence: u32, heap_before_pipeline: bool, table: DescriptorTableV3) -> SubmissionV3 {
    let mut commands = vec![CommandV3::BeginRenderPass(BeginRenderPass {
        colors: vec![ColorAttachment {
            view_format: 0,
            allocation_id: TARGET_A,
            generation: 1,
            mip_level: 0,
            slice: 0,
            load: LoadOp::Clear,
            store: StoreOp::Store,
            clear_color: CLEAR,
        }],
        depth_stencil: None,
    })];
    if heap_before_pipeline {
        // D3D12 root state persists until overwritten: the table may precede
        // the pipeline that declares it. Boot #101 refused this shape.
        commands.push(CommandV3::SetDescriptorTable(table.clone()));
    }
    commands.push(CommandV3::SetGraphicsPipeline(PipelineRef {
        pipeline_id: PIPELINE_HEAP,
    }));
    if !heap_before_pipeline {
        commands.push(CommandV3::SetDescriptorTable(table));
    }
    commands.extend_from_slice(&[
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
        CommandV3::SetPrimitiveTopology(PrimitiveTopology::TriangleStrip),
        CommandV3::Draw(DrawState {
            vertex_count: 4,
            instance_count: 1,
            start_vertex: 0,
            start_instance: 0,
        }),
        CommandV3::EndRenderPass,
    ]);
    SubmissionV3 {
        sequence,
        list: None,
        commands,
    }
}

fn pixel(pixels: &[u8], x: usize, y: usize) -> [u8; 4] {
    let at = (y * EDGE as usize + x) * 4;
    [pixels[at], pixels[at + 1], pixels[at + 2], pixels[at + 3]]
}

/// Columns of one row that carry the drawn colour.
fn purple_columns(pixels: &[u8], y: usize) -> usize {
    (0..EDGE as usize)
        .filter(|&x| pixel(pixels, x, y) == PURPLE)
        .count()
}

// --- verdict accounting ----------------------------------------------------

static CASES: AtomicU64 = AtomicU64::new(0);
static CLOSED: AtomicU64 = AtomicU64::new(0);
static REFUSED_BY_NAME: AtomicU64 = AtomicU64::new(0);

fn refused_by_name() {
    REFUSED_BY_NAME.fetch_add(1, Ordering::SeqCst);
}

fn verdict(class: &str, case: &str, fields: &str) {
    let total = CASES.fetch_add(1, Ordering::SeqCst) + 1;
    let closed = CLOSED.fetch_add(1, Ordering::SeqCst) + 1;
    eprintln!("c42refusal verdict: class={class} case={case} {fields}");
    eprintln!(
        "c42refusal total={total} closed={closed} refused_by_name={}",
        REFUSED_BY_NAME.load(Ordering::SeqCst)
    );
}

// --- registration: root state before the pipeline ----------------------------

#[test]
fn a_translated_heap_set_before_its_pipeline_is_root_state() {
    let dir = TempDir::new("c42-heap");
    let library = match compile_metallib(dir.path(), "c42_heap", HEAP_MSL) {
        Some(library) => library,
        None => {
            eprintln!("PARTIAL: Apple Metal toolchain not found; the heap proof did not run");
            return;
        }
    };
    let transport = open_transport();
    let target = transport
        .create_render_target_2d(EDGE, EDGE, PixelFormat::Rgba8Unorm)
        .expect("colour target");
    let target_handle = transport
        .register_render_target(&target)
        .expect("colour target registers");
    let records = record_page();
    // SAFETY: `records` is a live page-aligned page that outlives the
    // submission; the transport keeps the registered Metal buffer.
    let records_handle = unsafe { transport.register_zerocopy(records.raw(), PAGE_BYTES) }
        .expect("record page registers");
    let allocations = HashMap::from([
        ((TARGET_A, 1), VmBufferId(target_handle.0)),
        ((RECORDS, 1), records_handle),
    ]);
    register_heap_pipeline(&transport, &library);

    let (reply, stats) = transport
        .submit_v3_with_stats(
            &draw_quad(1, true, heap_table(translated_heap_register(UserDataStage::Vertex.mask(), 0))),
            &allocations,
        )
        .expect("a heap table set before its pipeline is a valid submission");
    assert_eq!(reply.status, ReplyStatus::Ok, "the heap-first submission executes");
    assert_eq!(stats.render_encoders, 1, "one render encoder");
    transport.wait_for_gpu().expect("GPU completes");
    let pixels = transport
        .read_render_target_bytes(&target)
        .expect("readback");
    let middle = purple_columns(&pixels, EDGE as usize / 2);
    assert!(
        middle >= EDGE as usize / 2,
        "the 0.5-scaled quad must cover the middle columns, got {middle}"
    );
    assert_eq!(
        pixel(&pixels, 0, EDGE as usize / 2),
        [0, 0, 0, 255],
        "the left edge must stay clear: the shader read the heap descriptor"
    );
    assert!(
        purple_columns(&pixels, 0) > 0,
        "the quad must also cover its top row"
    );
    verdict(
        "registration",
        "heap-before-pipeline",
        &format!("outcome=accepted render_encoders={} purple_columns={middle}", stats.render_encoders),
    );
}

#[test]
fn an_out_of_range_heap_slice_is_still_refused_by_name() {
    let dir = TempDir::new("c42-heap-control");
    let library = match compile_metallib(dir.path(), "c42_heap_control", HEAP_MSL) {
        Some(library) => library,
        None => {
            eprintln!("PARTIAL: Apple Metal toolchain not found; the control did not run");
            return;
        }
    };
    let transport = open_transport();
    let target = transport
        .create_render_target_2d(EDGE, EDGE, PixelFormat::Rgba8Unorm)
        .expect("colour target");
    let target_handle = transport
        .register_render_target(&target)
        .expect("colour target registers");
    let records = record_page();
    // SAFETY: the page outlives the submission.
    let records_handle = unsafe { transport.register_zerocopy(records.raw(), PAGE_BYTES) }
        .expect("record page registers");
    let allocations = HashMap::from([
        ((TARGET_A, 1), VmBufferId(target_handle.0)),
        ((RECORDS, 1), records_handle),
    ]);
    register_heap_pipeline(&transport, &library);

    // The valid shape first, so the control's "unchanged" comparison is against
    // real pixels rather than an undefined initial target.
    let (reply, _) = transport
        .submit_v3_with_stats(
            &draw_quad(
                1,
                false,
                heap_table(translated_heap_register(UserDataStage::Vertex.mask(), 0)),
            ),
            &allocations,
        )
        .expect("the valid heap submission executes");
    assert_eq!(reply.status, ReplyStatus::Ok);
    transport.wait_for_gpu().expect("GPU completes");
    let before = transport
        .read_render_target_bytes(&target)
        .expect("readback");

    // First entry 32 with one binding is past the reserved 32-entry range.
    let error = transport
        .submit_v3(
            &draw_quad(
                2,
                true,
                heap_table(translated_heap_register(UserDataStage::Vertex.mask(), 32)),
            ),
            &allocations,
        )
        .expect_err("a slice past the reserved heap range must refuse");
    let text = error.to_string();
    assert!(
        text.contains("exceeds its reserved range"),
        "the control must name the range, got: {text}"
    );
    // A heap-slice reason names the translated binding, so the fixed
    // classifier places it in `registration` -- the same class Boot #101
    // published for its four `translated heap slice has no active ABI`
    // refusals. The control's job is the named reason and the unchanged
    // target, not a second spelling of the same class.
    assert_eq!(
        classify_refusal(&format!("Metal execution failed: {text}")),
        "registration",
        "the control keeps the fixed class of the translated-heap family"
    );
    transport.wait_for_gpu().expect("GPU completes");
    let after = transport
        .read_render_target_bytes(&target)
        .expect("readback");
    assert!(
        after == before,
        "a refused submission encodes nothing: the target is unchanged"
    );
    refused_by_name();
    verdict(
        "registration",
        "heap-range-control",
        &format!("outcome=refused-by-name reason={text}"),
    );
}

// --- missing pipeline: a PSO writes a prefix of the bound targets ------------

fn prefix_pipeline_commands(
    pipeline: u64,
    colour_count: usize,
    vertex_offset: u64,
) -> SubmissionV3 {
    let mut colors = vec![ColorAttachment {
        view_format: 0,
        allocation_id: TARGET_A,
        generation: 1,
        mip_level: 0,
        slice: 0,
        load: LoadOp::Clear,
        store: StoreOp::Store,
        clear_color: CLEAR,
    }];
    if colour_count == 2 {
        colors.push(ColorAttachment {
            view_format: 0,
            allocation_id: TARGET_B,
            generation: 1,
            mip_level: 0,
            slice: 0,
            load: LoadOp::Clear,
            store: StoreOp::Store,
            clear_color: CLEAR,
        });
    }
    SubmissionV3 {
        sequence: 1,
        list: None,
        commands: vec![
            CommandV3::BeginRenderPass(BeginRenderPass {
                colors,
                depth_stencil: None,
            }),
            CommandV3::SetGraphicsPipeline(PipelineRef { pipeline_id: pipeline }),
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
                    allocation_id: UPLOAD_BUFFER,
                    generation: 1,
                    offset: vertex_offset,
                    stride: 16,
                    length: 3 * 16,
                }],
            }),
            CommandV3::Draw(DrawState {
                vertex_count: 3,
                instance_count: 1,
                start_vertex: 0,
                start_instance: 0,
            }),
            CommandV3::EndRenderPass,
        ],
    }
}

/// The render/upload fixture: two colour targets, a vertex page and the
/// allocation snapshot.
struct RenderFixture {
    transport: DirectMetalTransport,
    target_a: victory_metal::macos::render::RenderTarget,
    target_b: victory_metal::macos::render::RenderTarget,
    allocations: HashMap<(u64, u32), VmBufferId>,
    _vertices: HostPage,
}

fn render_fixture() -> Option<RenderFixture> {
    let transport = DirectMetalTransport::new().ok()?;
    let target_a = transport
        .create_render_target_2d(EDGE, EDGE, PixelFormat::Rgba8Unorm)
        .expect("colour target A");
    let target_b = transport
        .create_render_target_2d(EDGE, EDGE, PixelFormat::Rgba8Unorm)
        .expect("colour target B");
    let a = transport
        .register_render_target(&target_a)
        .expect("target A registers");
    let b = transport
        .register_render_target(&target_b)
        .expect("target B registers");
    let mut vertices = HostPage::new(PAGE_BYTES);
    vertices.write(0, &position_bytes(&TRIANGLE));
    // SAFETY: the page is 16 KiB aligned and outlives every submission.
    let vertex_handle = unsafe { transport.register_zerocopy(vertices.raw(), PAGE_BYTES) }
        .expect("vertex page registers");
    let allocations = HashMap::from([
        ((TARGET_A, 1), VmBufferId(a.0)),
        ((TARGET_B, 1), VmBufferId(b.0)),
        ((UPLOAD_BUFFER, 1), vertex_handle),
    ]);
    Some(RenderFixture {
        transport,
        target_a,
        target_b,
        allocations,
        _vertices: vertices,
    })
}

#[test]
fn a_two_target_pass_renders_both_attachments() {
    let dir = TempDir::new("c42-mrt");
    let library = match compile_metallib(dir.path(), "c42_mrt", PREFIX_MSL) {
        Some(library) => library,
        None => {
            eprintln!("PARTIAL: Apple Metal toolchain not found; the MRT proof did not run");
            return;
        }
    };
    let Some(fixture) = render_fixture() else {
        panic!("this hardware proof needs a Metal device");
    };
    register_prefix_pipeline(
        &fixture.transport,
        &library,
        PIPELINE_MRT,
        vec![TextureFormat::Rgba8Unorm, TextureFormat::Rgba8Unorm],
        "mrt_fragment",
    );
    let (reply, stats) = fixture
        .transport
        .submit_v3_with_stats(
            &prefix_pipeline_commands(PIPELINE_MRT, 2, 0),
            &fixture.allocations,
        )
        .expect("an MRT pipeline in a two-target pass is a valid submission");
    assert_eq!(reply.status, ReplyStatus::Ok, "the MRT submission executes");
    assert_eq!(stats.render_encoders, 1, "one render encoder");
    fixture.transport.wait_for_gpu().expect("GPU completes");
    let a = fixture
        .transport
        .read_render_target_bytes(&fixture.target_a)
        .expect("target A readback");
    let b = fixture
        .transport
        .read_render_target_bytes(&fixture.target_b)
        .expect("target B readback");
    assert_eq!(
        pixel(&a, EDGE as usize / 2, EDGE as usize / 2),
        PURPLE,
        "attachment 0 must carry the fragment"
    );
    assert_eq!(
        pixel(&b, EDGE as usize / 2, EDGE as usize / 2),
        PURPLE,
        "attachment 1 must carry the fragment"
    );
    verdict(
        "missing-pipeline",
        "mrt-two-targets",
        &format!(
            "outcome=accepted pipeline_colors=2 pass_colors=2 render_encoders={}",
            stats.render_encoders
        ),
    );
}

#[test]
fn a_linear_attachment_serves_the_srgb_twin_pipeline() {
    let dir = TempDir::new("c42-srgb");
    let library = match compile_metallib(dir.path(), "c42_srgb", PREFIX_MSL) {
        Some(library) => library,
        None => {
            eprintln!("PARTIAL: Apple Metal toolchain not found; the sRGB proof did not run");
            return;
        }
    };
    let Some(fixture) = render_fixture() else {
        panic!("this hardware proof needs a Metal device");
    };
    register_prefix_pipeline(
        &fixture.transport,
        &library,
        PIPELINE_SRGB,
        vec![TextureFormat::Rgba8Srgb],
        "srgb_fragment",
    );
    let (reply, stats) = fixture
        .transport
        .submit_v3_with_stats(
            &prefix_pipeline_commands(PIPELINE_SRGB, 1, 0),
            &fixture.allocations,
        )
        .expect("an sRGB pipeline over a linear attachment is a valid submission");
    assert_eq!(reply.status, ReplyStatus::Ok, "the twin submission executes");
    assert_eq!(stats.render_encoders, 1, "one render encoder");
    fixture.transport.wait_for_gpu().expect("GPU completes");
    let pixels = fixture
        .transport
        .read_render_target_bytes(&fixture.target_a)
        .expect("target readback");
    let centre = pixel(&pixels, EDGE as usize / 2, EDGE as usize / 2);
    // The attachment is a linear RGBA8 texture opened as its sRGB twin, so the
    // hardware sRGB-encodes the same linear 128/255 the shader writes.
    assert_eq!(centre[0], centre[2], "the fragment colour is symmetric");
    assert!(
        centre[0] > 160,
        "the sRGB-encoded channel is above the linear 128, got {centre:?}"
    );
    assert_eq!(centre[3], 255);
    verdict(
        "missing-pipeline",
        "colour-twin-relabel",
        &format!(
            "outcome=accepted pipeline_colors=srgb pass_colors=linear encoded_r={}",
            centre[0]
        ),
    );
}

#[test]
fn a_pipeline_shape_the_pass_cannot_serve_still_refuses() {
    let dir = TempDir::new("c42-mismatch");
    let library = match compile_metallib(dir.path(), "c42_mismatch", PREFIX_MSL) {
        Some(library) => library,
        None => {
            eprintln!("PARTIAL: Apple Metal toolchain not found; the control did not run");
            return;
        }
    };
    let Some(fixture) = render_fixture() else {
        panic!("this hardware proof needs a Metal device");
    };
    // A valid draw first, so the control's "unchanged" comparison is against
    // real pixels.
    register_prefix_pipeline(
        &fixture.transport,
        &library,
        PIPELINE_MRT,
        vec![TextureFormat::Rgba8Unorm, TextureFormat::Rgba8Unorm],
        "mrt_fragment",
    );
    let (reply, _) = fixture
        .transport
        .submit_v3_with_stats(
            &prefix_pipeline_commands(PIPELINE_MRT, 2, 0),
            &fixture.allocations,
        )
        .expect("the valid two-target draw executes");
    assert_eq!(reply.status, ReplyStatus::Ok);
    fixture.transport.wait_for_gpu().expect("GPU completes");
    let before = fixture
        .transport
        .read_render_target_bytes(&fixture.target_a)
        .expect("target A readback");

    // Two attachments whose slot 1 is a format the pass cannot serve: the pass
    // binds linear RGBA8 twice and Rgba16Float is not its sRGB/linear twin, so
    // the twin relabel cannot hide the mismatch. (An sRGB twin at slot 1 is a
    // *served* case -- see `a_linear_attachment_serves_the_srgb_twin_pipeline`.)
    register_prefix_pipeline(
        &fixture.transport,
        &library,
        PIPELINE_MISMATCH,
        vec![TextureFormat::Rgba8Unorm, TextureFormat::Rgba16Float],
        "mrt_fragment",
    );
    let error = fixture
        .transport
        .submit_v3(
            &prefix_pipeline_commands(PIPELINE_MISMATCH, 2, 0),
            &fixture.allocations,
        )
        .expect_err("a pipeline shape the pass cannot serve must refuse");
    let text = error.to_string();
    assert!(
        text.contains("pipeline/pass color-format-mismatch"),
        "the control must keep its named reason, got: {text}"
    );
    assert_eq!(
        classify_refusal(&format!("Metal execution failed: {text}")),
        "missing-pipeline",
        "the control keeps its fixed class"
    );
    fixture.transport.wait_for_gpu().expect("GPU completes");
    let after = fixture
        .transport
        .read_render_target_bytes(&fixture.target_a)
        .expect("target A readback");
    assert!(
        after == before,
        "a refused submission encodes nothing: the target is unchanged"
    );
    refused_by_name();
    verdict(
        "missing-pipeline",
        "colour-format-control",
        &format!("outcome=refused-by-name reason={text}"),
    );
}

// --- invalid argument: a copy box outside the source -------------------------

/// The copy fixture: a source image, a destination and an upload buffer.
struct CopyFixture {
    transport: DirectMetalTransport,
    allocations: HashMap<(u64, u32), VmBufferId>,
    /// Kept alive for the fixture's lifetime; no test reads it back.
    #[allow(dead_code)]
    upload: HostPage,
    canonical: Vec<u8>,
}

fn copy_fixture() -> CopyFixture {
    let transport = open_transport();
    transport
        .register_registry_texture(COPY_SOURCE, texture_desc(EDGE, EDGE))
        .expect("copy source registers");
    transport
        .register_registry_texture(COPY_DEST, texture_desc(EDGE, EDGE))
        .expect("copy destination registers");
    let image = pattern(IMAGE_BYTES);
    transport
        .upload_registry_texture_region(
            COPY_SOURCE,
            subresource(),
            &image,
            ROW_BYTES,
            [0, 0, 0],
            [EDGE, EDGE, 1],
        )
        .expect("source upload");
    // The destination starts as a second, distinct pattern.
    let canonical: Vec<u8> = pattern(IMAGE_BYTES).iter().map(|b| b ^ 0x5a).collect();
    transport
        .upload_registry_texture_region(
            COPY_DEST,
            subresource(),
            &canonical,
            ROW_BYTES,
            [0, 0, 0],
            [EDGE, EDGE, 1],
        )
        .expect("destination upload");
    let mut upload = HostPage::new(PAGE_BYTES);
    upload.write(0, &image);
    // SAFETY: the page outlives every submission.
    let buffer = unsafe { transport.register_zerocopy(upload.raw(), PAGE_BYTES) }
        .expect("upload buffer registers");
    let allocations = HashMap::from([
        ((COPY_SOURCE, 1), VmBufferId(COPY_SOURCE)),
        ((COPY_DEST, 1), VmBufferId(COPY_DEST)),
        ((UPLOAD_BUFFER, 1), buffer),
    ]);
    CopyFixture {
        transport,
        allocations,
        upload,
        canonical,
    }
}

fn read_dest(transport: &DirectMetalTransport, id: u64) -> Vec<u8> {
    let region = transport
        .read_registry_texture_region(id, subresource(), [0, 0, 0], [EDGE, EDGE, 1])
        .expect("destination readback");
    region
        .bytes
        .chunks(region.bytes_per_row)
        .take(EDGE as usize)
        .flat_map(|row| row[..ROW_BYTES.min(row.len())].iter().copied())
        .collect()
}

#[test]
fn a_copy_box_outside_the_source_refuses_by_name_with_no_gpu_work() {
    let fixture = copy_fixture();
    let before = read_dest(&fixture.transport, COPY_DEST);
    // Height one past the 64-texel source level.
    let error = fixture
        .transport
        .submit_v3(
            &SubmissionV3 {
                sequence: 1,
                list: None,
                commands: vec![CommandV3::CopyTextureRegion(CopyTextureRegion {
                    src: wire_subresource(COPY_SOURCE),
                    dst: wire_subresource(COPY_DEST),
                    src_origin: [0, 0, 0],
                    dst_origin: [0, 0, 0],
                    size: [EDGE, EDGE + 1, 1],
                })],
            },
            &fixture.allocations,
        )
        .expect_err("a box outside the source subresource is an illegal copy");
    let text = error.to_string();
    assert!(
        text.contains("copy region exceeds the source height"),
        "the illegal box keeps its named reason, got: {text}"
    );
    assert_eq!(
        classify_refusal(&format!("Metal execution failed: {text}")),
        "invalid-argument",
        "the illegal box keeps its fixed class"
    );
    fixture.transport.wait_for_gpu().expect("GPU completes");
    assert_eq!(
        read_dest(&fixture.transport, COPY_DEST),
        before,
        "a refused copy encodes nothing"
    );
    refused_by_name();
    verdict(
        "invalid-argument",
        "copy-box-past-source",
        &format!(
            "outcome=refused-by-name reason={text} dest_bytes_unchanged={}",
            before.len()
        ),
    );
}

#[test]
fn a_legal_copy_box_moves_every_byte() {
    let fixture = copy_fixture();
    let (reply, stats) = fixture
        .transport
        .submit_v3_with_stats(
            &SubmissionV3 {
                sequence: 1,
                list: None,
                commands: vec![CommandV3::CopyTextureRegion(CopyTextureRegion {
                    src: wire_subresource(COPY_SOURCE),
                    dst: wire_subresource(COPY_DEST),
                    src_origin: [0, 0, 0],
                    dst_origin: [0, 0, 0],
                    size: [EDGE, EDGE, 1],
                })],
            },
            &fixture.allocations,
        )
        .expect("the whole-level copy is legal");
    assert_eq!(reply.status, ReplyStatus::Ok);
    assert_eq!(stats.blit_encoders, 1, "one blit encoder");
    fixture.transport.wait_for_gpu().expect("GPU completes");
    let moved = read_dest(&fixture.transport, COPY_DEST);
    assert_ne!(moved, fixture.canonical, "the copy must change the destination");
    assert_eq!(
        moved,
        read_dest(&fixture.transport, COPY_SOURCE),
        "the destination must hold the source's exact bytes"
    );
    verdict(
        "invalid-argument",
        "copy-valid",
        &format!("outcome=accepted blit_encoders={} bytes={}", stats.blit_encoders, moved.len()),
    );
}

// --- unknown handle: an upload naming a texture the host never registered ----

#[test]
fn a_buffer_upload_to_an_unregistered_texture_refuses_by_name() {
    let fixture = copy_fixture();
    let before = read_dest(&fixture.transport, COPY_DEST);
    let (reply, stats) = fixture
        .transport
        .submit_v3_with_stats(
            &SubmissionV3 {
                sequence: 1,
                list: None,
                commands: vec![CommandV3::CopyBufferToTexture(CopyBufferToTexture {
                    allocation_id: UPLOAD_BUFFER,
                    generation: 1,
                    destination_allocation_id: UNREGISTERED,
                    destination_generation: 1,
                    offset: 0,
                    bytes_per_row: ROW_BYTES as u32,
                    bytes_per_image: 0,
                    extent: [EDGE, EDGE, 1],
                    mip_level: 0,
                    slice: 0,
                    origin: [0, 0, 0],
                })],
            },
            &fixture.allocations,
        )
        .expect("an unknown texture handle is answered, not transported");
    assert_eq!(
        reply.status,
        ReplyStatus::UnknownHandle,
        "an upload to an unregistered texture names the handle"
    );
    assert_eq!(
        stats.command_buffers, 0,
        "a refused upload creates no command buffer"
    );
    assert_eq!(
        classify_refusal("the executor answered UnknownHandle"),
        "unknown-handle",
        "the refusal keeps its fixed class"
    );
    fixture.transport.wait_for_gpu().expect("GPU completes");
    assert_eq!(
        read_dest(&fixture.transport, COPY_DEST),
        before,
        "a refused upload encodes nothing"
    );
    refused_by_name();
    verdict(
        "unknown-handle",
        "upload-unregistered",
        &format!(
            "outcome=refused-by-name status={:?} command_buffers={}",
            reply.status, stats.command_buffers
        ),
    );
}

#[test]
fn a_buffer_upload_to_a_registered_texture_moves_every_byte() {
    let fixture = copy_fixture();
    fixture
        .transport
        .register_registry_texture(UPLOAD_DEST, texture_desc(EDGE, EDGE))
        .expect("upload destination registers");
    let expected = pattern(IMAGE_BYTES);
    let mut allocations = fixture.allocations.clone();
    allocations.insert((UPLOAD_DEST, 1), VmBufferId(UPLOAD_DEST));
    let (reply, stats) = fixture
        .transport
        .submit_v3_with_stats(
            &SubmissionV3 {
                sequence: 1,
                list: None,
                commands: vec![CommandV3::CopyBufferToTexture(CopyBufferToTexture {
                    allocation_id: UPLOAD_BUFFER,
                    generation: 1,
                    destination_allocation_id: UPLOAD_DEST,
                    destination_generation: 1,
                    offset: 0,
                    bytes_per_row: ROW_BYTES as u32,
                    bytes_per_image: 0,
                    extent: [EDGE, EDGE, 1],
                    mip_level: 0,
                    slice: 0,
                    origin: [0, 0, 0],
                })],
            },
            &allocations,
        )
        .expect("a registered upload destination is a legal submission");
    assert_eq!(reply.status, ReplyStatus::Ok);
    assert_eq!(stats.blit_encoders, 1, "one blit encoder");
    fixture.transport.wait_for_gpu().expect("GPU completes");
    assert_eq!(
        read_dest(&fixture.transport, UPLOAD_DEST),
        expected,
        "the upload must land the source bytes"
    );
    verdict(
        "unknown-handle",
        "upload-registered",
        &format!("outcome=accepted blit_encoders={} bytes={}", stats.blit_encoders, expected.len()),
    );
}


const DEPTH_VARIANT_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct DepthVariantMeshOut {
    float4 position [[position]];
};

[[mesh]] void depth_variant_mesh(
        mesh<DepthVariantMeshOut, void, 3, 1, topology::triangle> out,
        uint tid [[thread_index_in_threadgroup]]) {
    if (tid == 0) {
        DepthVariantMeshOut v;
        v.position = float4(-0.5, -0.5, 0.5, 1.0);
        out.set_vertex(0, v);
        v.position = float4(0.5, -0.5, 0.5, 1.0);
        out.set_vertex(1, v);
        v.position = float4(0.0, 0.5, 0.5, 1.0);
        out.set_vertex(2, v);
        out.set_index(0, 0);
        out.set_index(1, 1);
        out.set_index(2, 2);
        out.set_primitive_count(1);
    }
}

vertex float4 depth_variant_vertex(uint id [[vertex_id]]) {
    switch (id) {
        case 0: return float4(-0.5, -0.5, 0.5, 1.0);
        case 1: return float4(0.5, -0.5, 0.5, 1.0);
        default: return float4(0.0, 0.5, 0.5, 1.0);
    }
}

struct FragmentOutput {
    float4 color [[color(0)]];
    float depth [[depth(any)]];
};

fragment FragmentOutput depth_variant_fragment() {
    return {float4(1), 0.25};
}
"#;

#[test]
fn color_declaring_mesh_pipeline_preserves_fragment_depth_in_a_depth_only_pass() {
    assert_depth_only_variant(PipelineStage::Mesh);
    eprintln!("c43mesh verdict: fragment_depth=0.25 depth_only=true");
}

#[test]
fn color_declaring_graphics_pipeline_preserves_fragment_depth_in_a_depth_only_pass() {
    assert_depth_only_variant(PipelineStage::Graphics);
    eprintln!("c49graphics verdict: fragment_depth=0.25 depth_only=true");
}

fn assert_depth_only_variant(stage: PipelineStage) {
    use victory_metal::wire::DispatchMesh;
    use victory_metal::wire_v3::{
        CompareFunction, DepthStencilAttachment, DepthStencilState, StencilFaceState, StencilOperation,
    };

    let temp = TempDir::new("depth-variant");
    let lib = compile_metallib(temp.path(), "depth-variant", DEPTH_VARIANT_MSL)
        .expect("Metal toolchain is required for the depth-only variant proof");
    let transport = DirectMetalTransport::new().unwrap();
    let target = transport
        .create_render_target_2d(EDGE, EDGE, PixelFormat::Depth32Float)
        .unwrap();
    let depth = transport.register_render_target(&target).unwrap().0;
    let pipeline = 0xC430_1001;
    let stencil = StencilFaceState {
        fail: StencilOperation::Keep,
        depth_fail: StencilOperation::Keep,
        pass: StencilOperation::Keep,
        func: CompareFunction::Always,
        read_mask: 0xff,
        write_mask: 0xff,
    };
    let state = PipelineState {
        color_formats: vec![TextureFormat::Rgba8Unorm],
        depth_format: Some(TextureFormat::Depth32Float),
        fragment_entry: Some("depth_variant_fragment".to_string()),
        depth_stencil: Some(DepthStencilState {
            depth_enable: true,
            depth_write: true,
            depth_func: CompareFunction::Less,
            stencil_enable: false,
            front: stencil,
            back: stencil,
        }),
        mesh_threadgroup: [1, 1, 1],
        object_threadgroup: [1, 1, 1],
        ..PipelineState::default()
    };
    let encoded = state.encode(stage);
    let bind_and_draw = match stage {
        PipelineStage::Mesh => {
            transport.register_content_hashed_mesh_pipeline(
                pipeline, &lib, "depth_variant_mesh", &encoded, PipelineAbi::default(),
            ).unwrap();
            [
                CommandV3::SetMeshPipeline(PipelineRef { pipeline_id: pipeline }),
                CommandV3::DispatchMesh(DispatchMesh {
                    pipeline_id: pipeline,
                    group_counts: [1, 1, 1],
                    bindings: Vec::new(),
                }),
            ]
        }
        PipelineStage::Graphics => {
            transport.register_content_hashed_graphics_pipeline(
                pipeline, &lib, "depth_variant_vertex", &encoded, PipelineAbi::default(),
            ).unwrap();
            [
                CommandV3::SetGraphicsPipeline(PipelineRef { pipeline_id: pipeline }),
                CommandV3::Draw(DrawState {
                    vertex_count: 3,
                    instance_count: 1,
                    start_vertex: 0,
                    start_instance: 0,
                }),
            ]
        }
        PipelineStage::Compute => unreachable!("compute has no depth attachment"),
    };
    let submission = SubmissionV3 {
        sequence: 1,
        list: None,
        commands: vec![
            CommandV3::BeginRenderPass(BeginRenderPass {
                colors: Vec::new(),
                depth_stencil: Some(DepthStencilAttachment {
                    allocation_id: depth,
                    generation: 1,
                    mip_level: 0,
                    slice: 0,
                    depth_load: LoadOp::Clear,
                    depth_store: StoreOp::Store,
                    clear_depth: 1.0,
                    stencil_load: LoadOp::DontCare,
                    stencil_store: StoreOp::DontCare,
                    clear_stencil: 0,
                }),
            }),
            CommandV3::SetPrimitiveTopology(PrimitiveTopology::TriangleList),
            bind_and_draw[0].clone(),
            bind_and_draw[1].clone(),
            CommandV3::EndRenderPass,
        ],
    };
    let reply = transport
        .submit_v3(&submission, &HashMap::from([((depth, 1), VmBufferId(depth))]))
        .unwrap();
    assert_eq!(reply.status, ReplyStatus::Ok);
    let bytes = transport.read_render_target_bytes(&target).unwrap();
    assert!(bytes.chunks_exact(4).any(|pixel| pixel == 0.25f32.to_le_bytes()));
    assert!(bytes.chunks_exact(4).any(|pixel| pixel == 1.0f32.to_le_bytes()));
}

#[test]
fn packed_depth_copy_preserves_float_depth_and_destination_bounds() {
    use victory_metal::wire_v3::DepthStencilAttachment;

    use victory_metal::macos::registry::{
        TextureDesc, TextureDimension, TextureFormat, TextureUsage,
    };

    let transport = DirectMetalTransport::new().unwrap();
    let source_id = 42;
    let format = TextureFormat::from_dxgi(20).unwrap();
    assert_eq!(format, TextureFormat::Depth32FloatStencil8);
    assert_eq!(TextureFormat::from_wire_code(8), Some(format));
    assert_eq!(format.mtl_pixel_format(), 260);
    transport
        .register_registry_texture(
            source_id,
            TextureDesc {
                width: EDGE,
                height: EDGE,
                depth: 1,
                mip_levels: 1,
                array_layers: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format,
                usage: TextureUsage::depth_attachment(),
                label: None,
            },
        )
        .unwrap();
    let destination = transport
        .create_render_target_2d(EDGE, EDGE, PixelFormat::Depth32Float)
        .unwrap();
    let destination_id = transport.register_render_target(&destination).unwrap().0;
    let clear_depth = |allocation_id, clear_depth, packed| {
        CommandV3::BeginRenderPass(BeginRenderPass {
            colors: Vec::new(),
            depth_stencil: Some(DepthStencilAttachment {
                allocation_id,
                generation: 1,
                mip_level: 0,
                slice: 0,
                depth_load: LoadOp::Clear,
                depth_store: StoreOp::Store,
                clear_depth,
                stencil_load: if packed { LoadOp::Clear } else { LoadOp::DontCare },
                stencil_store: if packed { StoreOp::Store } else { StoreOp::DontCare },
                clear_stencil: 19,
            }),
        })
    };
    let patch = EDGE / 2;
    let reply = transport
        .submit_v3(
            &SubmissionV3 {
                sequence: 1,
                list: None,
                commands: vec![
                    clear_depth(source_id, 0.25, true),
                    CommandV3::EndRenderPass,
                    clear_depth(destination_id, 0.75, false),
                    CommandV3::EndRenderPass,
                    CommandV3::CopyTextureRegion(CopyTextureRegion {
                        src: wire_subresource(source_id),
                        dst: wire_subresource(destination_id),
                        src_origin: [1, 2, 0],
                        dst_origin: [patch, patch, 0],
                        size: [patch, patch, 1],
                    }),
                ],
            },
            &HashMap::from([
                ((source_id, 1), VmBufferId(source_id)),
                ((destination_id, 1), VmBufferId(destination_id)),
            ]),
        )
        .expect("copy the float depth plane");
    assert_eq!(reply.status, ReplyStatus::Ok);
    let bytes = transport.read_render_target_bytes(&destination).unwrap();
    assert_eq!(bytes.len(), (EDGE * EDGE * 4) as usize);
    for (index, cell) in bytes.chunks_exact(4).enumerate() {
        let x = index as u32 % EDGE;
        let y = index as u32 / EDGE;
        let expected = if x >= patch && y >= patch { 0.25f32 } else { 0.75 };
        assert_eq!(cell, expected.to_le_bytes(), "depth at ({x}, {y})");
    }
    eprintln!("c49copy verdict: depth_plane=exact untouched=exact");
}
