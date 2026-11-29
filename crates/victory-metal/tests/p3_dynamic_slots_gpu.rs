//! Hardware proof that **every** dynamic vertex slot carries its stride.
//!
//! Cycle 30 fixed the rect-list rebind for dynamic slot 0 only: the expansion
//! asked `is_dynamic_slot(0)` and a pipeline whose attributes lived in slot 1 or
//! 2 was still bound with the plain `setVertexBuffer:offset:atIndex:` selector,
//! which leaves `attributeStride` at `0` and collapses every fetch to element 0.
//! The fix moves the decision into one place
//! ([`victory_metal::macos::vertex_layout::vertex_binding_selector`], consulted
//! by the render encoder for every vertex slot) and makes a dynamic slot with no
//! stride a **named, counted refusal** instead of a silent bind.
//!
//! Three cases run on one real device:
//!
//! * **A — rect list, two dynamic slots.** Slot 0 carries the `float4` corner
//!   stream, slot 1 the `uchar_norm4` tint. Both install
//!   `MTLBufferLayoutStrideDynamic`; the guest binds 16 and 4. The expansion
//!   synthesizes the fourth corner and rebinds slot 0 with the pitch it wrote,
//!   while slot 1 keeps the guest's bind. Expected: full coverage, exactly the
//!   fixture's red, and a published row naming both slots
//!   `selector=attribute_stride`.
//! * **B — triangle list, `DrawIndexed`, same two dynamic slots.** Same
//!   pipeline, same streams, explicit index buffer.
//! * **C — control.** The same pipeline, the same two dynamic slots, the same
//!   shader and the same streams, with **one slot's pitch deliberately wrong**:
//!   slot 0 is offered a 64-byte stride while its data is a 16-byte stream, so
//!   three of the four fetched elements land in zeroed memory (`w = 0`) and
//!   nothing rasterizes: `0` of `4096` samples. A bind with no stride at all is
//!   no longer reachable — the gate refuses it by name and counts it — so this
//!   case reproduces the *consequence* (a pitch the data cannot serve) instead
//!   of the removed defect. Without it, case A/B's `100%` could be vacuous.
//!
//! Every case prints one measured verdict line:
//!
//! ```text
//! p3slots verdict: case=A slots=2 covered=4096/4096 rgba=[255, 0, 0, 255] ...
//! ```
//!
//! No title asset, binary name or path appears here. The test does not take an
//! outer GPU lock (ADR-089); it serialises itself through `--test-threads=1` and
//! must finish well under 60 s.
//!
//! ```text
//! export PATH="/opt/homebrew/opt/rustup/bin:$PATH";
//! cargo test --locked -p victory-metal --target aarch64-apple-darwin \
//!   --test p3_dynamic_slots_gpu -- --test-threads=1 --nocapture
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
use victory_metal::macos::registry::{self, PipelineStage, PipelineState, TextureFormat};
use victory_metal::macos::render::PixelFormat;
use victory_metal::macos::trace;
use victory_metal::macos::vertex_layout::{
    VERTEX_ATTRIBUTE_LEN, VERTEX_LAYOUT_HEADER_LEN, VERTEX_LAYOUT_MAGIC, VERTEX_LAYOUT_VERSION_3,
    VertexFormat, VertexLayout, VertexStepFunction,
};
use victory_metal::wire::ReplyStatus;
use victory_metal::wire_v3::{
    BeginRenderPass, ColorAttachment, CommandV3, CullMode, DrawIndexedState, DrawState, FillMode,
    FrontFaceWinding, IndexBufferBinding, IndexFormat, LoadOp, PipelineRef, PrimitiveTopology,
    RasterizerState, ScissorRect, StoreOp, SubmissionV3, VertexBuffer, VertexBufferSet, Viewport,
};

/// Attachment edge in texels.
const EDGE: u32 = 64;
/// Pixels in one attachment.
const PIXELS: usize = (EDGE * EDGE) as usize;

/// The two stream pitches the dynamic cases bind.
const POSITION_STRIDE: u32 = 16;
const TINT_STRIDE: u32 = 4;
/// The pitch the control case *offers* for slot 0 while its stream is written
/// at `POSITION_STRIDE`: three of four fetches land past the data.
const CONTROL_POSITION_STRIDE: u32 = 64;

/// Allocation identity of the targets and streams.
const ALLOC_TARGET_A: u64 = 1;
const ALLOC_TARGET_B: u64 = 2;
const ALLOC_TARGET_C: u64 = 3;
const ALLOC_POSITION: u64 = 20;
const ALLOC_TINT: u64 = 21;
const ALLOC_POSITION_WIDE: u64 = 22;
const ALLOC_INDEX: u64 = 24;

/// The pipeline every case draws.
const HANDLE_DYNAMIC: u64 = 0x3D10;

/// The fixture's tint: `R8G8B8A8_UNORM` `(1, 0, 0, 1)`, exactly red.
const TINT: [u8; 4] = [255, 0, 0, 255];
/// The drawn colour after the pixel program.
const DRAWN: [u8; 4] = [255, 0, 0, 255];
/// The clear colour `0, 0, 1, 1` as `RGBA8` bytes.
const CLEAR: [u8; 4] = [0, 0, 255, 255];

/// Attribute index of the `float4` corner and of the `uchar_norm4` tint.
const ATTRIBUTE_POSITION: u8 = 11;
const ATTRIBUTE_TINT: u8 = 12;

/// One vertex program reading one attribute from each of two vertex buffers.
const SLOTS_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct VIn {
    float4 position [[attribute(11)]];
    float4 tint [[attribute(12)]];
};

struct VOut {
    float4 position [[position]];
    float4 color;
};

vertex VOut slots_vertex(VIn in [[stage_in]]) {
    VOut out;
    out.position = in.position;
    out.color = in.tint;
    return out;
}

fragment float4 slots_fragment(VOut in [[stage_in]]) {
    return in.color;
}
"#;

/// Corners of the square a full-target quad covers, in rect-list order: `v3` is
/// synthesized as `v0 + v2 - v1`, which is the fourth corner.
const CORNERS: [[f32; 4]; 4] = [
    [-1.0, -1.0, 0.0, 1.0],
    [1.0, -1.0, 0.0, 1.0],
    [1.0, 1.0, 0.0, 1.0],
    [-1.0, 1.0, 0.0, 1.0],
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

/// One `float4` clip-space corner per element at `stride`.
fn position_stream(stride: u32) -> Vec<u8> {
    assert!(stride >= POSITION_STRIDE);
    let mut bytes = Vec::with_capacity(CORNERS.len() * stride as usize);
    for corner in CORNERS {
        let mut vertex = vec![0u8; stride as usize];
        for (component, value) in corner.iter().enumerate() {
            vertex[component * 4..component * 4 + 4].copy_from_slice(&value.to_le_bytes());
        }
        bytes.extend_from_slice(&vertex);
    }
    bytes
}

/// Four tint elements at `stride`: the same red, so the synthesized fourth
/// corner's tint (fetched at index 3) is the fixture's red too.
fn tint_stream(stride: u32) -> Vec<u8> {
    assert!(stride >= TINT_STRIDE);
    let mut bytes = Vec::with_capacity(CORNERS.len() * stride as usize);
    for _ in 0..CORNERS.len() {
        let mut vertex = vec![0u8; stride as usize];
        vertex[0..4].copy_from_slice(&TINT);
        bytes.extend_from_slice(&vertex);
    }
    bytes
}

/// The six `uint16` indices of the square: `[0,1,2, 0,2,3]`.
fn index_bytes() -> Vec<u8> {
    let mut bytes = Vec::with_capacity(12);
    for index in [0u16, 1, 2, 0, 2, 3] {
        bytes.extend_from_slice(&index.to_le_bytes());
    }
    bytes
}

/// A `VMVD` chunk with one attribute on each of two slots.
///
/// `slots` is `(buffer, stride)`; a zero stride in version 3 means *dynamic* and
/// in version 2 means "derive the packed stride", which is how the fixed
/// control descriptor gets a stride the control stream deliberately disagrees
/// with.
fn vmvd_chunk(version: u8, slots: &[(u8, u32)]) -> Vec<u8> {
    let float4 = VertexFormat::with_components(VertexFormat::FLOAT, 4).expect("float4");
    let unorm8x4 = VertexFormat::with_components(VertexFormat::UNORM8, 4).expect("unorm8x4");
    let mut out = Vec::new();
    out.extend_from_slice(&VERTEX_LAYOUT_MAGIC);
    out.push(version);
    out.push(2);
    for (index, format, buffer_index) in [
        (ATTRIBUTE_POSITION, float4, slots[0].0),
        (ATTRIBUTE_TINT, unorm8x4, slots[1].0),
    ] {
        out.push(index);
        out.push(format.code());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.push(buffer_index);
        // A dynamic slot carries no stride at all; a fixed one is normalised
        // from its slot by the decode.
        out.extend_from_slice(&0u32.to_le_bytes());
    }
    assert_eq!(
        out.len(),
        VERTEX_LAYOUT_HEADER_LEN + VERTEX_ATTRIBUTE_LEN * 2
    );
    out.push(u8::try_from(slots.len()).expect("two slots"));
    for (buffer, stride) in slots {
        out.push(*buffer);
        out.extend_from_slice(&stride.to_le_bytes());
        out.push(VertexStepFunction::PerVertex.code());
        out.extend_from_slice(&1u32.to_le_bytes());
    }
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

/// One pass that clears `target` and encodes one draw of `pipeline`.
#[allow(clippy::too_many_arguments)]
fn one_draw_commands(
    target: u64,
    pipeline: u64,
    topology: PrimitiveTopology,
    position: (u64, u32, u64),
    tint: (u64, u32, u64),
    draw: DrawKind,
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
                clear_color: [0.0, 0.0, 1.0, 1.0],
            }],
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
        CommandV3::SetPrimitiveTopology(topology),
        CommandV3::SetVertexBuffers(VertexBufferSet {
            start_slot: 0,
            buffers: vec![
                VertexBuffer {
                    allocation_id: position.0,
                    generation: 1,
                    offset: 0,
                    stride: position.1,
                    length: position.2,
                },
                VertexBuffer {
                    allocation_id: tint.0,
                    generation: 1,
                    offset: 0,
                    stride: tint.1,
                    length: tint.2,
                },
            ],
        }),
    ];
    match draw {
        DrawKind::RectList => commands.push(CommandV3::Draw(DrawState {
            vertex_count: 3,
            instance_count: 1,
            start_vertex: 0,
            start_instance: 0,
        })),
        DrawKind::Indexed => {
            commands.push(CommandV3::SetIndexBuffer(IndexBufferBinding {
                allocation_id: ALLOC_INDEX,
                generation: 1,
                offset: 0,
                length: 12,
                format: IndexFormat::Uint16,
            }));
            commands.push(CommandV3::DrawIndexed(DrawIndexedState {
                index_count: 6,
                instance_count: 1,
                start_index: 0,
                base_vertex: 0,
                start_instance: 0,
            }));
        }
    }
    commands.push(CommandV3::EndRenderPass);
    commands
}

#[derive(Clone, Copy)]
enum DrawKind {
    RectList,
    Indexed,
}

fn pixel_at(pixels: &[[u8; 4]], x: usize, y: usize) -> [u8; 4] {
    pixels[y * EDGE as usize + x]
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
        .expect("the submission must execute");
    assert_eq!(reply.status, ReplyStatus::Ok, "{label}: submission status");
    assert_eq!(stats.render_encoders, 1, "{label}: one render pass");
    transport.wait_for_gpu().expect("GPU completion");
    let rows = device::draw_visibility();
    assert_eq!(
        rows.len(),
        1,
        "{label}: one armed draw per submission: {rows:?}"
    );
    rows[0]
}

/// Counts the pixels of the exact drawn colour.
fn covered(pixels: &[[u8; 4]]) -> usize {
    pixels.iter().filter(|pixel| **pixel == DRAWN).count()
}

#[test]
fn every_dynamic_vertex_slot_carries_its_stride() {
    let started = Instant::now();
    let dir = TempDir::new("p3-dynamic-slots");
    let Some(library) = compile_metallib(dir.path(), "p3_slots", SLOTS_MSL) else {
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
    device::reset_dynamic_slot_rows();
    victory_metal::macos::vertex_layout::reset_dynamic_slots_bound_without_stride();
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

    // Two slots, both dynamic: slot 0 the `float4` corner, slot 1 the tint.
    let dynamic_layout =
        VertexLayout::decode(&vmvd_chunk(VERTEX_LAYOUT_VERSION_3, &[(0, 0), (1, 0)]))
            .expect("the dynamic chunk decodes");
    assert_eq!(dynamic_layout.dynamic_buffers(), &[0, 1]);
    {
        let state = PipelineState {
            color_formats: vec![TextureFormat::Rgba8Unorm],
            depth_format: None,
            fragment_entry: Some("slots_fragment".to_string()),
            vertex_layout: Some(dynamic_layout),
            rasterizer: Some(rasterizer()),
            ..PipelineState::default()
        }
        .encode(PipelineStage::Graphics);
        if let Err(error) = transport.register_content_hashed_graphics_pipeline(
            HANDLE_DYNAMIC,
            &library,
            "slots_vertex",
            &state,
            PipelineAbi::default(),
        ) {
            eprintln!(
                "PARTIAL: the multi-slot pipeline could not be created ({error}); proof skipped"
            );
            return;
        }
    }
    assert_eq!(
        registry::dynamic_stride_fallbacks(),
        fallbacks_before,
        "the dynamic descriptor must be accepted, never silently packed"
    );

    let mut targets = Vec::new();
    for _ in 0..3 {
        let target = transport
            .create_render_target_2d(EDGE, EDGE, PixelFormat::Rgba8Unorm)
            .expect("colour target");
        let id = transport
            .register_render_target(&target)
            .expect("register target");
        targets.push((target, id));
    }

    // Four streams: the pair each case binds, written at its own pitch.
    let mut pages = Vec::new();
    for (allocation, bytes) in [
        (ALLOC_POSITION, position_stream(POSITION_STRIDE)),
        (ALLOC_TINT, tint_stream(TINT_STRIDE)),
        // The control reads its slot 0 through this same 16-byte stream while
        // the wire claims a 64-byte pitch.
        (ALLOC_POSITION_WIDE, position_stream(POSITION_STRIDE)),
    ] {
        let mut page = HostPage::new(16 * 1024);
        page.write(0, &bytes);
        // SAFETY: the page outlives every submission made below.
        let id = unsafe { transport.register_zerocopy(page.raw(), 16 * 1024) }
            .expect("stream page registers");
        pages.push((allocation, id, page));
    }
    let mut index_page = HostPage::new(16 * 1024);
    index_page.write(0, &index_bytes());
    // SAFETY: the page outlives every submission made below.
    let index_id = unsafe { transport.register_zerocopy(index_page.raw(), 16 * 1024) }
        .expect("index page registers");

    let mut allocations = HashMap::new();
    for (position, (_, id)) in targets.iter().enumerate() {
        allocations.insert((ALLOC_TARGET_A + position as u64, 1u32), VmBufferId(id.0));
    }
    allocations.insert((ALLOC_INDEX, 1u32), index_id);
    for (allocation, id, _) in &pages {
        allocations.insert((*allocation, 1u32), *id);
    }

    let length = |stride: u32| u64::from(stride) * CORNERS.len() as u64;

    // Case A: rect list, two dynamic slots.
    let case_a = submit_one_draw(
        &transport,
        &allocations,
        3100,
        one_draw_commands(
            ALLOC_TARGET_A,
            HANDLE_DYNAMIC,
            PrimitiveTopology::RectList,
            (ALLOC_POSITION, POSITION_STRIDE, length(POSITION_STRIDE)),
            (ALLOC_TINT, TINT_STRIDE, length(TINT_STRIDE)),
            DrawKind::RectList,
        ),
        "case A",
    );
    let pixels_a = transport
        .read_render_target_rgba8(&targets[0].0)
        .expect("case A readback");

    // Case B: the same two dynamic slots on a triangle-list indexed draw.
    let case_b = submit_one_draw(
        &transport,
        &allocations,
        3101,
        one_draw_commands(
            ALLOC_TARGET_B,
            HANDLE_DYNAMIC,
            PrimitiveTopology::TriangleList,
            (ALLOC_POSITION, POSITION_STRIDE, length(POSITION_STRIDE)),
            (ALLOC_TINT, TINT_STRIDE, length(TINT_STRIDE)),
            DrawKind::Indexed,
        ),
        "case B",
    );
    let pixels_b = transport
        .read_render_target_rgba8(&targets[1].0)
        .expect("case B readback");

    // Case C: the control. The same pipeline and shader, slot 1 correct, and
    // slot 0 offered a 64-byte pitch over a 16-byte stream: elements 1..3 are
    // fetched past the data (zeros, `w = 0`) and nothing rasterizes.
    let case_c = submit_one_draw(
        &transport,
        &allocations,
        3102,
        one_draw_commands(
            ALLOC_TARGET_C,
            HANDLE_DYNAMIC,
            PrimitiveTopology::TriangleList,
            (
                ALLOC_POSITION_WIDE,
                CONTROL_POSITION_STRIDE,
                length(CONTROL_POSITION_STRIDE),
            ),
            (ALLOC_TINT, TINT_STRIDE, length(TINT_STRIDE)),
            DrawKind::Indexed,
        ),
        "case C",
    );
    let pixels_c = transport
        .read_render_target_rgba8(&targets[2].0)
        .expect("case C readback");

    let covered_a = covered(&pixels_a);
    let covered_b = covered(&pixels_b);
    let covered_c = covered(&pixels_c);
    let counter = victory_metal::macos::vertex_layout::dynamic_slots_bound_without_stride();

    eprintln!(
        "p3slots verdict: case=A slots=2 covered={covered_a}/{PIXELS} rgba={DRAWN:?} \
         samples={} pipeline={:#x} tied_to_lower_left={} counter={counter}",
        case_a.samples_passed,
        case_a.pipeline_id,
        pixel_at(&pixels_a, 8, 48) == DRAWN,
    );
    eprintln!(
        "p3slots verdict: case=B slots=2 covered={covered_b}/{PIXELS} rgba={DRAWN:?} \
         samples={} pipeline={:#x} tied_to_lower_left={} counter={counter}",
        case_b.samples_passed,
        case_b.pipeline_id,
        pixel_at(&pixels_b, 8, 48) == DRAWN,
    );
    eprintln!(
        "p3slots verdict: case=C slots=2 covered={covered_c}/{PIXELS} rgba={:?} \
         samples={} pipeline={:#x} counter={counter}",
        pixel_at(&pixels_c, 8, 48),
        case_c.samples_passed,
        case_c.pipeline_id,
    );

    // Case A and B: full coverage, exactly the fixture's red, and the hardware
    // counted one sample per covered texel.
    for (label, row, pixels) in [
        ("case A", &case_a, &pixels_a),
        ("case B", &case_b, &pixels_b),
    ] {
        assert_eq!(row.pipeline_id, HANDLE_DYNAMIC, "{label}: pipeline id");
        assert_eq!(
            row.samples_passed, PIXELS as u64,
            "{label}: every fragment of the target must pass: {row:?}"
        );
        assert_eq!(covered(pixels), PIXELS, "{label}: full coverage");
        assert_eq!(
            pixels
                .iter()
                .filter(|pixel| **pixel != DRAWN && **pixel != CLEAR)
                .count(),
            0,
            "{label}: every pixel is the fixture's red or the clear colour"
        );
        assert_eq!(pixel_at(pixels, 8, 48), DRAWN, "{label}: lower left");
        assert_eq!(pixel_at(pixels, 56, 8), DRAWN, "{label}: upper right");
        assert_eq!(
            pixels.iter().filter(|pixel| **pixel == CLEAR).count(),
            0,
            "{label}: nothing is left to the clear colour"
        );
    }

    // Case C: the control collapses. Without this the two successes above would
    // be vacuous.
    assert_eq!(case_c.pipeline_id, HANDLE_DYNAMIC);
    assert_eq!(
        covered_c, 0,
        "the control's wrong fetch pitch must cover nothing"
    );
    assert_eq!(
        case_c.samples_passed, 0,
        "the control must pass no samples: {case_c:?}"
    );
    assert_eq!(pixel_at(&pixels_c, 8, 48), CLEAR, "case C: lower left");

    // The hardware run is over; the surviving row belongs to the control, so
    // re-run each shape and read the row it publishes. One row per pipeline is
    // the contract: the last draw replaces the earlier one.
    let row_of = |pipeline: u64| {
        device::dynamic_slot_rows()
            .into_iter()
            .find(|row| row.pipeline_id == pipeline)
            .expect("the pipeline published a row")
    };

    let _ = submit_one_draw(
        &transport,
        &allocations,
        3103,
        one_draw_commands(
            ALLOC_TARGET_A,
            HANDLE_DYNAMIC,
            PrimitiveTopology::RectList,
            (ALLOC_POSITION, POSITION_STRIDE, length(POSITION_STRIDE)),
            (ALLOC_TINT, TINT_STRIDE, length(TINT_STRIDE)),
            DrawKind::RectList,
        ),
        "case A row",
    );
    let row_rect = row_of(HANDLE_DYNAMIC);
    assert_eq!(row_rect.shape, "rect_list");
    assert_eq!(row_rect.guest_topology, "rect_list");
    assert_eq!(row_rect.encoded_primitive, "triangle");
    assert_eq!(row_rect.vertex_count, 3, "three guest corners");
    assert_eq!(row_rect.index_count, 6, "one rect is two triangles");
    assert_eq!(row_rect.corner_slot, 0);
    assert_eq!(row_rect.refusal, "none");
    assert!(row_rect.encoded);
    assert_eq!(
        row_rect.clip,
        vec![[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]],
        "the expansion fed these four clip-space corners: {row_rect:?}"
    );
    assert_eq!(
        row_rect.slots.len(),
        2,
        "both slots were bound: {row_rect:?}"
    );
    for slot in &row_rect.slots {
        assert_eq!(
            slot.selector, "attribute_stride",
            "every dynamic slot must carry its stride: {slot:?}"
        );
        assert!(slot.dynamic, "{slot:?}");
        assert_eq!(slot.offset, 0, "{slot:?}");
    }
    let position_slot = row_rect
        .slots
        .iter()
        .find(|slot| slot.buffer == 0)
        .expect("slot 0");
    assert_eq!(position_slot.stride, POSITION_STRIDE);
    let tint_slot = row_rect
        .slots
        .iter()
        .find(|slot| slot.buffer == 1)
        .expect("slot 1");
    assert_eq!(tint_slot.stride, TINT_STRIDE);
    assert_eq!(row_rect.layout.len(), 2);
    assert!(row_rect.layout.iter().all(|slot| slot.dynamic));
    assert!(
        row_rect.layout.iter().all(|slot| slot.installed_stride == 0),
        "a dynamic descriptor installs no stride: {:?}",
        row_rect.layout
    );

    let _ = submit_one_draw(
        &transport,
        &allocations,
        3104,
        one_draw_commands(
            ALLOC_TARGET_B,
            HANDLE_DYNAMIC,
            PrimitiveTopology::TriangleList,
            (ALLOC_POSITION, POSITION_STRIDE, length(POSITION_STRIDE)),
            (ALLOC_TINT, TINT_STRIDE, length(TINT_STRIDE)),
            DrawKind::Indexed,
        ),
        "case B row",
    );
    let row_tri = row_of(HANDLE_DYNAMIC);
    assert_eq!(row_tri.shape, "draw_indexed");
    assert_eq!(row_tri.guest_topology, "triangle_list");
    assert_eq!(row_tri.index_count, 6);
    assert_eq!(row_tri.first_index, 0);
    assert_eq!(row_tri.base_vertex, 0);
    assert_eq!(row_tri.corner_slot, u32::MAX, "not a rect list");
    assert_eq!(row_tri.refusal, "none");
    assert!(row_tri.encoded);
    assert_eq!(row_tri.fragment_textures, 0, "the pixel program reads no texture");
    assert_eq!(row_tri.fragment_samplers, 0);
    assert_eq!(row_tri.slots.len(), 2);
    assert!(
        row_tri
            .slots
            .iter()
            .all(|slot| slot.selector == "attribute_stride" && slot.dynamic),
        "{row_tri:?}"
    );

    // The control's row names the wrong pitch the host actually supplied. It
    // was recorded before the two re-runs above, so re-run it once more.
    let _ = submit_one_draw(
        &transport,
        &allocations,
        3105,
        one_draw_commands(
            ALLOC_TARGET_C,
            HANDLE_DYNAMIC,
            PrimitiveTopology::TriangleList,
            (
                ALLOC_POSITION_WIDE,
                CONTROL_POSITION_STRIDE,
                length(CONTROL_POSITION_STRIDE),
            ),
            (ALLOC_TINT, TINT_STRIDE, length(TINT_STRIDE)),
            DrawKind::Indexed,
        ),
        "case C row",
    );
    let row_control = row_of(HANDLE_DYNAMIC);
    assert_eq!(row_control.shape, "draw_indexed");
    let control_position = row_control
        .slots
        .iter()
        .find(|slot| slot.buffer == 0)
        .expect("slot 0");
    assert_eq!(
        control_position.stride, CONTROL_POSITION_STRIDE,
        "the host supplied the control's own (wrong) pitch: {row_control:?}"
    );
    assert_eq!(control_position.selector, "attribute_stride");

    // The published JSON is the last row (the control), with both dynamic
    // slots on the attribute-stride selector and the counter that must be 0.
    let json = device::dynamic_slot_bindings_json();
    assert!(json.contains("\"shape\": \"draw_indexed\""), "{json}");
    assert_eq!(
        json.matches("\"selector\": \"attribute_stride\"").count(),
        2,
        "both dynamic slots bind with their stride: {json}"
    );
    assert!(
        json.contains("\"dynamic_slots_bound_without_stride\": 0"),
        "{json}"
    );

    // The counter that must stay 0 is published with the pass census.
    assert_eq!(
        victory_metal::macos::vertex_layout::dynamic_slots_bound_without_stride(),
        0,
        "no dynamic slot may ever be bound without a stride"
    );
    let census = device::pipeline_pass_compatibility_json();
    assert!(
        census.contains("\"dynamic_slots_bound_without_stride\": 0"),
        "{census}"
    );
    let json = device::dynamic_slot_bindings_json();
    assert!(
        json.contains("\"dynamic_slots_bound_without_stride\": 0"),
        "{json}"
    );

    // No vertex-input refusal and no descriptor fallback on this host.
    assert_eq!(
        victory_metal::macos::vertex_layout::vertex_input_refusals(),
        refusals_before,
        "a legal dynamic pair must not be refused"
    );
    assert_eq!(registry::dynamic_stride_fallbacks(), fallbacks_before);

    transport
        .unregister_buffer(index_id)
        .expect("unregister the index page");
    for (_, id, _) in &pages {
        transport
            .unregister_buffer(*id)
            .expect("unregister a stream page");
    }

    let elapsed = started.elapsed();
    eprintln!(
        "p3slots: {} covered A, {} B, {} C of {}; counter {}; elapsed {:?}",
        covered_a, covered_b, covered_c, PIXELS, counter, elapsed
    );
    assert!(
        elapsed < Duration::from_secs(45),
        "the proof must finish well under 60 s, took {elapsed:?}"
    );
}
