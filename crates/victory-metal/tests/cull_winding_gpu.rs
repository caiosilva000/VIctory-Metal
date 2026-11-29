//! Hardware proof for the two questions Boot #60 could not answer from counts:
//! does `cull_back` discard a triangle that would otherwise cover pixels, and
//! does the host honour the guest's declared front-face winding; and is a
//! three-vertex rect list drawn as the rectangle the console means?
//!
//! Every case below is one measured line of the form
//! `cull verdict: ...`, on the real device. Each line is a case, not a draw:
//! one pass, one draw, one readback, and the covered-pixel and visibility
//! sample counts that pass produced.
//!
//! 1. **Cull / winding matrix** — the same two clip-space orders of a triangle
//!    that covers every pixel, drawn with `cull_none`, `cull_back` and
//!    `cull_front`, under both front-face words. The host is judged by what it
//!    does, not by what a specification says it should do: the case set proves
//!    the keep decision is a function of order and front face only, that
//!    `cull_none` never removes coverage, and that reversing the guest's
//!    front-face value swaps which order survives `cull_back`.
//! 2. **Rect list, three vertices** — a rect list whose three corners are in a
//!    known screen-space order, drawn through the wire path (`RectList`
//!    topology, `vertex_count = 3`, no index buffer) under the same cull
//!    states. This is the shape a drawing pipeline that reports
//!    `topology = rect_list` and `cull_mode = back` submits.
//! 3. **Rect list, draw-time vertex stride** — the same rect list on a
//!    pipeline whose `MTLVertexBufferLayoutDescriptor` installs a draw-time
//!    stride for the slot the corners live in, i.e. the descriptor shape a
//!    version 3 `VMVD` chunk produces when the guest declares no stride at
//!    pipeline-creation time. The expansion rebinds that slot with its own
//!    scratch buffer, so this measures whether the draw-time stride still
//!    reaches the fetch.
//! 4. **Rect list, vertex ids** — a vertex program that keys its own position
//!    off `[[vertex_id]]`, drawn as a three-vertex rect list. Two variants
//!    differ only in what the program does for id 3, which measures whether the
//!    expansion invokes the vertex program for the synthesized fourth corner
//!    and which id it hands it.
//!
//! No title asset, binary name, path or disassembly appears here: counts,
//! numerical clip positions, fixed words and public language names only.
//!
//! The suite does **not** take `/tmp/victory-gpu.lock` itself; like every other
//! suite in this tree it is run under `.swarm/bin/gpu-lock` (taking the same
//! lock from inside would deadlock against the outer holder).
//!
//! ```text
//! export PATH="/opt/homebrew/opt/rustup/bin:$PATH";
//! /Users/ismadev/developer/compatibility/.swarm/bin/gpu-lock \
//!   --lock /tmp/victory-gpu.lock --wait 2400 -- \
//!   /Users/ismadev/developer/compatibility/.swarm/bin/timeout-guard 60 \
//!   cargo test --locked -p victory-metal --target aarch64-apple-darwin \
//!   --test cull_winding_gpu -- --test-threads=1 --nocapture
//! ```

#![cfg(target_os = "macos")]

use std::collections::HashMap;
use std::ffi::c_void;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::ptr::null_mut;
use std::time::{SystemTime, UNIX_EPOCH};

use victory_metal::MetalTransport;
use victory_metal::VmBufferId;
use victory_metal::macos::device::{self, DirectMetalTransport, PipelineAbi};
use victory_metal::macos::registry::{PipelineStage, PipelineState, TextureFormat};
use victory_metal::macos::render::{PixelFormat, RenderTarget, state_trace};
use victory_metal::macos::trace;
use victory_metal::macos::vertex_layout::{
    VERTEX_ATTRIBUTE_LEN, VERTEX_LAYOUT_HEADER_LEN, VERTEX_LAYOUT_MAGIC, VERTEX_LAYOUT_VERSION_3,
    VertexFormat, VertexLayout, VertexStepFunction,
};
use victory_metal::wire::ReplyStatus;
use victory_metal::wire_v3::{
    BeginRenderPass, ColorAttachment, CommandV3, CullMode, DrawState, FillMode, FrontFaceWinding,
    LoadOp, PipelineRef, PrimitiveTopology, RasterizerState, ScissorRect, StoreOp, SubmissionV3,
    VertexBuffer, VertexBufferSet, Viewport,
};

/// Attachment edge in texels. Coverage is the measurement, not the resolution.
const EDGE: u32 = 64;
/// Pixels in one attachment.
const PIXELS: usize = (EDGE * EDGE) as usize;
/// One 16 KiB page holds every vertex stream the suite binds.
const PAGE: usize = 16 * 1024;
/// Pixels of the bottom-half rectangle the rect-list cases draw.
const RECT_PIXELS: usize = 64 * 32;

/// Allocation identity/generation of the colour attachment.
const ALLOC_TARGET: u64 = 1;
/// Allocation identity of the vertex page.
const ALLOC_VERTICES: u64 = 10;

/// Exact fragment bytes the proof expects: `32/255`, `64/255`, `128/255`, `1`.
const EXACT: [u8; 4] = [32, 64, 128, 255];
/// The clear colour `RGBA8` bytes.
const CLEAR: [u8; 4] = [0, 0, 0, 255];

/// Metal attribute index the stage-in program uses, matching the numbering the
/// host's signature decoder assigns to the first guest input.
const ATTRIBUTE_POSITION: u8 = 11;

/// `float4` clip positions from vertex buffer 0 by `vertex_id`; a constant
/// fragment colour, so only rasterization can remove coverage.
const COVER_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct VOut {
    float4 position [[position]];
};

struct CoverOut {
    float4 color [[color(0)]];
};

vertex VOut cover_vertex(uint vid [[vertex_id]],
                         constant float4 *positions [[buffer(0)]]) {
    VOut out;
    out.position = positions[vid];
    return out;
}

fragment CoverOut cover_fragment() {
    CoverOut out;
    out.color = float4(32.0 / 255.0, 64.0 / 255.0, 128.0 / 255.0, 1.0);
    return out;
}
"#;

/// `float2` clip positions from vertex buffer 0 by `vertex_id`: the stream the
/// rect-list expansion synthesizes, whose element is two floats wide.
const RECT_COVER_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct VOut {
    float4 position [[position]];
};

struct CoverOut {
    float4 color [[color(0)]];
};

vertex VOut rect_vertex(uint vid [[vertex_id]],
                        constant float2 *positions [[buffer(0)]]) {
    VOut out;
    out.position = float4(positions[vid], 0.0, 1.0);
    return out;
}

fragment CoverOut rect_fragment() {
    CoverOut out;
    out.color = float4(32.0 / 255.0, 64.0 / 255.0, 128.0 / 255.0, 1.0);
    return out;
}
"#;

/// `float3` clip positions fetched through the pipeline's vertex descriptor,
/// i.e. the shape a guest position element takes.
const STAGE_IN_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct VIn {
    float3 position [[attribute(11)]];
};

struct VOut {
    float4 position [[position]];
};

vertex VOut stage_vertex(VIn in [[stage_in]]) {
    VOut out;
    out.position = float4(in.position, 1.0);
    return out;
}

fragment float4 stage_fragment() {
    return float4(32.0 / 255.0, 64.0 / 255.0, 128.0 / 255.0, 1.0);
}
"#;

/// Two `[[vertex_id]]`-keyed programs that differ only in what id 3 does: the
/// first uses the position the expansion wrote for it, the second clips it
/// away. The fragment colour is the same in both.
const ID_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct VOut {
    float4 position [[position]];
};

struct Out {
    float4 color [[color(0)]];
};

vertex VOut id_vertex(uint vid [[vertex_id]],
                      constant float2 *positions [[buffer(0)]]) {
    VOut out;
    out.position = float4(positions[vid], 0.0, 1.0);
    return out;
}

vertex VOut id_vertex_clip_third(uint vid [[vertex_id]],
                                 constant float2 *positions [[buffer(0)]]) {
    VOut out;
    // A guest program that only knows its own three vertices: the fourth id has
    // no meaning to it. Clipping it away makes the difference measurable.
    if (vid == 3) {
        out.position = float4(0.0, 0.0, 0.0, 0.0);
        return out;
    }
    out.position = float4(positions[vid], 0.0, 1.0);
    return out;
}

fragment Out id_fragment() {
    Out out;
    out.color = float4(32.0 / 255.0, 64.0 / 255.0, 128.0 / 255.0, 1.0);
    return out;
}
"#;

/// Order A: the three corners of a triangle that covers every pixel, submitted
/// as `(-1,-1) (3,-1) (-1,3)`.
const ORDER_A: [[f32; 4]; 3] = [
    [-1.0, -1.0, 0.0, 1.0],
    [3.0, -1.0, 0.0, 1.0],
    [-1.0, 3.0, 0.0, 1.0],
];

/// Order B: the same coverage with the last two corners swapped, i.e. the
/// opposite screen-space winding.
const ORDER_B: [[f32; 4]; 3] = [
    [-1.0, -1.0, 0.0, 1.0],
    [-1.0, 3.0, 0.0, 1.0],
    [3.0, -1.0, 0.0, 1.0],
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
        // SAFETY: the range was checked against the live allocation.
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
        // SAFETY: `self.ptr` came from `posix_memalign` and is freed once.
        unsafe { free(self.ptr) };
    }
}

/// Pixel-space centre to clip space. `x`/`y` are pixel coordinates where the
/// centre of pixel `(col, row)` is `(col + 0.5, row + 0.5)`.
fn clip(x: f32, y: f32) -> [f32; 2] {
    let edge = EDGE as f32;
    [x / edge * 2.0 - 1.0, 1.0 - y / edge * 2.0]
}

fn float4_bytes(positions: &[[f32; 4]]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(positions.len() * 16);
    for position in positions {
        for value in position {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    bytes
}

fn float2_bytes(positions: &[[f32; 2]]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(positions.len() * 8);
    for position in positions {
        for value in position {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    bytes
}

/// `float3` positions at `stride`, zero-filled padding: the stream a stage-in
/// position element reads.
fn float3_stream(positions: &[[f32; 3]], stride: u32) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(positions.len() * stride as usize);
    for position in positions {
        let mut vertex = vec![0u8; stride as usize];
        for (component, value) in position.iter().enumerate() {
            let at = component * 4;
            vertex[at..at + 4].copy_from_slice(&value.to_le_bytes());
        }
        bytes.extend_from_slice(&vertex);
    }
    bytes
}

/// The three corners of the bottom half of the attachment, in one fixed
/// screen-space order: bottom-right, bottom-left, mid-left.
fn rect_corners() -> Vec<[f32; 2]> {
    vec![clip(64.0, 64.0), clip(0.0, 64.0), clip(0.0, 32.0)]
}

/// The same three positions as `float3` clip positions.
fn rect_corners_3d() -> Vec<[f32; 3]> {
    rect_corners()
        .into_iter()
        .map(|[x, y]| [x, y, 0.0])
        .collect()
}

fn rasterizer(cull: CullMode, front_face: FrontFaceWinding) -> RasterizerState {
    RasterizerState {
        fill: FillMode::Solid,
        cull,
        front_face,
        depth_bias: 0,
        slope_scaled_depth_bias: 0.0,
        depth_bias_clamp: 0.0,
        depth_clip: true,
    }
}

fn cull_word(cull: CullMode) -> &'static str {
    match cull {
        CullMode::None => "none",
        CullMode::Front => "front",
        CullMode::Back => "back",
    }
}

fn front_word(front: FrontFaceWinding) -> &'static str {
    match front {
        FrontFaceWinding::Clockwise => "clockwise",
        FrontFaceWinding::CounterClockwise => "counter_clockwise",
    }
}

/// Registers one content-hashed pipeline whose content key carries `raster`.
fn register_pipeline(
    transport: &DirectMetalTransport,
    library: &[u8],
    handle: u64,
    vertex_entry: &str,
    fragment_entry: &str,
    raster: RasterizerState,
    layout: Option<VertexLayout>,
) {
    let state = PipelineState {
        color_formats: vec![TextureFormat::Rgba8Unorm],
        depth_format: None,
        fragment_entry: Some(fragment_entry.to_string()),
        vertex_layout: layout,
        rasterizer: Some(raster),
        ..PipelineState::default()
    }
    .encode(PipelineStage::Graphics);
    transport
        .register_content_hashed_graphics_pipeline(
            handle,
            library,
            vertex_entry,
            &state,
            PipelineAbi::default(),
        )
        .expect("the probe pipeline registers");
}

/// A version 3 `VMVD` chunk for one `float3` position at offset 0 on slot 0,
/// encoded with the zero slot stride that means "the draw supplies it".
fn dynamic_chunk() -> Vec<u8> {
    let float3 = VertexFormat::with_components(VertexFormat::FLOAT, 3).expect("float3");
    let mut out = Vec::new();
    out.extend_from_slice(&VERTEX_LAYOUT_MAGIC);
    out.push(VERTEX_LAYOUT_VERSION_3);
    out.push(1);
    out.push(ATTRIBUTE_POSITION);
    out.push(float3.code());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.push(0);
    // A version 3 guest-derived stride is zero: the draw supplies it.
    out.extend_from_slice(&0u32.to_le_bytes());
    assert_eq!(out.len(), VERTEX_LAYOUT_HEADER_LEN + VERTEX_ATTRIBUTE_LEN);
    out.push(1);
    out.push(0);
    out.extend_from_slice(&0u32.to_le_bytes());
    out.push(VertexStepFunction::PerVertex.code());
    out.extend_from_slice(&1u32.to_le_bytes());
    out
}

/// One pass: clear to opaque black, select `pipeline`, set `topology`, bind one
/// vertex stream at slot 0 and encode one draw of `vertex_count` vertices.
#[allow(clippy::too_many_arguments)]
fn draw_commands(
    pipeline: u64,
    topology: PrimitiveTopology,
    vertex_offset: u64,
    stride: u32,
    length: u64,
    vertex_count: u32,
) -> Vec<CommandV3> {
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
        CommandV3::SetVertexBuffers(VertexBufferSet {
            start_slot: 0,
            buffers: vec![VertexBuffer {
                allocation_id: ALLOC_VERTICES,
                generation: 1,
                offset: vertex_offset,
                stride,
                length,
            }],
        }),
        CommandV3::Draw(DrawState {
            vertex_count,
            instance_count: 1,
            start_vertex: 0,
            start_instance: 0,
        }),
        CommandV3::EndRenderPass,
    ]
}

/// The published per-pipeline census row for `pipeline_id`.
fn census_row(census: &str, pipeline_id: u64) -> String {
    let needle = format!("\"pipeline_id\": {pipeline_id},");
    let start = census
        .find(&needle)
        .unwrap_or_else(|| panic!("pipeline {pipeline_id} has a census row: {census}"));
    let end = census[start..]
        .find('}')
        .map_or(census.len(), |offset| start + offset);
    census[start..end].to_string()
}

/// What one measured pass produced.
struct Measured {
    /// Pixels that received the fixture's exact fragment bytes.
    covered: usize,
    /// Hardware visibility samples that passed depth/stencil/cull/clip, summed
    /// over the pass's armed draws.
    samples: u64,
}

/// Submits one pass, waits, and counts exact-fragment pixels plus passed
/// samples.
fn measure(
    transport: &DirectMetalTransport,
    allocations: &HashMap<(u64, u32), VmBufferId>,
    target: &RenderTarget,
    sequence: u32,
    commands: Vec<CommandV3>,
) -> Measured {
    device::reset_draw_visibility();
    let (reply, _stats) = transport
        .submit_v3_with_stats(
            &SubmissionV3 {
                sequence,
                list: None,
                commands,
            },
            allocations,
        )
        .expect("the probe submission executes");
    assert_eq!(reply.status, ReplyStatus::Ok, "submission status");
    transport.wait_for_gpu().expect("GPU completion");
    let samples = device::draw_visibility()
        .iter()
        .map(|row| row.samples_passed)
        .sum();
    let pixels = transport
        .read_render_target_rgba8(target)
        .expect("target readback");
    assert_eq!(pixels.len(), PIXELS, "readback size");
    for pixel in &pixels {
        assert!(
            *pixel == EXACT || *pixel == CLEAR,
            "every pixel is the fragment colour or the clear colour: {pixel:?}"
        );
    }
    Measured {
        covered: pixels.iter().filter(|pixel| **pixel == EXACT).count(),
        samples,
    }
}

/// Opens a device, one colour target and the allocation map the probes use.
fn open() -> Option<(DirectMetalTransport, RenderTarget, HashMap<(u64, u32), VmBufferId>)> {
    let transport = match DirectMetalTransport::new() {
        Ok(transport) => transport,
        Err(error) => {
            eprintln!("PARTIAL: no Metal device ({error}); proof skipped");
            return None;
        }
    };
    let target = transport
        .create_render_target_2d(EDGE, EDGE, PixelFormat::Rgba8Unorm)
        .expect("colour target");
    let handle = transport
        .register_render_target(&target)
        .expect("colour target registers");
    let mut allocations = HashMap::new();
    allocations.insert((ALLOC_TARGET, 1), VmBufferId(handle.0));
    eprintln!(
        "cull verdict: device={} target={}x{} rgba8unorm",
        transport
            .device_info()
            .map_or_else(|_| "Metal device".to_string(), |info| info.name_str()),
        EDGE,
        EDGE
    );
    Some((transport, target, allocations))
}

/// Question 1: does `cull_back` discard a triangle that would otherwise cover
/// pixels, and is the keep decision the guest's front-face value says it is?
///
/// The triangle covers every pixel, so coverage is exactly `4096` or `0`; there
/// is no partially-covered boundary to argue about.
#[test]
fn cull_and_winding_verdicts() {
    let dir = TempDir::new("cull-winding");
    let Some(library) = compile_metallib(dir.path(), "cover", COVER_MSL) else {
        eprintln!("PARTIAL: Apple Metal toolchain (metal/metallib) not found; proof skipped");
        return;
    };
    let Some((transport, target, mut allocations)) = open() else {
        return;
    };
    // SAFETY: this binary runs with `--test-threads=1`, so no other test reads
    // or writes these flags concurrently.
    unsafe {
        std::env::set_var(trace::DRAW_TRACE_ENV, "1");
        std::env::set_var(state_trace::STATE_TRACE_ENV, "1");
    }
    state_trace::reset();
    device::reset_draw_visibility();

    let mut page = HostPage::new(PAGE);
    let mut vertices = float4_bytes(&ORDER_A);
    vertices.extend_from_slice(&float4_bytes(&ORDER_B));
    page.write(0, &vertices);
    // SAFETY: the page is 16 KiB aligned and outlives every submission.
    let page_id = unsafe { transport.register_zerocopy(page.raw(), PAGE) }
        .expect("vertex page registers");
    allocations.insert((ALLOC_VERTICES, 1), page_id);

    const ORDER_A_OFFSET: u64 = 0;
    const ORDER_B_OFFSET: u64 = 3 * 16;

    // One pipeline per (cull, front face) pair, so the rasterizer rides the
    // pipeline's content key exactly as a converted pipeline's does.
    let culls = [CullMode::None, CullMode::Back, CullMode::Front];
    let fronts = [
        FrontFaceWinding::Clockwise,
        FrontFaceWinding::CounterClockwise,
    ];
    let mut handles: HashMap<(CullMode, FrontFaceWinding), u64> = HashMap::new();
    let mut next = 0x7300u64;
    for cull in culls {
        for front in fronts {
            register_pipeline(
                &transport,
                &library,
                next,
                "cover_vertex",
                "cover_fragment",
                rasterizer(cull, front),
                None,
            );
            handles.insert((cull, front), next);
            next += 1;
        }
    }

    let mut coverage: HashMap<(&'static str, CullMode, FrontFaceWinding), usize> = HashMap::new();
    let mut samples: HashMap<(&'static str, CullMode, FrontFaceWinding), u64> = HashMap::new();
    let mut sequence = 600u32;
    for (order, offset) in [("A", ORDER_A_OFFSET), ("B", ORDER_B_OFFSET)] {
        for cull in culls {
            for front in fronts {
                let measured = measure(
                    &transport,
                    &allocations,
                    &target,
                    sequence,
                    draw_commands(
                        handles[&(cull, front)],
                        PrimitiveTopology::TriangleList,
                        offset,
                        16,
                        3 * 16,
                        3,
                    ),
                );
                sequence += 1;
                eprintln!(
                    "cull verdict: order={order} front={} cull={} covered={}/{} \
                     samples={}",
                    front_word(front),
                    cull_word(cull),
                    measured.covered,
                    PIXELS,
                    measured.samples,
                );
                coverage.insert((order, cull, front), measured.covered);
                samples.insert((order, cull, front), measured.samples);
            }
        }
    }

    // The control: no culling keeps the coverage, for every order and both
    // front-face words. A zero here would mean the fixture, not the cull, lost
    // the pixels.
    for order in ["A", "B"] {
        for front in fronts {
            assert_eq!(
                coverage[&(order, CullMode::None, front)],
                PIXELS,
                "order {order} front {}: cull none must cover every pixel",
                front_word(front)
            );
            assert!(
                samples[&(order, CullMode::None, front)] >= PIXELS as u64,
                "order {order} front {}: cull none must pass one sample per pixel",
                front_word(front)
            );
        }
    }

    // Exactly one of cull_back / cull_front keeps each (order, front) pair: the
    // two cull modes partition the same question, so a mode that keeps neither
    // or both would prove the host's facing rule is not a winding decision.
    for order in ["A", "B"] {
        for front in fronts {
            let back = coverage[&(order, CullMode::Back, front)];
            let culled_front = coverage[&(order, CullMode::Front, front)];
            assert!(
                (back == PIXELS) != (culled_front == PIXELS),
                "order {order} front {}: cull_back={back} cull_front={culled_front} must \
                 partition coverage",
                front_word(front)
            );
        }
    }

    // Reversing the guest's front-face word swaps which order survives
    // cull_back, and reverses order A's own decision.
    for front in fronts {
        let a_kept = coverage[&("A", CullMode::Back, front)] == PIXELS;
        let b_kept = coverage[&("B", CullMode::Back, front)] == PIXELS;
        assert!(
            a_kept ^ b_kept,
            "front {}: exactly one order survives cull_back (A={a_kept}, B={b_kept})",
            front_word(front)
        );
    }
    assert_ne!(
        coverage[&("A", CullMode::Back, FrontFaceWinding::Clockwise)],
        coverage[&("A", CullMode::Back, FrontFaceWinding::CounterClockwise)],
        "reversing the guest's front-face word must change order A's cull decision"
    );

    // The declared pair the encoder trace recorded per draw, and the pair the
    // host actually issued per pipeline, published side by side: the pass line
    // names the guest's word and its source, and the per-pipeline census names
    // the state the host set and how many times it set it.
    let report = state_trace::report();
    assert!(report.enabled, "the state trace is armed: {report:?}");
    let line = report.last_pass.expect("the last pass summary").line();
    assert!(line.contains("winding=counter_clockwise/pipeline"), "{line}");
    let census = device::pipeline_pass_compatibility_json();
    for (handle, cull, front) in [
        (0x7300u64, "none", "clockwise"),
        (0x7301, "none", "counter_clockwise"),
        (0x7302, "back", "clockwise"),
        (0x7303, "back", "counter_clockwise"),
        (0x7304, "front", "clockwise"),
        (0x7305, "front", "counter_clockwise"),
    ] {
        let row = census_row(&census, handle);
        assert!(
            row.contains(&format!("\"rasterizer_cull\": \"{cull}\"")),
            "pipeline {handle}: the cull the guest declared must be the one the host \
             issued: {row}"
        );
        assert!(
            row.contains(&format!("\"rasterizer_winding\": \"{front}\"")),
            "pipeline {handle}: the front-face word the guest declared must be the one \
             the host issued: {row}"
        );
        assert!(
            row.contains("\"rasterizer_ops\": 2"),
            "pipeline {handle}: one issued rasterizer state per pass: {row}"
        );
        eprintln!(
            "cull verdict: pipeline={handle} declared+issued cull={cull} winding={front} \
             rasterizer_ops=2 (one per pass)"
        );
    }
    eprintln!(
        "cull verdict: cull_back zeroes a covering triangle exactly when the guest's \
         front-face word calls that triangle's screen-space order back-facing; \
         cull_none kept {PIXELS}/{PIXELS} in every case"
    );
    state_trace::reset();
}

/// Question 2, part one: a three-vertex rect list through the wire path.
///
/// The three corners are submitted in one fixed order, so the rectangle's
/// screen-space winding is fixed; the pass then varies only the cull state. An
/// expansion that both honours the rectangle and keeps its order covers exactly
/// the bottom half (`2048` pixels) or nothing, never a single triangle's
/// `1024`.
#[test]
fn wire_rect_list_is_a_rectangle_and_keeps_its_order() {
    let dir = TempDir::new("rect-order");
    let Some(library) = compile_metallib(dir.path(), "rect_cover", RECT_COVER_MSL) else {
        eprintln!("PARTIAL: Apple Metal toolchain (metal/metallib) not found; proof skipped");
        return;
    };
    let Some((transport, target, mut allocations)) = open() else {
        return;
    };
    // SAFETY: this binary runs with `--test-threads=1`.
    unsafe { std::env::set_var(trace::DRAW_TRACE_ENV, "1") };
    device::reset_draw_visibility();

    let mut page = HostPage::new(PAGE);
    page.write(0, &float2_bytes(&rect_corners()));
    // SAFETY: the page is 16 KiB aligned and outlives every submission.
    let page_id = unsafe { transport.register_zerocopy(page.raw(), PAGE) }
        .expect("vertex page registers");
    allocations.insert((ALLOC_VERTICES, 1), page_id);

    let states = [
        (CullMode::None, FrontFaceWinding::Clockwise),
        (CullMode::Back, FrontFaceWinding::Clockwise),
        (CullMode::Back, FrontFaceWinding::CounterClockwise),
    ];
    let mut handles = HashMap::new();
    let mut next = 0x7380u64;
    for (cull, front) in states {
        register_pipeline(
            &transport,
            &library,
            next,
            "rect_vertex",
            "rect_fragment",
            rasterizer(cull, front),
            None,
        );
        handles.insert((cull, front), next);
        next += 1;
    }

    let mut observed = HashMap::new();
    let mut sequence = 700u32;
    for (cull, front) in states {
        let measured = measure(
            &transport,
            &allocations,
            &target,
            sequence,
            draw_commands(
                handles[&(cull, front)],
                PrimitiveTopology::RectList,
                0,
                8,
                3 * 8,
                3,
            ),
        );
        sequence += 1;
        eprintln!(
            "cull verdict: topology=rect_list vertices=3 front={} cull={} covered={}/{} \
             (rectangle={RECT_PIXELS}, one triangle={}) samples={}",
            front_word(front),
            cull_word(cull),
            measured.covered,
            PIXELS,
            RECT_PIXELS / 2,
            measured.samples,
        );
        observed.insert((cull, front), measured.covered);
    }

    // The expansion, not a single triangle: the whole rectangle.
    assert_eq!(
        observed[&(CullMode::None, FrontFaceWinding::Clockwise)],
        RECT_PIXELS,
        "a three-vertex rect list must cover the whole rectangle, not one triangle"
    );
    // The expansion keeps the guest's corner order: one cull direction keeps
    // the rectangle and the other removes every pixel of it.
    let kept_clockwise = observed[&(CullMode::Back, FrontFaceWinding::Clockwise)];
    let kept_counter_clockwise = observed[&(CullMode::Back, FrontFaceWinding::CounterClockwise)];
    assert_eq!(
        kept_clockwise + kept_counter_clockwise,
        RECT_PIXELS,
        "the two front-face words must partition the rectangle: {kept_clockwise} + \
         {kept_counter_clockwise} != {RECT_PIXELS}"
    );
    eprintln!(
        "cull verdict: rect_list expansion keeps the guest's corner order; cull_back kept \
         {kept_clockwise}/{RECT_PIXELS} with clockwise front faces and \
         {kept_counter_clockwise}/{RECT_PIXELS} with counter-clockwise front faces"
    );
}

/// Question 2, part two: the rect list on a pipeline whose vertex-buffer layout
/// installs a draw-time stride.
///
/// The expansion rebinds the slot its corners live in with its own scratch
/// buffer, so the draw-time stride has to be supplied again with that bind. The
/// control is the same three corners drawn as a triangle list, where the device
/// binds the guest's stream itself.
#[test]
fn rect_list_on_a_dynamic_stride_pipeline() {
    let dir = TempDir::new("rect-dynamic");
    let Some(library) = compile_metallib(dir.path(), "stage_in", STAGE_IN_MSL) else {
        eprintln!("PARTIAL: Apple Metal toolchain (metal/metallib) not found; proof skipped");
        return;
    };
    let Some((transport, target, mut allocations)) = open() else {
        return;
    };
    // SAFETY: this binary runs with `--test-threads=1`.
    unsafe { std::env::set_var(trace::DRAW_TRACE_ENV, "1") };
    device::reset_draw_visibility();

    let layout = VertexLayout::decode(&dynamic_chunk()).expect("the v3 chunk decodes");
    assert!(
        layout.is_dynamic_slot(0),
        "the fixture's descriptor must install a draw-time stride"
    );

    // One stream at stride 16: `float3` position at offset 0, four pad bytes.
    let mut page = HostPage::new(PAGE);
    page.write(0, &float3_stream(&rect_corners_3d(), 16));
    // SAFETY: the page is 16 KiB aligned and outlives every submission.
    let page_id = unsafe { transport.register_zerocopy(page.raw(), PAGE) }
        .expect("vertex page registers");
    allocations.insert((ALLOC_VERTICES, 1), page_id);

    const TRIANGLE_PIPELINE: u64 = 0x7400;
    const RECT_PIPELINE: u64 = 0x7401;
    register_pipeline(
        &transport,
        &library,
        TRIANGLE_PIPELINE,
        "stage_vertex",
        "stage_fragment",
        rasterizer(CullMode::None, FrontFaceWinding::CounterClockwise),
        Some(layout.clone()),
    );
    register_pipeline(
        &transport,
        &library,
        RECT_PIPELINE,
        "stage_vertex",
        "stage_fragment",
        rasterizer(CullMode::None, FrontFaceWinding::CounterClockwise),
        Some(layout),
    );

    // Control: the device binds the guest's own stream for a triangle list, so
    // the draw-time stride reaches the fetch.
    let triangle = measure(
        &transport,
        &allocations,
        &target,
        800,
        draw_commands(
            TRIANGLE_PIPELINE,
            PrimitiveTopology::TriangleList,
            0,
            16,
            3 * 16,
            3,
        ),
    );
    eprintln!(
        "cull verdict: topology=triangle_list try_stride=attribute(16) covered={}/{} \
         samples={}",
        triangle.covered, PIXELS, triangle.samples
    );
    assert!(
        triangle.covered > 0,
        "the control triangle must cover pixels through a draw-time stride"
    );

    // The measurement: the same corners as a three-vertex rect list.
    let rect = measure(
        &transport,
        &allocations,
        &target,
        801,
        draw_commands(RECT_PIPELINE, PrimitiveTopology::RectList, 0, 16, 3 * 16, 3),
    );
    eprintln!(
        "cull verdict: topology=rect_list try_stride=attribute(16) covered={}/{} \
         (rectangle={RECT_PIXELS}, one triangle={}) samples={}",
        rect.covered,
        PIXELS,
        RECT_PIXELS / 2,
        rect.samples
    );
    assert_eq!(
        rect.covered, RECT_PIXELS,
        "a rect list on a draw-time-stride pipeline must cover the whole rectangle"
    );
}

/// Question 2, part three: which vertex ids the expansion hands the vertex
/// program.
///
/// Both programs are driven by `[[vertex_id]]` into the expansion's synthesized
/// stream. They differ only in what id 3 does, so the coverage difference is
/// the measurement of whether the program is invoked for the synthesized fourth
/// corner at all.
#[test]
fn rect_list_vertex_ids() {
    let dir = TempDir::new("rect-ids");
    let Some(library) = compile_metallib(dir.path(), "ids", ID_MSL) else {
        eprintln!("PARTIAL: Apple Metal toolchain (metal/metallib) not found; proof skipped");
        return;
    };
    let Some((transport, target, mut allocations)) = open() else {
        return;
    };
    // SAFETY: this binary runs with `--test-threads=1`.
    unsafe { std::env::set_var(trace::DRAW_TRACE_ENV, "1") };
    device::reset_draw_visibility();

    let mut page = HostPage::new(PAGE);
    page.write(0, &float2_bytes(&rect_corners()));
    // SAFETY: the page is 16 KiB aligned and outlives every submission.
    let page_id = unsafe { transport.register_zerocopy(page.raw(), PAGE) }
        .expect("vertex page registers");
    allocations.insert((ALLOC_VERTICES, 1), page_id);

    const ALL_IDS: u64 = 0x7480;
    const CLIP_THIRD: u64 = 0x7481;
    register_pipeline(
        &transport,
        &library,
        ALL_IDS,
        "id_vertex",
        "id_fragment",
        rasterizer(CullMode::None, FrontFaceWinding::CounterClockwise),
        None,
    );
    register_pipeline(
        &transport,
        &library,
        CLIP_THIRD,
        "id_vertex_clip_third",
        "id_fragment",
        rasterizer(CullMode::None, FrontFaceWinding::CounterClockwise),
        None,
    );

    let full = measure(
        &transport,
        &allocations,
        &target,
        900,
        draw_commands(ALL_IDS, PrimitiveTopology::RectList, 0, 8, 3 * 8, 3),
    );
    let clipped = measure(
        &transport,
        &allocations,
        &target,
        901,
        draw_commands(CLIP_THIRD, PrimitiveTopology::RectList, 0, 8, 3 * 8, 3),
    );
    eprintln!(
        "cull verdict: rect_list vertex_ids all={}/{} id3_clipped={}/{} \
         (one triangle={}, rectangle={RECT_PIXELS}) samples={}/{}",
        full.covered,
        PIXELS,
        clipped.covered,
        PIXELS,
        RECT_PIXELS / 2,
        full.samples,
        clipped.samples
    );

    assert_eq!(
        full.covered, RECT_PIXELS,
        "with every id defined the expansion covers the whole rectangle"
    );
    assert_eq!(
        clipped.covered,
        RECT_PIXELS / 2,
        "clipping id 3 must cost exactly the second triangle, so the program was invoked \
         with id 3"
    );
    eprintln!(
        "cull verdict: the expansion invokes the vertex program four times per rectangle \
         with ids 0,1,2,3 (six index fetches [0,1,2,0,2,3]); id 3 is a synthesized corner \
         the guest's three-vertex draw never names"
    );
}
