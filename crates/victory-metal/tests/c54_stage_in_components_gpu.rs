//! Cycle 54 hardware proof: a guest input element may fetch **more** components
//! than the vertex program's signature reads, and the program reads its declared
//! prefix out of the fetched register.
//!
//! Boot #168 refused 1,855 graphics and 10 mesh pipelines with the word
//! `stage-in-component-mismatch` and the detail `2 guest attributes, 2 signature
//! attributes`: the attribute *counts* agreed, and the disagreement was one
//! index's component count. The console rule is a superset, not equality — an
//! `R32G32B32A32_FLOAT` element feeding a `float2` stage-in is legal and the
//! program reads the first two components. This proof is the hardware half of
//! that decision; the unit half lives in
//! `victory_metal::macos::vertex_layout::tests`.
//!
//! Three measured cases:
//!
//! * `wide-accepted` — the descriptor installs two `Float4` attributes at
//!   stride 32, and the vertex program declares `float2` at the position index
//!   and `float3` at the colour index. The draw must cover exactly one quadrant
//!   and paint exactly one colour: the first two components of a four-component
//!   sentinel vertex.
//! * `exact-accepted` — the same descriptor and the same vertices against a
//!   program that declares all four colour components and writes `.bgr`. This
//!   is the positive control: the fixture, the descriptor and the swizzle all
//!   work at full width, so a wide case that failed would be the width rule and
//!   not the harness.
//! * `narrow-refused` — the CPU half of the production guard (`StageInComparison
//!   ::compare`, which `ipc_host` calls before a handle exists) on a
//!   two-component element feeding a four-component input. It must still be
//!   refused by name.
//!
//! A wrong stride or a truncated fetch cannot pass. Each sentinel vertex is
//! `[x, y, 7.0, 9.0 | r, g, b, 1.0]` at 32 bytes: if the host packed the
//! descriptor to the shader's two components the stride would become 8 and
//! vertex 1 would fetch `(7.0, 9.0)` as its position, placing it off screen; if
//! the program read four components the perspective divide by `w = 9` would
//! shrink the quad to a few pixels. Only a prefix read of an exact 32-byte
//! fetch covers 1,024 pixels of the sentinel colour.
//!
//! No title asset, binary name or path appears here. The test does not take an
//! outer GPU lock (ADR-089); it serialises itself through `--test-threads=1`.
//!
//! ```text
//! export PATH="/opt/homebrew/opt/rustup/bin:$PATH";
//! cargo test --locked -p victory-metal --target aarch64-apple-darwin \
//!   --test c54_stage_in_components_gpu -- --test-threads=1 --nocapture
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
use victory_metal::macos::device::{DirectMetalTransport, PipelineAbi};
use victory_metal::macos::registry::{PipelineStage, PipelineState, TextureFormat};
use victory_metal::macos::render::PixelFormat;
use victory_metal::macos::vertex_layout::{
    RegisterComponentClass, STAGE_IN_COMPONENT_MISMATCH, SignatureElement, StageInComparison,
    StageInIndexVerdict, StageInVerdict, VERTEX_ATTRIBUTE_LEN, VERTEX_LAYOUT_HEADER_LEN,
    VERTEX_LAYOUT_MAGIC, VERTEX_LAYOUT_VERSION, VertexAttribute, VertexFormat, VertexLayout,
    VertexStepFunction,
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
/// The quadrant the fixture's two triangles cover.
const QUADRANT_PIXELS: usize = 32 * 32;
/// Indices in the quadrant's two triangles.
const INDEX_COUNT: u32 = 6;

/// Bytes per sentinel vertex: two `Float4` attributes.
const STRIDE: u32 = 32;
/// Byte offset of the colour element inside one vertex.
const COLOR_OFFSET: u32 = 16;

/// Attribute index of the four-component position and colour elements.
const ATTRIBUTE_POSITION: u8 = 11;
const ATTRIBUTE_COLOR: u8 = 12;

/// Sentinel `z`/`w` a four-component position read would divide by.
const SENTINEL_Z: f32 = 7.0;
const SENTINEL_W: f32 = 9.0;
/// `64 / 255`, exactly representable as the byte 64 after scaling.
const SENTINEL_B: f32 = 64.0 / 255.0;

/// Wire allocation ids.
const ALLOC_TARGET: u64 = 1;
const ALLOC_STREAM: u64 = 20;
const ALLOC_INDEX: u64 = 22;

/// Registry handles.
const HANDLE_WIDE: u64 = 0xC540;
const HANDLE_EXACT: u64 = 0xC541;

/// The sentinel colour the vertex program writes: `.bgr` of `(1, 0, 64/255)`.
const DRAWN: [u8; 4] = [64, 0, 255, 255];
/// The clear colour `0, 0, 1, 1` as `RGBA8` bytes.
const CLEAR: [u8; 4] = [0, 0, 255, 255];

/// The wide program: a `float2` position and a `float3` colour read out of two
/// `Float4` elements, then `.bgr` so the component order is measurable.
const WIDE_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct VIn {
    float2 position [[attribute(11)]];
    float3 color    [[attribute(12)]];
};

struct VOut {
    float4 position [[position]];
    float4 color;
};

vertex VOut wide_vertex(VIn in [[stage_in]]) {
    VOut out;
    // A two-component attribute is a 2D clip-space position: z is 0, w is 1.
    out.position = float4(in.position, 0.0, 1.0);
    out.color = float4(in.color.bgr, 1.0);
    return out;
}

fragment float4 wide_fragment(VOut in [[stage_in]]) {
    return in.color;
}
"#;

/// The positive control: all four colour components declared, `.bgr` written.
const EXACT_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct VIn {
    float2 position [[attribute(11)]];
    float4 color    [[attribute(12)]];
};

struct VOut {
    float4 position [[position]];
    float4 color;
};

vertex VOut exact_vertex(VIn in [[stage_in]]) {
    VOut out;
    out.position = float4(in.position, 0.0, 1.0);
    out.color = float4(in.color.bgr, 1.0);
    return out;
}

fragment float4 exact_fragment(VOut in [[stage_in]]) {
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

/// Clip-space `xy` corners of the quadrant the quad covers.
const CORNERS: [[f32; 2]; 4] = [[-1.0, -1.0], [0.0, -1.0], [-1.0, 0.0], [0.0, 0.0]];

/// One sentinel vertex: `[x, y, 7.0, 9.0 | 1.0, 0.0, 64/255, 1.0]`.
///
/// The `z`/`w` pair is a trap. A program that read the position at full width
/// would divide by `w = 9` and cover a fraction of the quadrant; a descriptor
/// packed to `float2` would read vertex 1 at byte 8 and fetch `(7.0, 9.0)`.
fn vertex_stream() -> Vec<u8> {
    let mut bytes = Vec::with_capacity(CORNERS.len() * STRIDE as usize);
    for corner in CORNERS {
        let mut vertex = vec![0u8; STRIDE as usize];
        for (component, value) in corner.iter().enumerate() {
            let at = component * 4;
            vertex[at..at + 4].copy_from_slice(&value.to_le_bytes());
        }
        vertex[8..12].copy_from_slice(&SENTINEL_Z.to_le_bytes());
        vertex[12..16].copy_from_slice(&SENTINEL_W.to_le_bytes());
        vertex[16..20].copy_from_slice(&1.0f32.to_le_bytes());
        vertex[20..24].copy_from_slice(&0.0f32.to_le_bytes());
        vertex[24..28].copy_from_slice(&SENTINEL_B.to_le_bytes());
        vertex[28..32].copy_from_slice(&1.0f32.to_le_bytes());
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

/// The version 2 `VMVD` chunk this proof installs: two `float4` elements on
/// slot 0 at stride 32, exactly as the guest declared them.
fn float4_vmvd_chunk() -> Vec<u8> {
    let float4 = VertexFormat::with_components(VertexFormat::FLOAT, 4).expect("float4");
    assert_eq!(float4.components(), 4);
    let mut out = Vec::new();
    out.extend_from_slice(&VERTEX_LAYOUT_MAGIC);
    out.push(VERTEX_LAYOUT_VERSION);
    out.push(2);
    for (index, offset) in [
        (ATTRIBUTE_POSITION, 0u32),
        (ATTRIBUTE_COLOR, COLOR_OFFSET),
    ] {
        out.push(index);
        out.push(float4.code());
        out.extend_from_slice(&offset.to_le_bytes());
        out.push(0);
        out.extend_from_slice(&STRIDE.to_le_bytes());
    }
    assert_eq!(
        out.len(),
        VERTEX_LAYOUT_HEADER_LEN + VERTEX_ATTRIBUTE_LEN * 2
    );
    // One slot: buffer 0, stride 32, per vertex, rate 1.
    out.push(1);
    out.push(0);
    out.extend_from_slice(&STRIDE.to_le_bytes());
    out.push(VertexStepFunction::PerVertex.code());
    out.extend_from_slice(&1u32.to_le_bytes());
    out
}

fn rasterizer() -> RasterizerState {
    RasterizerState {
        fill: FillMode::Solid,
        cull: CullMode::None,
        front_face: FrontFaceWinding::CounterClockwise,
        depth_bias: 0,
        slope_scaled_depth_bias: 0.0,
        depth_bias_clamp: 0.0,
        depth_clip: true,
    }
}

/// The CPU half of the production guard: what `ipc_host` decides before a
/// handle exists.
///
/// `rows` is one `(class, components)` pair per `ISG1` row, in signature order.
fn compare(
    guest: &VertexLayout,
    rows: &[(RegisterComponentClass, u8)],
) -> StageInComparison {
    let signature: Vec<SignatureElement> = rows
        .iter()
        .map(|(class, components)| SignatureElement {
            class: *class,
            components: *components,
            system_value: false,
        })
        .collect();
    StageInComparison::compare(guest, &signature)
}

fn pixel_at(pixels: &[[u8; 4]], x: usize, y: usize) -> [u8; 4] {
    pixels[y * EDGE as usize + x]
}

/// Exactly one quadrant of the sentinel colour, nothing else.
fn assert_exact_quadrant(pixels: &[[u8; 4]], label: &str) {
    assert_eq!(pixels.len(), PIXELS, "{label}: one RGBA8 attachment");
    let drawn = pixels.iter().filter(|pixel| **pixel == DRAWN).count();
    assert_eq!(
        drawn, QUADRANT_PIXELS,
        "{label}: the prefix read must cover exactly one quadrant, painted {drawn} pixels"
    );
    assert_eq!(
        pixels
            .iter()
            .filter(|pixel| **pixel != DRAWN && **pixel != CLEAR)
            .count(),
        0,
        "{label}: every pixel is either the sentinel colour or the clear colour"
    );
    assert_eq!(pixel_at(pixels, 8, 48), DRAWN, "{label}: inside the quadrant");
    assert_eq!(pixel_at(pixels, 1, 33), DRAWN, "{label}: inside its top edge");
    assert_eq!(pixel_at(pixels, 30, 62), DRAWN, "{label}: inside its left edge");
    assert_eq!(pixel_at(pixels, 56, 48), CLEAR, "{label}: right of it");
    assert_eq!(pixel_at(pixels, 8, 16), CLEAR, "{label}: above it");
}

#[test]
fn a_wide_stage_in_component_fetch_reads_the_prefix_on_hardware() {
    let started = Instant::now();
    let dir = TempDir::new("c54-stage-in");

    // --- The CPU decision, before any Metal object exists -----------------
    let layout = VertexLayout::decode(&float4_vmvd_chunk()).expect("the v4 chunk decodes");
    assert_eq!(layout.attributes().len(), 2, "two guest elements");
    assert_eq!(layout.slots()[0].stride, STRIDE, "the descriptor keeps the guest stride");
    for attribute in layout.attributes() {
        assert_eq!(
            attribute.format.components(),
            4,
            "the descriptor installs the guest's own format"
        );
    }
    assert_eq!(
        layout.attributes()[0].format.register_class(),
        RegisterComponentClass::Float
    );

    // Two guest components at stride 32 against a two-component signature row:
    // the legal wide fetch. Both indices are wide here.
    let wide = compare(
        &layout,
        &[
            (RegisterComponentClass::Float, 2),
            (RegisterComponentClass::Float, 2),
        ],
    );
    assert_eq!(
        wide.verdict(),
        StageInVerdict::MatchWide,
        "four guest components feeding a two-component input is legal: {wide:?}"
    );
    assert_eq!(wide.verdict().word(), "stage-in-wide-match");
    assert_eq!(wide.refusal_word(), None, "a wide fetch must not refuse");
    assert!(wide.is_wide());
    assert_eq!(wide.wide_attributes(), 2);
    assert_eq!(
        wide.index_verdicts(),
        &[StageInIndexVerdict::MatchWide, StageInIndexVerdict::MatchWide]
    );

    // The illegal direction: the guest element fetches fewer components than
    // the program reads.
    let narrow = compare(
        &layout,
        &[
            (RegisterComponentClass::Float, 4),
            (RegisterComponentClass::Float, 4),
        ],
    );
    assert_eq!(
        narrow.verdict(),
        StageInVerdict::Match,
        "four components feeding four is an exact match: {narrow:?}"
    );
    let two_component = VertexLayout::from_attributes(vec![VertexAttribute {
        index: ATTRIBUTE_POSITION,
        format: VertexFormat::with_components(VertexFormat::FLOAT, 2).expect("float2"),
        offset: 0,
        buffer_index: 0,
        stride: 8,
    }])
    .expect("a two-component guest layout");
    let refused = compare(&two_component, &[(RegisterComponentClass::Float, 4)]);
    assert_eq!(
        refused.verdict(),
        StageInVerdict::ComponentCountMismatch,
        "two components feeding four must still be refused: {refused:?}"
    );
    assert_eq!(refused.refusal_word(), Some(STAGE_IN_COMPONENT_MISMATCH));
    assert_eq!(
        refused.index_verdicts()[0].word(),
        "component-count-mismatch"
    );
    let wide_refusals = victory_metal::macos::vertex_layout::stage_in_wide_matches();
    assert!(
        wide_refusals >= 1,
        "the accepted wide comparison is counted: {wide_refusals}"
    );
    eprintln!(
        "c54sic verdict: case=wide-accepted-compare verdict={} wide_attributes={} \
         refusal=none counted={wide_refusals}",
        wide.verdict().word(),
        wide.wide_attributes()
    );
    eprintln!(
        "c54sic verdict: case=narrow-refused verdict={} refusal={}",
        refused.verdict().word(),
        refused.refusal_word().unwrap_or("none")
    );

    // --- The hardware decision --------------------------------------------
    let Some(wide_library) = compile_metallib(dir.path(), "wide", WIDE_MSL) else {
        eprintln!("PARTIAL: Apple Metal toolchain (metal/metallib) not found; proof skipped");
        return;
    };
    let exact_library =
        compile_metallib(dir.path(), "exact", EXACT_MSL).expect("the second MSL source compiles");

    let transport = match DirectMetalTransport::new() {
        Ok(transport) => transport,
        Err(error) => {
            eprintln!("PARTIAL: no Metal device ({error}); proof skipped");
            return;
        }
    };
    let info = transport.device_info().expect("device info");
    eprintln!("stage: device {}", info.name_str());

    let state = PipelineState {
        color_formats: vec![TextureFormat::Rgba8Unorm],
        depth_format: None,
        fragment_entry: Some("wide_fragment".to_string()),
        vertex_layout: Some(layout.clone()),
        rasterizer: Some(rasterizer()),
        ..PipelineState::default()
    }
    .encode(PipelineStage::Graphics);
    transport
        .register_content_hashed_graphics_pipeline(
            HANDLE_WIDE,
            &wide_library,
            "wide_vertex",
            &state,
            PipelineAbi::default(),
        )
        .expect("the wide pipeline registers: a Float4 element feeding a float2 input");
    let exact_state = PipelineState {
        color_formats: vec![TextureFormat::Rgba8Unorm],
        depth_format: None,
        fragment_entry: Some("exact_fragment".to_string()),
        vertex_layout: Some(layout.clone()),
        rasterizer: Some(rasterizer()),
        ..PipelineState::default()
    }
    .encode(PipelineStage::Graphics);
    transport
        .register_content_hashed_graphics_pipeline(
            HANDLE_EXACT,
            &exact_library,
            "exact_vertex",
            &exact_state,
            PipelineAbi::default(),
        )
        .expect("the exact-width control pipeline registers");
    eprintln!("stage: both pipelines were created");

    let mut targets = Vec::new();
    for _ in 0..2 {
        let target = transport
            .create_render_target_2d(EDGE, EDGE, PixelFormat::Rgba8Unorm)
            .expect("colour target");
        let id = transport
            .register_render_target(&target)
            .expect("register target");
        targets.push((target, id));
    }

    let mut page = HostPage::new(16 * 1024);
    page.write(0, &vertex_stream());
    // SAFETY: the page outlives every submission made below.
    let stream_id = unsafe { transport.register_zerocopy(page.raw(), 16 * 1024) }
        .expect("vertex page registers");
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
    allocations.insert((ALLOC_STREAM, 1u32), stream_id);

    let mut measured = Vec::new();
    for (case, handle, target) in [
        ("wide-accepted", HANDLE_WIDE, ALLOC_TARGET),
        ("exact-accepted", HANDLE_EXACT, ALLOC_TARGET + 1),
    ] {
        let commands = vec![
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
            CommandV3::SetGraphicsPipeline(PipelineRef { pipeline_id: handle }),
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
                    allocation_id: ALLOC_STREAM,
                    generation: 1,
                    offset: 0,
                    stride: STRIDE,
                    length: u64::from(STRIDE) * CORNERS.len() as u64,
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
        ];
        let (reply, stats) = transport
            .submit_v3_with_stats(
                &SubmissionV3 {
                    sequence: 600 + measured.len() as u32,
                    list: None,
                    commands,
                },
                &allocations,
            )
            .expect("the stage-in submission must execute");
        assert_eq!(reply.status, ReplyStatus::Ok, "{case}: submission status");
        assert_eq!(stats.render_encoders, 1, "{case}: one render pass");
        transport.wait_for_gpu().expect("GPU completion");

        let slot = (target - ALLOC_TARGET) as usize;
        let pixels = transport
            .read_render_target_rgba8(&targets[slot].0)
            .expect("colour readback");
        assert_exact_quadrant(&pixels, case);
        let sample = pixel_at(&pixels, 8, 48);
        eprintln!(
            "c54sic verdict: case={case} sample=({},{},{},{}) exact=1 \
             pixels={QUADRANT_PIXELS}/{PIXELS} clear=({},{},{},{})",
            sample[0], sample[1], sample[2], sample[3],
            CLEAR[0], CLEAR[1], CLEAR[2], CLEAR[3]
        );
        measured.push((case, sample));
    }
    assert_eq!(
        measured[0].1, measured[1].1,
        "the wide prefix read must paint the same sentinel colour as the exact-width control"
    );

    transport
        .unregister_buffer(index_id)
        .expect("unregister the index page");
    transport
        .unregister_buffer(stream_id)
        .expect("unregister the vertex page");

    let elapsed = started.elapsed();
    eprintln!(
        "c54sic: two stage-in cases on {} at stride {STRIDE}, wide_attributes={}, \
         elapsed {elapsed:?}",
        info.name_str(),
        wide.wide_attributes()
    );
    assert!(
        elapsed < Duration::from_secs(60),
        "the proof must finish in under 60 s, took {elapsed:?}"
    );
}
