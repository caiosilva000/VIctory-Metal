//! Hardware proof that a stage-in slot is addressed by *signature order*.
//!
//! D3D12 matches an input-layout element to a shader input by semantic, so a
//! title's `D3D12_INPUT_ELEMENT_DESC` order is allowed to differ from the
//! shader's declaration order. The converter does not name attributes by
//! semantic: it numbers them `11 + ISG1 row`, so the only descriptor a
//! converted vertex function can read is the one built in *signature* order.
//! When the two orders differ and the host installs the guest's declaration
//! order anyway, every stride and offset check still passes and the draw feeds
//! the wrong stream into every slot.
//!
//! This proof pins that discriminator with one vertex function and two
//! descriptors built from the same 16-byte stream:
//!
//! * the signature is `(float2 position, uchar4 colour, float factor)`, so the program reads
//!   attribute 11 as the position and attribute 12 as the colour;
//! * the guest declares `(uchar4 colour, float2 position, float factor)`, i.e. attribute 11
//!   is the colour and attribute 12 is the position.
//!
//! The declaration-order descriptor is the shape today's mapping installs. The
//! draw it encodes must cover **zero** pixels, or Metal must refuse the
//! pipeline outright because the descriptor contradicts the function's
//! `[[attribute(n)]]` formats. The signature-order descriptor must cover the
//! exact expected quadrant and report `visibility_samples_passed > 0`.
//!
//! The proof also asserts the CPU decision that now refuses the first shape:
//! [`StageInComparison`] names it `stage-in-order-mismatch`.
//!
//! No title asset, binary name or path appears here. The test does not take an
//! outer GPU lock (ADR-089); it serialises itself through `--test-threads=1`.
//!
//! ```text
//! export PATH="/opt/homebrew/opt/rustup/bin:$PATH";
//! cargo test --locked -p victory-metal --target aarch64-apple-darwin \
//!   --test stage_in_signature_gpu -- --test-threads=1 --nocapture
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
    self, DirectMetalTransport, PipelineAbi, ProbeDrawVisibility,
};
use victory_metal::macos::registry::{PipelineStage, PipelineState, TextureFormat};
use victory_metal::macos::render::PixelFormat;
use victory_metal::macos::trace;
use victory_metal::macos::vertex_layout::{
    STAGE_IN_ORDER_MISMATCH, StageInComparison, StageInVerdict, VertexAttribute, VertexFormat,
    VertexLayout, VertexSlot, VertexStepFunction, signature_elements, signature_semantics,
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
/// One quadrant of the viewport: the triangle's exact coverage.
const QUADRANT_PIXELS: usize = 32 * 32;

/// Indices in the quadrant's two triangles.
const INDEX_COUNT: u32 = 6;

/// The stream pitch both descriptors describe.
const STRIDE: u32 = 16;

/// Allocation identities.
const ALLOC_TARGET_DECLARATION: u64 = 1;
const ALLOC_TARGET_SIGNATURE: u64 = 2;
const ALLOC_STREAM: u64 = 20;
const ALLOC_INDEX: u64 = 22;

/// The two pipelines this proof registers: one descriptor per order.
const HANDLE_DECLARATION_ORDER: u64 = 0xC28B;
const HANDLE_SIGNATURE_ORDER: u64 = 0xC28C;

/// The fixture's tint: `R8G8B8A8_UNORM` `(1, 0, 0, 1)`, exactly red.
const TINT: [u8; 4] = [255, 0, 0, 255];
/// The fixture's opaque red after the pixel program.
const DRAWN: [u8; 4] = [255, 0, 0, 255];
/// The clear colour `0, 0, 1, 1` as `RGBA8` bytes.
const CLEAR: [u8; 4] = [0, 0, 255, 255];

/// Attribute index the program reads as its signature's first element: the
/// `float2` position.
const FIRST_ATTRIBUTE: u8 = 11;
/// Attribute index the program reads as its signature's second element: the
/// `uchar_norm4` colour.
const SECOND_ATTRIBUTE: u8 = 12;

/// The vertex function every draw uses: the signature order is this one.
const STAGE_IN_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct VIn {
    float2 position [[attribute(11)]];
    float4 colour [[attribute(12)]];
    float factor [[attribute(13)]];
};

struct VOut {
    float4 position [[position]];
    float4 color;
};

vertex VOut stage_in_vertex(VIn in [[stage_in]]) {
    VOut out;
    // A two-component attribute is a 2D clip-space position: z is 0, w is 1.
    out.position = float4(in.position, 0.0, 1.0);
    out.color = in.colour * in.factor;
    return out;
}

fragment float4 stage_in_fragment(VOut in [[stage_in]]) {
    return in.color;
}
"#;

/// D3D register component types the input signature carries.
const D3D_COMPONENT_FLOAT: u32 = 3;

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

/// Compiles the fixture into a real `.metallib`, or `None` without the Apple
/// Metal toolchain.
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

/// One synthetic `ISG1` row: the register class and the component mask.
struct SignatureRow {
    name: &'static str,
    component_type: u32,
    mask: u8,
    system_value: u32,
}

/// Builds an `ISG1` part exactly as a container writer does: a count, the row
/// base and 32-byte rows whose name offsets point past the rows.
fn isg1(rows: &[SignatureRow]) -> Vec<u8> {
    let base = 8u32;
    let mut names = Vec::new();
    let mut name_offsets = Vec::new();
    let mut next = base + (32 * rows.len()) as u32;
    for row in rows {
        name_offsets.push(next);
        names.extend_from_slice(row.name.as_bytes());
        names.push(0);
        next += row.name.len() as u32 + 1;
    }
    let mut out = Vec::new();
    out.extend_from_slice(&(rows.len() as u32).to_le_bytes());
    out.extend_from_slice(&base.to_le_bytes());
    for (index, row) in rows.iter().enumerate() {
        // stream, name offset, semantic index, system value, component type,
        // register, mask, read/write mask, reserved.
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&name_offsets[index].to_le_bytes());
        out.extend_from_slice(&(index as u32).to_le_bytes());
        out.extend_from_slice(&row.system_value.to_le_bytes());
        out.extend_from_slice(&row.component_type.to_le_bytes());
        out.extend_from_slice(&(index as u32).to_le_bytes());
        out.push(row.mask);
        out.push(row.mask);
        out.extend_from_slice(&[0, 0]);
        out.extend_from_slice(&0u32.to_le_bytes());
    }
    out.extend_from_slice(&names);
    out
}

/// Wraps one part in the minimal DXBC container.
fn container(fourcc: &[u8; 4], data: &[u8]) -> Vec<u8> {
    let header = 0x20usize;
    let table = header + 4;
    let total = table + 8 + data.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"DXBC");
    out.extend_from_slice(&[0; 16]);
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&(table as u32).to_le_bytes());
    out.extend_from_slice(fourcc);
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out.extend_from_slice(data);
    out
}

/// The vertex function's signature: `(float2 position, uchar4 colour, float factor)`.
///
/// The colour row is a `float` register because the guest's `R8G8B8A8_UNORM`
/// element is fetched into one; D3D12 matches a layout element to a shader
/// input by register class, not by storage type.
fn signature_container() -> Vec<u8> {
    container(
        b"ISG1",
        &isg1(&[
            SignatureRow {
                name: "A",
                component_type: D3D_COMPONENT_FLOAT,
                mask: 0x03,
                system_value: 0,
            },
            SignatureRow {
                name: "B",
                component_type: D3D_COMPONENT_FLOAT,
                mask: 0x0f,
                system_value: 0,
            },
            SignatureRow {
                name: "C",
                component_type: D3D_COMPONENT_FLOAT,
                mask: 0x01,
                system_value: 0,
            },
        ]),
    )
}

fn format(group: u8, components: u8) -> VertexFormat {
    VertexFormat::with_components(group, components).expect("a supported fixture format")
}

/// A descriptor built in `entries` order over one 16-byte interleaved slot.
fn descriptor(entries: &[(u8, VertexFormat, u32)]) -> VertexLayout {
    let attributes = entries
        .iter()
        .map(|(index, format, offset)| VertexAttribute {
            index: *index,
            format: *format,
            offset: *offset,
            buffer_index: 0,
            stride: STRIDE,
        })
        .collect();
    VertexLayout::from_attributes_and_slots(
        attributes,
        vec![VertexSlot {
            buffer_index: 0,
            stride: STRIDE,
            step_function: VertexStepFunction::PerVertex,
            step_rate: 1,
        }],
    )
    .expect("a fixture descriptor")
}

/// Today's mapping: the guest's declaration order, `(colour, position)`. The
/// colour lands in the slot the program reads as its position and vice versa.
fn declaration_order_layout() -> VertexLayout {
    descriptor(&[
        (FIRST_ATTRIBUTE, format(VertexFormat::UNORM8, 4), 0),
        (SECOND_ATTRIBUTE, format(VertexFormat::FLOAT, 2), 8),
        (13, format(VertexFormat::FLOAT, 1), 4),
    ])
}

/// The signature order: `(position, colour)`, the only one the program reads.
fn signature_order_layout() -> VertexLayout {
    descriptor(&[
        (FIRST_ATTRIBUTE, format(VertexFormat::FLOAT, 2), 8),
        (SECOND_ATTRIBUTE, format(VertexFormat::UNORM8, 4), 0),
        (13, format(VertexFormat::FLOAT, 1), 4),
    ])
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

/// One interleaved stream: `uchar_norm4` colour at offset 0, `float2` position
/// at offset 8, and a float factor at offset 4, 16 bytes per vertex.
fn vertex_stream() -> Vec<u8> {
    let mut bytes = Vec::with_capacity(CORNERS.len() * STRIDE as usize);
    for corner in CORNERS {
        let mut vertex = vec![0u8; STRIDE as usize];
        vertex[0..4].copy_from_slice(&TINT);
        vertex[4..8].copy_from_slice(&1f32.to_le_bytes());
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

/// One pass that clears `target`, binds the fixture stream and encodes one
/// indexed draw of `pipeline`.
fn one_draw_commands(target: u64, pipeline: u64) -> Vec<CommandV3> {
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
    ]
}

/// The fixture's exact coverage: one quadrant of red, nothing else drawn.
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
    assert_eq!(pixels[48 * EDGE as usize + 8], DRAWN, "{label}: inside");
    assert_eq!(pixels[48 * EDGE as usize + 56], CLEAR, "{label}: right of it");
    assert_eq!(pixels[16 * EDGE as usize + 8], CLEAR, "{label}: above it");
}

/// Submits one draw and returns its own armed visibility row.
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
        .expect("the stage-in submission must execute");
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
fn the_stage_in_slot_is_addressed_by_signature_order() {
    let started = Instant::now();
    let dir = TempDir::new("stage-in-signature");
    let Some(library) = compile_metallib(dir.path(), "stage_in", STAGE_IN_MSL) else {
        eprintln!("PARTIAL: Apple Metal toolchain (metal/metallib) not found; proof skipped");
        return;
    };

    // SAFETY: this binary runs with `--test-threads=1`, so no other test reads
    // or writes the flag concurrently.
    unsafe { std::env::set_var(trace::DRAW_TRACE_ENV, "1") };
    trace::reset();
    device::reset_draw_visibility();
    let refusals_before = victory_metal::macos::vertex_layout::stage_in_refusals();

    let transport = match DirectMetalTransport::new() {
        Ok(transport) => transport,
        Err(error) => {
            eprintln!("PARTIAL: no Metal device ({error}); proof skipped");
            return;
        }
    };
    let info = transport.device_info().expect("device info");
    eprintln!("stage: device {}", info.name_str());

    // --- The CPU decision: declaration order is refused by name -----------
    let signature = signature_elements(&signature_container())
        .expect("the fixture signature parses")
        .expect("the fixture carries an ISG1 part");
    assert_eq!(signature.len(), 3, "three signature rows");
    assert!(signature.iter().all(|row| !row.system_value));
    assert_eq!(signature[0].components, 2, "the first row is the float2");
    assert_eq!(signature[1].components, 4, "the second row is the uchar4");

    let declaration = StageInComparison::compare(&declaration_order_layout(), &signature);
    assert_eq!(
        declaration.verdict(),
        StageInVerdict::OrderMismatch,
        "the guest's declaration order is the signature order transposed: {declaration:?}"
    );
    assert_eq!(declaration.refusal_word(), Some(STAGE_IN_ORDER_MISMATCH));
    assert_eq!(declaration.guest_attributes(), 3);
    assert_eq!(declaration.signature_attributes(), 3);

    use victory_metal::input_semantics::identity;
    let semantics = signature_semantics(&signature_container()).unwrap();
    let remapped = declaration_order_layout()
        .reorder_to_signature(&[identity(b"B", 1), identity(b"a", 0), identity(b"C", 2)], &semantics)
        .expect("a three-attribute semantic permutation");
    assert_eq!(remapped, signature_order_layout());

    let ordered = StageInComparison::compare(&signature_order_layout(), &signature);
    assert_eq!(
        ordered.verdict(),
        StageInVerdict::Match,
        "a descriptor built in signature order is what the program reads: {ordered:?}"
    );
    assert_eq!(ordered.refusal_word(), None);
    eprintln!(
        "stage: the guard names declaration order {} and accepts signature order {}",
        declaration.verdict().word(),
        ordered.verdict().word()
    );

    // --- The hardware decision: declaration order covers nothing ----------
    let targets = [
        ("declaration", ALLOC_TARGET_DECLARATION, HANDLE_DECLARATION_ORDER),
        ("signature", ALLOC_TARGET_SIGNATURE, HANDLE_SIGNATURE_ORDER),
    ]
    .into_iter()
    .map(|(label, allocation, handle)| {
        let target = transport
            .create_render_target_2d(EDGE, EDGE, PixelFormat::Rgba8Unorm)
            .expect("colour target");
        let id = transport
            .register_render_target(&target)
            .expect("register target");
        (label, allocation, handle, target, id)
    })
    .collect::<Vec<_>>();

    let mut installed = Vec::new();
    for (label, _, handle, _, _) in &targets {
        let layout = if *label == "declaration" {
            declaration_order_layout()
        } else {
            remapped.clone()
        };
        let state = PipelineState {
            color_formats: vec![TextureFormat::Rgba8Unorm],
            depth_format: None,
            fragment_entry: Some("stage_in_fragment".to_string()),
            vertex_layout: Some(layout),
            rasterizer: Some(rasterizer()),
            ..PipelineState::default()
        }
        .encode(PipelineStage::Graphics);
        let outcome = transport.register_content_hashed_graphics_pipeline(
            *handle,
            &library,
            "stage_in_vertex",
            &state,
            PipelineAbi::default(),
        );
        installed.push((*label, outcome));
    }

    // The declaration-order descriptor must either be refused outright (Metal
    // rejects a descriptor that contradicts the function's attribute formats)
    // or encode a draw that covers nothing. Never both, never neither.
    let declaration_refused = installed
        .iter()
        .find(|(label, _)| *label == "declaration")
        .and_then(|(_, outcome)| outcome.as_ref().err().map(ToString::to_string));
    let signature_installed = installed
        .iter()
        .find(|(label, _)| *label == "signature")
        .is_some_and(|(_, outcome)| outcome.is_ok());
    assert!(
        signature_installed,
        "the signature-order descriptor must install: {installed:?}"
    );

    let mut index_page = HostPage::new(16 * 1024);
    index_page.write(0, &index_bytes());
    let mut stream_page = HostPage::new(16 * 1024);
    stream_page.write(0, &vertex_stream());
    // SAFETY: both pages outlive every submission made below.
    let index_id = unsafe { transport.register_zerocopy(index_page.raw(), 16 * 1024) }
        .expect("index page registers");
    let stream_id = unsafe { transport.register_zerocopy(stream_page.raw(), 16 * 1024) }
        .expect("vertex page registers");

    let mut allocations = HashMap::new();
    allocations.insert((ALLOC_INDEX, 1u32), index_id);
    allocations.insert((ALLOC_STREAM, 1u32), stream_id);
    for (_, allocation, _, _, id) in &targets {
        allocations.insert((*allocation, 1u32), VmBufferId(id.0));
    }

    // Declaration order: refused, or a draw that covers zero pixels.
    let declaration_pixels = match &declaration_refused {
        Some(reason) => {
            eprintln!("stage: Metal refused the declaration-order descriptor: {reason}");
            0
        }
        None => {
            let row = submit_one_draw(
                &transport,
                &allocations,
                3000,
                one_draw_commands(ALLOC_TARGET_DECLARATION, HANDLE_DECLARATION_ORDER),
                "declaration order",
            );
            let pixels = transport
                .read_render_target_rgba8(&targets[0].3)
                .expect("colour readback");
            let drawn = pixels.iter().filter(|pixel| **pixel == DRAWN).count();
            assert_eq!(
                drawn, 0,
                "a declaration-order descriptor must cover no pixel; it covered {drawn} \
                 (samples passed {})",
                row.samples_passed
            );
            assert_eq!(
                pixels.iter().filter(|pixel| **pixel == CLEAR).count(),
                PIXELS,
                "the clear colour must be untouched by a draw that covers nothing"
            );
            drawn
        }
    };

    // Signature order: the exact quadrant, with an armed sample that passed.
    let (label, allocation, handle, target, _) = &targets[1];
    assert_eq!(*label, "signature");
    let row = submit_one_draw(
        &transport,
        &allocations,
        3001,
        one_draw_commands(*allocation, *handle),
        "signature order",
    );
    assert_eq!(row.pipeline_id, HANDLE_SIGNATURE_ORDER, "the drawn pipeline");
    assert!(
        row.samples_passed > 0,
        "the signature-order draw must pass a visibility sample: {row:?}"
    );
    let pixels = transport
        .read_render_target_rgba8(target)
        .expect("colour readback");
    assert_exact_quadrant(&pixels, "signature order");
    let signature_pixels = pixels.iter().filter(|pixel| **pixel == DRAWN).count();
    assert_eq!(signature_pixels, QUADRANT_PIXELS);

    // The guard refused nothing here: it is a registration-time decision, and
    // this proof drives the registry directly to measure both descriptors.
    assert_eq!(
        victory_metal::macos::vertex_layout::stage_in_refusals(),
        refusals_before,
        "the hardware proof must not advance the refusal counter"
    );

    transport
        .unregister_buffer(index_id)
        .expect("unregister the index page");
    transport
        .unregister_buffer(stream_id)
        .expect("unregister the vertex page");

    eprintln!(
        "stage-in order proof: declaration_order={declaration_pixels} \
         signature_order={signature_pixels} pixels remapped_attributes=3"
    );
    let elapsed = started.elapsed();
    eprintln!(
        "stage-in order on {}: signature order covered {} of {} pixels with {} visibility \
         samples, declaration order covered {} ({}), elapsed {:?}",
        info.name_str(),
        signature_pixels,
        PIXELS,
        row.samples_passed,
        declaration_pixels,
        declaration_refused
            .as_deref()
            .unwrap_or("installed, covered nothing"),
        elapsed,
    );
    assert!(
        elapsed < Duration::from_secs(20),
        "the proof must finish in under 20 s, took {elapsed:?}"
    );
}
