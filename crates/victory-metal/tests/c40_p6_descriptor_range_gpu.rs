//! Cycle 40 hardware proof for the translated glyph-record descriptor range.
//!
//! The live text vertex program reads a descriptor from the translated heap at
//! index `0x400 >> 5 = 32`, and that descriptor names a structured buffer of
//! 64-byte records. The view declares only two records (`NumElements = 2`,
//! `len = 0x80`), but the selector indexes up to record 255. The console reads
//! the underlying resource past the declared count; a translated table that
//! carries only `NumElements * element` bytes stops the shader at the declared
//! records.
//!
//! This file reproduces that shape on the real GPU with the host's own
//! translated-heap encoding: one synthetic Srv descriptor table bound as a
//! translated heap slice, one 24-byte `{address, 0, valid_length}` descriptor
//! at heap index 32 (the host writes the table entry's valid byte length
//! there), and one shader that selects record 200.
//!
//! * `case=fixed`: the entry carries the resource's reachable extent (256
//!   records, 16,384 bytes). Record 200 scales the quad to `0.5`: the quad ends
//!   inside the target, `right_edge=0`, `interior=64/64`.
//! * `case=negative-control`: the same table and records, but the entry carries
//!   only the declared two records (128 bytes), the pre-fix shape. A load at
//!   record 200 is outside that valid length and reads the declared first
//!   record (scale `7.0`), so the quad reaches the last column: `right_edge=64`.
//!
//! Each case prints one line:
//!
//! ```text
//! c40 verdict: case=fixed binding=reachable declared_records=2 reachable_records=256 selector=200 right_edge=0 interior=64/64
//! c40 verdict: case=negative-control binding=declared declared_records=2 reachable_records=256 selector=200 right_edge=64 interior=64/64
//! ```
//!
//! Clean-room: one synthetic record buffer, one synthetic shader, one index
//! page. No guest binary, asset, path or dump.
//!
//! ```text
//! export PATH="/opt/homebrew/opt/rustup/bin:$PATH";
//! cargo test --locked -p victory-metal --target aarch64-apple-darwin \
//!   --test c40_p6_descriptor_range_gpu -- --test-threads=1 --nocapture
//! ```
#![cfg(target_os = "macos")]

use std::collections::HashMap;
use std::ffi::c_void;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::ptr::null_mut;
use std::time::{SystemTime, UNIX_EPOCH};

use victory_metal::macos::bindings::{
    DescriptorTableKind, ReflectedStage, RootParameterKind, RootParameterSpec, RootSignatureLayout,
};
use victory_metal::macos::device::{DirectMetalTransport, PipelineAbi};
use victory_metal::macos::registry::{PipelineStage, PipelineState, TextureFormat};
use victory_metal::wire::{BufferBinding, ReplyStatus};
use victory_metal::wire_v3::{
    BeginRenderPass, ColorAttachment, CommandV3, DescriptorKind, DescriptorTableEntryV3,
    DescriptorTableV3, DrawIndexedState, IndexBufferBinding, IndexFormat, LoadOp, PipelineRef,
    PrimitiveTopology, ScissorRect, StoreOp, SubmissionV3, TRANSLATED_HEAP_SET, UserDataStage,
    Viewport, translated_heap_register,
};
use victory_metal::{MetalError, MetalTransport, VmBufferId};

/// Small surface: the verdict is per-row, not per-pixel-count.
const WIDTH: u32 = 256;
const HEIGHT: u32 = 64;
const PIXELS: usize = (WIDTH as usize) * (HEIGHT as usize);
/// The clear the pass starts from.
const CLEAR_FLOAT: [f64; 4] = [0.0, 0.0, 0.0, 1.0];
/// The drawn colour: `(0.5, 0, 0.5, 1)`, exact in unorm8.
const COLOUR: [u8; 4] = [128, 0, 128, 255];

const TARGET: u64 = 0xC400;
const RECORDS: u64 = 0xC401;
const INDEX: u64 = 0xC402;
const PAGE_BYTES: usize = 16 * 1024;

/// One glyph record: four 16-byte rows. `m0.x` is the x scale the shader reads.
const RECORD_BYTES: usize = 64;
/// The record table the console's selector reaches: 256 records = 16 KiB.
const REACHABLE_RECORDS: u64 = 256;
const REACHABLE_BYTES: u64 = REACHABLE_RECORDS * RECORD_BYTES as u64;
/// The view's declared count and span (the live audit's `len=0x80`).
const DECLARED_RECORDS: u64 = 2;
const DECLARED_BYTES: u64 = DECLARED_RECORDS * RECORD_BYTES as u64;
/// The selected record: beyond the declared two, inside the resource.
const SELECTOR: u32 = 200;
/// The translated heap index `0x400 >> 5` the live program computes.
const HEAP_INDEX: u32 = 32;
/// Record 0 is the pre-fix shape; record 200 is the intended one.
const EXTRUDING_SCALE: f32 = 7.0;
const FIXED_SCALE: f32 = 0.5;

/// Reads descriptor `heap[32]` (the live `0x400 >> 5`), then record 200 of the
/// buffer it names. A load outside the descriptor's valid byte length reads
/// the declared first record: this is the truncated table's shape (the view
/// declares two records, so the shader never sees record 200).
const MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct Record {
    float4 m0;
    float4 m1;
    float4 m2;
    float4 m3;
};

// The converter's 24-byte address descriptor: the third field carries the
// valid byte length; a load outside it reads the declared element.
struct Desc {
    device const Record *data;
    long reserved0;
    long valid_bytes;
};

struct VOut {
    float4 position [[position]];
};

vertex VOut range_vertex(constant Desc *heap [[buffer(0)]],
                         uint vid [[vertex_id]]) {
    const uint heap_index = 32;   // the live dword 0x400 >> 5
    const uint selector = 200;    // a record past the declared two
    Desc d = heap[heap_index];
    uint record = selector;
    if ((selector + 1) * 64 > uint(d.valid_bytes)) {
        record = 0;               // the pre-fix table exposes only its view
    }
    float scale = d.data[record].m0.x;
    float2 corners[4] = { float2(-1.0, -1.0), float2(1.0, -1.0),
                          float2(1.0, 1.0), float2(-1.0, 1.0) };
    float2 p = corners[vid];
    p.x *= scale;
    VOut out;
    out.position = float4(p, 0.0, 1.0);
    return out;
}

fragment float4 range_fragment() {
    return float4(0.5, 0.0, 0.5, 1.0);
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
        let path = std::env::temp_dir().join(format!(
            "victory-{label}-{}-{stamp}",
            std::process::id()
        ));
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

/// A page-aligned zero-copy host page: the guest-side allocation the title
/// writes and the Metal buffer the host binds.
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
        // SAFETY: `self.ptr` came from `posix_memalign`; the transport no
        // longer references it once its guard has dropped.
        unsafe { free(self.ptr) };
    }
}

/// One 64-byte record: `m0.x` is the x scale the shader reads.
fn record_bytes(scale: f32) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(RECORD_BYTES);
    bytes.extend_from_slice(&scale.to_le_bytes());
    for _ in 1..16 {
        bytes.extend_from_slice(&0.0f32.to_le_bytes());
    }
    bytes
}

/// A reached record buffer: record 0 extrudes, record 200 is contained.
fn record_page() -> HostPage {
    let mut page = HostPage::new(PAGE_BYTES);
    page.write(0, &record_bytes(EXTRUDING_SCALE));
    page.write(
        SELECTOR as usize * RECORD_BYTES,
        &record_bytes(FIXED_SCALE),
    );
    page
}

/// One reflected Srv descriptor table at flattened parameter 0. The shader
/// reads the translated heap directly (`buffer(0)`), exactly as the converted
/// program does; the field only makes the wire slice addressable.
fn table_abi() -> PipelineAbi {
    let layout = RootSignatureLayout::from_parameters(
        ReflectedStage::Vertex,
        &[
            RootParameterSpec {
                kind: RootParameterKind::DescriptorTable(DescriptorTableKind::ShaderResourceView),
                size: 8,
                register: 0,
                space: 0,
            },
            // The translated USER_DATA block: its declaration is what makes
            // the stage's translated heap active and bound at `buffer(0)`.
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

fn register_pipeline(transport: &DirectMetalTransport, metallib: &[u8], handle: u64) {
    let pipeline_state = PipelineState {
        color_formats: vec![TextureFormat::Rgba8Unorm],
        depth_format: None,
        fragment_entry: Some("range_fragment".to_string()),
        ..Default::default()
    }
    .encode(PipelineStage::Graphics);
    transport
        .register_content_hashed_graphics_pipeline(
            handle,
            metallib,
            "range_vertex",
            &pipeline_state,
            table_abi(),
        )
        .expect("content-hashed graphics pipeline must register");
}

struct Fixture {
    transport: DirectMetalTransport,
    target: victory_metal::macos::render::RenderTarget,
    allocations: HashMap<(u64, u32), VmBufferId>,
    index: IndexBufferBinding,
    /// Kept alive for the registered zero-copy binding's lifetime.
    _index_page: HostPage,
}

fn fixture() -> Option<Fixture> {
    let transport = match DirectMetalTransport::new() {
        Ok(transport) => transport,
        Err(MetalError::DeviceUnavailable) => {
            eprintln!("SKIP: no Metal device is available; the range proof did not run");
            return None;
        }
        Err(error) => panic!("Metal transport must open: {error}"),
    };
    let target = transport
        .create_render_target_2d(
            WIDTH,
            HEIGHT,
            victory_metal::macos::render::PixelFormat::Rgba8Unorm,
        )
        .expect("colour target creates");
    let handle = transport
        .register_render_target(&target)
        .expect("render target registers");
    let mut allocations = HashMap::new();
    allocations.insert((TARGET, 1u32), VmBufferId(handle.0));

    let mut indices = HostPage::new(PAGE_BYTES);
    indices.write(0, &[0u8, 0, 1, 0, 2, 0, 0, 0, 2, 0, 3, 0]);
    // SAFETY: `indices` is a live page-aligned page that outlives the
    // submission, and its length is one page.
    let index_handle = unsafe { transport.register_zerocopy(indices.raw(), PAGE_BYTES) }
        .expect("index page must register");
    allocations.insert((INDEX, 1), index_handle);
    let index = IndexBufferBinding {
        allocation_id: INDEX,
        generation: 1,
        offset: 0,
        length: 12,
        format: IndexFormat::Uint16,
    };

    Some(Fixture {
        transport,
        target,
        allocations,
        index,
        _index_page: indices,
    })
}

/// One pass, one quad, with the record descriptor's valid byte length set to
/// `length`.
fn draw_over(length: u64, index: &IndexBufferBinding, pipeline: u64) -> Vec<CommandV3> {
    vec![
        CommandV3::BeginRenderPass(BeginRenderPass {
            colors: vec![ColorAttachment {
                view_format: 0,
                allocation_id: TARGET,
                generation: 1,
                mip_level: 0,
                slice: 0,
                load: LoadOp::Clear,
                store: StoreOp::Store,
                clear_color: CLEAR_FLOAT,
            }],
            depth_stencil: None,
        }),
        CommandV3::SetGraphicsPipeline(PipelineRef {
            pipeline_id: pipeline,
        }),
        CommandV3::SetViewport(Viewport {
            x: 0.0,
            y: 0.0,
            width: f64::from(WIDTH),
            height: f64::from(HEIGHT),
            near: 0.0,
            far: 1.0,
        }),
        CommandV3::SetScissor(ScissorRect {
            x: 0,
            y: 0,
            width: WIDTH,
            height: HEIGHT,
        }),
        CommandV3::SetPrimitiveTopology(PrimitiveTopology::TriangleList),
        CommandV3::SetIndexBuffer(index.clone()),
        CommandV3::SetDescriptorTable(DescriptorTableV3 {
            set: TRANSLATED_HEAP_SET + 0,
            base_register: translated_heap_register(UserDataStage::Vertex.mask(), 0),
            kind: DescriptorKind::Srv,
            bindings: vec![DescriptorTableEntryV3::Buffer(BufferBinding {
                allocation_id: RECORDS,
                generation: 1,
                offset: 0,
                length,
            })],
        }),
        CommandV3::DrawIndexed(DrawIndexedState {
            index_count: 6,
            instance_count: 1,
            start_index: 0,
            base_vertex: 0,
            start_instance: 0,
        }),
        CommandV3::EndRenderPass,
    ]
}

fn submit(fixture: &Fixture, commands: Vec<CommandV3>, sequence: u32) -> Vec<u8> {
    let (reply, _stats) = fixture
        .transport
        .submit_v3_with_stats(
            &SubmissionV3 {
                sequence,
                list: None,
                commands,
            },
            &fixture.allocations,
        )
        .expect("submission executes");
    assert_eq!(reply.status, ReplyStatus::Ok, "submission status");
    fixture.transport.wait_for_gpu().expect("GPU completes");
    fixture
        .transport
        .read_render_target_bytes(&fixture.target)
        .expect("readback")
}

fn pixel(pixels: &[u8], x: usize, y: usize) -> [u8; 4] {
    let at = (y * WIDTH as usize + x) * 4;
    [pixels[at], pixels[at + 1], pixels[at + 2], pixels[at + 3]]
}

/// Rows whose last column carries the drawn colour, and rows whose three
/// interior columns all do.
fn measure(pixels: &[u8]) -> (usize, usize) {
    let interior = [
        WIDTH as usize * 2 / 5,
        WIDTH as usize / 2,
        WIDTH as usize * 3 / 5,
    ];
    let right_edge = (0..HEIGHT as usize)
        .filter(|&y| pixel(pixels, WIDTH as usize - 1, y) == COLOUR)
        .count();
    let interior = (0..HEIGHT as usize)
        .filter(|&y| interior.iter().all(|&x| pixel(pixels, x, y) == COLOUR))
        .count();
    (right_edge, interior)
}

#[test]
fn a_translated_table_reaches_the_resource_past_the_declared_element_count() {
    let Some(mut fixture) = fixture() else {
        return;
    };
    let dir = TempDir::new("c40-range");
    let Some(metallib) = compile_metallib(dir.path(), "range", MSL) else {
        eprintln!(
            "SKIP: Apple Metal toolchain (metal/metallib) not found; the range proof did not run"
        );
        return;
    };

    let records = record_page();
    // SAFETY: `records` is a live page-aligned page that outlives the
    // submissions; the transport keeps the registered Metal buffer.
    let records_handle = unsafe { fixture.transport.register_zerocopy(records.raw(), PAGE_BYTES) }
        .expect("record page must register");
    fixture.allocations.insert((RECORDS, 1), records_handle);

    let pipeline = 0xC40_0001;
    register_pipeline(&fixture.transport, &metallib, pipeline);

    // Fixed: the binding carries the reachable extent. Control: the declared
    // two-record span, the pre-fix translated table.
    let fixed = submit(
        &fixture,
        draw_over(REACHABLE_BYTES, &fixture.index, pipeline),
        1,
    );
    let control = submit(
        &fixture,
        draw_over(DECLARED_BYTES, &fixture.index, pipeline),
        2,
    );

    let (fixed_edge, fixed_interior) = measure(&fixed);
    let (control_edge, control_interior) = measure(&control);

    let device = fixture
        .transport
        .device_info()
        .ok()
        .map(|info| {
            let end = info
                .name
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(info.name.len());
            String::from_utf8_lossy(&info.name[..end]).into_owned()
        })
        .unwrap_or_else(|| "unknown".to_string());

    eprintln!(
        "c40 verdict: case=fixed binding=reachable declared_records={DECLARED_RECORDS} \
         reachable_records={REACHABLE_RECORDS} selector={SELECTOR} right_edge={fixed_edge} \
         interior={fixed_interior}/{HEIGHT}"
    );
    eprintln!(
        "c40 verdict: case=negative-control binding=declared declared_records={DECLARED_RECORDS} \
         reachable_records={REACHABLE_RECORDS} selector={SELECTOR} right_edge={control_edge} \
         interior={control_interior}/{HEIGHT}"
    );
    eprintln!(
        "c40 detail: device={device} fixed_length={REACHABLE_BYTES} \
         control_length={DECLARED_BYTES} record_bytes={RECORD_BYTES} heap_index={HEAP_INDEX} \
         pixels={WIDTH}x{HEIGHT}"
    );

    assert_eq!(
        fixed_edge, 0,
        "the reachable binding must read record {SELECTOR} and stop before the last column"
    );
    assert_eq!(
        fixed_interior, HEIGHT as usize,
        "the fixed draw must cover a non-vacuous interior"
    );
    assert_eq!(
        control_edge, HEIGHT as usize,
        "the declared-only binding is the pre-fix shape and must extrude"
    );
    assert_eq!(
        control_interior, HEIGHT as usize,
        "the control still covers the interior"
    );
    let _ = PIXELS;
}
