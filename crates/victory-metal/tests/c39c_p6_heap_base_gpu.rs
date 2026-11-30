//! Cycle 39C hardware proof for the translated glyph-table heap index.
//!
//! The live text pipeline's vertex program reads its record table through
//! `createHandleFromHeap(value >> 5)`, where `value` is a user-data dword the
//! host fills with the translated heap byte offset of the table's run. The
//! translated heap's index base is 0: root slot 0 lives at index 32, so the
//! host writes `32 * 32 = 0x400`. The value is not the title's GPU descriptor
//! handle, so no heap base is subtracted.
//!
//! This file reproduces the rule on the real GPU with one synthetic heap: a
//! 64-byte header carrying the user-data dword, then 64-byte records. Record 0
//! is an extruding scale (7.0); record 32 is the contained scale (0.5). The
//! shader computes `index = word >> 5` and scales a quad by that record.
//!
//! * `case=heap-relative`: `word = 0x400` → index 32 → scale 0.5. The quad
//!   ends inside the target: `right_edge=0`, `interior=64/64`.
//! * `case=rebased-to-zero`: the same heap with the base subtracted
//!   (`word = 0`) → index 0 → scale 7.0. The quad reaches the last column:
//!   `right_edge=64`.
//!
//! Each case prints one line:
//!
//! ```text
//! c39c verdict: case=heap-relative value=0x400 index=32 right_edge=0 interior=64/64
//! c39c verdict: case=rebased-to-zero value=0x0 index=0 right_edge=64 interior=64/64
//! ```
//!
//! Clean-room: one synthetic heap buffer, one synthetic shader, one index
//! page. No guest binary, asset, path or dump.
//!
//! ```text
//! export PATH="/opt/homebrew/opt/rustup/bin:$PATH";
//! cargo test --locked -p victory-metal --target aarch64-apple-darwin \
//!   --test c39c_p6_heap_base_gpu -- --test-threads=1 --nocapture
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
    ReflectedStage, RootParameterKind, RootParameterSpec, RootSignatureLayout,
};
use victory_metal::macos::device::{DirectMetalTransport, PipelineAbi};
use victory_metal::macos::registry::{PipelineStage, PipelineState, TextureFormat};
use victory_metal::wire::ReplyStatus;
use victory_metal::wire_v3::{
    BeginRenderPass, ColorAttachment, CommandV3, DrawIndexedState, IndexBufferBinding, IndexFormat,
    LoadOp, PipelineRef, PrimitiveTopology, RootBufferView, ScissorRect, StoreOp, SubmissionV3,
    Viewport,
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

const TARGET: u64 = 0xC39C;
const HEAP_FIXED: u64 = 0xC39D;
const HEAP_CONTROL: u64 = 0xC39E;
const INDEX: u64 = 0xC39F;
const PAGE_BYTES: usize = 16 * 1024;
/// The record table starts after a 64-byte header holding the user-data dword.
const RECORD_BYTES: usize = 64;
const HEADER_BYTES: usize = 64;
/// The translated heap index root slot 0 occupies (the live value 0x400).
const HEAP_WORD: u32 = 0x400;
const HEAP_INDEX: u32 = HEAP_WORD >> 5;
/// Record 0 is the pre-fix shape; record 32 is the intended one.
const EXTRUDING_SCALE: f32 = 7.0;
const FIXED_SCALE: f32 = 0.5;
const HEAP_WORDS: usize = (HEADER_BYTES + 33 * RECORD_BYTES) / 4;

/// Reads the user-data dword from the heap's 64-byte header, recovers the
/// index with `>> 5`, and scales the quad by that 64-byte record's first
/// float. The record table follows the header at `heap[16]`.
const MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct VOut {
    float4 position [[position]];
};

struct HeapAbi {
    device const uint *words [[id(0)]];
};

vertex VOut heap_vertex(constant HeapAbi &abi [[buffer(2)]],
                        uint vid [[vertex_id]]) {
    uint word = abi.words[0];
    uint index = word >> 5;
    // 64-byte header = 16 dwords; each 64-byte record = 16 dwords.
    float scale = as_type<float>(abi.words[16 + index * 16]);
    float2 corners[4] = { float2(-1.0, -1.0), float2(1.0, -1.0),
                          float2(1.0, 1.0), float2(-1.0, 1.0) };
    float2 p = corners[vid];
    p.x *= scale;
    VOut out;
    out.position = float4(p, 0.0, 1.0);
    return out;
}

fragment float4 heap_fragment() {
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

/// One synthetic translated heap: a 64-byte header holding the user-data
/// dword, then 64-byte records. Record 0 extrudes, record 32 is contained.
fn heap_page(word: u32) -> HostPage {
    let mut page = HostPage::new(PAGE_BYTES);
    page.write(0, &word.to_le_bytes());
    page.write(HEADER_BYTES, &EXTRUDING_SCALE.to_le_bytes());
    page.write(
        HEADER_BYTES + HEAP_INDEX as usize * RECORD_BYTES,
        &FIXED_SCALE.to_le_bytes(),
    );
    page
}

/// One declared root CBV at flattened parameter 0, in the translated root-CBV
/// space the converter binds a root view's address in.
fn root_cbv_abi() -> PipelineAbi {
    let layout = RootSignatureLayout::from_parameters(
        ReflectedStage::Vertex,
        &[RootParameterSpec {
            kind: RootParameterKind::ConstantBufferView,
            size: 8,
            register: 0,
            space: 0,
        }],
    )
    .expect("vertex root signature must build");
    PipelineAbi::graphics(Some(layout), None)
}

fn register_pipeline(transport: &DirectMetalTransport, metallib: &[u8], handle: u64) {
    let pipeline_state = PipelineState {
        color_formats: vec![TextureFormat::Rgba8Unorm],
        depth_format: None,
        fragment_entry: Some("heap_fragment".to_string()),
        ..Default::default()
    }
    .encode(PipelineStage::Graphics);
    transport
        .register_content_hashed_graphics_pipeline(
            handle,
            metallib,
            "heap_vertex",
            &pipeline_state,
            root_cbv_abi(),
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
            eprintln!("SKIP: no Metal device is available; the heap proof did not run");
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

/// One pass, one quad, with the heap bound as root slot 0.
fn draw_over(heap: RootBufferView, index: &IndexBufferBinding, pipeline: u64) -> Vec<CommandV3> {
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
        CommandV3::SetRootBufferView(heap),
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
fn a_table_user_data_dword_indexes_the_translated_heap_without_rebasing() {
    let Some(mut fixture) = fixture() else {
        return;
    };
    let dir = TempDir::new("c39c-heap");
    let Some(metallib) = compile_metallib(dir.path(), "heap", MSL) else {
        eprintln!("SKIP: Apple Metal toolchain (metal/metallib) not found; the heap proof did not run");
        return;
    };

    let fixed = heap_page(HEAP_WORD);
    let control = heap_page(0);
    // The header word is the only difference; both pages keep the same
    // records (0 extrudes, 32 is contained).

    // SAFETY: both pages are live page-aligned pages that outlive the
    // submissions; the transport keeps the registered Metal buffers.
    let fixed_handle = unsafe { fixture.transport.register_zerocopy(fixed.raw(), PAGE_BYTES) }
        .expect("fixed heap page must register");
    let control_handle = unsafe { fixture.transport.register_zerocopy(control.raw(), PAGE_BYTES) }
        .expect("control heap page must register");
    fixture.allocations.insert((HEAP_FIXED, 1), fixed_handle);
    fixture.allocations.insert((HEAP_CONTROL, 1), control_handle);

    let pipeline = 0xC39C_0001;
    register_pipeline(&fixture.transport, &metallib, pipeline);

    let view = |allocation_id| RootBufferView {
        slot: 0,
        allocation_id,
        generation: 1,
        offset: 0,
        length: HEAP_WORDS as u64 * 4,
    };

    let fixed_pixels = submit(&fixture, draw_over(view(HEAP_FIXED), &fixture.index, pipeline), 1);
    let control_pixels = submit(
        &fixture,
        draw_over(view(HEAP_CONTROL), &fixture.index, pipeline),
        2,
    );

    let (fixed_edge, fixed_interior) = measure(&fixed_pixels);
    let (control_edge, control_interior) = measure(&control_pixels);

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
        "c39c verdict: case=heap-relative value={HEAP_WORD:#x} index={HEAP_INDEX} \
         right_edge={fixed_edge} interior={fixed_interior}/{HEIGHT}"
    );
    eprintln!(
        "c39c verdict: case=rebased-to-zero value=0x0 index=0 right_edge={control_edge} \
         interior={control_interior}/{HEIGHT}"
    );
    eprintln!(
        "c39c detail: device={device} fixed_edge={fixed_edge} control_edge={control_edge} \
         heap_word={HEAP_WORD:#x} heap_index={HEAP_INDEX} pixels={WIDTH}x{HEIGHT}"
    );

    assert_eq!(
        fixed_edge, 0,
        "the host-relative 0x400 must stop before the last column"
    );
    assert_eq!(
        fixed_interior, HEIGHT as usize,
        "the fixed draw must cover a non-vacuous interior"
    );
    assert_eq!(
        control_edge, HEIGHT as usize,
        "re-basing the value to 0 reads the extruding record"
    );
    assert_eq!(
        control_interior, HEIGHT as usize,
        "the control still covers the interior"
    );
    let _ = PIXELS;
}
