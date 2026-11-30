//! Hardware proof for the root-view range (cycle 41, wave 41B).
//!
//! Boot #100 refused a submission whose translated root-view heap slice carried
//! `offset + length` as a *length*: a view at in-allocation offset 5,368,512,512
//! with length 65,536 produced `5,368,578,048`, past the wire's
//! `MAX_RESOURCE_LEN` (4 GiB). The value was the view's end offset, not its
//! length.
//!
//! This proof drives the accepted shape on the real GPU: a root constant-buffer
//! view deep inside its allocation, bound as `(offset = deep, length = small)`.
//! The numbers are chosen so an end-as-length encoding could not pass: with
//! `offset = 49,152` and `length = 64`, a length of `offset + length = 49,216`
//! at offset 49,152 would end at 98,368, past the 65,536-byte allocation, and
//! the host would refuse it. The draw rasterises the view's own bytes, so a
//! pass proves both the offset and the length were read as such.
//!
//! The negative control binds `offset = 49,152, length = 20,000`, whose end
//! (69,152) overruns the allocation. The host must refuse it by name
//! (`unknown_handle_site = buffer`) and do no GPU work.
//!
//! Verdict lines are greppable: every case prints `c41range verdict: …`.
//!
//! Run serialised:
//! ```text
//! cargo test --locked -p victory-metal --target aarch64-apple-darwin \
//!   --test c41_root_view_range_gpu -- --test-threads=1 --nocapture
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
use victory_metal::macos::device::{
    DirectMetalTransport, PipelineAbi, last_unknown_site,
};
use victory_metal::macos::registry::{PipelineStage, PipelineState, TextureFormat};
use victory_metal::wire::{ReplyStatus, MAX_RESOURCE_LEN};
use victory_metal::wire_v3::{
    BeginRenderPass, ColorAttachment, CommandV3, DrawState, LoadOp, PipelineRef, PrimitiveTopology,
    RootBufferView, ScissorRect, StoreOp, SubmissionV3, Viewport,
};
use victory_metal::{MetalError, MetalTransport, VmBufferId};

const EDGE: u32 = 64;
const PIXELS: usize = (EDGE * EDGE) as usize;
const TARGET: u64 = 0x7B00;
const VIEW_HANDLE: u64 = 0x7B10;
const PIPELINE_HANDLE: u64 = 0x7B20;
/// One 64 KiB zero-copy page: the allocation a translating producer resolves
/// the root view into.
const PAGE_BYTES: usize = 64 * 1024;
/// The view starts 48 KiB into its allocation: deep enough that an
/// end-as-length encoding overruns the page.
const VIEW_OFFSET: u64 = 48 * 1024;
/// Three clip-space corners, 48 bytes.
const CORNER_BYTES: u64 = 48;
const GREEN: [u8; 4] = [0, 255, 0, 255];

/// Vertex stage whose positions come only from the root CBV at `buffer(2)`.
/// The host binds `SetRootBufferView` there, so the bytes it reads are exactly
/// the bytes the wire range names.
const READ_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct Corners {
    device const float4 *tri [[id(0)]];
};

struct VOut {
    float4 position [[position]];
};

vertex VOut range_vertex(constant Corners &abi [[buffer(2)]],
                         uint vid [[vertex_id]]) {
    VOut out;
    out.position = abi.tri[vid];
    return out;
}

fragment float4 range_fragment() {
    return float4(0.0, 1.0, 0.0, 1.0);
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

/// A page-aligned zero-copy host page: the guest-side allocation the producer
/// resolves and the Metal buffer the host binds.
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
        // SAFETY: `posix_memalign` writes a valid 64 KiB-aligned allocation.
        let rc = unsafe { posix_memalign(&mut raw, 64 * 1024, len) };
        assert_eq!(rc, 0, "posix_memalign failed");
        assert!(!raw.is_null());
        // SAFETY: `raw` is a fresh allocation of `len` writable bytes.
        unsafe { std::ptr::write_bytes(raw.cast::<u8>(), 0, len) };
        Self { ptr: raw, len }
    }

    fn write(&mut self, offset: usize, bytes: &[u8]) {
        assert!(offset + bytes.len() <= self.len, "host page write out of bounds");
        // SAFETY: the write was checked in bounds and `self.ptr` is live.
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

fn float4_bytes(values: [f32; 4]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// The three clip-space corners the vertex stage fetches from the bound view.
fn corner_bytes() -> Vec<u8> {
    [
        float4_bytes([-1.0, -1.0, 0.0, 1.0]),
        float4_bytes([3.0, -1.0, 0.0, 1.0]),
        float4_bytes([-1.0, 3.0, 0.0, 1.0]),
    ]
    .concat()
}

/// One declared root CBV at flattened parameter 0, in the translated
/// root-CBV space the converter binds a root view's address in.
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

struct Fixture {
    transport: DirectMetalTransport,
    target: victory_metal::macos::render::RenderTarget,
    allocations: HashMap<(u64, u32), VmBufferId>,
}

fn fixture() -> Option<Fixture> {
    let transport = match DirectMetalTransport::new() {
        Ok(transport) => transport,
        Err(MetalError::DeviceUnavailable) => {
            eprintln!("SKIP: no Metal device is available; the c41 range proof did not run");
            return None;
        }
        Err(error) => panic!("Metal transport must open: {error}"),
    };
    let target = transport
        .create_render_target_2d(
            EDGE,
            EDGE,
            victory_metal::macos::render::PixelFormat::Rgba8Unorm,
        )
        .expect("colour target creates");
    let handle = transport
        .register_render_target(&target)
        .expect("render target registers");
    let mut allocations = HashMap::new();
    allocations.insert((TARGET, 1u32), VmBufferId(handle.0));
    Some(Fixture {
        transport,
        target,
        allocations,
    })
}

fn register_pipeline(transport: &DirectMetalTransport, dir: &Path, msl: &str) -> bool {
    let Some(metallib) = compile_metallib(dir, "range", msl) else {
        eprintln!(
            "SKIP: Apple Metal toolchain (metal/metallib) not found; the c41 range proof did not run"
        );
        return false;
    };
    let pipeline_state = PipelineState {
        color_formats: vec![TextureFormat::Rgba8Unorm],
        depth_format: None,
        fragment_entry: Some("range_fragment".to_string()),
        ..Default::default()
    }
    .encode(PipelineStage::Graphics);
    transport
        .register_content_hashed_graphics_pipeline(
            PIPELINE_HANDLE,
            &metallib,
            "range_vertex",
            &pipeline_state,
            root_cbv_abi(),
        )
        .expect("content-hashed graphics pipeline must register");
    true
}

/// One 64×64 pass: a full-screen triangle whose positions come from `view`.
fn draw_over(view: RootBufferView) -> Vec<CommandV3> {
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
                clear_color: [0.0, 0.0, 0.0, 1.0],
            }],
            depth_stencil: None,
        }),
        CommandV3::SetGraphicsPipeline(PipelineRef {
            pipeline_id: PIPELINE_HANDLE,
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
        CommandV3::SetRootBufferView(view),
        CommandV3::Draw(DrawState {
            vertex_count: 3,
            instance_count: 1,
            start_vertex: 0,
            start_instance: 0,
        }),
        CommandV3::EndRenderPass,
    ]
}

#[test]
fn a_deep_root_view_binds_and_samples_its_own_bytes_and_an_overrun_is_refused() {
    let dir = TempDir::new("c41-root-view-range");
    let Some(fx) = fixture() else {
        return;
    };
    if !register_pipeline(&fx.transport, dir.path(), READ_MSL) {
        return;
    }

    // The page's view bytes sit at VIEW_OFFSET; the rest of the page is zero.
    let mut page = HostPage::new(PAGE_BYTES);
    let corners = corner_bytes();
    page.write(VIEW_OFFSET as usize, &corners);
    // SAFETY: `page` is a live page-aligned allocation that outlives the
    // submissions, and its length is one page.
    let handle = unsafe { fx.transport.register_zerocopy(page.raw(), PAGE_BYTES) }
        .expect("root view page must register");
    let mut allocations = fx.allocations.clone();
    allocations.insert((VIEW_HANDLE, 1u32), handle);

    assert!(
        CORNER_BYTES <= MAX_RESOURCE_LEN,
        "the accepted view's length is inside the wire limit"
    );

    // Accepted: offset deep, length small. An end-as-length encoding
    // (49,216 at offset 49,152) would end past this 65,536-byte page and be
    // refused; the draw passing proves the host read a length.
    let accepted = RootBufferView {
        slot: 0,
        allocation_id: VIEW_HANDLE,
        generation: 1,
        offset: VIEW_OFFSET,
        length: CORNER_BYTES,
    };
    assert!(
        VIEW_OFFSET + accepted.length < PAGE_BYTES as u64,
        "the accepted view itself is inside the allocation"
    );
    let (reply, stats) = fx
        .transport
        .submit_v3_with_stats(
            &SubmissionV3 {
                sequence: 941,
                list: None,
                commands: draw_over(accepted),
            },
            &allocations,
        )
        .expect("the accepted submission is expressible");
    assert_eq!(
        reply.status,
        ReplyStatus::Ok,
        "an in-bounds deep view is accepted: {reply:?}"
    );
    fx.transport.wait_for_gpu().expect("GPU completes");
    assert_eq!(stats.render_encoders, 1, "the draw encoded");

    let pixels = fx
        .transport
        .read_render_target_rgba8(&fx.target)
        .expect("colour readback");
    assert_eq!(pixels.len(), PIXELS);
    for (index, pixel) in pixels.iter().enumerate() {
        assert_eq!(
            *pixel, GREEN,
            "the triangle's positions came from the view's own bytes; pixel {index}"
        );
    }
    eprintln!(
        "c41range verdict: accepted view offset={VIEW_OFFSET} length={CORNER_BYTES} \
         allocation={PAGE_BYTES} sampled=exact_green"
    );

    // Negative control: the same offset with a length whose end overruns the
    // allocation. A wire length of `offset + length` is exactly this shape, so
    // the refusal also proves such a frame never runs.
    let overrun = RootBufferView {
        slot: 0,
        allocation_id: VIEW_HANDLE,
        generation: 1,
        offset: VIEW_OFFSET,
        length: 20_000,
    };
    assert!(
        overrun.offset + overrun.length > PAGE_BYTES as u64,
        "the control overruns its allocation"
    );
    let (reply, stats) = fx
        .transport
        .submit_v3_with_stats(
            &SubmissionV3 {
                sequence: 942,
                list: None,
                commands: draw_over(overrun),
            },
            &allocations,
        )
        .expect("the overrun is an answered refusal, not a transport error");
    assert_eq!(
        reply.status,
        ReplyStatus::UnknownHandle,
        "an out-of-range view is refused before any GPU work: {reply:?}"
    );
    assert_eq!(
        last_unknown_site(),
        "buffer",
        "the refusal names the resolution site"
    );
    assert_eq!(
        stats.render_encoders, 0,
        "a refused range encodes no render pass"
    );
    eprintln!(
        "c41range verdict: overrun refused site=buffer offset={} length={} \
         allocation={PAGE_BYTES} render_encoders=0",
        overrun.offset, overrun.length
    );
}
