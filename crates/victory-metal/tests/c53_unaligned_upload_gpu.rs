//! Cycle 53 hardware proofs for the two legal-but-unaligned buffer sites that
//! the old global 4-byte rule refused.
//!
//! 1. [`an_unaligned_buffer_to_texture_copy_lands_exact_texels`] submits a
//!    pitched `CopyBufferToTexture` whose first source row starts two bytes
//!    into a word (a D3D12 placed-footprint row address). The host must
//!    re-align through its own shared staging buffer and every texel must land
//!    byte-exactly; the guest bytes are never rewritten. The same submission
//!    with an allocation that is absent from the session snapshot must still
//!    answer `UnknownHandle`, and the bounded census must name the refusing
//!    site and reason.
//!
//! 2. [`an_unaligned_16bit_index_buffer_encodes_and_paints`] binds a Uint16
//!    index buffer at byte offset 6 inside a render pass and draws a
//!    full-screen triangle. Metal aligns an index buffer to its element width,
//!    not to four bytes, so the pass must encode and every pixel must be the
//!    fragment's exact colour.
//!
//! Both proofs run on the real Apple GPU under the serialised GPU lock:
//!
//! ```text
//! export PATH="/opt/homebrew/opt/rustup/bin:$PATH"
//! .swarm/bin/gpu-lock --lock /tmp/victory-gpu.lock --wait 2400 -- \
//!   .swarm/bin/timeout-guard 120 -- cargo test --locked -p victory-metal \
//!   --target aarch64-apple-darwin --test c53_unaligned_upload_gpu \
//!   -- --test-threads=1 --nocapture
//! ```
//!
//! Without a Metal device or Apple's `metal`/`metallib` toolchain a proof
//! prints `PARTIAL` and returns instead of failing.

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
use victory_metal::macos::registry::{
    PipelineStage, PipelineState, TextureDesc, TextureDimension, TextureFormat,
    TextureSubresource, TextureUsage,
};
use victory_metal::wire::ReplyStatus;
use victory_metal::wire_v3::{
    BeginRenderPass, ColorAttachment, CommandV3, CopyBufferToTexture, DrawIndexedState,
    IndexBufferBinding, IndexFormat, LoadOp, PipelineRef, PrimitiveTopology, ScissorRect, StoreOp,
    SubmissionV3, Viewport,
};

const PAGE: usize = 16 * 1024;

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
        assert!(offset + bytes.len() <= self.len, "host page write out of bounds");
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
        // SAFETY: `self.ptr` came from `posix_memalign`.
        unsafe { free(self.ptr) };
    }
}

fn open_transport(case: &str) -> Option<DirectMetalTransport> {
    match DirectMetalTransport::new() {
        Ok(transport) => Some(transport),
        Err(error) => {
            eprintln!("PARTIAL {case}: no Metal device available ({error}); proof skipped");
            None
        }
    }
}

fn rgba8_desc(width: u32, height: u32, usage: TextureUsage) -> TextureDesc {
    TextureDesc {
        width,
        height,
        depth: 1,
        mip_levels: 1,
        sample_count: 1,
        array_layers: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8Unorm,
        usage,
        label: Some("c53-unaligned".to_string()),
    }
}

fn wait(transport: &DirectMetalTransport, sequence: u32) {
    transport
        .wait_for_gpu()
        .unwrap_or_else(|error| panic!("submission {sequence} completes: {error}"));
}

// ------------------------------------------------- case 1: unaligned upload

#[test]
fn an_unaligned_buffer_to_texture_copy_lands_exact_texels() {
    const WIDTH: u32 = 4;
    const HEIGHT: u32 = 2;
    const PITCH: usize = 256;
    /// Two bytes into a word, exactly like the measured host miss.
    const OFFSET: usize = 0x402;
    const SOURCE_ALLOCATION: u64 = 1;
    const DESTINATION_HANDLE: u64 = 2;

    let Some(transport) = open_transport("unaligned-upload") else {
        return;
    };
    let mut page = HostPage::new(PAGE);
    let mut expected = vec![[0u8; 4]; (WIDTH * HEIGHT) as usize];
    for row in 0..HEIGHT as usize {
        for column in 0..WIDTH as usize {
            let texel = [
                0x10 + row as u8,
                0x20 + column as u8,
                0x30 + (row * WIDTH as usize + column) as u8,
                0xFF,
            ];
            expected[row * WIDTH as usize + column] = texel;
            let at = OFFSET + row * PITCH + column * 4;
            page.write(at, &texel);
        }
    }
    // SAFETY: the page is a live 16 KiB-aligned allocation that outlives the
    // transport's submissions.
    let source = unsafe { transport.register_zerocopy(page.raw(), PAGE) }.expect("source page");
    transport
        .register_registry_texture(
            DESTINATION_HANDLE,
            rgba8_desc(WIDTH, HEIGHT, TextureUsage::sampled()),
        )
        .expect("destination texture");

    let copy = CopyBufferToTexture {
        allocation_id: SOURCE_ALLOCATION,
        generation: 1,
        destination_allocation_id: DESTINATION_HANDLE,
        destination_generation: 1,
        offset: OFFSET as u64,
        bytes_per_row: PITCH as u32,
        bytes_per_image: 0,
        extent: [WIDTH, HEIGHT, 1],
        mip_level: 0,
        slice: 0,
        origin: [0; 3],
    };
    let allocations = HashMap::from([
        ((SOURCE_ALLOCATION, 1), source),
        ((DESTINATION_HANDLE, 1), VmBufferId(DESTINATION_HANDLE)),
    ]);
    let submission = |sequence, copy| SubmissionV3 {
        sequence,
        list: None,
        commands: vec![CommandV3::CopyBufferToTexture(copy)],
    };

    device::reset_buffer_range_miss_census();
    let reply = transport
        .submit_v3(&submission(1, copy), &allocations)
        .expect("an unaligned pitched upload executes");
    assert_eq!(reply.status, ReplyStatus::Ok);
    wait(&transport, 1);

    let read = transport
        .read_registry_texture_region(
            DESTINATION_HANDLE,
            TextureSubresource::single(0, 0),
            [0; 3],
            [WIDTH, HEIGHT, 1],
        )
        .expect("exact destination readback");
    for row in 0..HEIGHT as usize {
        for column in 0..WIDTH as usize {
            let at = row * read.bytes_per_row + column * 4;
            assert_eq!(
                &read.bytes[at..at + 4],
                &expected[row * WIDTH as usize + column],
                "texel ({column},{row}) from unaligned source offset {OFFSET}"
            );
        }
    }
    // The guest's own bytes are never rewritten in place.
    let guest = unsafe {
        std::slice::from_raw_parts(page.raw().cast::<u8>().add(OFFSET), 4)
    };
    assert_eq!(guest, &expected[0][..]);
    assert!(
        device::buffer_range_miss_census().is_empty(),
        "a legal unaligned copy must not enter the refusal census"
    );

    // A genuinely unknown handle still refuses with the same named word, and
    // the census names both the site and the reason.
    device::reset_buffer_range_miss_census();
    let mut unknown = copy;
    unknown.allocation_id = 0xDEAD;
    let reply = transport
        .submit_v3(&submission(2, unknown), &allocations)
        .expect("an unknown source allocation answers a reply");
    assert_eq!(reply.status, ReplyStatus::UnknownHandle);
    let census = device::buffer_range_miss_census();
    let bucket = census
        .iter()
        .find(|row| row.site == "copy-buffer-to-texture")
        .unwrap_or_else(|| panic!("the refused copy names its site: {census:?}"));
    assert_eq!(bucket.why, "not-in-session-snapshot");
    assert_eq!(bucket.allocation_id, 0xDEAD);
    assert_eq!(bucket.offset, OFFSET as u64);
    eprintln!(
        "put unaligned copy offset {OFFSET} exact; refusal census site={} why={} total={}",
        bucket.site, bucket.why, bucket.count
    );
}

// --------------------------------------------- case 2: unaligned index buffer

const EDGE: u32 = 64;
const PIXELS: usize = (EDGE * EDGE) as usize;
const COVER_COLOR: [u8; 4] = [0, 255, 64, 255];
const CLEAR_COLOR: [u8; 4] = [0, 0, 0, 255];
const CLEAR_FLOAT: [f64; 4] = [0.0, 0.0, 0.0, 1.0];
const TARGET_HANDLE: u64 = 0x7C01;
const TARGET_ALLOCATION: u64 = 1;
const INDEX_ALLOCATION: u64 = 3;
const PIPELINE: u64 = 0x7C10;
const INDEX_OFFSET: u64 = 6;

const FULLSCREEN_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct VOut {
    float4 position [[position]];
};

vertex VOut c53_vertex(uint vertex_id [[vertex_id]]) {
    // The indexed draw's values are 0, 1, 2: one full-screen triangle.
    float2 corners[3] = {
        float2(-1.0, -1.0),
        float2( 3.0, -1.0),
        float2(-1.0,  3.0)
    };
    VOut out;
    out.position = float4(corners[vertex_id], 0.0, 1.0);
    return out;
}

fragment float4 c53_fragment() {
    return float4(0.0, 1.0, 0.25, 1.0);
}
"#;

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

fn compile_metallib(dir: &Path) -> Option<Vec<u8>> {
    let metal = tool_path("metal")?;
    let metallib = tool_path("metallib")?;
    let source = dir.join("c53.metal");
    let air = dir.join("c53.air");
    let library = dir.join("c53.metallib");
    fs::write(&source, FULLSCREEN_MSL).expect("write MSL source");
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

fn register_pipeline(transport: &DirectMetalTransport, library: &[u8]) {
    let state = PipelineState {
        color_formats: vec![TextureFormat::Rgba8Unorm],
        depth_format: None,
        fragment_entry: Some("c53_fragment".to_string()),
        vertex_layout: None,
        ..PipelineState::default()
    }
    .encode(PipelineStage::Graphics);
    transport
        .register_content_hashed_graphics_pipeline(
            PIPELINE,
            library,
            "c53_vertex",
            &state,
            PipelineAbi::graphics(None, None),
        )
        .expect("the unaligned-index pipeline registers");
}

#[test]
fn an_unaligned_16bit_index_buffer_encodes_and_paints() {
    let dir = TempDir::new("c53-unaligned-index");
    let Some(library) = compile_metallib(dir.path()) else {
        eprintln!("PARTIAL: Apple Metal toolchain (metal/metallib) not found; proof skipped");
        return;
    };
    let Some(transport) = open_transport("unaligned-index") else {
        return;
    };
    register_pipeline(&transport, &library);

    // Indices 0, 1, 2 at byte offset 6 (two bytes past a word boundary).
    let mut index_page = HostPage::new(16 * 1024);
    let indices = [0u16, 1, 2];
    let mut bytes = Vec::new();
    for index in indices {
        bytes.extend_from_slice(&index.to_le_bytes());
    }
    index_page.write(INDEX_OFFSET as usize, &bytes);

    transport
        .register_registry_texture(
            TARGET_HANDLE,
            rgba8_desc(EDGE, EDGE, TextureUsage::color_attachment()),
        )
        .expect("the colour target creates");
    // SAFETY: the page outlives the transport's submissions.
    let index_id = unsafe { transport.register_zerocopy(index_page.raw(), 16 * 1024) }
        .expect("index page registers");
    let allocations = HashMap::from([
        ((TARGET_ALLOCATION, 1), VmBufferId(TARGET_HANDLE)),
        ((INDEX_ALLOCATION, 1), index_id),
    ]);

    let commands = vec![
        CommandV3::BeginRenderPass(BeginRenderPass {
            colors: vec![ColorAttachment {
                view_format: 0,
                allocation_id: TARGET_ALLOCATION,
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
            pipeline_id: PIPELINE,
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
        CommandV3::SetIndexBuffer(IndexBufferBinding {
            allocation_id: INDEX_ALLOCATION,
            generation: 1,
            offset: INDEX_OFFSET,
            length: bytes.len() as u64,
            format: IndexFormat::Uint16,
        }),
        CommandV3::DrawIndexed(DrawIndexedState {
            index_count: 3,
            instance_count: 1,
            start_index: 0,
            base_vertex: 0,
            start_instance: 0,
        }),
        CommandV3::EndRenderPass,
    ];
    let reply = transport
        .submit_v3(
            &SubmissionV3 {
                sequence: 1,
                list: None,
                commands,
            },
            &allocations,
        )
        .expect("the unaligned index buffer pass executes");
    assert_eq!(reply.status, ReplyStatus::Ok);
    wait(&transport, 1);

    let pixels = transport
        .read_registered_texture_rgba8(TARGET_HANDLE)
        .expect("target readback");
    assert_eq!(pixels.len(), PIXELS);
    for (index, pixel) in pixels.iter().enumerate() {
        assert_eq!(
            *pixel, COVER_COLOR,
            "pixel {index} after an index buffer at byte offset {INDEX_OFFSET}"
        );
    }
    // The clear colour is only the control: every pixel must have been painted.
    assert_ne!(COVER_COLOR, CLEAR_COLOR);
    eprintln!(
        "put unaligned Uint16 index buffer at byte {INDEX_OFFSET}: {PIXELS} pixels painted"
    );
}
