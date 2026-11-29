//! Hardware proof that a pass which samples its **own** colour attachment is
//! snapshotted instead of read in place.
//!
//! A Metal colour attachment written by the same pass that samples it is
//! undefined; on this driver it reads as all-zero, so a correct draw list still
//! produces a uniform black surface. The host therefore detects a vertex or
//! fragment SRV that aliases a live attachment, blits the attachment into a
//! cached scratch texture on the same command buffer *before* the render
//! encoder opens, and binds the snapshot instead.
//!
//! Three submissions prove it end to end, plus one repeat of the hazard:
//!
//! 1. one pass writes an exact non-zero colour into render target `A`; the
//!    readback proves `A` really holds those bytes (`pass_target_snapshots == 0`,
//!    nothing samples anything);
//! 2. one pass targets `A` with `Clear` (the composite shape: the pass clears
//!    the surface it is about to read) and samples `A` as a fragment SRV,
//!    doubling every channel. Without the snapshot the sample is an undefined
//!    read of the attachment being written — on this driver the tile-interior
//!    rows come back wrong — so only the snapshot can produce the exact
//!    doubled pixels. `pass_target_snapshots == 1` and
//!    `pass_target_snapshot_bytes == A's size`.
//! 3. one pass targets `A` with `Load` but samples an unrelated texture `B`.
//!    It must double `B`'s colour, report `pass_target_snapshots == 0` and open
//!    no snapshot blit encoder (no spurious snapshot).
//! 4. the self-sampled pass repeats and reuses the cached scratch texture
//!    (`pass_target_scratch_counters == (1 allocated, 1 reuse)`).
//!
//! Run serialised with the GPU lock:
//! ```text
//! /Users/ismadev/developer/compatibility/.swarm/bin/gpu-lock \
//!   --lock /tmp/victory-gpu.lock --wait 3600 -- \
//!   cargo test --locked -p victory-metal --target aarch64-apple-darwin \
//!     --test self_sample_gpu -- --test-threads=1 --nocapture
//! ```

#![cfg(target_os = "macos")]

use std::collections::HashMap;
use std::ffi::c_void;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::ptr::null_mut;
use std::time::{SystemTime, UNIX_EPOCH};

use victory_metal::MetalError;
use victory_metal::MetalTransport;
use victory_metal::VmBufferId;
use victory_metal::macos::bindings::{
    DescriptorTableKind, ReflectedStage, RootParameterKind, RootParameterSpec, RootSignatureLayout,
};
use victory_metal::macos::device::{DirectMetalTransport, EncoderStats, PipelineAbi, SamplerDesc};
use victory_metal::macos::registry::{
    PipelineStage, PipelineState, TextureDesc, TextureDimension, TextureFormat, TextureUsage,
};
use victory_metal::wire::ReplyStatus;
use victory_metal::wire_v3::{
    BeginRenderPass, ColorAttachment, CommandV3, CopyBufferToTexture, DescriptorKind,
    DescriptorTableEntryV3, DescriptorTableV3, DrawState, LoadOp, PipelineRef, PrimitiveTopology,
    ScissorRect, StoreOp, SubmissionV3, Viewport,
};

const EDGE: u32 = 1024;
const PIXELS: usize = (EDGE * EDGE) as usize;
/// One row of the upload image. The extent is tile-crossing on purpose: a
/// single-tile target can read back coherently even in the undefined case, so
/// the proof would not distinguish the snapshot path from the live read.
const ROW_PITCH: usize = 4096;
const PAGE_BYTES: usize = ROW_PITCH * EDGE as usize;

const TARGET: u64 = 0x2000;
const SOURCE: u64 = 0x3000;
const SAMPLER: u64 = 0x4000;

const ALLOC_TARGET: u64 = 1;
const ALLOC_SOURCE: u64 = 2;
const ALLOC_UPLOAD: u64 = 3;

const HANDLE_SOLID: u64 = 0x5000;
const HANDLE_DOUBLE: u64 = 0x5001;

/// Exact RGBA8 colour pass 1 writes into `A`.
const SOLID_RGBA: [u8; 4] = [32, 64, 96, 255];
/// Exact RGBA8 colour the unrelated source texture holds.
const SOURCE_RGBA: [u8; 4] = [10, 20, 30, 255];
/// `2 * A` with every channel still inside 0..=255.
const DOUBLED_SOLID_RGBA: [u8; 4] = [64, 128, 192, 255];
/// `2 * SOURCE`.
const DOUBLED_SOURCE_RGBA: [u8; 4] = [20, 40, 60, 255];

/// One metallib with both fragment stages the proof needs.
///
/// `solid_fragment` writes the exact colour pass 1 stores into `A`.
/// `double_fragment` samples the converted texture table and doubles every
/// channel, so sampling the live attachment (all-zero here) and sampling the
/// snapshot (the real bytes) cannot produce the same pixels.
const SELF_SAMPLE_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct TextureDescriptor {
    texture2d<float> primary;
    texture2d<float> duplicate;
    long reserved;
};

struct SamplerDescriptor {
    sampler state;
    long reserved0;
    long reserved1;
};

struct TableAbi {
    device TextureDescriptor *textures [[id(0)]];
    device SamplerDescriptor *samplers [[id(1)]];
};

struct VOut {
    float4 position [[position]];
};

vertex VOut pass_vertex(uint vid [[vertex_id]]) {
    float2 corners[3] = { float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0) };
    VOut out;
    out.position = float4(corners[vid], 0.0, 1.0);
    return out;
}

fragment float4 solid_fragment() {
    return float4(32.0 / 255.0, 64.0 / 255.0, 96.0 / 255.0, 1.0);
}

fragment float4 double_fragment(constant TableAbi &abi [[buffer(2)]]) {
    float4 c = abi.textures[0].primary.sample(abi.samplers[0].state, float2(0.5, 0.5));
    return float4(c.r * 2.0, c.g * 2.0, c.b * 2.0, 1.0);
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

/// Compiles `source_text` into a real `.metallib`.
///
/// The proof fails loudly when the Metal toolchain is missing: skipped hardware
/// work is not evidence.
fn compile_metallib(dir: &Path, stem: &str, source_text: &str) -> Vec<u8> {
    let metal = tool_path("metal").expect("the Metal toolchain (metal) must be installed");
    let metallib = tool_path("metallib").expect("the Metal toolchain (metallib) must be installed");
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
    fs::read(&library).expect("read compiled metallib")
}

fn rgba8_desc(label: &str) -> TextureDesc {
    TextureDesc {
        width: EDGE,
        height: EDGE,
        depth: 1,
        mip_levels: 1,
        sample_count: 1,
        array_layers: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsage::color_attachment(),
        label: Some(label.to_string()),
    }
}

/// The converted ABI `double_fragment` reads: one SRV texture table and one
/// sampler table at consecutive root parameters.
fn texture_table_abi() -> PipelineAbi {
    let layout = RootSignatureLayout::from_parameters(
        ReflectedStage::Fragment,
        &[
            RootParameterSpec {
                kind: RootParameterKind::DescriptorTable(DescriptorTableKind::Texture),
                size: 8,
                register: 0,
                space: 0,
            },
            RootParameterSpec {
                kind: RootParameterKind::DescriptorTable(DescriptorTableKind::Sampler),
                size: 8,
                register: 0,
                space: 0,
            },
        ],
    )
    .expect("fragment root signature must build");
    PipelineAbi::graphics(None, Some(layout))
}

fn color_attachment(load: LoadOp) -> ColorAttachment {
    ColorAttachment {
        view_format: 0,
        allocation_id: ALLOC_TARGET,
        generation: 1,
        mip_level: 0,
        slice: 0,
        load,
        store: StoreOp::Store,
        clear_color: [0.0, 0.0, 0.0, 1.0],
    }
}

fn full_viewport() -> Viewport {
    Viewport {
        x: 0.0,
        y: 0.0,
        width: f64::from(EDGE),
        height: f64::from(EDGE),
        near: 0.0,
        far: 1.0,
    }
}

fn full_scissor() -> ScissorRect {
    ScissorRect {
        x: 0,
        y: 0,
        width: EDGE,
        height: EDGE,
    }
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
        // SAFETY: `self.ptr` came from `posix_memalign` and is unregistered
        // before this guard drops.
        unsafe { free(self.ptr) };
    }
}

fn assert_uniform(pixels: &[[u8; 4]], expected: [u8; 4], label: &str) {
    assert_eq!(pixels.len(), PIXELS, "{label} pixel count");
    for (index, pixel) in pixels.iter().enumerate() {
        assert_eq!(*pixel, expected, "{label} pixel {index}");
    }
}

fn copy_to_source() -> CommandV3 {
    CommandV3::CopyBufferToTexture(CopyBufferToTexture {
        allocation_id: ALLOC_UPLOAD,
        generation: 1,
        destination_allocation_id: ALLOC_SOURCE,
        destination_generation: 1,
        offset: 0,
        bytes_per_row: ROW_PITCH as u32,
        bytes_per_image: 0,
        extent: [EDGE, EDGE, 1],
        mip_level: 0,
        slice: 0,
        origin: [0, 0, 0],
    })
}

fn texture_table(texture: u64) -> DescriptorTableV3 {
    DescriptorTableV3 {
        set: 0,
        base_register: 0,
        kind: DescriptorKind::Srv,
        bindings: vec![DescriptorTableEntryV3::Texture(texture)],
    }
}

fn sampler_table() -> DescriptorTableV3 {
    DescriptorTableV3 {
        set: 1,
        base_register: 0,
        kind: DescriptorKind::Sampler,
        bindings: vec![DescriptorTableEntryV3::Sampler(SAMPLER)],
    }
}

/// One full-screen draw of `pipeline` over `A` with the given tables.
fn draw_commands(pipeline: u64, load: LoadOp, texture: Option<u64>) -> Vec<CommandV3> {
    let mut commands = vec![
        CommandV3::BeginRenderPass(BeginRenderPass {
            colors: vec![color_attachment(load)],
            depth_stencil: None,
        }),
        CommandV3::SetGraphicsPipeline(PipelineRef {
            pipeline_id: pipeline,
        }),
        CommandV3::SetViewport(full_viewport()),
        CommandV3::SetScissor(full_scissor()),
        CommandV3::SetPrimitiveTopology(PrimitiveTopology::TriangleList),
    ];
    if let Some(texture) = texture {
        commands.push(CommandV3::SetDescriptorTable(texture_table(texture)));
        commands.push(CommandV3::SetDescriptorTable(sampler_table()));
    }
    commands.push(CommandV3::Draw(DrawState {
        vertex_count: 3,
        instance_count: 1,
        start_vertex: 0,
        start_instance: 0,
    }));
    commands.push(CommandV3::EndRenderPass);
    commands
}

/// Snapshots a self-sampled colour attachment and proves the exact
/// transformed pixels; an unrelated sample opens no snapshot blit.
#[test]
fn self_sampled_pass_target_is_snapshotted_exactly() {
    let dir = TempDir::new("self-sample");
    let metallib = compile_metallib(dir.path(), "self_sample", SELF_SAMPLE_MSL);
    let transport = match DirectMetalTransport::new() {
        Ok(transport) => transport,
        Err(MetalError::DeviceUnavailable) => {
            eprintln!(
                "SKIP: no Metal device is available; the pass-target snapshot proof did not run"
            );
            return;
        }
        Err(error) => panic!("Metal transport must open: {error}"),
    };
    let info = transport.device_info().expect("device info");

    for (handle, label) in [(TARGET, "target"), (SOURCE, "source")] {
        transport
            .register_registry_texture(handle, rgba8_desc(label))
            .expect("registry texture must create");
    }
    transport
        .register_sampler(SAMPLER, SamplerDesc::nearest_clamp())
        .expect("sampler must register");

    let mut upload = HostPage::new(PAGE_BYTES);
    for row in 0..EDGE as usize {
        for column in 0..EDGE as usize {
            upload.write(row * ROW_PITCH + column * 4, &SOURCE_RGBA);
        }
    }
    // SAFETY: the page is a live, 16 KiB-aligned allocation that outlives every
    // synchronous submission and is unregistered before it drops.
    let upload_id = unsafe { transport.register_zerocopy(upload.raw(), PAGE_BYTES) }
        .expect("upload page must register");

    let mut allocations = HashMap::new();
    allocations.insert((ALLOC_TARGET, 1), VmBufferId(TARGET));
    allocations.insert((ALLOC_SOURCE, 1), VmBufferId(SOURCE));
    allocations.insert((ALLOC_UPLOAD, 1), upload_id);

    transport
        .register_content_hashed_graphics_pipeline(
            HANDLE_SOLID,
            &metallib,
            "pass_vertex",
            &PipelineState {
                color_formats: vec![TextureFormat::Rgba8Unorm],
                depth_format: None,
                fragment_entry: Some("solid_fragment".to_string()),
                ..Default::default()
            }
            .encode(PipelineStage::Graphics),
            PipelineAbi::graphics(None, None),
        )
        .expect("solid pipeline must register");
    transport
        .register_content_hashed_graphics_pipeline(
            HANDLE_DOUBLE,
            &metallib,
            "pass_vertex",
            &PipelineState {
                color_formats: vec![TextureFormat::Rgba8Unorm],
                depth_format: None,
                fragment_entry: Some("double_fragment".to_string()),
                ..Default::default()
            }
            .encode(PipelineStage::Graphics),
            texture_table_abi(),
        )
        .expect("doubling pipeline must register");

    // --- case 1: write the exact colour into A. No sample, no snapshot.
    let mut commands = vec![copy_to_source()];
    commands.extend(draw_commands(HANDLE_SOLID, LoadOp::Clear, None));
    let (reply, stats) = transport
        .submit_v3_with_stats(
            &SubmissionV3 {
                sequence: 401,
                list: None,
                commands,
            },
            &allocations,
        )
        .expect("the fill submission must execute");
    assert_eq!(reply.status, ReplyStatus::Ok, "fill status");
    assert_eq!(
        stats,
        EncoderStats {
            command_buffers: 1,
            compute_encoders: 0,
            render_encoders: 1,
            blit_encoders: 1,
            barriers: 0,
        },
        "one blit uploads the source image and one render encoder fills A"
    );
    assert_eq!(
        transport.pass_target_snapshot_count(),
        0,
        "a pass that samples nothing is never snapshotted"
    );
    transport
        .wait_for_gpu()
        .expect("the fill pass must complete");
    let filled = transport
        .read_registered_texture_rgba8(TARGET)
        .expect("target readback");
    assert_uniform(&filled, SOLID_RGBA, "fill pass target");
    assert!(filled.iter().any(|pixel| *pixel != [0, 0, 0, 255]));

    // --- case 2: A is cleared and sampled in the same pass. The clear would
    // otherwise destroy the composited contents this draw is meant to read, and
    // a live sample of a concurrently written attachment is undefined.
    let (snapshots_before, bytes_before) = transport.pass_target_snapshot_counters();
    let (reply, stats) = transport
        .submit_v3_with_stats(
            &SubmissionV3 {
                sequence: 402,
                list: None,
                commands: draw_commands(HANDLE_DOUBLE, LoadOp::Clear, Some(TARGET)),
            },
            &allocations,
        )
        .expect("the self-sampled pass must execute");
    assert_eq!(reply.status, ReplyStatus::Ok, "self-sampled status");
    assert_eq!(
        stats,
        EncoderStats {
            command_buffers: 1,
            compute_encoders: 0,
            render_encoders: 1,
            blit_encoders: 1,
            barriers: 0,
        },
        "the self-sampled pass opens the snapshot blit before its render encoder"
    );
    let (snapshots_after, bytes_after) = transport.pass_target_snapshot_counters();
    let snapshot_bytes = u64::from(EDGE) * u64::from(EDGE) * 4;
    assert_eq!(
        snapshots_after - snapshots_before,
        1,
        "exactly one pass-target snapshot"
    );
    assert_eq!(
        bytes_after - bytes_before,
        snapshot_bytes,
        "the snapshot copies the whole RGBA8 attachment"
    );
    assert_eq!(
        transport.pass_target_snapshot_skip_count(),
        0,
        "no snapshot was skipped"
    );
    assert_eq!(transport.abi_refusal_count(), 0, "no ABI refusals");
    assert_eq!(
        transport.pass_target_scratch_counters(),
        (1, 0),
        "one scratch texture allocated, none reused yet"
    );
    transport
        .wait_for_gpu()
        .expect("the self-sampled pass must complete");
    let doubled = transport
        .read_registered_texture_rgba8(TARGET)
        .expect("target readback");
    assert_uniform(&doubled, DOUBLED_SOLID_RGBA, "self-sampled target");

    // --- case 3: A is loaded but an unrelated texture is sampled.
    let (snapshots_before, bytes_before) = transport.pass_target_snapshot_counters();
    let (reply, stats) = transport
        .submit_v3_with_stats(
            &SubmissionV3 {
                sequence: 403,
                list: None,
                commands: draw_commands(HANDLE_DOUBLE, LoadOp::Load, Some(SOURCE)),
            },
            &allocations,
        )
        .expect("the no-hazard pass must execute");
    assert_eq!(reply.status, ReplyStatus::Ok, "no-hazard status");
    assert_eq!(
        stats,
        EncoderStats {
            command_buffers: 1,
            compute_encoders: 0,
            render_encoders: 1,
            blit_encoders: 0,
            barriers: 0,
        },
        "sampling an unrelated texture opens no snapshot blit"
    );
    let (snapshots_after, bytes_after) = transport.pass_target_snapshot_counters();
    assert_eq!(
        snapshots_after, snapshots_before,
        "no spurious snapshot for an unrelated sample"
    );
    assert_eq!(
        bytes_after, bytes_before,
        "no snapshot bytes for an unrelated sample"
    );
    transport
        .wait_for_gpu()
        .expect("the no-hazard pass must complete");
    let unrelated = transport
        .read_registered_texture_rgba8(TARGET)
        .expect("target readback");
    assert_uniform(&unrelated, DOUBLED_SOURCE_RGBA, "no-hazard target");

    // --- case 4: the same self-sample again. The cached scratch shape is
    // reused rather than allocated a second time.
    let (snapshots_before, _) = transport.pass_target_snapshot_counters();
    let (reply, stats) = transport
        .submit_v3_with_stats(
            &SubmissionV3 {
                sequence: 404,
                list: None,
                commands: draw_commands(HANDLE_DOUBLE, LoadOp::Clear, Some(TARGET)),
            },
            &allocations,
        )
        .expect("the repeated self-sampled pass must execute");
    assert_eq!(
        reply.status,
        ReplyStatus::Ok,
        "repeated self-sampled status"
    );
    assert_eq!(
        stats.blit_encoders, 1,
        "the repeated pass snapshots through one blit encoder"
    );
    assert_eq!(
        transport.pass_target_snapshot_count() - snapshots_before,
        1,
        "the repeated pass is snapshotted too"
    );
    assert_eq!(
        transport.pass_target_scratch_counters(),
        (1, 1),
        "the second snapshot reuses the cached scratch texture"
    );
    transport
        .wait_for_gpu()
        .expect("the repeated self-sampled pass must complete");
    let repeated = transport
        .read_registered_texture_rgba8(TARGET)
        .expect("target readback");
    assert_uniform(
        &repeated,
        [40, 80, 120, 255],
        "repeated self-sampled target",
    );

    transport
        .unregister_buffer(upload_id)
        .expect("unregister the upload page");

    eprintln!(
        "self-sampled pass-target proof on {}: filled={:?} doubled={:?} unrelated={:?} \
         repeated={:?} pass_target_snapshots={} pass_target_snapshot_bytes={} skips={} \
         scratch=(alloc,reuse)={:?}",
        info.name_str(),
        filled[0],
        doubled[0],
        unrelated[0],
        repeated[0],
        transport.pass_target_snapshot_count(),
        transport.pass_target_snapshot_byte_count(),
        transport.pass_target_snapshot_skip_count(),
        transport.pass_target_scratch_counters(),
    );
}
