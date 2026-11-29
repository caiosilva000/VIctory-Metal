//! Hardware proof that pass-target hazard detection compares identity **below**
//! the `MTLTexture` object pointer.
//!
//! Boot #48 measured one 3840×2160 `rgba8unorm` descriptor wrapped by two
//! distinct `MTLTexture` objects. Comparing raw pointers missed exactly that
//! alias, so `pass_target_snapshots` stayed zero. This proof registers a
//! full-resource SRV **view** over a render target's allocation — a second
//! object over one allocation — and shows the pass is still snapshotted, with
//! the identity class named by the counter.
//!
//! Cases:
//! 1. pass 1 writes an exact non-zero colour into `A`;
//! 2. pass 2 clears `A` and samples `B`, a distinct `MTLTexture` view over `A`'s
//!    allocation. The snapshot blit copies `A` before the render encoder opens,
//!    so the fragment doubles the pre-pass colour; without the identity fix the
//!    live, just-cleared attachment is sampled instead. Asserts exact pixels,
//!    `pass_target_snapshots == 1`, the copied byte count, and the
//!    `allocation` identity class;
//! 3. the same draw samples an unrelated allocation `C` with the same
//!    descriptor: no snapshot, no reason, exact doubled `C`.
//!
//! Run serialised with the GPU lock:
//! ```text
//! /Users/ismadev/developer/compatibility/.swarm/bin/gpu-lock \
//!   --lock /tmp/victory-gpu.lock --wait 3600 -- \
//!   cargo test --locked -p victory-metal --target aarch64-apple-darwin \
//!     --test self_sample_alias_gpu -- --test-threads=1 --nocapture
//! ```

#![cfg(target_os = "macos")]

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use victory_metal::MetalError;
use victory_metal::MetalTransport;
use victory_metal::VmBufferId;
use victory_metal::macos::bindings::{
    DescriptorTableKind, ReflectedStage, RootParameterKind, RootParameterSpec, RootSignatureLayout,
};
use victory_metal::macos::device::{DirectMetalTransport, PipelineAbi, SamplerDesc};
use victory_metal::macos::registry::reset_texture_object_census;
use victory_metal::macos::registry::{
    PipelineStage, PipelineState, TextureDesc, TextureDimension, TextureFormat, TextureUsage,
};
use victory_metal::wire::ReplyStatus;
use victory_metal::wire_v3::{
    BeginRenderPass, ColorAttachment, CommandV3, DescriptorKind, DescriptorTableEntryV3,
    DescriptorTableV3, DrawState, LoadOp, PipelineRef, PrimitiveTopology, ScissorRect, StoreOp,
    SubmissionV3, Viewport,
};

const EDGE: u32 = 64;
const PIXELS: usize = (EDGE * EDGE) as usize;

const TARGET: u64 = 0x2000;
const ALIAS_VIEW: u64 = 0x2001;
const CONTROL: u64 = 0x3000;
const SAMPLER: u64 = 0x4000;

const ALLOC_TARGET: u64 = 1;
const ALLOC_CONTROL: u64 = 2;

const HANDLE_SOLID: u64 = 0x5000;
const HANDLE_CONTROL: u64 = 0x5001;
const HANDLE_DOUBLE: u64 = 0x5002;

/// Exact RGBA8 colour pass 1 writes into `A`.
const SOLID_RGBA: [u8; 4] = [32, 64, 96, 255];
/// Exact RGBA8 colour the unrelated control texture holds.
const CONTROL_RGBA: [u8; 4] = [10, 20, 30, 255];
/// `2 * SOLID_RGBA`, every channel inside `0..=255`.
const DOUBLED_SOLID_RGBA: [u8; 4] = [64, 128, 192, 255];
/// `2 * CONTROL_RGBA`.
const DOUBLED_CONTROL_RGBA: [u8; 4] = [20, 40, 60, 255];

/// Fragment stages the proof needs: an exact solid colour and a sampler that
/// doubles every channel of the bound texture table.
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

fragment float4 control_fragment() {
    return float4(10.0 / 255.0, 20.0 / 255.0, 30.0 / 255.0, 1.0);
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

fn color_attachment(allocation_id: u64, load: LoadOp) -> ColorAttachment {
    ColorAttachment {
        view_format: 0,
        allocation_id,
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

/// One full-screen draw over `target` with an optional sampled texture.
fn draw_commands(
    pipeline: u64,
    allocation_id: u64,
    load: LoadOp,
    sampled: Option<u64>,
) -> Vec<CommandV3> {
    let mut commands = vec![
        CommandV3::BeginRenderPass(BeginRenderPass {
            colors: vec![color_attachment(allocation_id, load)],
            depth_stencil: None,
        }),
        CommandV3::SetGraphicsPipeline(PipelineRef {
            pipeline_id: pipeline,
        }),
        CommandV3::SetViewport(full_viewport()),
        CommandV3::SetScissor(full_scissor()),
        CommandV3::SetPrimitiveTopology(PrimitiveTopology::TriangleList),
    ];
    if let Some(texture) = sampled {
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

fn assert_uniform(pixels: &[[u8; 4]], expected: [u8; 4], label: &str) {
    assert_eq!(pixels.len(), PIXELS, "{label} pixel count");
    for (index, pixel) in pixels.iter().enumerate() {
        assert_eq!(*pixel, expected, "{label} pixel {index}");
    }
}

#[test]
fn two_objects_over_one_allocation_still_snapshot_the_attachment() {
    reset_texture_object_census();
    let dir = TempDir::new("self-sample-alias");
    let metallib = compile_metallib(dir.path(), "self_sample_alias", SELF_SAMPLE_MSL);
    let transport = match DirectMetalTransport::new() {
        Ok(transport) => transport,
        Err(MetalError::DeviceUnavailable) => {
            eprintln!(
                "SKIP: no Metal device is available; the identity-alias snapshot proof did not run"
            );
            return;
        }
        Err(error) => panic!("Metal transport must open: {error}"),
    };
    let info = transport.device_info().expect("device info");

    transport
        .register_registry_texture(TARGET, rgba8_desc("target"))
        .expect("target texture must create");
    transport
        .register_registry_texture(CONTROL, rgba8_desc("control"))
        .expect("control texture must create");
    transport
        .register_registry_texture_view(ALIAS_VIEW, TARGET)
        .expect("a full-resource SRV view over the target must create");
    transport
        .register_sampler(SAMPLER, SamplerDesc::nearest_clamp())
        .expect("sampler must register");

    // The registry observed two distinct objects for the target's allocation;
    // the class counter below proves the identity match, not a pointer match.
    let mut allocations = HashMap::new();
    allocations.insert((ALLOC_TARGET, 1), VmBufferId(TARGET));
    allocations.insert((ALLOC_CONTROL, 1), VmBufferId(CONTROL));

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
            HANDLE_CONTROL,
            &metallib,
            "pass_vertex",
            &PipelineState {
                color_formats: vec![TextureFormat::Rgba8Unorm],
                depth_format: None,
                fragment_entry: Some("control_fragment".to_string()),
                ..Default::default()
            }
            .encode(PipelineStage::Graphics),
            PipelineAbi::graphics(None, None),
        )
        .expect("control pipeline must register");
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
    let (reply, _stats) = transport
        .submit_v3_with_stats(
            &SubmissionV3 {
                sequence: 401,
                list: None,
                commands: draw_commands(HANDLE_SOLID, ALLOC_TARGET, LoadOp::Clear, None),
            },
            &allocations,
        )
        .expect("the fill submission must execute");
    assert_eq!(reply.status, ReplyStatus::Ok, "fill status");
    transport
        .wait_for_gpu()
        .expect("the fill pass must complete");
    assert_eq!(
        transport.pass_target_snapshot_count(),
        0,
        "a pass that samples nothing is never snapshotted"
    );
    let filled = transport
        .read_registered_texture_rgba8(TARGET)
        .expect("target readback");
    assert_uniform(&filled, SOLID_RGBA, "fill pass target");

    // The deterministic hazard: the pass clears A, so sampling the live
    // attachment would read the cleared (zero) tile instead of the pre-pass
    // colour. Only a snapshot of A before the encoder can double `SOLID_RGBA`.
    let (snapshots_before, bytes_before) = transport.pass_target_snapshot_counters();
    let reasons_before = transport.pass_target_snapshot_reason_counters();
    let skips_before = transport.pass_target_snapshot_skip_count();
    let (reply, stats) = transport
        .submit_v3_with_stats(
            &SubmissionV3 {
                sequence: 402,
                list: None,
                commands: draw_commands(
                    HANDLE_DOUBLE,
                    ALLOC_TARGET,
                    LoadOp::Clear,
                    Some(ALIAS_VIEW),
                ),
            },
            &allocations,
        )
        .expect("the aliased self-sampled pass must execute");
    assert_eq!(reply.status, ReplyStatus::Ok, "aliased self-sample status");
    assert_eq!(
        stats.blit_encoders, 1,
        "the aliased self-sampled pass opens the snapshot blit before its render encoder"
    );
    let (snapshots_after, bytes_after) = transport.pass_target_snapshot_counters();
    let reasons_after = transport.pass_target_snapshot_reason_counters();
    assert_eq!(
        snapshots_after - snapshots_before,
        1,
        "exactly one pass-target snapshot for two objects over one allocation"
    );
    assert_eq!(
        bytes_after - bytes_before,
        u64::from(EDGE) * u64::from(EDGE) * 4,
        "the snapshot copies the whole RGBA8 attachment"
    );
    assert_eq!(
        transport.pass_target_snapshot_skip_count(),
        skips_before,
        "the aliased snapshot was not skipped"
    );
    // The registry knows the view is a second object for the target's handle,
    // so the class that fires is `allocation` (index 1).
    assert_eq!(
        reasons_after[1] - reasons_before[1],
        1,
        "the identity class that fired must be `allocation`: before={reasons_before:?} \
         after={reasons_after:?} names={:?}",
        DirectMetalTransport::PASS_TARGET_SNAPSHOT_REASON_NAMES
    );
    assert_eq!(
        reasons_after[0] - reasons_before[0],
        0,
        "the two objects are distinct pointers"
    );
    transport
        .wait_for_gpu()
        .expect("the aliased self-sampled pass must complete");
    let doubled = transport
        .read_registered_texture_rgba8(TARGET)
        .expect("target readback");
    assert_uniform(&doubled, DOUBLED_SOLID_RGBA, "aliased self-sampled target");

    // --- control: an unrelated allocation with the same descriptor.
    let (reply, _stats) = transport
        .submit_v3_with_stats(
            &SubmissionV3 {
                sequence: 403,
                list: None,
                commands: draw_commands(HANDLE_CONTROL, ALLOC_CONTROL, LoadOp::Clear, None),
            },
            &allocations,
        )
        .expect("the control fill must execute");
    assert_eq!(reply.status, ReplyStatus::Ok, "control fill status");
    transport
        .wait_for_gpu()
        .expect("the control fill must complete");
    let control = transport
        .read_registered_texture_rgba8(CONTROL)
        .expect("control readback");
    assert_uniform(&control, CONTROL_RGBA, "control fill");

    let (snapshots_before, bytes_before) = transport.pass_target_snapshot_counters();
    let reasons_before = transport.pass_target_snapshot_reason_counters();
    let (reply, stats) = transport
        .submit_v3_with_stats(
            &SubmissionV3 {
                sequence: 404,
                list: None,
                commands: draw_commands(HANDLE_DOUBLE, ALLOC_TARGET, LoadOp::Clear, Some(CONTROL)),
            },
            &allocations,
        )
        .expect("the unrelated-sample pass must execute");
    assert_eq!(reply.status, ReplyStatus::Ok, "unrelated sample status");
    assert_eq!(
        stats.blit_encoders, 0,
        "an unrelated allocation of the same shape opens no snapshot blit"
    );
    assert_eq!(
        transport.pass_target_snapshot_counters(),
        (snapshots_before, bytes_before),
        "an unrelated allocation is never snapshotted"
    );
    assert_eq!(
        transport.pass_target_snapshot_reason_counters(),
        reasons_before,
        "an unrelated allocation fires no identity class"
    );
    transport
        .wait_for_gpu()
        .expect("the unrelated-sample pass must complete");
    let unrelated = transport
        .read_registered_texture_rgba8(TARGET)
        .expect("target readback");
    assert_uniform(&unrelated, DOUBLED_CONTROL_RGBA, "unrelated-sample target");

    let reasons = transport.pass_target_snapshot_reason_counters();
    eprintln!(
        "identity-alias proof on {}: filled={:?} doubled={:?} unrelated={:?} \
         pass_target_snapshots={} pass_target_snapshot_bytes={} skips={} \
         reasons={:?} names={:?}",
        info.name_str(),
        filled[0],
        doubled[0],
        unrelated[0],
        transport.pass_target_snapshot_count(),
        transport.pass_target_snapshot_byte_count(),
        transport.pass_target_snapshot_skip_count(),
        reasons,
        DirectMetalTransport::PASS_TARGET_SNAPSHOT_REASON_NAMES,
    );
}
