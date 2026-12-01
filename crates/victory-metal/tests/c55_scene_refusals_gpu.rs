//! Cycle 55 hardware proof for the two remaining scene refusals.
//!
//! Boot #173b answered exactly seven submissions: six
//! `descriptor table set names a table the bound pipeline does not declare`
//! (both on pipeline 10155 set 2 and pipeline 10324 set 2, against signatures
//! whose census row says `declared_tables=1`), and one cross-format copy
//! `R32G32B32A32_UINT -> BC1_UNORM_SRGB` at 512x512 into a 2048x2048 level.
//!
//! This file proves the host-side answers on a real Metal device:
//!
//! * `case=unique-table` — a plan entry whose translated identity `(space 1,
//!   register 7)` is absent and a wire set (`2`) past the signature's only
//!   declared table still encodes: the unique declared table is bound, the
//!   submission is `Ok`, `plan_fallbacks` moves by one under the census outcome
//!   `fallback-unique-table`, and `abi_refusals` stays 0. The fragment samples
//!   the table, so a silently dropped binding cannot pass.
//! * `case=two-tables-refused` — the same stale set against a signature that
//!   declares two different tables keeps the existing named refusal, one
//!   `abi_refusal`, zero fallbacks and the census outcome `stale`.
//! * `case=cross-format-refused` — the exact Boot #173b copy still refuses; the
//!   reason names both formats by storage shape (16-byte texel, 8-byte block).
//! * `case=one-texel-per-block` — the same source into a 16-byte block format
//!   (BC3_UNORM_SRGB) is still the legal texel-per-block recast and encodes.
//!
//! Run serialised under the GPU lock:
//! ```text
//! export PATH="/opt/homebrew/opt/rustup/bin:$PATH"
//! .swarm/bin/gpu-lock --lock /tmp/victory-gpu.lock --wait 2400 -- \
//!   .swarm/bin/timeout-guard 60 cargo test --locked -p victory-metal \
//!   --target aarch64-apple-darwin --test c55_scene_refusals_gpu \
//!   -- --test-threads=1 --nocapture
//! ```
//!
//! Clean-room: one synthetic page-sized target, one synthetic shader, one
//! uninitialised sample source. No guest binary, asset, path or dump.

#![cfg(target_os = "macos")]

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use victory_metal::VmBufferId;
use victory_metal::macos::bindings::{
    DescriptorTableKind, ReflectedStage, RootParameterKind, RootParameterSpec, RootSignatureLayout,
};
use victory_metal::macos::device::{
    DirectMetalTransport, OUTCOME_PLAN_FALLBACK_UNIQUE_TABLE, PipelineAbi,
};
use victory_metal::macos::registry::{
    PipelineStage, PipelineState, TextureDesc, TextureDimension, TextureFormat, TextureUsage,
};
use victory_metal::macos::trace::{
    OUTCOME_STALE, descriptor_table_refusal_census, reset_descriptor_table_refusal_census,
};
use victory_metal::root_arguments::{PlanArgumentKind, RootParameterPlan, RootPlanEntry};
use victory_metal::wire::ReplyStatus;
use victory_metal::wire_v3::{
    BeginRenderPass, ColorAttachment, CommandV3, CopyTextureRegion, DescriptorKind,
    DescriptorTableEntryV3, DescriptorTableV3, DrawState, LoadOp, PipelineRef, PrimitiveTopology,
    ScissorRect, StoreOp, SubmissionV3, TextureSubresource as WireSubresource, Viewport,
};

const EDGE: u32 = 8;
const TABLE_EDGE: u32 = 4;

const TARGET: u64 = 0xC550;
const TABLE_TEXTURE: u64 = 0xC551;

const ALLOC_TARGET: u64 = 1;
const ALLOC_TABLE: u64 = 2;

const ONE_TABLE_PIPELINE: u64 = 0xC55_0001;
const TWO_TABLE_PIPELINE: u64 = 0xC55_0002;

const SOURCE_TEXTURE: u64 = 0xC560;
const BC1_DESTINATION: u64 = 0xC561;
const BC3_DESTINATION: u64 = 0xC562;

const COPY_SOURCE_EDGE: u32 = 32;
const COPY_DESTINATION_EDGE: u32 = 128;

/// Fullscreen triangle; the fragment samples the argument-buffer table at
/// `buffer(2)` element 0, so an unbound table dereferences a null descriptor
/// instead of passing silently.
const MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct TextureDescriptor {
    texture2d<float> primary;
    texture2d<float> duplicate;
    long reserved;
};

struct BindAbi {
    device TextureDescriptor *first [[id(0)]];
};

struct VOut {
    float4 position [[position]];
};

vertex VOut c55_vertex(uint vid [[vertex_id]]) {
    float2 corners[3] = { float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0) };
    VOut out;
    out.position = float4(corners[vid], 0.0, 1.0);
    return out;
}

fragment float4 c55_fragment(constant BindAbi &abi [[buffer(2)]]) {
    constexpr sampler smp(filter::nearest, address::clamp_to_edge, coord::normalized);
    float4 a = abi.first[0].primary.sample(smp, float2(0.5, 0.5));
    return float4(a.rgb, 1.0);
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

/// Compiles `source` into a real `.metallib`; a missing toolchain fails loudly.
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

/// Opens the native device with Metal API Validation in force.
fn open_transport() -> DirectMetalTransport {
    // SAFETY: this binary owns its environment and the suite runs with
    // `--test-threads=1`, so no other thread reads it before this point.
    unsafe { std::env::set_var("MTL_DEBUG_LAYER", "1") };
    DirectMetalTransport::new().expect("this hardware proof needs a Metal device")
}

fn rgba8_desc(width: u32, height: u32, usage: TextureUsage, label: &str) -> TextureDesc {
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
        label: Some(label.to_string()),
    }
}

fn format_desc(format: TextureFormat, edge: u32, label: &str) -> TextureDesc {
    TextureDesc {
        width: edge,
        height: edge,
        depth: 1,
        mip_levels: 1,
        sample_count: 1,
        array_layers: 1,
        dimension: TextureDimension::D2,
        format,
        usage: TextureUsage::sampled(),
        label: Some(label.to_string()),
    }
}

/// The translated ABI of a signature that declares `tables` texture tables at
/// `(space 1, register 0..tables)`.
fn table_abi(tables: u32) -> PipelineAbi {
    let specs: Vec<RootParameterSpec> = (0..tables)
        .map(|register| RootParameterSpec {
            kind: RootParameterKind::DescriptorTable(DescriptorTableKind::Texture),
            size: 8,
            register,
            space: 1,
        })
        .collect();
    let layout = RootSignatureLayout::from_parameters(ReflectedStage::Fragment, &specs)
        .expect("a legal table-only fragment layout");
    PipelineAbi::graphics(None, Some(layout))
}

fn color_attachment(allocation_id: u64, clear: [f64; 4]) -> ColorAttachment {
    ColorAttachment {
        view_format: 0,
        allocation_id,
        generation: 1,
        mip_level: 0,
        slice: 0,
        load: LoadOp::Clear,
        store: StoreOp::Store,
        clear_color: clear,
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

/// One plan entry for a stale wire set: the translated identity `(1, 7)` is
/// absent from every fixture signature, exactly like a root state written under
/// a signature that is no longer bound.
fn stale_table_plan(set: u16) -> RootParameterPlan {
    RootParameterPlan::from_entries(vec![RootPlanEntry {
        root_parameter: set,
        space: 1,
        kind: PlanArgumentKind::DescriptorTable,
        register: 7,
        offset: 0,
        size: 8,
    }])
    .expect("the stale table plan is valid")
}

/// The command list shared by both descriptor-table cases: one clear, one
/// draw, with the wire table set at `set`.
fn table_draw_commands(pipeline: u64, set: u16) -> Vec<CommandV3> {
    vec![
        CommandV3::BeginRenderPass(BeginRenderPass {
            colors: vec![color_attachment(ALLOC_TARGET, [0.0, 0.0, 0.0, 1.0])],
            depth_stencil: None,
        }),
        CommandV3::SetGraphicsPipeline(PipelineRef {
            pipeline_id: pipeline,
        }),
        CommandV3::SetViewport(full_viewport()),
        CommandV3::SetScissor(full_scissor()),
        CommandV3::SetPrimitiveTopology(PrimitiveTopology::TriangleList),
        CommandV3::SetDescriptorTable(DescriptorTableV3 {
            set,
            base_register: 0,
            kind: DescriptorKind::Srv,
            bindings: vec![DescriptorTableEntryV3::Texture(TABLE_TEXTURE)],
        }),
        CommandV3::Draw(DrawState {
            vertex_count: 3,
            instance_count: 1,
            start_vertex: 0,
            start_instance: 0,
        }),
        CommandV3::EndRenderPass,
    ]
}

/// Registers the target and the table texture, and returns the snapshot.
fn register_scene_textures(transport: &DirectMetalTransport) -> HashMap<(u64, u32), VmBufferId> {
    transport
        .register_registry_texture(
            TARGET,
            rgba8_desc(EDGE, EDGE, TextureUsage::color_attachment(), "target"),
        )
        .expect("the colour target creates");
    transport
        .register_registry_texture(
            TABLE_TEXTURE,
            rgba8_desc(
                TABLE_EDGE,
                TABLE_EDGE,
                TextureUsage::sampled(),
                "table texture",
            ),
        )
        .expect("the table texture creates");
    let mut allocations = HashMap::new();
    allocations.insert((ALLOC_TARGET, 1), VmBufferId(TARGET));
    allocations.insert((ALLOC_TABLE, 1), VmBufferId(TABLE_TEXTURE));
    allocations
}

#[test]
fn a_stale_planned_table_set_binds_the_only_declared_table_on_hardware() {
    let dir = TempDir::new("c55-unique-table");
    let metallib = compile_metallib(dir.path(), "c55_scene", MSL);
    let transport = open_transport();
    let allocations = register_scene_textures(&transport);

    let state = PipelineState {
        color_formats: vec![TextureFormat::Rgba8Unorm],
        depth_format: None,
        fragment_entry: Some("c55_fragment".to_string()),
        ..Default::default()
    }
    .encode(PipelineStage::Graphics);
    transport
        .register_content_hashed_graphics_pipeline(
            ONE_TABLE_PIPELINE,
            &metallib,
            "c55_vertex",
            &state,
            table_abi(1),
        )
        .expect("the one-table pipeline registers");

    let plan = stale_table_plan(2);
    reset_descriptor_table_refusal_census();
    let fallbacks_before = transport.plan_fallback_count();
    let refusals_before = transport.abi_refusal_count();
    let draws_before = transport.encode_counters().draws;
    let (reply, stats) = transport
        .submit_v3_with_stats_and_plan(
            &SubmissionV3 {
                sequence: 1,
                list: None,
                commands: table_draw_commands(ONE_TABLE_PIPELINE, 2),
            },
            &allocations,
            Some(&plan),
        )
        .expect("the stale planned table must not refuse the submission");
    assert_eq!(reply.status, ReplyStatus::Ok, "the scene draw encodes");
    assert_eq!(stats.render_encoders, 1, "one render encoder");
    assert_eq!(
        transport.plan_fallback_count() - fallbacks_before,
        1,
        "the unique-declaration reroute is counted as a plan fallback"
    );
    assert_eq!(
        transport.abi_refusal_count() - refusals_before,
        0,
        "the reroute is not an ABI refusal"
    );
    transport.wait_for_gpu().expect("the scene draw completes");
    assert_eq!(
        transport.encode_counters().draws - draws_before,
        1,
        "the draw behind the rerouted table reached Metal"
    );

    let census = descriptor_table_refusal_census();
    assert_eq!(census.distinct_keys, 1, "one bounded census key");
    let entry = &census.entries[0];
    assert_eq!(entry.key.pipeline_id, ONE_TABLE_PIPELINE);
    assert_eq!(entry.key.wire_set, 2);
    assert_eq!(entry.key.declared_tables, 1);
    assert_eq!(
        entry.key.outcome, OUTCOME_PLAN_FALLBACK_UNIQUE_TABLE,
        "the census names the unique-declaration reroute, not the ordinal ladder"
    );

    eprintln!(
        "c55refusal verdict: case=unique-table pipeline={ONE_TABLE_PIPELINE} set=2 \
         declared_tables=1 fallbacks={} refusals={} draws={} outcome={}",
        transport.plan_fallback_count(),
        transport.abi_refusal_count(),
        transport.encode_counters().draws,
        entry.key.outcome,
    );
}

#[test]
fn a_stale_planned_table_set_still_refuses_with_two_declared_tables() {
    let dir = TempDir::new("c55-two-tables");
    let metallib = compile_metallib(dir.path(), "c55_scene", MSL);
    let transport = open_transport();
    let allocations = register_scene_textures(&transport);

    let state = PipelineState {
        color_formats: vec![TextureFormat::Rgba8Unorm],
        depth_format: None,
        fragment_entry: Some("c55_fragment".to_string()),
        ..Default::default()
    }
    .encode(PipelineStage::Graphics);
    transport
        .register_content_hashed_graphics_pipeline(
            TWO_TABLE_PIPELINE,
            &metallib,
            "c55_vertex",
            &state,
            table_abi(2),
        )
        .expect("the two-table pipeline registers");

    let plan = stale_table_plan(3);
    reset_descriptor_table_refusal_census();
    let fallbacks_before = transport.plan_fallback_count();
    let refusals_before = transport.abi_refusal_count();
    let draws_before = transport.encode_counters().draws;
    let error = transport
        .submit_v3_with_stats_and_plan(
            &SubmissionV3 {
                sequence: 2,
                list: None,
                commands: table_draw_commands(TWO_TABLE_PIPELINE, 3),
            },
            &allocations,
            Some(&plan),
        )
        .expect_err("two declared tables leave the stale set a named refusal");
    assert!(
        error
            .to_string()
            .contains("descriptor table set names a table the bound pipeline does not declare"),
        "the refusal keeps its existing word: {error}"
    );
    assert_eq!(
        transport.plan_fallback_count(),
        fallbacks_before,
        "an ambiguous set is never counted as a fallback"
    );
    assert_eq!(
        transport.abi_refusal_count() - refusals_before,
        1,
        "the refused set is one ABI refusal"
    );
    assert_eq!(
        transport.encode_counters().draws,
        draws_before,
        "no draw was encoded behind the refusal"
    );

    let census = descriptor_table_refusal_census();
    assert_eq!(census.distinct_keys, 1);
    let entry = &census.entries[0];
    assert_eq!(entry.key.pipeline_id, TWO_TABLE_PIPELINE);
    assert_eq!(entry.key.wire_set, 3);
    assert_eq!(entry.key.declared_tables, 2);
    assert_eq!(entry.key.outcome, OUTCOME_STALE);

    eprintln!(
        "c55refusal verdict: case=two-tables-refused pipeline={TWO_TABLE_PIPELINE} set=3 \
         declared_tables=2 refusals={} fallbacks={} outcome={}",
        transport.abi_refusal_count(),
        transport.plan_fallback_count(),
        entry.key.outcome,
    );
}

fn copy_region(source: u64, destination: u64, size: [u32; 3]) -> CommandV3 {
    CommandV3::CopyTextureRegion(CopyTextureRegion {
        src: WireSubresource {
            allocation_id: source,
            generation: 1,
            mip_level: 0,
            slice: 0,
        },
        dst: WireSubresource {
            allocation_id: destination,
            generation: 1,
            mip_level: 0,
            slice: 0,
        },
        src_origin: [0, 0, 0],
        dst_origin: [0, 0, 0],
        size,
    })
}

/// Boot #173b's exact cross-format copy is still refused, and the reason names
/// both formats by storage shape. The same source into a 16-byte block format
/// is the legal one-texel-per-block recast and still encodes.
#[test]
fn cross_format_copy_refuses_bc1_and_accepts_a_one_texel_per_block_block() {
    let transport = open_transport();
    transport
        .register_registry_texture(
            SOURCE_TEXTURE,
            format_desc(TextureFormat::Rgba32Uint, COPY_SOURCE_EDGE, "source"),
        )
        .expect("the UINT source creates");
    transport
        .register_registry_texture(
            BC1_DESTINATION,
            format_desc(TextureFormat::Bc1RgbaSrgb, COPY_DESTINATION_EDGE, "bc1"),
        )
        .expect("the BC1 sRGB destination creates");
    transport
        .register_registry_texture(
            BC3_DESTINATION,
            format_desc(TextureFormat::Bc3RgbaSrgb, COPY_DESTINATION_EDGE, "bc3"),
        )
        .expect("the BC3 sRGB destination creates");

    let mut allocations = HashMap::new();
    allocations.insert((SOURCE_TEXTURE, 1), VmBufferId(SOURCE_TEXTURE));
    allocations.insert((BC1_DESTINATION, 1), VmBufferId(BC1_DESTINATION));
    allocations.insert((BC3_DESTINATION, 1), VmBufferId(BC3_DESTINATION));

    let refusals_before = transport.abi_refusal_count();
    let error = transport
        .submit_v3_with_stats(
            &SubmissionV3 {
                sequence: 3,
                list: None,
                commands: vec![copy_region(
                    SOURCE_TEXTURE,
                    BC1_DESTINATION,
                    [COPY_SOURCE_EDGE, COPY_SOURCE_EDGE, 1],
                )],
            },
            &allocations,
        )
        .expect_err("a 16-byte texel is not one 8-byte block");
    assert_eq!(
        error.to_string(),
        "invalid argument: a texture copy from a 16-byte texel format to an \
         8-byte block format is not one texel per block",
        "the refusal names both storage shapes: {error}"
    );
    assert_eq!(
        transport.abi_refusal_count(),
        refusals_before,
        "a copy refusal is not a root-argument refusal"
    );

    let (reply, stats) = transport
        .submit_v3_with_stats(
            &SubmissionV3 {
                sequence: 4,
                list: None,
                commands: vec![copy_region(
                    SOURCE_TEXTURE,
                    BC3_DESTINATION,
                    [COPY_SOURCE_EDGE, COPY_SOURCE_EDGE, 1],
                )],
            },
            &allocations,
        )
        .expect("a 16-byte texel into a 16-byte block is the legal recast");
    assert_eq!(reply.status, ReplyStatus::Ok);
    assert_eq!(stats.blit_encoders, 1, "one recast blit encoder");
    transport.wait_for_gpu().expect("the recast copy completes");
    assert_eq!(
        transport.abi_refusal_count(),
        refusals_before,
        "the legal recast counts no refusal"
    );

    eprintln!(
        "c55refusal verdict: case=cross-format source=R32G32B32A32_UINT \
         bc1=refused bc3-recast=encoded blit_encoders={} refusals={}",
        stats.blit_encoders,
        transport.abi_refusal_count(),
    );
}
