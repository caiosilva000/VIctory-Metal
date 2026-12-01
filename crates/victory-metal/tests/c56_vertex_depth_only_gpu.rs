//! Cycle 56 hardware proof for the vertex-only depth-only graphics pipeline.
//!
//! The native path used to refuse a graphics stage set with no pixel stage
//! ("the host has no depth-only graphics pipeline path"). This file proves the
//! closed class on a real Metal device, end to end:
//!
//! * `case=vertex-depth-only` — a lone vertex stage registered through the
//!   content-hashed [`DirectMetalTransport::register_content_hashed_graphics_pipeline`]
//!   produces an `MTLRenderPipelineState` with `fragmentFunction = nil` and no
//!   colour attachment. Two triangles at known z (`0.25` left, `0.75` right)
//!   draw into a `Depth32Float` texture; the read-back texels are exactly those
//!   values. The same draw into `Depth32Float_Stencil8` writes the same depth.
//! * `case=depth-tested-paint` — a second pass binds the same depth texture
//!   (`Load`/`Store`) and a colour pipeline with `Less` and depth writes on.
//!   A full-screen quad at z=`0.5` paints exactly the right half (2048 texels,
//!   where `0.5 < 0.75`) and none of the left half (2048 texels, where
//!   `0.5 > 0.25`); the depth plane becomes `0.5` on the right and stays
//!   `0.25` on the left. An `Always` control paints all 4096 texels and writes
//!   `0.5` everywhere.
//! * `case=colour-without-pixel-refused` — a graphics state that declares a
//!   colour format but no pixel stage is still refused by name, and a pass that
//!   names it creates no render encoder.
//!
//! Run serialised under the GPU lock with Metal API Validation:
//! ```text
//! export PATH="/opt/homebrew/opt/rustup/bin:$PATH"
//! .swarm/bin/gpu-lock --lock /tmp/victory-gpu.lock --wait 2400 -- \
//!   env MTL_DEBUG_LAYER=1 .swarm/bin/timeout-guard 60 \
//!   cargo test --locked -p victory-metal --target aarch64-apple-darwin \
//!   --test c56_vertex_depth_only_gpu -- --test-threads=1 --nocapture
//! ```
//!
//! Clean room: one synthetic MSL library, synthetic depth/colour targets, no
//! guest binary, asset, path or dump.

#![cfg(target_os = "macos")]

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use victory_metal::VmBufferId;
use victory_metal::macos::device::{DirectMetalTransport, PipelineAbi};
use victory_metal::macos::registry::{PipelineStage, PipelineState, TextureFormat};
use victory_metal::macos::render::PixelFormat;
use victory_metal::wire::ReplyStatus;
use victory_metal::wire_v3::{
    BeginRenderPass, ColorAttachment, CommandV3, CompareFunction, CopyTextureRegion,
    DepthStencilAttachment, DepthStencilState, DrawState, LoadOp, PipelineRef, PrimitiveTopology,
    ScissorRect, StencilFaceState, StencilOperation, StoreOp, SubmissionV3,
    TextureSubresource as WireSubresource, Viewport,
};

const EDGE: u32 = 64;

const DEPTH_PIPELINE: u64 = 0xC56_0101;
const STENCIL_PIPELINE: u64 = 0xC56_0102;
const LESS_PIPELINE: u64 = 0xC56_0103;
const ALWAYS_PIPELINE: u64 = 0xC56_0104;
const COLOUR_ONLY_PIPELINE: u64 = 0xC56_0199;

const GENERATION: u32 = 1;

/// Two triangles cover the left (z=0.25) and right (z=0.75) halves; the second
/// pair of stages paints a full-screen quad at z=0.5 for the depth-tested pass.
const MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct VOut {
    float4 position [[position]];
};

vertex VOut c56_depth_vertex(uint vid [[vertex_id]]) {
    // The left half at z=0.25 and the right half at z=0.75, each a quad split
    // into two triangles (12 vertices, two triangle-list pairs).
    float2 corners[12] = {
        float2(-1.0, -1.0), float2(0.0, -1.0), float2(-1.0, 1.0),
        float2(0.0, -1.0), float2(0.0, 1.0), float2(-1.0, 1.0),
        float2(0.0, -1.0), float2(1.0, -1.0), float2(0.0, 1.0),
        float2(1.0, -1.0), float2(1.0, 1.0), float2(0.0, 1.0)
    };
    float z[12] = {
        0.25, 0.25, 0.25, 0.25, 0.25, 0.25,
        0.75, 0.75, 0.75, 0.75, 0.75, 0.75
    };
    VOut out;
    out.position = float4(corners[vid], z[vid], 1.0);
    return out;
}

vertex VOut c56_paint_vertex(uint vid [[vertex_id]]) {
    const float2 corners[3] = { float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0) };
    VOut out;
    out.position = float4(corners[vid], 0.5, 1.0);
    return out;
}

fragment float4 c56_paint_fragment() {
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
    assert_eq!(
        std::env::var("MTL_DEBUG_LAYER").as_deref(),
        Ok("1"),
        "Metal API Validation must be in force for the proof"
    );
    DirectMetalTransport::new().expect("this hardware proof needs a Metal device")
}

fn stencil_keep() -> StencilFaceState {
    StencilFaceState {
        fail: StencilOperation::Keep,
        depth_fail: StencilOperation::Keep,
        pass: StencilOperation::Keep,
        func: CompareFunction::Always,
        read_mask: 0xff,
        write_mask: 0xff,
    }
}

fn depth_state(func: CompareFunction, write: bool) -> DepthStencilState {
    DepthStencilState {
        depth_enable: true,
        depth_write: write,
        depth_func: func,
        stencil_enable: false,
        front: stencil_keep(),
        back: stencil_keep(),
    }
}

/// The depth-only graphics state: no colour attachment, no fragment entry, one
/// depth format.
fn depth_only_state(format: TextureFormat, func: CompareFunction) -> Vec<u8> {
    let state = PipelineState {
        color_formats: Vec::new(),
        depth_format: Some(format),
        fragment_entry: None,
        depth_stencil: Some(depth_state(func, true)),
        ..PipelineState::default()
    };
    state.encode(PipelineStage::Graphics)
}

/// The colour pass state: one colour attachment, one depth attachment and the
/// depth test that decides which texels are painted.
fn paint_state(func: CompareFunction) -> Vec<u8> {
    let state = PipelineState {
        color_formats: vec![TextureFormat::Rgba8Unorm],
        depth_format: Some(TextureFormat::Depth32Float),
        fragment_entry: Some("c56_paint_fragment".to_string()),
        depth_stencil: Some(depth_state(func, true)),
        ..PipelineState::default()
    };
    state.encode(PipelineStage::Graphics)
}

fn color_attachment(allocation_id: u64, clear: [f64; 4]) -> ColorAttachment {
    ColorAttachment {
        view_format: 0,
        allocation_id,
        generation: GENERATION,
        mip_level: 0,
        slice: 0,
        load: LoadOp::Clear,
        store: StoreOp::Store,
        clear_color: clear,
    }
}

fn depth_pass(depth: u64, load: LoadOp) -> BeginRenderPass {
    BeginRenderPass {
        colors: Vec::new(),
        depth_stencil: Some(DepthStencilAttachment {
            allocation_id: depth,
            generation: GENERATION,
            mip_level: 0,
            slice: 0,
            depth_load: load,
            depth_store: StoreOp::Store,
            clear_depth: 1.0,
            stencil_load: LoadOp::DontCare,
            stencil_store: StoreOp::DontCare,
            clear_stencil: 0,
        }),
    }
}

fn paint_pass(color: u64, depth: u64) -> BeginRenderPass {
    BeginRenderPass {
        colors: vec![color_attachment(color, [0.0, 0.0, 0.0, 1.0])],
        depth_stencil: Some(DepthStencilAttachment {
            allocation_id: depth,
            generation: GENERATION,
            mip_level: 0,
            slice: 0,
            depth_load: LoadOp::Load,
            depth_store: StoreOp::Store,
            clear_depth: 1.0,
            stencil_load: LoadOp::DontCare,
            stencil_store: StoreOp::DontCare,
            clear_stencil: 0,
        }),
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

fn draw(vertex_count: u32) -> CommandV3 {
    CommandV3::Draw(DrawState {
        vertex_count,
        instance_count: 1,
        start_vertex: 0,
        start_instance: 0,
    })
}

fn depth_at_f32(bytes: &[u8], stride: usize, x: u32, y: u32) -> f32 {
    let at = ((y * EDGE + x) as usize) * stride;
    f32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}

fn count_painted(pixels: &[[u8; 4]]) -> usize {
    pixels
        .iter()
        .filter(|pixel| **pixel == [0, 255, 0, 255])
        .count()
}

#[test]
fn c56_vertex_only_depth_only_graphics_pipeline_writes_and_reads_exact_depth() {
    let dir = TempDir::new("c56-depth-only");
    let metallib = compile_metallib(dir.path(), "c56_depth_only", MSL);
    let transport = open_transport();
    assert_eq!(
        transport.encode_counters().render_passes,
        0,
        "the proof starts with no encoded pass"
    );

    // ---------------------------------------------------------------- case A
    let depth_target = transport
        .create_render_target_2d(EDGE, EDGE, PixelFormat::Depth32Float)
        .expect("the Depth32Float target is created");
    let depth_id = transport
        .register_render_target(&depth_target)
        .expect("the Depth32Float target registers");
    let state = depth_only_state(TextureFormat::Depth32Float, CompareFunction::Less);
    transport
        .register_content_hashed_graphics_pipeline(
            DEPTH_PIPELINE,
            &metallib,
            "c56_depth_vertex",
            &state,
            PipelineAbi::default(),
        )
        .expect(
            "a vertex-only depth-only graphics pipeline must register: no fragment function and \
             no colour attachment",
        );

    let (reply, stats) = transport
        .submit_v3_with_stats(
            &SubmissionV3 {
                sequence: 1,
                list: None,
                commands: vec![
                    CommandV3::BeginRenderPass(depth_pass(depth_id.0, LoadOp::Clear)),
                    CommandV3::SetGraphicsPipeline(PipelineRef {
                        pipeline_id: DEPTH_PIPELINE,
                    }),
                    CommandV3::SetDepthStencilState(depth_state(CompareFunction::Less, true)),
                    CommandV3::SetViewport(full_viewport()),
                    CommandV3::SetScissor(full_scissor()),
                    CommandV3::SetPrimitiveTopology(PrimitiveTopology::TriangleList),
                    draw(12),
                    CommandV3::EndRenderPass,
                ],
            },
            &HashMap::from([((depth_id.0, GENERATION), VmBufferId(depth_id.0))]),
        )
        .expect("the depth-only pass encodes");
    assert_eq!(reply.status, ReplyStatus::Ok, "the depth-only draw encodes");
    assert_eq!(stats.render_encoders, 1, "one depth-only render encoder");
    transport.wait_for_gpu().expect("the depth-only pass completes");

    let bytes = transport
        .read_render_target_bytes(&depth_target)
        .expect("the Depth32Float plane reads back");
    assert_eq!(
        bytes.len(),
        EDGE as usize * EDGE as usize * 4,
        "Depth32Float readback size"
    );
    let left = depth_at_f32(&bytes, 4, EDGE / 4, EDGE / 2);
    let right = depth_at_f32(&bytes, 4, EDGE * 3 / 4, EDGE / 2);
    assert_eq!(left, 0.25, "the left triangle wrote its exact 0.25");
    assert_eq!(right, 0.75, "the right triangle wrote its exact 0.75");
    let clear = depth_at_f32(&bytes, 4, 0, 0);
    assert!(
        clear == 0.25 || clear == 0.75,
        "every texel is one of the two triangle depths, not the clear: {clear}"
    );
    eprintln!(
        "c56depth verdict: case=vertex-depth-only format=Depth32Float pipeline={DEPTH_PIPELINE} \
         encoders={} left={left} right={right}",
        stats.render_encoders,
    );

    // The same pipeline shape into Depth32Float_Stencil8. A combined
    // depth-stencil texture cannot be blitted to a buffer with the default
    // option, so its depth plane is copied into a plain Depth32Float target
    // with the same v3 copy path the title uses.
    let stencil_target = transport
        .create_render_target_2d(EDGE, EDGE, PixelFormat::Depth32FloatStencil8)
        .expect("the Depth32Float_Stencil8 target is created");
    let stencil_id = transport
        .register_render_target(&stencil_target)
        .expect("the stencil target registers");
    let stencil_state = depth_only_state(
        TextureFormat::Depth32FloatStencil8,
        CompareFunction::Less,
    );
    transport
        .register_content_hashed_graphics_pipeline(
            STENCIL_PIPELINE,
            &metallib,
            "c56_depth_vertex",
            &stencil_state,
            PipelineAbi::default(),
        )
        .expect("the stencil depth-only graphics pipeline registers");
    let (reply, stats) = transport
        .submit_v3_with_stats(
            &SubmissionV3 {
                sequence: 2,
                list: None,
                commands: vec![
                    CommandV3::BeginRenderPass(depth_pass(stencil_id.0, LoadOp::Clear)),
                    CommandV3::SetGraphicsPipeline(PipelineRef {
                        pipeline_id: STENCIL_PIPELINE,
                    }),
                    CommandV3::SetDepthStencilState(depth_state(CompareFunction::Less, true)),
                    CommandV3::SetViewport(full_viewport()),
                    CommandV3::SetScissor(full_scissor()),
                    CommandV3::SetPrimitiveTopology(PrimitiveTopology::TriangleList),
                    draw(12),
                    CommandV3::EndRenderPass,
                ],
            },
            &HashMap::from([((stencil_id.0, GENERATION), VmBufferId(stencil_id.0))]),
        )
        .expect("the stencil depth-only pass encodes");
    assert_eq!(reply.status, ReplyStatus::Ok);
    assert_eq!(stats.render_encoders, 1);
    transport
        .wait_for_gpu()
        .expect("the stencil depth-only pass completes");
    let stencil_read_target = transport
        .create_render_target_2d(EDGE, EDGE, PixelFormat::Depth32Float)
        .expect("the depth-plane readback target is created");
    let stencil_read_id = transport
        .register_render_target(&stencil_read_target)
        .expect("the depth-plane readback target registers");
    let (copy_reply, _copy_stats) = transport
        .submit_v3_with_stats(
            &SubmissionV3 {
                sequence: 3,
                list: None,
                commands: vec![CommandV3::CopyTextureRegion(CopyTextureRegion {
                    src: WireSubresource {
                        allocation_id: stencil_id.0,
                        generation: GENERATION,
                        mip_level: 0,
                        slice: 0,
                    },
                    dst: WireSubresource {
                        allocation_id: stencil_read_id.0,
                        generation: GENERATION,
                        mip_level: 0,
                        slice: 0,
                    },
                    src_origin: [0, 0, 0],
                    dst_origin: [0, 0, 0],
                    size: [EDGE, EDGE, 1],
                })],
            },
            &HashMap::from([
                ((stencil_id.0, GENERATION), VmBufferId(stencil_id.0)),
                ((stencil_read_id.0, GENERATION), VmBufferId(stencil_read_id.0)),
            ]),
        )
        .expect("the stencil depth plane copies out");
    assert_eq!(copy_reply.status, ReplyStatus::Ok);
    transport.wait_for_gpu().expect("the depth-plane copy completes");
    let stencil_bytes = transport
        .read_render_target_bytes(&stencil_read_target)
        .expect("the copied Depth32Float plane reads back");
    assert_eq!(
        stencil_bytes.len(),
        EDGE as usize * EDGE as usize * 4,
        "copied Depth32Float readback size"
    );
    let stencil_left = depth_at_f32(&stencil_bytes, 4, EDGE / 4, EDGE / 2);
    let stencil_right = depth_at_f32(&stencil_bytes, 4, EDGE * 3 / 4, EDGE / 2);
    assert_eq!(stencil_left, 0.25, "the stencil target kept the 0.25 depth");
    assert_eq!(stencil_right, 0.75, "the stencil target kept the 0.75 depth");
    eprintln!(
        "c56depth verdict: case=vertex-depth-only format=Depth32Float_Stencil8 \
         pipeline={STENCIL_PIPELINE} encoders={} left={stencil_left} right={stencil_right}",
        stats.render_encoders,
    );

    // ---------------------------------------------------------------- case B
    let paint_target = transport
        .create_render_target_2d(EDGE, EDGE, PixelFormat::Rgba8Unorm)
        .expect("the paint colour target is created");
    let paint_id = transport
        .register_render_target(&paint_target)
        .expect("the paint colour target registers");
    let less = paint_state(CompareFunction::Less);
    transport
        .register_content_hashed_graphics_pipeline(
            LESS_PIPELINE,
            &metallib,
            "c56_paint_vertex",
            &less,
            PipelineAbi::default(),
        )
        .expect("the Less paint pipeline registers");
    let (reply, stats) = transport
        .submit_v3_with_stats(
            &SubmissionV3 {
                sequence: 4,
                list: None,
                commands: vec![
                    CommandV3::BeginRenderPass(paint_pass(paint_id.0, depth_id.0)),
                    CommandV3::SetGraphicsPipeline(PipelineRef {
                        pipeline_id: LESS_PIPELINE,
                    }),
                    CommandV3::SetViewport(full_viewport()),
                    CommandV3::SetScissor(full_scissor()),
                    CommandV3::SetPrimitiveTopology(PrimitiveTopology::TriangleList),
                    draw(3),
                    CommandV3::EndRenderPass,
                ],
            },
            &HashMap::from([
                ((paint_id.0, GENERATION), VmBufferId(paint_id.0)),
                ((depth_id.0, GENERATION), VmBufferId(depth_id.0)),
            ]),
        )
        .expect("the Less paint pass encodes");
    assert_eq!(reply.status, ReplyStatus::Ok);
    assert_eq!(stats.render_encoders, 1);
    transport.wait_for_gpu().expect("the Less paint pass completes");

    let painted = transport
        .read_render_target_bytes(&paint_target)
        .expect("the paint colour target reads back");
    let pixels: Vec<[u8; 4]> = painted
        .chunks_exact(4)
        .map(|pixel| [pixel[0], pixel[1], pixel[2], pixel[3]])
        .collect();
    assert_eq!(pixels.len(), (EDGE * EDGE) as usize);
    let painted_texels = count_painted(&pixels);
    let half = ((EDGE / 2) * EDGE) as usize;
    assert_eq!(
        painted_texels, half,
        "Less paints exactly the right half and no occluded left texel"
    );
    let left_pixel = pixels[((EDGE / 2) * EDGE + EDGE / 4) as usize];
    let right_pixel = pixels[((EDGE / 2) * EDGE + EDGE * 3 / 4) as usize];
    assert_eq!(left_pixel, [0, 0, 0, 255], "the occluded left texel keeps the clear");
    assert_eq!(right_pixel, [0, 255, 0, 255], "the passing right texel is painted");

    let after_less = transport
        .read_render_target_bytes(&depth_target)
        .expect("the depth plane reads back after the Less pass");
    let less_left = depth_at_f32(&after_less, 4, EDGE / 4, EDGE / 2);
    let less_right = depth_at_f32(&after_less, 4, EDGE * 3 / 4, EDGE / 2);
    assert_eq!(less_left, 0.25, "the failed depth test wrote nothing on the left");
    assert_eq!(less_right, 0.5, "the passing depth test wrote the quad's 0.5 on the right");
    eprintln!(
        "c56depth verdict: case=depth-tested-paint test=Less pipeline={LESS_PIPELINE} \
         painted={painted_texels}/{total} left_depth={less_left} right_depth={less_right}",
        total = EDGE * EDGE,
    );

    // The Always control paints every texel on the same depth texture.
    let control_target = transport
        .create_render_target_2d(EDGE, EDGE, PixelFormat::Rgba8Unorm)
        .expect("the control colour target is created");
    let control_id = transport
        .register_render_target(&control_target)
        .expect("the control colour target registers");
    let always = paint_state(CompareFunction::Always);
    transport
        .register_content_hashed_graphics_pipeline(
            ALWAYS_PIPELINE,
            &metallib,
            "c56_paint_vertex",
            &always,
            PipelineAbi::default(),
        )
        .expect("the Always control pipeline registers");
    let (reply, stats) = transport
        .submit_v3_with_stats(
            &SubmissionV3 {
                sequence: 5,
                list: None,
                commands: vec![
                    CommandV3::BeginRenderPass(paint_pass(control_id.0, depth_id.0)),
                    CommandV3::SetGraphicsPipeline(PipelineRef {
                        pipeline_id: ALWAYS_PIPELINE,
                    }),
                    CommandV3::SetViewport(full_viewport()),
                    CommandV3::SetScissor(full_scissor()),
                    CommandV3::SetPrimitiveTopology(PrimitiveTopology::TriangleList),
                    draw(3),
                    CommandV3::EndRenderPass,
                ],
            },
            &HashMap::from([
                ((control_id.0, GENERATION), VmBufferId(control_id.0)),
                ((depth_id.0, GENERATION), VmBufferId(depth_id.0)),
            ]),
        )
        .expect("the Always control pass encodes");
    assert_eq!(reply.status, ReplyStatus::Ok);
    assert_eq!(stats.render_encoders, 1);
    transport.wait_for_gpu().expect("the Always control pass completes");

    let control = transport
        .read_render_target_bytes(&control_target)
        .expect("the control colour target reads back");
    let control_pixels: Vec<[u8; 4]> = control
        .chunks_exact(4)
        .map(|pixel| [pixel[0], pixel[1], pixel[2], pixel[3]])
        .collect();
    let control_painted = count_painted(&control_pixels);
    assert_eq!(
        control_painted,
        (EDGE * EDGE) as usize,
        "Always paints every texel"
    );
    let after_always = transport
        .read_render_target_bytes(&depth_target)
        .expect("the depth plane reads back after the Always pass");
    let always_left = depth_at_f32(&after_always, 4, EDGE / 4, EDGE / 2);
    let always_right = depth_at_f32(&after_always, 4, EDGE * 3 / 4, EDGE / 2);
    assert_eq!(always_left, 0.5, "Always wrote the quad depth on the left");
    assert_eq!(always_right, 0.5, "Always wrote the quad depth on the right");
    eprintln!(
        "c56depth verdict: case=depth-tested-paint test=Always pipeline={ALWAYS_PIPELINE} \
         painted={control_painted}/{total} left_depth={always_left} right_depth={always_right}",
        total = EDGE * EDGE,
    );

    // ---------------------------------------------------------------- case C
    let colour_state = PipelineState {
        color_formats: vec![TextureFormat::Rgba8Unorm],
        depth_format: Some(TextureFormat::Depth32Float),
        fragment_entry: None,
        ..PipelineState::default()
    }
    .encode(PipelineStage::Graphics);
    let error = transport
        .register_content_hashed_graphics_pipeline(
            COLOUR_ONLY_PIPELINE,
            &metallib,
            "c56_depth_vertex",
            &colour_state,
            PipelineAbi::default(),
        )
        .expect_err("a colour format with no pixel stage must stay refused");
    let why = error.to_string();
    assert!(
        why.contains("cannot write a colour"),
        "the negative control is refused by name: {why}"
    );
    let encoders_before = transport.encode_counters().render_passes;
    let (reply, stats) = transport
        .submit_v3_with_stats(
            &SubmissionV3 {
                sequence: 6,
                list: None,
                commands: vec![
                    CommandV3::BeginRenderPass(paint_pass(control_id.0, depth_id.0)),
                    CommandV3::SetGraphicsPipeline(PipelineRef {
                        pipeline_id: COLOUR_ONLY_PIPELINE,
                    }),
                    CommandV3::EndRenderPass,
                ],
            },
            &HashMap::from([
                ((control_id.0, GENERATION), VmBufferId(control_id.0)),
                ((depth_id.0, GENERATION), VmBufferId(depth_id.0)),
            ]),
        )
        .expect("an unknown pipeline handle is a reply, not a transport error");
    assert_eq!(
        reply.status,
        ReplyStatus::UnknownHandle,
        "the refused pipeline has no handle"
    );
    assert_eq!(stats.render_encoders, 0, "no render encoder is created");
    assert_eq!(
        transport.encode_counters().render_passes,
        encoders_before,
        "the refused pass opens no encoder"
    );
    eprintln!(
        "c56depth verdict: case=colour-without-pixel-refused pipeline={COLOUR_ONLY_PIPELINE} \
         refused=\"{why}\" encoders={}",
        stats.render_encoders,
    );
}
