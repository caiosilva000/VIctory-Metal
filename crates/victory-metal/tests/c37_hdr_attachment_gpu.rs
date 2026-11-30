//! Hardware proof for HDR / G-buffer colour targets and depth-only passes.
//!
//! Two behaviours are proven on a real Apple GPU, end to end through the v3
//! encoder:
//!
//! 1. A known constant renders into `R32Float`, `RG16Float` and `RG32Float`
//!    colour targets, and the texels read back are exactly the values written.
//!    These are the Metal pixel formats the guest bound as render targets and
//!    that the renderer used to refuse as "unsupported for render attachments".
//! 2. A pass with **zero colour attachments** and one depth attachment
//!    (a shadow-map / Z-pre-pass shape) clears, draws depth-writing geometry
//!    under `LessEqual` and reads the resulting depth plane back. A later,
//!    farther fragment is rejected, so the read-back is depth testing and not
//!    just a clear.
//!
//! Every case prints exactly one `c37hdr verdict: ...` line. A missing Metal
//! device fails the test instead of skipping: this file is a hardware gate.
//!
//! Run serialised (Metal API Validation on):
//! ```text
//! /Users/ismadev/developer/compatibility/.swarm/bin/gpu-lock \
//!   --lock /tmp/victory-gpu.lock --wait 3600 -- \
//!   env MTL_DEBUG_LAYER=1 cargo test --locked -p victory-metal \
//!     --target aarch64-apple-darwin --test c37_hdr_attachment_gpu \
//!     -- --test-threads=1 --nocapture
//! ```

#![cfg(target_os = "macos")]

use std::collections::HashMap;

use victory_metal::VmBufferId;
use victory_metal::macos::device::DirectMetalTransport;
use victory_metal::macos::render::{GraphicsPipeline, PixelFormat};
use victory_metal::wire::ReplyStatus;
use victory_metal::wire_v3::{
    BeginRenderPass, CommandV3, CompareFunction, DepthStencilAttachment, DepthStencilState,
    DrawState, LoadOp, PipelineRef, PrimitiveTopology, ScissorRect, StencilFaceState,
    StencilOperation, StoreOp, SubmissionV3, Viewport,
};

const EDGE: u32 = 64;
/// Colour allocation id the pass names.
const COLOUR: u64 = 0x1;
/// Depth allocation id the depth-only pass names.
const DEPTH: u64 = 0x2;

/// A full-viewport triangle whose fragment writes a known constant.
///
/// The first component is 0.25 and the second 0.5, both exactly representable
/// in 32-bit float and in 16-bit float, so each format's read-back is compared
/// against an exact value rather than an approximation.
const COLOUR_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct VOut {
    float4 position [[position]];
};

vertex VOut c37_vertex(uint vid [[vertex_id]]) {
    float2 positions[3] = {
        float2(-1.0, -1.0),
        float2(3.0, -1.0),
        float2(-1.0, 3.0),
    };
    VOut out;
    out.position = float4(positions[vid], 0.0, 1.0);
    return out;
}

fragment float4 c37_fragment() {
    return float4(0.25, 0.5, 0.75, 1.0);
}
"#;

/// Depth-only geometry: nine vertices in three draws.
///
/// * vertex ids 0..2: the full-screen triangle at z = 0.75 (fills depth),
/// * vertex ids 3..5: the lower-left triangle at z = 0.25 (passes `LessEqual`),
/// * vertex ids 6..8: the full-screen triangle at z = 0.90 (fails `LessEqual`
///   everywhere the plane is already 0.25 or 0.75).
///
/// The fragment stage writes no colour, which is what makes the pipeline
/// compatible with a pass that has no colour attachment.
const DEPTH_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct VOut {
    float4 position [[position]];
};

vertex VOut c37_depth_vertex(uint vid [[vertex_id]]) {
    float2 positions[9] = {
        float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0),
        float2(-1.0, -1.0), float2(1.0, -1.0), float2(-1.0, 1.0),
        float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0),
    };
    float depths[9] = {
        0.75, 0.75, 0.75,
        0.25, 0.25, 0.25,
        0.90, 0.90, 0.90,
    };
    VOut out;
    out.position = float4(positions[vid], depths[vid], 1.0);
    return out;
}

fragment void c37_depth_fragment() {
}
"#;

fn open_transport() -> DirectMetalTransport {
    DirectMetalTransport::new()
        .expect("this hardware proof needs a Metal device; a missing device is a failure, not a skip")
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

fn submit(
    transport: &DirectMetalTransport,
    allocations: &HashMap<(u64, u32), VmBufferId>,
    commands: Vec<CommandV3>,
    sequence: u32,
) {
    let (reply, _stats) = transport
        .submit_v3_with_stats(
            &SubmissionV3 {
                sequence,
                list: None,
                commands,
            },
            allocations,
        )
        .expect("submission executes");
    assert_eq!(reply.status, ReplyStatus::Ok, "submission status");
    transport.wait_for_gpu().expect("GPU completes");
}

/// One colour-format case: render 0.25/0.5, read the texels back, assert exact
/// values for every texel of the target.
fn colour_case(
    transport: &DirectMetalTransport,
    format: PixelFormat,
    sequence: u32,
    expected: &dyn Fn(&[u8]) -> bool,
) {
    let target = transport
        .create_render_target_2d(EDGE, EDGE, format)
        .unwrap_or_else(|error| panic!("{format:?} target creation failed: {error}"));
    let handle = transport
        .register_render_target(&target)
        .expect("target registers");

    let pipeline = GraphicsPipeline::compile(
        transport,
        COLOUR_MSL,
        "c37_vertex",
        "c37_fragment",
        format,
        None,
    )
    .unwrap_or_else(|error| panic!("{format:?} pipeline failed to compile: {error}"));
    let pipeline_id = transport
        .register_graphics_pipeline_state(pipeline)
        .expect("pipeline registers")
        .0;

    let commands = vec![
        CommandV3::BeginRenderPass(BeginRenderPass {
            colors: vec![victory_metal::wire_v3::ColorAttachment {
                view_format: 0,
                allocation_id: COLOUR,
                generation: 1,
                mip_level: 0,
                slice: 0,
                load: LoadOp::Clear,
                store: StoreOp::Store,
                clear_color: [0.0, 0.0, 0.0, 0.0],
            }],
            depth_stencil: None,
        }),
        CommandV3::SetGraphicsPipeline(PipelineRef { pipeline_id }),
        CommandV3::SetViewport(full_viewport()),
        CommandV3::SetScissor(full_scissor()),
        CommandV3::SetPrimitiveTopology(PrimitiveTopology::TriangleList),
        CommandV3::Draw(DrawState {
            vertex_count: 3,
            instance_count: 1,
            start_vertex: 0,
            start_instance: 0,
        }),
        CommandV3::EndRenderPass,
    ];
    submit(
        transport,
        &HashMap::from([((COLOUR, 1), VmBufferId(handle.0))]),
        commands,
        sequence,
    );

    let texels = transport
        .read_render_target_bytes(&target)
        .unwrap_or_else(|error| panic!("{format:?} readback failed: {error}"));
    let bytes_per_texel = format.bytes_per_texel() as usize;
    assert_eq!(
        texels.len(),
        EDGE as usize * EDGE as usize * bytes_per_texel,
        "{format:?} readback size"
    );
    let mut mismatches = 0usize;
    for texel in texels.chunks_exact(bytes_per_texel) {
        if !expected(texel) {
            mismatches += 1;
        }
    }
    assert_eq!(
        mismatches, 0,
        "{format:?}: {mismatches} of {} texels differ from the written constant",
        EDGE as usize * EDGE as usize
    );
    eprintln!(
        "c37hdr verdict: colour format={} texels={} exact=ok",
        format_name(format),
        EDGE as usize * EDGE as usize
    );
}

fn format_name(format: PixelFormat) -> &'static str {
    match format {
        PixelFormat::R32Float => "r32float",
        PixelFormat::Rg16Float => "rg16float",
        PixelFormat::Rg32Float => "rg32float",
        other => panic!("unexpected colour case {other:?}"),
    }
}

#[test]
fn hdr_colour_targets_accept_known_values() {
    let transport = open_transport();

    // R32Float (MTL 55): the guest's most common single-channel G-buffer
    // target. Fragment component 0 (0.25) lands in the one channel.
    colour_case(
        &transport,
        PixelFormat::R32Float,
        901,
        &|texel| f32::from_le_bytes([texel[0], texel[1], texel[2], texel[3]]) == 0.25,
    );

    // RG16Float (MTL 65): two half-float channels. 0.25 is 0x3400 and 0.5 is
    // 0x3800, both exact bit patterns.
    colour_case(&transport, PixelFormat::Rg16Float, 902, &|texel| {
        u16::from_le_bytes([texel[0], texel[1]]) == 0x3400
            && u16::from_le_bytes([texel[2], texel[3]]) == 0x3800
    });

    // RG32Float (MTL 105): two 32-bit float channels.
    colour_case(&transport, PixelFormat::Rg32Float, 903, &|texel| {
        f32::from_le_bytes([texel[0], texel[1], texel[2], texel[3]]) == 0.25
            && f32::from_le_bytes([texel[4], texel[5], texel[6], texel[7]]) == 0.5
    });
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

/// A pass with zero colour attachments clears depth, draws three depth-writing
/// triangles under `LessEqual`, and the depth plane reads back exactly.
#[test]
fn depth_only_pass_clears_tests_and_writes_depth() {
    let transport = open_transport();

    let depth_target = transport
        .create_render_target_2d(EDGE, EDGE, PixelFormat::Depth32Float)
        .expect("Depth32Float target");
    let depth_handle = transport
        .register_render_target(&depth_target)
        .expect("depth target registers");

    let depth_state = DepthStencilState {
        depth_enable: true,
        depth_write: true,
        depth_func: CompareFunction::LessEqual,
        stencil_enable: false,
        front: stencil_keep(),
        back: stencil_keep(),
    };
    let pipeline = GraphicsPipeline::compile_mrt_with_state(
        &transport,
        DEPTH_MSL,
        "c37_depth_vertex",
        "c37_depth_fragment",
        &[],
        Some(PixelFormat::Depth32Float),
        None,
        Some(&depth_state),
    )
    .expect("a depth-only pipeline compiles with no colour outputs");
    let pipeline_id = transport
        .register_graphics_pipeline_state(pipeline)
        .expect("depth-only pipeline registers")
        .0;

    let draw_at = |start_vertex: u32| {
        CommandV3::Draw(DrawState {
            vertex_count: 3,
            instance_count: 1,
            start_vertex,
            start_instance: 0,
        })
    };
    let commands = vec![
        CommandV3::BeginRenderPass(BeginRenderPass {
            // Zero colour attachments: the depth-only shape a shadow map or a
            // Z pre-pass uses.
            colors: Vec::new(),
            depth_stencil: Some(DepthStencilAttachment {
                allocation_id: DEPTH,
                generation: 1,
                mip_level: 0,
                slice: 0,
                depth_load: LoadOp::Clear,
                depth_store: StoreOp::Store,
                clear_depth: 1.0,
                stencil_load: LoadOp::DontCare,
                stencil_store: StoreOp::DontCare,
                clear_stencil: 0,
            }),
        }),
        CommandV3::SetGraphicsPipeline(PipelineRef { pipeline_id }),
        CommandV3::SetViewport(full_viewport()),
        CommandV3::SetScissor(full_scissor()),
        CommandV3::SetPrimitiveTopology(PrimitiveTopology::TriangleList),
        draw_at(0),
        draw_at(3),
        draw_at(6),
        CommandV3::EndRenderPass,
    ];
    submit(
        &transport,
        &HashMap::from([((DEPTH, 1), VmBufferId(depth_handle.0))]),
        commands,
        904,
    );

    let bytes = transport
        .read_render_target_bytes(&depth_target)
        .expect("depth readback");
    assert_eq!(
        bytes.len(),
        EDGE as usize * EDGE as usize * 4,
        "Depth32Float readback size"
    );
    let mut near = 0usize; // 0.25: accepted against the 0.75 plane
    let mut far = 0usize; // 0.75: the first full-screen triangle
    let mut rejected = 0usize; // 0.90: must never win
    let mut cleared = 0usize; // 1.0: must not survive the full-screen draw
    for texel in bytes.chunks_exact(4) {
        let value = f32::from_le_bytes([texel[0], texel[1], texel[2], texel[3]]);
        if value == 0.25 {
            near += 1;
        } else if value == 0.75 {
            far += 1;
        } else if value == 0.90 {
            rejected += 1;
        } else if value == 1.0 {
            cleared += 1;
        } else {
            panic!("unexpected depth value {value}");
        }
    }
    let total = EDGE as usize * EDGE as usize;
    assert_eq!(rejected, 0, "the 0.90 draw must fail LessEqual everywhere");
    assert_eq!(cleared, 0, "the full-screen 0.75 draw must fill the plane");
    assert!(
        near > total / 8,
        "the 0.25 triangle must win where it covers: {near} texels"
    );
    assert!(
        far > total / 2,
        "the remaining plane keeps 0.75: {far} texels"
    );
    assert_eq!(near + far, total);
    eprintln!(
        "c37hdr verdict: depth_only colours=0 clear=1.0 accepted=0.25 kept=0.75 rejected=0.9 near={near} far={far} ok"
    );
}
