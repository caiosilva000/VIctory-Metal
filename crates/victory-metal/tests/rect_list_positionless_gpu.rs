//! Hardware proof for the vertexless rect-list path (Cycle 53).
//!
//! The guest submits `vertex_count = 3 * N` for `N` rectangles and binds no
//! position stream. The pipeline's vertex function derives its position from
//! `[[vertex_id]]`, so the host must synthesize the fourth id per rectangle as
//! an index buffer and encode two triangles per rectangle. Metal's
//! `[[vertex_id]]` for `drawIndexedPrimitives` is the fetched index value, so
//! the id sequence the shader sees is exactly `4r+0, 4r+1, 4r+2, 4r+1, 4r+3,
//! 4r+2`.
//!
//! Two tests run on a real Metal device and assert exact pixel sets:
//!
//! 1. [`single_positionless_rect_synthesises_the_missing_corner`] submits
//!    `vertex_count = 3` through the v3 wire path with no vertex buffer. A
//!    triangle-only fallback of ids `0..3` paints half of the rectangle, so the
//!    exact 32x16 red set fails unless the synthesized id 3 is fed.
//! 2. [`two_positionless_rects_use_ids_4_through_7`] submits
//!    `vertex_count = 6` with a second, differently coloured rectangle. It
//!    paints only if the second rectangle reads ids `4..7`; a `3..6` sequence or
//!    a triangle-list fallback leaves part of the second rectangle unpainted.
//!
//! Run serialised with the GPU lock:
//! ```text
//! .swarm/bin/gpu-lock --wait 1800 -- cargo test --locked -p victory-metal \
//!   --target aarch64-apple-darwin --test rect_list_positionless_gpu \
//!   -- --test-threads=1 --nocapture
//! ```

#![cfg(target_os = "macos")]

use std::collections::{HashMap, HashSet};

use victory_metal::VmBufferId;
use victory_metal::macos::device::DirectMetalTransport;
use victory_metal::macos::render::{
    GraphicsPipeline, PixelFormat, rect_list_stats, reset_rect_list_stats,
};
use victory_metal::wire::ReplyStatus;
use victory_metal::wire_v3::{
    BeginRenderPass, ColorAttachment, CommandV3, DrawState, LoadOp, PipelineRef, PrimitiveTopology,
    ScissorRect as WireScissor, StoreOp, SubmissionV3, Viewport as WireViewport,
};

const EDGE: u32 = 64;
const PIXELS: usize = (EDGE * EDGE) as usize;
const TARGET_ALLOCATION: u64 = 1;

const RED: [u8; 4] = [255, 0, 0, 255];
const GREEN: [u8; 4] = [0, 255, 0, 255];
const BLACK: [u8; 4] = [0, 0, 0, 255];

/// The vertex function reads only `[[vertex_id]]`. For rectangle `r` the four
/// ids are `4r+0..4r+3` with `p3 = p1 + p2 - p0`; the host's index sequence is
/// `4r+0, 4r+1, 4r+2, 4r+1, 4r+3, 4r+2`, i.e. triangles `(0,1,2)` and
/// `(1,3,2)`. Rectangle 0 is the 32x16 top-left block, rectangle 1 the 32x16
/// block at (32,32).
const VERTEXLESS_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct VOut {
    float4 position [[position]];
    float4 color;
};

vertex VOut vertexless_rect_vertex(uint vid [[vertex_id]]) {
    uint rect = vid / 4u;
    uint corner = vid % 4u;
    float2 px;
    if (rect == 0u) {
        // p0, p1, p2 and the synthesized p3 = p1 + p2 - p0.
        const float2 c[4] = {
            float2(0.0, 16.0), float2(32.0, 16.0),
            float2(0.0, 0.0), float2(32.0, 0.0)
        };
        px = c[corner];
    } else {
        const float2 c[4] = {
            float2(32.0, 48.0), float2(64.0, 48.0),
            float2(32.0, 32.0), float2(64.0, 32.0)
        };
        px = c[corner];
    }
    VOut out;
    out.position = float4(px.x / 32.0 - 1.0, 1.0 - px.y / 32.0, 0.0, 1.0);
    out.color = (rect == 0u) ? float4(1.0, 0.0, 0.0, 1.0)
                             : float4(0.0, 1.0, 0.0, 1.0);
    return out;
}

fragment float4 vertexless_rect_fragment(VOut in [[stage_in]]) {
    return in.color;
}
"#;

fn rect(x0: u32, y0: u32, x1: u32, y1: u32) -> Vec<(u32, u32)> {
    let mut pixels = Vec::new();
    for y in y0..=y1 {
        for x in x0..=x1 {
            pixels.push((x, y));
        }
    }
    pixels
}

fn full_viewport() -> WireViewport {
    WireViewport {
        x: 0.0,
        y: 0.0,
        width: f64::from(EDGE),
        height: f64::from(EDGE),
        near: 0.0,
        far: 1.0,
    }
}

fn full_scissor() -> WireScissor {
    WireScissor {
        x: 0,
        y: 0,
        width: EDGE,
        height: EDGE,
    }
}

fn begin_pass() -> CommandV3 {
    CommandV3::BeginRenderPass(BeginRenderPass {
        colors: vec![ColorAttachment {
            view_format: 0,
            allocation_id: TARGET_ALLOCATION,
            generation: 1,
            mip_level: 0,
            slice: 0,
            load: LoadOp::Clear,
            store: StoreOp::Store,
            clear_color: [0.0, 0.0, 0.0, 1.0],
        }],
        depth_stencil: None,
    })
}

fn submit_positionless_rect(transport: &DirectMetalTransport, vertex_count: u32) -> Vec<[u8; 4]> {
    let target = transport
        .create_render_target_2d(EDGE, EDGE, PixelFormat::Rgba8Unorm)
        .expect("offscreen RGBA8 target");
    let target_handle = transport
        .register_render_target(&target)
        .expect("target registers");
    let pipeline = GraphicsPipeline::compile(
        transport,
        VERTEXLESS_MSL,
        "vertexless_rect_vertex",
        "vertexless_rect_fragment",
        PixelFormat::Rgba8Unorm,
        None,
    )
    .expect("vertexless rect pipeline compiles");
    let pipeline_id = transport
        .register_graphics_pipeline_state(pipeline)
        .expect("vertexless rect pipeline registers")
        .0;

    let mut allocations = HashMap::new();
    allocations.insert((TARGET_ALLOCATION, 1), VmBufferId(target_handle.0));

    // No `SetVertexBuffers` and no `SetIndexBuffer`: the draw is vertexless.
    let commands = vec![
        begin_pass(),
        CommandV3::SetGraphicsPipeline(PipelineRef { pipeline_id }),
        CommandV3::SetViewport(full_viewport()),
        CommandV3::SetScissor(full_scissor()),
        CommandV3::SetPrimitiveTopology(PrimitiveTopology::RectList),
        CommandV3::Draw(DrawState {
            vertex_count,
            instance_count: 1,
            start_vertex: 0,
            start_instance: 0,
        }),
        CommandV3::EndRenderPass,
    ];

    let (reply, _stats) = transport
        .submit_v3_with_stats(
            &SubmissionV3 {
                sequence: vertex_count,
                list: None,
                commands,
            },
            &allocations,
        )
        .expect("submission executes");
    assert_eq!(reply.status, ReplyStatus::Ok, "submission status");
    transport.wait_for_gpu().expect("GPU completes");
    transport
        .read_render_target_rgba8(&target)
        .expect("target readback")
}

/// Asserts the exact red and green pixel sets, nothing else, and returns the
/// covered bounds so a failure names the region.
fn assert_exact_colours(
    pixels: &[[u8; 4]],
    red: &[(u32, u32)],
    green: &[(u32, u32)],
    label: &str,
) {
    assert_eq!(pixels.len(), PIXELS, "{label}: readback length");
    let red: HashSet<(u32, u32)> = red.iter().copied().collect();
    let green: HashSet<(u32, u32)> = green.iter().copied().collect();
    let mut seen_red = HashSet::new();
    let mut seen_green = HashSet::new();
    for y in 0..EDGE {
        for x in 0..EDGE {
            let pixel = pixels[(y * EDGE + x) as usize];
            match pixel {
                RED => {
                    seen_red.insert((x, y));
                }
                GREEN => {
                    seen_green.insert((x, y));
                }
                BLACK => {}
                other => panic!("{label}: unexpected pixel ({x},{y}) = {other:?}"),
            }
        }
    }
    assert_eq!(
        seen_red, red,
        "{label}: red pixels differ (covered={}, expected={})",
        seen_red.len(),
        red.len()
    );
    assert_eq!(
        seen_green, green,
        "{label}: green pixels differ (covered={}, expected={})",
        seen_green.len(),
        green.len()
    );
    let bounds = |set: &HashSet<(u32, u32)>| -> String {
        if set.is_empty() {
            return "empty".to_string();
        }
        let min_x = set.iter().map(|(x, _)| *x).min().unwrap();
        let max_x = set.iter().map(|(x, _)| *x).max().unwrap();
        let min_y = set.iter().map(|(_, y)| *y).min().unwrap();
        let max_y = set.iter().map(|(_, y)| *y).max().unwrap();
        format!("x={min_x}..={max_x} y={min_y}..={max_y} pixels={}", set.len())
    };
    eprintln!(
        "rect_list_positionless_gpu: {label} red[{}] green[{}] exact",
        bounds(&seen_red),
        bounds(&seen_green)
    );
}

/// One `vertex_count = 3` rect. A triangle-list fallback of ids 0..3 covers
/// only the lower-left half of the rectangle; the synthesized id 3 fills the
/// upper-right half, so the exact 32x16 set is the discriminating proof.
#[test]
fn single_positionless_rect_synthesises_the_missing_corner() {
    reset_rect_list_stats();
    let transport = DirectMetalTransport::new().expect("Metal device should open");
    let pixels = submit_positionless_rect(&transport, 3);

    let expected = rect(0, 0, 31, 15);
    assert_eq!(expected.len(), 512, "a 32x16 rectangle is 512 pixels");
    assert_exact_colours(&pixels, &expected, &[], "single positionless rect");

    let stats = rect_list_stats();
    assert_eq!(stats.vertexless_drawn_calls, 1, "one vertexless call encoded");
    assert_eq!(stats.vertexless_rects, 1, "one rectangle encoded");
    assert_eq!(
        stats.vertexless_expanded_ids, 4,
        "four ids fed, including the synthesized corner"
    );
    assert_eq!(
        stats.vertexless_encoded_indices, 6,
        "six triangle indices encoded"
    );
    assert_eq!(
        stats.drawn_calls, 0,
        "the position-stream expansion path was not used"
    );
    assert_eq!(stats.refusals, [0; 7], "no refusal");
    eprintln!(
        "rect_list_positionless_gpu: stats vertexless_calls={} rects={} ids={} indices={} \
         refusals={:?}",
        stats.vertexless_drawn_calls,
        stats.vertexless_rects,
        stats.vertexless_expanded_ids,
        stats.vertexless_encoded_indices,
        stats.refusals
    );
}

/// Two `vertex_count = 6` rects. The second rectangle is only fully painted if
/// it reads ids 4..7; a `3..6` sequence or a triangle-list fallback leaves it
/// half covered.
#[test]
fn two_positionless_rects_use_ids_4_through_7() {
    reset_rect_list_stats();
    let transport = DirectMetalTransport::new().expect("Metal device should open");
    let pixels = submit_positionless_rect(&transport, 6);

    let expected_red = rect(0, 0, 31, 15);
    let expected_green = rect(32, 32, 63, 47);
    assert_eq!(expected_red.len(), 512);
    assert_eq!(expected_green.len(), 512);
    assert_exact_colours(
        &pixels,
        &expected_red,
        &expected_green,
        "two positionless rects",
    );

    let stats = rect_list_stats();
    assert_eq!(stats.vertexless_drawn_calls, 1, "one vertexless call encoded");
    assert_eq!(stats.vertexless_rects, 2, "two rectangles encoded");
    assert_eq!(
        stats.vertexless_expanded_ids, 8,
        "eight ids fed across two rectangles"
    );
    assert_eq!(
        stats.vertexless_encoded_indices, 12,
        "twelve triangle indices encoded"
    );
    assert_eq!(stats.refusals, [0; 7], "no refusal");
}
