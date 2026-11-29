//! Hardware proof that a geometry pass into an offscreen target publishes
//! post-draw RT evidence, and that the per-pipeline census attributes it.
//!
//! Boot #48 sampled only the composition chain: every sampled pass read zero,
//! while 8,200 indexed draws of the geometry pipeline reported
//! `rt_known = false`. This proof renders one full-screen triangle into a 64×64
//! offscreen RGBA8 target and asserts:
//!
//! * the state trace's bounded sample is non-zero (`pass_nonzero_after_draw`),
//! * the draw trace names the offscreen RT (`rt_known == true`, non-zero
//!   `nonzero_bytes_after_draws`),
//! * `trace::note_pipeline_rt_sample` with the measured values publishes
//!   `rt_sampled == true` and `rt_nonzero_bytes_max > 0` on that pipeline's
//!   `pipeline_census` row;
//! * a pipeline whose draw writes zeros is still `rt_sampled == true` with
//!   `rt_nonzero_bytes_max == 0`, so "sampled and zero" is never reported as
//!   "not sampled".
//!
//! A skipped hardware case prints `SKIP`, never `PASS`. Run serialised:
//! ```text
//! /Users/ismadev/developer/compatibility/.swarm/bin/gpu-lock \
//!   --lock /tmp/victory-gpu.lock --wait 3600 -- \
//!   cargo test --locked -p victory-metal --target aarch64-apple-darwin \
//!     --test offscreen_rt_probe_gpu -- --test-threads=1 --nocapture
//! ```

#![cfg(target_os = "macos")]

use std::collections::HashMap;

use victory_metal::MetalError;
use victory_metal::VmBufferId;
use victory_metal::macos::device::DirectMetalTransport;
use victory_metal::macos::render::{GraphicsPipeline, PixelFormat, RenderTarget, state_trace};
use victory_metal::macos::trace;
use victory_metal::wire::ReplyStatus;
use victory_metal::wire_v3::{
    BeginRenderPass, ColorAttachment, CommandV3, DrawState, LoadOp, PipelineRef, PrimitiveTopology,
    ScissorRect, StoreOp, SubmissionV3, Viewport,
};

const EDGE: u32 = 64;
const TARGET: u64 = 1;

/// One full-viewport triangle, opaque red.
const RED_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct VOut {
    float4 position [[position]];
};

vertex VOut probe_vertex(uint vid [[vertex_id]]) {
    float2 positions[3] = {
        float2(-1.0, -1.0),
        float2(3.0, -1.0),
        float2(-1.0, 3.0),
    };
    VOut out;
    out.position = float4(positions[vid], 0.0, 1.0);
    return out;
}

fragment float4 red_fragment() {
    return float4(1.0, 0.0, 0.0, 1.0);
}
"#;

/// One full-viewport triangle that writes nothing at all.
const ZERO_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct VOut {
    float4 position [[position]];
};

vertex VOut zero_vertex(uint vid [[vertex_id]]) {
    float2 positions[3] = {
        float2(-1.0, -1.0),
        float2(3.0, -1.0),
        float2(-1.0, 3.0),
    };
    VOut out;
    out.position = float4(positions[vid], 0.0, 1.0);
    return out;
}

fragment float4 zero_fragment() {
    return float4(0.0, 0.0, 0.0, 0.0);
}
"#;

fn enable_trace() {
    // SAFETY: the test binary runs with `--test-threads=1` and writes both
    // flags before the first trace read in this process.
    unsafe {
        std::env::set_var(trace::DRAW_TRACE_ENV, "1");
        std::env::set_var(state_trace::STATE_TRACE_ENV, "1");
    }
    trace::reset();
    trace::reset_pipeline_census();
    state_trace::reset();
}

fn create_target(
    transport: &DirectMetalTransport,
) -> (RenderTarget, HashMap<(u64, u32), VmBufferId>) {
    let target = transport
        .create_render_target_2d(EDGE, EDGE, PixelFormat::Rgba8Unorm)
        .expect("offscreen RGBA8 target");
    let handle = transport
        .register_render_target(&target)
        .expect("offscreen target registers");
    let mut allocations = HashMap::new();
    allocations.insert((TARGET, 1), VmBufferId(handle.0));
    (target, allocations)
}

fn compile(transport: &DirectMetalTransport, msl: &str, vertex: &str, fragment: &str) -> u64 {
    let pipeline = GraphicsPipeline::compile(
        transport,
        msl,
        vertex,
        fragment,
        PixelFormat::Rgba8Unorm,
        None,
    )
    .expect("probe pipeline compiles");
    transport
        .register_graphics_pipeline_state(pipeline)
        .expect("probe pipeline registers")
        .0
}

fn draw_commands(pipeline_id: u64) -> Vec<CommandV3> {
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
                clear_color: [0.0, 0.0, 0.0, 0.0],
            }],
            depth_stencil: None,
        }),
        CommandV3::SetGraphicsPipeline(PipelineRef { pipeline_id }),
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
        CommandV3::Draw(DrawState {
            vertex_count: 3,
            instance_count: 1,
            start_vertex: 0,
            start_instance: 0,
        }),
        CommandV3::EndRenderPass,
    ]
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

#[test]
fn geometry_into_an_offscreen_target_reaches_the_pipeline_census() {
    enable_trace();
    let transport = match DirectMetalTransport::new() {
        Ok(transport) => transport,
        Err(MetalError::DeviceUnavailable) => {
            eprintln!("SKIP: no Metal device is available; the offscreen RT probe did not run");
            return;
        }
        Err(error) => panic!("Metal transport must open: {error}"),
    };
    let (_target, allocations) = create_target(&transport);
    let red = compile(&transport, RED_MSL, "probe_vertex", "red_fragment");

    let commands = draw_commands(red);
    // The census is fed by the host's wire scan in production; this proof
    // submits directly, so it records the same work itself.
    trace::note_pipeline_work(&commands);
    submit(&transport, &allocations, commands, 501);

    let state = state_trace::report();
    assert!(
        state.pass_sampled_passes >= 1,
        "the drawn pass must be sampled: {state:?}"
    );
    assert!(
        state.pass_nonzero_after_draw > 0,
        "a red full-screen triangle into an offscreen target is non-zero: {state:?}"
    );

    let draw_report = trace::report();
    assert!(draw_report.enabled);
    assert_eq!(draw_report.traced_passes, 1, "{draw_report:?}");
    assert!(
        draw_report.last_offscreen_nonzero_bytes > 0,
        "the offscreen RT must publish non-zero bytes: {draw_report:?}"
    );
    let evidence = trace::work_trace_evidence();
    assert!(
        evidence.indexed_probe.rt.known,
        "the geometry pass must report rt_known = true: {evidence:?}"
    );
    assert!(
        evidence.indexed_probe.rt.nonzero_bytes > 0,
        "the post-draw offscreen readback must be non-zero: {evidence:?}"
    );
    assert!(!evidence.indexed_probe.rt.is_swapchain);

    // Feed the measured values through the bounded ledger exactly as the state
    // trace does, and assert the census publishes them for this pipeline.
    trace::note_pipeline_rt_sample(
        red,
        evidence.indexed_probe.rt.nonzero_bytes,
        evidence.indexed_probe.rt.distinct_pixels_after_draws,
    );
    let census = trace::pipeline_census();
    let entry = census
        .entries
        .iter()
        .find(|entry| entry.pipeline_id == red)
        .expect("the geometry pipeline has a census row");
    assert!(
        entry.rt_sampled,
        "the geometry pipeline must be rt_sampled: {entry:?}"
    );
    assert_eq!(
        entry.rt_nonzero_bytes_max, evidence.indexed_probe.rt.nonzero_bytes,
        "the census publishes the measured non-zero bytes: {entry:?}"
    );
    assert!(entry.rt_nonzero_bytes_max > 0, "{entry:?}");
    let red_bytes = entry.rt_nonzero_bytes_max;
    let red_sampled = entry.rt_sampled;

    // --- a pipeline whose draw writes zeros: sampled, and exactly zero.
    trace::reset_pipeline_census();
    let zero = compile(&transport, ZERO_MSL, "zero_vertex", "zero_fragment");
    let commands = draw_commands(zero);
    trace::note_pipeline_work(&commands);
    submit(&transport, &allocations, commands, 502);
    let state = state_trace::report();
    assert!(
        state.pass_sampled_passes >= 2,
        "the zero-writing pass is sampled too: {state:?}"
    );
    assert_eq!(
        state.pass_nonzero_after_draw, 0,
        "the zero-writing draw leaves zero bytes: {state:?}"
    );
    let census = trace::pipeline_census();
    let entry = census
        .entries
        .iter()
        .find(|entry| entry.pipeline_id == zero)
        .expect("the zero pipeline has a census row");
    assert!(
        entry.rt_sampled,
        "a sampled zero-writing pass is still rt_sampled: {entry:?}"
    );
    assert_eq!(
        entry.rt_nonzero_bytes_max, 0,
        "a zero-writing draw publishes zero, not a missing sample: {entry:?}"
    );

    eprintln!(
        "offscreen RT probe: red_rt_known={} red_rt_sampled={} red_census_bytes={} \
         zero_pass_nonzero={} zero_rt_sampled={} zero_census_bytes={}",
        true,
        red_sampled,
        red_bytes,
        state.pass_nonzero_after_draw,
        entry.rt_sampled,
        entry.rt_nonzero_bytes_max,
    );
}
