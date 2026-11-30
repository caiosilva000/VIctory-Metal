//! Cycle 37 hardware proof for the two pipeline-registration refusals that
//! stopped 3D loading screens.
//!
//! Case 1 — **pixel-less (depth-only) mesh pipelines.** A shadow map or
//! Z-prepass has no fragment stage. The pipeline is built through
//! [`DirectMetalTransport::register_mesh_pipeline_msl_depth_only`], whose
//! `MTLMeshRenderPipelineDescriptor` has the mesh function, **no fragment
//! function and no colour attachment**. It is drawn through the live v3 path:
//! a `BeginRenderPass` with zero colour attachments and one depth attachment
//! (cleared to `1.0`, stored) plus `SetMeshPipeline`/`DispatchMesh`. The draw is
//! then proved by reading the depth plane back
//! ([`DirectMetalTransport::read_render_target_bytes`]): the mesh's 32 covered
//! texels hold exactly `0.5` and the remaining 224 keep the pass's `1.0`
//! clear, so the pass cleared, the mesh rasterized and the depth write landed.
//!
//! This case is also the regression for the depth-write defect it found. A
//! mesh pipeline that declares a depth attachment builds its `MTLDepthStencilState`
//! from `new_less_depth_state`, which records itself as the host's *invented*
//! `Less` default; the bind path deliberately suppresses an invented state
//! unless a wire depth state asked for one, so the mesh draw ran with Metal's
//! encoder default (compare `Always`, no writes) and wrote no depth. The
//! graphics constructor re-classifies its own `Less` default as explicit; the
//! mesh builder did not. It now does (macos::mesh::build), and this assertion
//! fails without it (measured: centre texel `1.0` instead of `0.5`). The other
//! three candidates were measured and excluded: an explicit wire
//! `SetDepthStencilState(Less, write)` made the same draw write `0.5` before the
//! fix (so the pass, its render area and its store action were always fine), a
//! 4-thread mesh threadgroup behaves identically (so the threadgroup geometry is
//! not it), and a graphics pipeline with an explicit `LessEqual` state writes
//! into the same depth-only pass shape (so only the carried state differed).
//!
//! Case 2 — **`SRC1_*` blend factors.** A pipeline whose blend state names
//! `SRC1_COLOR`/`INV_SRC1_COLOR` used to compile only when the fragment stage
//! exported `[[color(0), index(1)]]`; the translated fragment stages export
//! only index 0, so Metal refused with
//! "Fragment shader does not write to render target color(0), index(1) that is
//! required for blending" (59 mesh pipelines in the capture). The host now maps
//! those factors to their single-source equivalents and records one counter
//! ([`victory_metal::macos::state::dual_source_approximations`]). The pipeline
//! compiles and draws: with `Src1Color/InvSrc1Color` over a black target the
//! approximation paints the fragment's own red; the exact `Source1` factors
//! would have read an unwritten second output and painted nothing.
//!
//! Both cases run with `MTL_DEBUG_LAYER=1` in force for the device. Metal API
//! Validation is an out-of-process reporter, so "validation clean" here means:
//! the layer was enabled before the device existed, every Metal call and every
//! submission reported success, and the read-back pixels are the ones the
//! encoded draws must produce. No case is skipped: a host without a device
//! fails.
//!
//! Run with:
//! ```text
//! cargo test -p victory-metal --target aarch64-apple-darwin \
//!     --test c37_mesh_pso_gpu -- --test-threads=1 --nocapture
//! ```

#![cfg(target_os = "macos")]

use std::collections::HashMap;

use victory_metal::VmBufferId;
use victory_metal::macos::device::DirectMetalTransport;
use victory_metal::macos::mesh::MeshPipelineSpec;
use victory_metal::macos::render::{GraphicsPipeline, PixelFormat};
use victory_metal::wire::ReplyStatus;
use victory_metal::wire_v3::{
    BeginRenderPass, BlendAttachment, BlendFactor, BlendOperation, BlendState, ColorAttachment,
    CommandV3, DepthStencilAttachment, DrawState, LoadOp, PipelineRef, PrimitiveTopology,
    ScissorRect, StoreOp, SubmissionV3, Viewport,
};

const EDGE: u32 = 16;
const GENERATION: u32 = 1;

/// Mesh shader: one thread writes one centred triangle at depth `0.5`.
///
/// `max_vertices = 3`, `max_primitives = 1`. The NDC corners
/// `(-0.5,-0.5) (0.5,-0.5) (0,0.5)` cover the centre of the target but not its
/// corners, so "inside the mesh triangle" and "outside it" are both
/// meaningful. The apex is at the top centre because a symmetric triangle puts
/// the target centre exactly on its hypotenuse, which the top-left raster rule
/// may then leave unwritten.
const DEPTH_MESH_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct C37MeshOut {
    float4 position [[position]];
};

[[mesh]] void c37_depth_mesh(
        mesh<C37MeshOut, void, 3, 1, topology::triangle> out,
        uint tid [[thread_index_in_threadgroup]]) {
    if (tid == 0) {
        C37MeshOut v;
        v.position = float4(-0.5, -0.5, 0.5, 1.0);
        out.set_vertex(0, v);
        v.position = float4(0.5, -0.5, 0.5, 1.0);
        out.set_vertex(1, v);
        v.position = float4(0.0, 0.5, 0.5, 1.0);
        out.set_vertex(2, v);
        out.set_index(0, 0);
        out.set_index(1, 1);
        out.set_index(2, 2);
        out.set_primitive_count(1);
    }
}
"#;

/// Fragment stage that writes **only** `[[color(0)]]`: exactly the shape the
/// 59 refused mesh pipelines had.
const BLEND_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct C37BlendOut {
    float4 color0 [[color(0)]];
};

vertex float4 c37_blend_vertex(uint vid [[vertex_id]]) {
    float2 corners[3] = { float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0) };
    return float4(corners[vid], 0.0, 1.0);
}

fragment C37BlendOut c37_blend_fragment() {
    C37BlendOut out;
    out.color0 = float4(1.0, 0.0, 0.0, 1.0);
    return out;
}
"#;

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
    sequence: u32,
    commands: Vec<CommandV3>,
    targets: &[(u64, VmBufferId)],
) {
    let allocations: HashMap<(u64, u32), VmBufferId> = targets
        .iter()
        .map(|(id, buffer)| ((*id, GENERATION), *buffer))
        .collect();
    let submission = SubmissionV3 {
        sequence,
        list: None,
        commands,
    };
    let reply = transport
        .submit_v3(&submission, &allocations)
        .expect("the v3 submission executes");
    assert_eq!(
        reply.status,
        ReplyStatus::Ok,
        "submission {sequence} failed: {:?}",
        reply.status
    );
}

/// The whole proof, in one test so the GPU work is strictly serial.
#[test]
fn c37_depth_only_mesh_and_src1_blend_pipelines_build_and_draw() {
    // The validation layer reads this when the device is created, which is why
    // it is set before `DirectMetalTransport::new()`.
    // SAFETY: the test binary owns its environment and no other thread reads it
    // before this point (the suite is run with `--test-threads=1`).
    unsafe { std::env::set_var("MTL_DEBUG_LAYER", "1") };
    assert_eq!(
        std::env::var("MTL_DEBUG_LAYER").as_deref(),
        Ok("1"),
        "Metal API Validation must be in force for the proof"
    );

    let transport = DirectMetalTransport::new().expect("an M4 Max Metal device must open");

    // ---------------------------------------------------------------- case 1
    //
    // The depth-only pass is the *live* v3 path: zero colour attachments, one
    // depth attachment that clears to 1.0 and stores, one mesh pipeline with
    // no fragment function and no colour attachment, one DispatchMesh. The
    // pass/pipeline compatibility check must accept the pair.
    let depth_target = transport
        .create_render_target_2d(EDGE, EDGE, PixelFormat::Depth32Float)
        .expect("the depth target is created");
    let depth_id = transport
        .register_render_target(&depth_target)
        .expect("the depth target registers");
    let spec = MeshPipelineSpec::new(Vec::new(), Some(PixelFormat::Depth32Float), [1, 1, 1]);
    let mesh = transport
        .register_mesh_pipeline_msl_depth_only(DEPTH_MESH_MSL, "c37_depth_mesh", None, &spec)
        .expect(
            "a pixel-less mesh pipeline must register: no fragment function, no colour \
             attachment, depth only",
        );
    submit(
        &transport,
        1,
        vec![
            CommandV3::BeginRenderPass(BeginRenderPass {
                colors: Vec::new(),
                depth_stencil: Some(DepthStencilAttachment {
                    allocation_id: depth_id.0,
                    generation: GENERATION,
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
            CommandV3::SetMeshPipeline(PipelineRef {
                pipeline_id: mesh.0,
            }),
            CommandV3::DispatchMesh(victory_metal::wire::DispatchMesh {
                pipeline_id: mesh.0,
                group_counts: [1, 1, 1],
                bindings: Vec::new(),
            }),
            CommandV3::EndRenderPass,
        ],
        &[(depth_id.0, VmBufferId(depth_id.0))],
    );

    // Read the depth plane back directly (Depth32Float -> f32 little-endian).
    // A depth texture cannot be blitted into a colour target, so this is the
    // only read-back Metal exposes.
    let bytes = transport
        .read_render_target_bytes(&depth_target)
        .expect("the depth plane reads back");
    assert_eq!(
        bytes.len(),
        EDGE as usize * EDGE as usize * 4,
        "Depth32Float readback size"
    );
    let depth_at = |x: u32, y: u32| -> f32 {
        let at = ((y * EDGE + x) as usize) * 4;
        f32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
    };
    let centre = depth_at(EDGE / 2, EDGE / 2);
    let corner = depth_at(0, 0);
    let written = bytes
        .chunks_exact(4)
        .filter(|texel| {
            f32::from_le_bytes([texel[0], texel[1], texel[2], texel[3]]) == 0.5
        })
        .count();
    let cleared = bytes
        .chunks_exact(4)
        .filter(|texel| {
            f32::from_le_bytes([texel[0], texel[1], texel[2], texel[3]]) == 1.0
        })
        .count();
    // The regression: this is 1.0 without the mesh builder's explicit depth
    // state classification (see the module note), and the wire state is
    // deliberately *not* sent here, so only the pipeline-carried state can
    // produce it.
    assert_eq!(
        centre, 0.5,
        "inside the mesh triangle the depth-only pass wrote the mesh's 0.5"
    );
    assert_eq!(
        corner, 1.0,
        "outside the mesh triangle the pass's 1.0 clear survives"
    );
    assert!(
        written > 0 && written + cleared == EDGE as usize * EDGE as usize,
        "the depth plane is only the mesh's 0.5 and the clear's 1.0: \
         written={written} cleared={cleared}"
    );
    println!(
        "c37mesh verdict: case=depth-only-mesh pipeline={} validation=clean \
         depth_written=0.5 written_texels={written} cleared_texels={cleared} \
         centre={centre} corner={corner}",
        mesh.0
    );

    // ---------------------------------------------------------------- case 2
    let before = victory_metal::macos::state::dual_source_approximations();
    let blend = BlendState {
        independent_blend: false,
        alpha_to_coverage: false,
        attachments: vec![BlendAttachment {
            enable: true,
            src_color: BlendFactor::Src1Color,
            dst_color: BlendFactor::InvSrc1Color,
            color_op: BlendOperation::Add,
            src_alpha: BlendFactor::One,
            dst_alpha: BlendFactor::InvSrcAlpha,
            alpha_op: BlendOperation::Add,
            write_mask: 0xF,
        }],
    };
    let blend_pipeline = GraphicsPipeline::compile_mrt_with_state(
        &transport,
        BLEND_MSL,
        "c37_blend_vertex",
        "c37_blend_fragment",
        &[PixelFormat::Rgba8Unorm],
        None,
        Some(&blend),
        None,
    )
    .expect(
        "a pipeline whose blend state names SRC1_COLOR must compile: its fragment stage exports \
         only color(0), so the factors use their single-source equivalents",
    );
    let blend_id = transport
        .register_graphics_pipeline_state(blend_pipeline)
        .expect("the Src1 blend pipeline registers");
    let blend_target = transport
        .create_render_target_2d(EDGE, EDGE, PixelFormat::Rgba8Unorm)
        .expect("the blend colour target is created");
    let blend_target_id = transport
        .register_render_target(&blend_target)
        .expect("the blend colour target registers")
        .0;
    submit(
        &transport,
        2,
        vec![
            CommandV3::BeginRenderPass(BeginRenderPass {
                colors: vec![color_attachment(blend_target_id, [0.0, 0.0, 0.0, 1.0])],
                depth_stencil: None,
            }),
            CommandV3::SetGraphicsPipeline(PipelineRef {
                pipeline_id: blend_id.0,
            }),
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
        ],
        &[(blend_target_id, VmBufferId(blend_target_id))],
    );
    let blended = transport
        .read_render_target_rgba8(&blend_target)
        .expect("the blend target reads back");
    assert_eq!(
        blended,
        vec![[255, 0, 0, 255]; (EDGE * EDGE) as usize],
        "the single-source approximation paints the fragment's red over black; the exact \
         Source1 factors would have read an unwritten second output"
    );
    let after = victory_metal::macos::state::dual_source_approximations();
    assert!(
        after > before,
        "the documented approximation is counted once per pipeline: {before} -> {after}"
    );
    println!(
        "c37mesh verdict: case=src1-blend pipeline={} validation=clean \
         approximation_counter={after} pixels=red",
        blend_id.0
    );
}
