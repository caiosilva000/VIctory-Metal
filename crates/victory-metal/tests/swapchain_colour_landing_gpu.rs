//! Hardware proof that a known colour drawn on the swapchain path lands, and
//! that a pass whose colour is discarded is a named drop, not a measured zero.
//!
//! The per-pass colour-landing ledger publishes, for the colour attachment a
//! pass really binds, the pipeline's export target and write mask, the store
//! action and whether the export can reach the attachment. This proof pins it
//! on the M4 Max with three real GPU cases:
//!
//! * a full-viewport quad drawn into the IOSurface-backed texture registered as
//!   the present surface reports `landed`, samples the full `2x2` grid as
//!   non-zero, and presents the exact expected pixels;
//! * the same surface pass declared with a `DontCare` store is repaired by the
//!   bounded promotion (the surface's colour is the only copy a present can
//!   show), counted as `surface_store_promoted`, and still presents the exact
//!   pixels;
//! * an offscreen `DontCare` pass keeps its declared action: the landing row
//!   says `store-dont-care`, the named counter increments, and the pixel
//!   verdict is reported as unknown with `color_store_dont_care`, never as a
//!   measured zero.
//!
//! No window is opened, no title process runs and D3DMetal is never touched.
//! Run serialised:
//! ```text
//! /Users/ismadev/developer/compatibility/.swarm/bin/gpu-lock \
//!   --lock /tmp/victory-gpu.lock --wait 3600 -- \
//!   cargo test --locked -p victory-metal --target aarch64-apple-darwin \
//!     --test swapchain_colour_landing_gpu -- --test-threads=1 --nocapture
//! ```

#![cfg(target_os = "macos")]

use std::collections::HashMap;
use std::ffi::c_void;

use victory_metal::MetalError;
use victory_metal::VmBufferId;
use victory_metal::macos::device::DirectMetalTransport;
use victory_metal::macos::present::{
    PresentPath, RecordingSink, SurfaceImage, note_identity_pass_target, present_trace_report,
    reset_present_trace_for_test,
};
use victory_metal::macos::render::{GraphicsPipeline, PixelFormat, RenderTarget, state_trace};
use victory_metal::macos::trace;
use victory_metal::wire::ReplyStatus;
use victory_metal::wire_v3::{
    BeginRenderPass, ColorAttachment, CommandV3, DrawState, LoadOp, PipelineRef, PrimitiveTopology,
    ScissorRect, StoreOp, SubmissionV3, Viewport,
};

const EDGE: u32 = 64;
const GENERATION: u32 = 1;
/// Exact expected unorm8 colour of the drawn quad.
const COLOUR: [f32; 4] = [0.25, 0.5, 0.75, 1.0];
const COLOUR8: [u8; 4] = [64, 128, 191, 255];

/// A full-viewport triangle pair (a quad) with a flat constant colour.
const MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct VOut {
    float4 position [[position]];
    float4 color [[flat]];
};

vertex VOut landing_vertex(uint vid [[vertex_id]],
                           constant float4 &color [[buffer(1)]]) {
    float2 positions[3] = { float2(-1.0, -1.0),
                            float2( 3.0, -1.0),
                            float2(-1.0,  3.0) };
    VOut out;
    out.position = float4(positions[vid], 0.0, 1.0);
    out.color = color;
    return out;
}

fragment float4 landing_fragment(VOut in [[stage_in]]) {
    return in.color;
}
"#;

#[link(name = "objc")]
unsafe extern "C" {
    fn objc_msgSend();
    fn sel_registerName(name: *const std::ffi::c_char) -> *mut c_void;
}

#[link(name = "IOSurface", kind = "framework")]
unsafe extern "C" {
    fn IOSurfaceGetBaseAddress(surface: *mut c_void) -> *mut c_void;
    fn IOSurfaceLock(surface: *mut c_void, options: u32, seed: *mut u32) -> i32;
    fn IOSurfaceUnlock(surface: *mut c_void, options: u32, seed: *mut u32) -> i32;
}

/// `IOSurfaceLock` read-only option.
const IOSURFACE_LOCK_READ_ONLY: u32 = 1;

/// Reads the presented IOSurface's rows (RGBA8, padded pitch) as texels.
fn read_surface_rgba(image: &SurfaceImage) -> Vec<[u8; 4]> {
    let surface = image.iosurface_raw();
    // SAFETY: `surface` is the image's live IOSurface; a read-only lock is the
    // documented way to obtain stable CPU access.
    let rc = unsafe { IOSurfaceLock(surface, IOSURFACE_LOCK_READ_ONLY, std::ptr::null_mut()) };
    assert_eq!(rc, 0, "IOSurfaceLock(read-only) failed");
    // SAFETY: the locked surface's base address covers its rows.
    let base = unsafe { IOSurfaceGetBaseAddress(surface) }.cast::<u8>();
    assert!(!base.is_null(), "locked IOSurface has no base address");
    let row_bytes = image.bytes_per_row();
    let len = row_bytes * image.height() as usize;
    let mut bytes = vec![0u8; len];
    // SAFETY: `base` points to `len` readable bytes and `bytes` is a distinct
    // allocation of exactly that size.
    unsafe { std::ptr::copy_nonoverlapping(base, bytes.as_mut_ptr(), len) };
    // SAFETY: unlocks the same live surface with the matching option.
    let rc = unsafe { IOSurfaceUnlock(surface, IOSURFACE_LOCK_READ_ONLY, std::ptr::null_mut()) };
    assert_eq!(rc, 0, "IOSurfaceUnlock failed");
    let mut pixels = Vec::with_capacity((image.width() * image.height()) as usize);
    for y in 0..image.height() as usize {
        for x in 0..image.width() as usize {
            let at = y * row_bytes + x * 4;
            pixels.push([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]);
        }
    }
    pixels
}

fn retained_texture(raw: *mut c_void) -> *mut c_void {
    assert!(!raw.is_null(), "present surface texture is nil");
    // SAFETY: `raw` is a live `MTLTexture`; `retain` returns the same object +1.
    unsafe {
        let selector = sel_registerName(c"retain".as_ptr());
        let send: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void =
            std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
        send(raw, selector)
    }
}

fn wrap_surface_texture(image: &SurfaceImage) -> RenderTarget {
    let retained = retained_texture(image.texture_raw());
    // SAFETY: `retained` is a +1 retained `MTLTexture` over the IOSurface.
    unsafe { RenderTarget::from_retained_raw(retained) }
        .expect("surface texture should wrap as a render target")
}

fn enable_trace() {
    // SAFETY: this test binary runs with `--test-threads=1` and writes both
    // flags before the first trace read in the process.
    unsafe {
        std::env::set_var(trace::DRAW_TRACE_ENV, "1");
        std::env::set_var(state_trace::STATE_TRACE_ENV, "1");
    }
    trace::reset();
    state_trace::reset();
    reset_present_trace_for_test();
}

fn open_transport() -> Option<DirectMetalTransport> {
    match DirectMetalTransport::new() {
        Ok(transport) => Some(transport),
        Err(MetalError::DeviceUnavailable) => {
            eprintln!("SKIP: no Metal device is available; the landing proof did not run");
            None
        }
        Err(error) => panic!("Metal transport must open: {error}"),
    }
}

fn float4_bytes(rgba: [f32; 4]) -> Vec<u8> {
    rgba.iter().flat_map(|value| value.to_le_bytes()).collect()
}

fn compile(transport: &DirectMetalTransport) -> u64 {
    let pipeline = GraphicsPipeline::compile_mrt(
        transport,
        MSL,
        "landing_vertex",
        "landing_fragment",
        &[PixelFormat::Rgba8Unorm],
        None,
    )
    .expect("landing pipeline compiles");
    transport
        .register_graphics_pipeline_state(pipeline)
        .expect("landing pipeline registers")
        .0
}

/// One full-viewport indexed-free quad pass.
fn quad_commands(allocation_id: u64, store: StoreOp, pipeline_id: u64) -> Vec<CommandV3> {
    vec![
        CommandV3::BeginRenderPass(BeginRenderPass {
            colors: vec![ColorAttachment {
                view_format: 0,
                allocation_id,
                generation: GENERATION,
                mip_level: 0,
                slice: 0,
                load: LoadOp::Clear,
                store,
                clear_color: [0.0, 0.0, 0.0, 1.0],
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
        CommandV3::SetRootConstants(victory_metal::wire_v3::RootConstantsV3 {
            slot: 1,
            bytes: float4_bytes(COLOUR),
        }),
        CommandV3::Draw(DrawState {
            vertex_count: 3,
            instance_count: 1,
            start_vertex: 0,
            start_instance: 0,
        }),
        // A second scissored triangle writes a distinct colour to the right
        // half, so a uniform clear cannot pass as drawn content.
        CommandV3::SetScissor(ScissorRect {
            x: EDGE / 2,
            y: 0,
            width: EDGE / 2,
            height: EDGE,
        }),
        CommandV3::SetRootConstants(victory_metal::wire_v3::RootConstantsV3 {
            slot: 1,
            bytes: float4_bytes([0.75, 0.5, 0.25, 1.0]),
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

fn submit(
    transport: &DirectMetalTransport,
    allocation_id: u64,
    commands: Vec<CommandV3>,
    sequence: u32,
) {
    let mut allocations = HashMap::new();
    allocations.insert((allocation_id, GENERATION), VmBufferId(allocation_id));
    let (reply, _stats) = transport
        .submit_v3_with_stats(
            &SubmissionV3 {
                sequence,
                list: None,
                commands,
            },
            &allocations,
        )
        .expect("submission executes");
    assert_eq!(reply.status, ReplyStatus::Ok, "submission status");
    transport.wait_for_gpu().expect("GPU completes");
}

/// Asserts the two-tone drawn frame and returns the exact pixel count.
fn assert_two_tone(pixels: &[[u8; 4]]) {
    for y in 0..EDGE as usize {
        for x in 0..EDGE as usize {
            let expected = if x >= (EDGE / 2) as usize {
                [191, 128, 64, 255]
            } else {
                COLOUR8
            };
            assert_eq!(
                pixels[y * EDGE as usize + x],
                expected,
                "pixel ({x}, {y}) is not the drawn colour"
            );
        }
    }
}

/// A full-viewport quad drawn directly into the registered present surface
/// reports `landed`, samples non-zero pixels and presents the exact colour.
#[test]
fn a_known_quad_lands_on_the_swapchain_path() {
    enable_trace();
    let Some(transport) = open_transport() else {
        return;
    };
    let mut image = SurfaceImage::create_rgba8(&transport, EDGE, EDGE)
        .expect("IOSurface-backed rgba8unorm present surface");
    let surface_id = u64::from(image.surface_id());
    let target = wrap_surface_texture(&image);
    let identity_id = transport
        .register_render_target(&target)
        .expect("register the surface as the pass target");
    transport
        .register_present_surface(surface_id, &target)
        .expect("register the present surface");
    let pipeline_id = compile(&transport);

    submit(
        &transport,
        identity_id.0,
        quad_commands(identity_id.0, StoreOp::Store, pipeline_id),
        711,
    );

    let state = state_trace::report();
    assert_eq!(state.landing_passes, 1, "one drawn pass: {state:?}");
    assert!(
        state.landing_reachable_draws >= 2,
        "both quad draws reach attachment 0: {state:?}"
    );
    assert_eq!(state.landing_unreachable_draws, 0, "{state:?}");
    assert_eq!(state.landing_store_discarded_draws, 0, "{state:?}");
    let pass = state.last_pass.expect("the drawn pass summary");
    assert_eq!(pass.landing, "landed", "{pass:?}");
    assert_eq!(pass.landing_export, 0, "{pass:?}");
    assert_eq!(pass.landing_mask, 0x0f, "{pass:?}");
    assert_eq!(pass.landing_reachable, 2, "{pass:?}");
    let row = state.landing_rows.first().expect("one landing row");
    assert_eq!(row.verdict, "landed", "{row:?}");
    assert_eq!(row.store, "store", "{row:?}");
    assert_eq!(row.style, "non-indexed", "{row:?}");

    // The post-draw grid is a measurement, not a zero: every sampled texel is
    // drawn content.
    assert!(state.pass_pixel_verdict_known, "{state:?}");
    assert_eq!(
        state.pass_sample_pixels,
        EDGE * EDGE,
        "the whole 64x64 attachment is sampled: {state:?}"
    );
    assert_eq!(
        state.pass_nonzero_pixels,
        EDGE * EDGE,
        "the drawn quad covers every sampled texel: {state:?}"
    );

    // Present the drawn surface itself and read it back as exact bytes.
    note_identity_pass_target(
        transport
            .registered_texture_object(identity_id.0)
            .expect("the pass target object is registered"),
    );
    let mut path = PresentPath::new(&transport);
    let mut sink = RecordingSink::new();
    path.present_drawn(&mut image, &mut sink)
        .expect("the drawn surface presents");
    path.finish_present().expect("the frame finishes");
    let pixels = read_surface_rgba(&image);
    assert_two_tone(&pixels);

    let present = present_trace_report();
    assert!(
        present
            .composition_identity_paths
            .iter()
            .any(|entry| entry.path == "pass-target" && entry.surfaces >= 1),
        "the presented surface is the pass target: {present:?}"
    );
    eprintln!(
        "swapchain_colour_landing_gpu PASS target={surface_id} pixels={} \
         verdict={} sample_pixels={} nonzero_pixels={} identity={:?}",
        pixels.len(),
        pass.landing,
        state.pass_sample_pixels,
        state.pass_nonzero_pixels,
        present.composition_identity_paths,
    );
    eprintln!("{}", row.line());
}

/// The same surface pass declared `DontCare` is promoted to `Store`, counted,
/// and still presents the exact drawn pixels.
#[test]
fn a_surface_dont_care_store_is_promoted_and_still_lands() {
    enable_trace();
    let Some(transport) = open_transport() else {
        return;
    };
    let mut image = SurfaceImage::create_rgba8(&transport, EDGE, EDGE)
        .expect("IOSurface-backed rgba8unorm present surface");
    let surface_id = u64::from(image.surface_id());
    let target = wrap_surface_texture(&image);
    let identity_id = transport
        .register_render_target(&target)
        .expect("register the surface as the pass target");
    transport
        .register_present_surface(surface_id, &target)
        .expect("register the present surface");
    let pipeline_id = compile(&transport);

    submit(
        &transport,
        identity_id.0,
        quad_commands(identity_id.0, StoreOp::DontCare, pipeline_id),
        712,
    );

    let state = state_trace::report();
    assert_eq!(
        state.surface_store_promoted, 1,
        "the surface pass's DontCare store is promoted: {state:?}"
    );
    assert_eq!(
        state.landing_store_discarded_draws, 0,
        "the promoted pass no longer discards: {state:?}"
    );
    let pass = state.last_pass.expect("the drawn pass summary");
    assert_eq!(pass.landing, "landed", "{pass:?}");
    assert_eq!(pass.color_store, "store", "the promotion reached the row");

    let mut path = PresentPath::new(&transport);
    let mut sink = RecordingSink::new();
    path.present_drawn(&mut image, &mut sink)
        .expect("the promoted surface presents");
    path.finish_present().expect("the frame finishes");
    let pixels = read_surface_rgba(&image);
    assert_two_tone(&pixels);
    eprintln!(
        "swapchain_colour_landing_gpu PROMOTE PASS target={surface_id} \
         surface_store_promoted={} verdict={} discarded={}",
        state.surface_store_promoted, pass.landing, state.landing_store_discarded_draws,
    );
}

/// An offscreen `DontCare` pass keeps its declared action: the drop is named and
/// the pixel verdict is unknown, never a measured zero.
#[test]
fn an_offscreen_dont_care_store_is_the_named_drop() {
    enable_trace();
    let Some(transport) = open_transport() else {
        return;
    };
    let target = transport
        .create_render_target_2d(EDGE, EDGE, PixelFormat::Rgba8Unorm)
        .expect("offscreen rgba8unorm target");
    let offscreen_id = transport
        .register_render_target(&target)
        .expect("register the offscreen target");
    let pipeline_id = compile(&transport);

    submit(
        &transport,
        offscreen_id.0,
        quad_commands(offscreen_id.0, StoreOp::DontCare, pipeline_id),
        713,
    );

    let state = state_trace::report();
    assert!(
        state.landing_store_discarded_draws >= 2,
        "the offscreen DontCare draws are counted: {state:?}"
    );
    let pass = state.last_pass.expect("the drawn pass summary");
    assert_eq!(pass.landing, "store-dont-care", "{pass:?}");
    assert_eq!(pass.color_store, "dont_care", "the declared action stays");
    assert!(
        state.pass_sample_skips >= 1,
        "the sample plan skipped the undefined colour: {state:?}"
    );
    assert_eq!(
        state.pass_sample_skip_reason, "color_store_dont_care",
        "the skip is named: {state:?}"
    );
    assert!(
        !state.pass_pixel_verdict_known,
        "an undefined attachment is never a measured zero: {state:?}"
    );
    let row = state.landing_rows.first().expect("one landing row");
    assert_eq!(row.verdict, "store-dont-care", "{row:?}");
    assert_eq!(row.store, "dont_care", "{row:?}");
    assert_eq!(
        row.unreachable, 0,
        "the export reached before the discard: {row:?}"
    );
    eprintln!(
        "swapchain_colour_landing_gpu DROP PASS skips={} reason={} verdict_known={} \
         verdict={} discarded={}",
        state.pass_sample_skips,
        state.pass_sample_skip_reason,
        state.pass_pixel_verdict_known,
        pass.landing,
        state.landing_store_discarded_draws,
    );
}
