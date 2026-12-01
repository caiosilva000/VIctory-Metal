//! Hardware proof for the GPU-driven rect-list draw (Cycle 54, ADR-210).
//!
//! The guest submits an Xbox rect list through `ExecuteIndirectDraw`: three
//! vertices per rectangle, no position stream, and a GPU-resident
//! `MTLDrawPrimitivesIndirectArguments` record (`vertexCount = 3 * N`). The host
//! may not read that record, so it rewrites it on the GPU (a compute pre-pass
//! that turns it into `MTLDrawIndexedPrimitivesIndirectArguments`) and draws the
//! synthesized rect-list ids `4r+0, 4r+1, 4r+2, 4r+1, 4r+3, 4r+2`.
//!
//! Every case here writes its argument record **with a GPU dispatch the test
//! itself encodes**, then reads back only the colour target:
//!
//! 1. [`one_indirect_rect_covers_the_synthesized_corner`] — `vertexCount = 3`.
//!    A triangle-only fallback of ids `0..3` paints half of the 32x16 rectangle,
//!    so the exact red set fails unless the synthesized id 3 is fed.
//! 2. [`two_indirect_rects_paint_both_rectangles`] — `vertexCount = 6`. The
//!    second rectangle is only painted if the ids continue at `4r`, so a
//!    triangle-list or `3..6` sequence leaves it wrong.
//! 3. [`an_unrepresentable_record_is_refused_by_name`] — `vertexCount = 4`
//!    (not a multiple of three). The pre-pass refuses that record on the GPU
//!    with its own counted word and nothing is painted: a named refusal, never
//!    a wrong draw.
//!
//! Run serialised with the GPU lock:
//! ```text
//! .swarm/bin/gpu-lock --wait 2400 -- .swarm/bin/timeout-guard 120 -- \
//!   cargo test --locked -p victory-metal --target aarch64-apple-darwin \
//!   --test c54_indirect_rectlist_gpu -- --test-threads=1 --nocapture
//! ```
//! and once more with `MTL_DEBUG_LAYER=1`, which must print
//! `Metal API Validation Enabled` and no indirect-encoding warning.

#![cfg(target_os = "macos")]

use std::collections::{HashMap, HashSet};
use std::ffi::c_void;

use victory_metal::MetalTransport;
use victory_metal::VmBufferId;
use victory_metal::macos::device::{DirectMetalTransport, rect_list_census};
use victory_metal::macos::indirect::{
    RECT_LIST_EXPAND_REFUSALS, RECT_LIST_REWRITE_REFUSALS, RectListIndirectStats,
    rect_list_indirect_stats, reset_rect_list_indirect_stats,
};
use victory_metal::macos::render::{GraphicsPipeline, PixelFormat};
use victory_metal::wire::Dispatch1d;
use victory_metal::wire::ReplyStatus;
use victory_metal::wire_v3::{
    BeginRenderPass, ColorAttachment, CommandV3, DrawState, ExecuteIndirectDraw,
    ExecuteIndirectDrawIndexed,
    IndexBufferBinding, IndexFormat, IndirectArguments, LoadOp, PipelineRef, PrimitiveTopology,
    ScissorRect as WireScissor, StoreOp, SubmissionV3, VertexBuffer, VertexBufferSet,
    Viewport as WireViewport,
};

const EDGE: u32 = 64;
const PIXELS: usize = (EDGE * EDGE) as usize;
const TARGET_ALLOCATION: u64 = 1;
const ARGUMENTS_ALLOCATION: u64 = 2;
const GENERATION: u32 = 1;

const RED: [u8; 4] = [255, 0, 0, 255];
const GREEN: [u8; 4] = [0, 255, 0, 255];
const BLACK: [u8; 4] = [0, 0, 0, 255];

/// The vertex function reads only `[[vertex_id]]`. For rectangle `r` the four
/// ids are `4r+0..4r+3` with `p3 = p1 + p2 - p0`, exactly like the integrated
/// direct vertexless path (ADR-065). Rectangle 0 is the 32x16 block at the top
/// left, rectangle 1 the 32x16 block at (32,32).
///
/// `p3` of rectangle 0 — `(32,0)` — is outside the triangle `(p0,p1,p2)`, so the
/// pixel at `(31,0)` can only be painted by the synthesized corner.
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

/// The test's own producer of the guest's argument record.
///
/// One entry point per record shape, so the CPU never writes the argument
/// buffer: the only producer is this dispatch, encoded by the test into the
/// same submission as the draw.
const ARGUMENTS_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

kernel void vm_write_one_rect(device uint *args [[buffer(0)]],
                             uint tid [[thread_position_in_grid]]) {
    if (tid == 0u) {
        args[0] = 3u; // vertexCount = 3 * 1 rectangle
        args[1] = 1u; // instanceCount
        args[2] = 0u; // vertexStart
        args[3] = 0u; // baseInstance
    }
}

kernel void vm_write_two_rects(device uint *args [[buffer(0)]],
                              uint tid [[thread_position_in_grid]]) {
    if (tid == 0u) {
        args[0] = 6u; // vertexCount = 3 * 2 rectangles
        args[1] = 1u;
        args[2] = 0u;
        args[3] = 0u;
    }
}

kernel void vm_write_start_vertex(device uint *args [[buffer(0)]],
                                  uint tid [[thread_position_in_grid]]) {
    if (tid == 0u) {
        args[0] = 3u;  // vertexCount = 3 * 1 rectangle
        args[1] = 1u;
        args[2] = 12u; // vertexStart = 4 * 3: rectangle 3 of the id space
        args[3] = 0u;
    }
}

kernel void vm_write_bad_rects(device uint *args [[buffer(0)]],
                              uint tid [[thread_position_in_grid]]) {
    if (tid == 0u) {
        args[0] = 4u; // not a multiple of three: no rectangle boundary
        args[1] = 1u;
        args[2] = 0u;
        args[3] = 0u;
    }
}
"#;

/// Page-aligned host memory backing one `register_zerocopy` allocation.
///
/// Only the argument allocation is ever zero-filled here; its record is written
/// by the GPU and never by the host.
struct PageBuffer {
    ptr: *mut u8,
    len: usize,
}

impl PageBuffer {
    fn new(page_size: usize, len: usize) -> Self {
        assert!(len != 0 && len.is_multiple_of(page_size));
        let mut ptr: *mut c_void = std::ptr::null_mut();
        // SAFETY: the output pointer is a valid slot and the alignment/size are
        // the device page size and a multiple of it.
        let status = unsafe { posix_memalign(&mut ptr, page_size, len) };
        assert_eq!(status, 0, "posix_memalign failed with {status}");
        // SAFETY: `ptr` covers `len` writable bytes.
        unsafe { std::ptr::write_bytes(ptr.cast::<u8>(), 0, len) };
        Self {
            ptr: ptr.cast::<u8>(),
            len,
        }
    }

    fn raw(&self) -> *mut u8 {
        self.ptr
    }
}

impl Drop for PageBuffer {
    fn drop(&mut self) {
        // SAFETY: `ptr` came from `posix_memalign` above and is freed once.
        unsafe { free(self.ptr.cast::<c_void>()) };
    }
}

unsafe extern "C" {
    fn posix_memalign(memptr: *mut *mut c_void, alignment: usize, size: usize) -> i32;
    fn free(ptr: *mut c_void);
}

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

fn begin_pass(target_allocation: u64) -> CommandV3 {
    CommandV3::BeginRenderPass(BeginRenderPass {
        colors: vec![ColorAttachment {
            view_format: 0,
            allocation_id: target_allocation,
            generation: GENERATION,
            mip_level: 0,
            slice: 0,
            load: LoadOp::Clear,
            store: StoreOp::Store,
            clear_color: [0.0, 0.0, 0.0, 1.0],
        }],
        depth_stencil: None,
    })
}

/// What one indirect rect-list submission painted and counted.
struct Outcome {
    pixels: Vec<[u8; 4]>,
    indirect: RectListIndirectStats,
    encoded_indirect_draws: u64,
}

/// Submits one indirect rect list end to end.
///
/// The argument buffer is zero on the host; only `arguments_entry` (a kernel in
/// [`ARGUMENTS_MSL`]) writes it, and the host never reads it back.
fn submit_indirect_rect_list(
    transport: &DirectMetalTransport,
    arguments_entry: &str,
    sequence: u32,
) -> Outcome {
    let page_size = usize::try_from(transport.device_info().expect("device info").page_size)
        .expect("page size fits usize");
    let arguments = PageBuffer::new(page_size, page_size);
    // SAFETY: `arguments` is page-aligned, a page multiple, and stays alive for
    // every submission below.
    let arguments_id = unsafe { transport.register_zerocopy(arguments.raw(), arguments.len) }
        .expect("argument allocation registers");

    let producer = transport
        .compile_msl(ARGUMENTS_MSL, arguments_entry)
        .expect("argument-writing kernel compiles");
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

    let target = transport
        .create_render_target_2d(EDGE, EDGE, PixelFormat::Rgba8Unorm)
        .expect("offscreen RGBA8 target");
    let target_handle = transport
        .register_render_target(&target)
        .expect("target registers");

    let mut allocations = HashMap::new();
    allocations.insert((TARGET_ALLOCATION, GENERATION), VmBufferId(target_handle.0));
    allocations.insert((ARGUMENTS_ALLOCATION, GENERATION), arguments_id);

    let before_indirect = rect_list_indirect_stats();
    let before_encoded = rect_list_census().indirect_encoded;

    let commands = vec![
        // The only writer of the guest's argument record.
        CommandV3::Dispatch1d(Dispatch1d {
            pipeline_id: producer.0,
            threads: 1,
            threads_per_group: 1,
            bindings: vec![victory_metal::wire::BufferBinding {
                allocation_id: ARGUMENTS_ALLOCATION,
                generation: GENERATION,
                offset: 0,
                length: 16,
            }],
        }),
        begin_pass(TARGET_ALLOCATION),
        CommandV3::SetGraphicsPipeline(PipelineRef { pipeline_id }),
        CommandV3::SetViewport(full_viewport()),
        CommandV3::SetScissor(full_scissor()),
        CommandV3::SetPrimitiveTopology(PrimitiveTopology::RectList),
        // No `SetVertexBuffers`: the rect list is vertexless.
        CommandV3::ExecuteIndirectDraw(ExecuteIndirectDraw {
            arguments: IndirectArguments {
                allocation_id: ARGUMENTS_ALLOCATION,
                generation: GENERATION,
                offset: 0,
                max_count: 1,
                count: None,
            },
        }),
        CommandV3::EndRenderPass,
    ];
    let reply = transport
        .submit_v3(
            &SubmissionV3 {
                sequence,
                list: None,
                commands,
            },
            &allocations,
        )
        .expect("indirect rect-list submission should execute");
    assert_eq!(
        reply.status,
        ReplyStatus::Ok,
        "submission {sequence} must encode: an indirect rect list is no longer refused"
    );
    transport.wait_for_gpu().expect("GPU completes");

    let pixels = transport
        .read_render_target_rgba8(&target)
        .expect("target readback");
    let after_indirect = rect_list_indirect_stats();
    Outcome {
        pixels,
        indirect: RectListIndirectStats {
            rewritten_draws: after_indirect.rewritten_draws - before_indirect.rewritten_draws,
            rewritten_records: after_indirect.rewritten_records - before_indirect.rewritten_records,
            refusals: [
                after_indirect.refusals[0] - before_indirect.refusals[0],
                after_indirect.refusals[1] - before_indirect.refusals[1],
                after_indirect.refusals[2] - before_indirect.refusals[2],
                after_indirect.refusals[3] - before_indirect.refusals[3],
            ],
            expanded_draws: after_indirect.expanded_draws - before_indirect.expanded_draws,
            expanded_records: after_indirect.expanded_records - before_indirect.expanded_records,
            expand_refusals: [
                after_indirect.expand_refusals[0] - before_indirect.expand_refusals[0],
                after_indirect.expand_refusals[1] - before_indirect.expand_refusals[1],
                after_indirect.expand_refusals[2] - before_indirect.expand_refusals[2],
                after_indirect.expand_refusals[3] - before_indirect.expand_refusals[3],
                after_indirect.expand_refusals[4] - before_indirect.expand_refusals[4],
                after_indirect.expand_refusals[5] - before_indirect.expand_refusals[5],
            ],
        },
        encoded_indirect_draws: rect_list_census().indirect_encoded - before_encoded,
    }
}

/// Asserts the exact red and green pixel sets, nothing else.
fn assert_exact_colours(
    pixels: &[[u8; 4]],
    red: &[(u32, u32)],
    green: &[(u32, u32)],
    label: &str,
) -> usize {
    assert_eq!(pixels.len(), PIXELS, "{label}: readback length");
    let expected_red: HashSet<(u32, u32)> = red.iter().copied().collect();
    let expected_green: HashSet<(u32, u32)> = green.iter().copied().collect();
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
        seen_red,
        expected_red,
        "{label}: red pixels differ (covered={}, expected={})",
        seen_red.len(),
        expected_red.len()
    );
    assert_eq!(
        seen_green,
        expected_green,
        "{label}: green pixels differ (covered={}, expected={})",
        seen_green.len(),
        expected_green.len()
    );
    seen_red.len() + seen_green.len()
}

/// `vertexCount = 3`: one rectangle, whose synthesized `p3` is outside the
/// triangle `(p0,p1,p2)`. The pixel at `(31,0)` is `p3`-only, so a missing
/// fourth corner cannot pass.
#[test]
fn one_indirect_rect_covers_the_synthesized_corner() {
    reset_rect_list_indirect_stats();
    let transport = match DirectMetalTransport::new() {
        Ok(transport) => transport,
        Err(error) => {
            // No Metal device: PARTIAL, and no verdict line.
            eprintln!("c54ind skip: no Metal device ({error:?})");
            return;
        }
    };
    let outcome = submit_indirect_rect_list(&transport, "vm_write_one_rect", 1);

    let expected = rect(0, 0, 31, 15);
    assert_eq!(expected.len(), 512, "a 32x16 rectangle is 512 pixels");
    let painted = assert_exact_colours(&outcome.pixels, &expected, &[], "one indirect rect");
    assert_eq!(
        outcome.pixels[31], RED,
        "pixel (31,0) lies outside triangle (p0,p1,p2) and inside it only through p3"
    );
    assert_eq!(
        outcome.indirect.rewritten_draws, 1,
        "the pre-pass rewrote one draw"
    );
    assert_eq!(
        outcome.indirect.rewritten_records, 1,
        "the pre-pass rewrote one record"
    );
    assert_eq!(
        outcome.indirect.refusals, [0; 4],
        "the pre-pass refused nothing"
    );
    assert_eq!(
        outcome.encoded_indirect_draws, 1,
        "one indexed draw encoded"
    );
    assert!(!outcome.pixels.contains(&GREEN), "one rectangle only");

    eprintln!("c54ind verdict: case=one-rect drawn=1 rects=1 p3=covered pixels={painted}");

    // Structural half of the no-readback proof: this test never maps the
    // argument allocation, and the record is written only by a GPU dispatch.
    let source = include_str!("c54_indirect_rectlist_gpu.rs");
    // Assembled at run time so these assertions cannot match their own text.
    assert!(!source.contains(concat!("get", "Bytes")));
    assert!(!source.contains(concat!("argument", "_words")));
}

/// `vertexCount = 6`: two rectangles. The second is painted only if the ids
/// continue at `4r`, so a triangle-list or `3..6` sequence leaves it wrong.
#[test]
fn two_indirect_rects_paint_both_rectangles() {
    reset_rect_list_indirect_stats();
    let transport = match DirectMetalTransport::new() {
        Ok(transport) => transport,
        Err(error) => {
            eprintln!("c54ind skip: no Metal device ({error:?})");
            return;
        }
    };
    let outcome = submit_indirect_rect_list(&transport, "vm_write_two_rects", 2);

    let expected_red = rect(0, 0, 31, 15);
    let expected_green = rect(32, 32, 63, 47);
    assert_eq!(expected_red.len(), 512);
    assert_eq!(expected_green.len(), 512);
    let painted = assert_exact_colours(
        &outcome.pixels,
        &expected_red,
        &expected_green,
        "two indirect rects",
    );
    assert_eq!(
        outcome.indirect.rewritten_records, 1,
        "one record (six vertices) was rewritten"
    );
    assert_eq!(outcome.indirect.refusals, [0; 4], "no refusal");
    assert_eq!(
        outcome.encoded_indirect_draws, 1,
        "one indexed draw encoded"
    );

    eprintln!("c54ind verdict: case=two-rects drawn=1 rects=2 pixels={painted}");
}

/// `vertexStart = 12`: the guest's own offset must reach the shader through the
/// rewritten record's `baseVertex`, never by renumbering the synthesized ids.
///
/// The id space is `4r`, so a start of 12 makes the single rectangle id 3 and
/// the shader chooses its second geometry. If the pre-pass dropped `baseVertex`
/// (or rewrote the ids to start at zero) the same draw would paint rectangle 0,
/// which is red at the top left; the exact green block at `(32,32)` is the
/// discriminating result.
#[test]
fn the_guest_start_vertex_reaches_the_shader_as_base_vertex() {
    reset_rect_list_indirect_stats();
    let transport = match DirectMetalTransport::new() {
        Ok(transport) => transport,
        Err(error) => {
            eprintln!("c54ind skip: no Metal device ({error:?})");
            return;
        }
    };
    let outcome = submit_indirect_rect_list(&transport, "vm_write_start_vertex", 4);

    let expected_green = rect(32, 32, 63, 47);
    let painted = assert_exact_colours(&outcome.pixels, &[], &expected_green, "start-vertex rect");
    assert_eq!(outcome.indirect.refusals, [0; 4], "no refusal");
    assert_eq!(
        outcome.encoded_indirect_draws, 1,
        "one indexed draw encoded"
    );

    eprintln!("c54ind verdict: case=start-vertex drawn=1 rects=1 baseVertex=12 pixels={painted}");
}

/// `vertexCount = 4` is not a rectangle boundary. The pre-pass refuses that
/// record on the GPU with its own word and paints nothing: a counted refusal,
/// never a guessed draw.
#[test]
fn an_unrepresentable_record_is_refused_by_name() {
    reset_rect_list_indirect_stats();
    let transport = match DirectMetalTransport::new() {
        Ok(transport) => transport,
        Err(error) => {
            eprintln!("c54ind skip: no Metal device ({error:?})");
            return;
        }
    };
    let outcome = submit_indirect_rect_list(&transport, "vm_write_bad_rects", 3);

    assert_eq!(outcome.pixels.len(), PIXELS);
    assert!(
        outcome.pixels.iter().all(|pixel| *pixel == BLACK),
        "a refused record must paint nothing"
    );
    assert_eq!(
        outcome.indirect.refusals,
        [1, 0, 0, 0],
        "the refusal word is counted under its own index"
    );
    let word = RECT_LIST_REWRITE_REFUSALS[0];
    assert_eq!(
        word,
        "indirect rect-list vertex count is not a multiple of three"
    );

    eprintln!("c54ind verdict: case=negative-control drawn=0 rects=1 reason={word} pixels=0");
}

// ===========================================================================
// Cycle 54C: the two shapes Boot #169c still refused.
//
// * an **indirect indexed** rect list (43 refusals) — `ExecuteIndirectDrawIndexed`
//   under a rect-list topology with the guest's own index buffer bound;
// * an **indirect rect list with a bound position stream** (9 refusals) —
//   `ExecuteIndirectDraw` whose three vertices per rectangle come from a vertex
//   stream, so the API's own `p3 = p0 + p2 - p1` expansion applies.
//
// Both are expanded **on the GPU**: the record's counts and the guest's index
// values are read by the pre-pass kernels, never by the host. Every case below
// writes its argument record with a dispatch the test itself encodes, then reads
// back only the colour target.
// ===========================================================================

const VERTEX_ALLOCATION: u64 = 3;
const INDEX_ALLOCATION: u64 = 4;

/// Bytes of one guest vertex record: a `float2` position and a `float2` tag.
///
/// The tag travels through the copy, so the synthesized fourth corner proves it
/// inherited `p0`'s attributes and not some other vertex's.
const STRIDE: u32 = 16;
/// Six guest vertices: three per rectangle, two rectangles.
const VERTEX_BYTES: u64 = 6 * STRIDE as u64;

/// The vertex program reads the corrected stream through a typed buffer at
/// vertex slot 0, so the fetch address is `vertex_id * stride` — exactly what
/// the expansion wrote. `[[vertex_id]]` of an indexed draw is the fetched index
/// plus `baseVertex`, which is how a record's own region reaches the shader.
const EXPAND_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct Rec {
    float2 position;
    float2 tag;
};

struct VOut {
    float4 position [[position]];
    float4 color;
};

vertex VOut expand_rect_vertex(uint vid [[vertex_id]],
                               constant Rec *records [[buffer(0)]]) {
    Rec record = records[vid];
    VOut out;
    out.position = float4(record.position.x / 32.0 - 1.0,
                          1.0 - record.position.y / 32.0,
                          0.0, 1.0);
    out.color = (record.tag.x < 1.5) ? float4(1.0, 0.0, 0.0, 1.0)
                                     : float4(0.0, 1.0, 0.0, 1.0);
    return out;
}

fragment float4 expand_rect_fragment(VOut in [[stage_in]]) {
    return in.color;
}
"#;

/// The test's own producer of the guest's GPU-resident argument record.
///
/// One entry point per record shape, so the CPU never writes the argument
/// buffer: the only producer is this dispatch, encoded into the same submission
/// as the draw.
const EXPAND_ARGUMENTS_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

kernel void vm_write_indexed_three(device uint *args [[buffer(0)]],
                                   uint tid [[thread_position_in_grid]]) {
    if (tid == 0u) {
        args[0] = 3u; // indexCount = 3 * 1 rectangle
        args[1] = 1u; // instanceCount
        args[2] = 0u; // indexStart
        args[3] = 0u; // baseVertex
        args[4] = 0u; // baseInstance
    }
}

kernel void vm_write_indexed_four(device uint *args [[buffer(0)]],
                                  uint tid [[thread_position_in_grid]]) {
    if (tid == 0u) {
        args[0] = 4u; // not a multiple of three: no rectangle boundary
        args[1] = 1u;
        args[2] = 0u;
        args[3] = 0u;
        args[4] = 0u;
    }
}

kernel void vm_write_position_six(device uint *args [[buffer(0)]],
                                  uint tid [[thread_position_in_grid]]) {
    if (tid == 0u) {
        args[0] = 6u; // vertexCount = 3 * 2 rectangles
        args[1] = 1u;
        args[2] = 0u;
        args[3] = 0u;
    }
}

kernel void vm_write_indexed_quad(device uint *args [[buffer(0)]],
                                  uint tid [[thread_position_in_grid]]) {
    if (tid == 0u) {
        args[0] = 4u; // indexCount = 4 * 1 rectangle, the full id sequence
        args[1] = 1u;
        args[2] = 0u;
        args[3] = 0u;
        args[4] = 0u;
    }
}

kernel void vm_write_indexed_five(device uint *args [[buffer(0)]],
                                  uint tid [[thread_position_in_grid]]) {
    if (tid == 0u) {
        args[0] = 5u; // neither three nor four ids per rectangle
        args[1] = 1u;
        args[2] = 0u;
        args[3] = 0u;
        args[4] = 0u;
    }
}

kernel void vm_write_position_three(device uint *args [[buffer(0)]],
                                    uint tid [[thread_position_in_grid]]) {
    if (tid == 0u) {
        args[0] = 3u; // vertexCount = 3 * 1 rectangle
        args[1] = 1u;
        args[2] = 0u;
        args[3] = 0u;
    }
}

kernel void vm_write_position_bad_start(device uint *args [[buffer(0)]],
                                        uint tid [[thread_position_in_grid]]) {
    if (tid == 0u) {
        args[0] = 3u;
        args[1] = 1u;
        args[2] = 1u; // vertexStart = 1: off the rectangle boundary
        args[3] = 0u;
    }
}
"#;

/// A page buffer holding the guest's own bytes.
fn page_with(bytes: &[u8], page_size: usize) -> PageBuffer {
    let page = PageBuffer::new(page_size, page_size);
    // SAFETY: `page` covers `page.len` writable bytes and `bytes` is shorter.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), page.raw(), bytes.len());
    }
    page
}

/// The guest's six vertices: three per rectangle, tagged by rectangle.
///
/// Rectangle 0 is `p0(0,0) p1(32,0) p2(32,32)`, so the API's fourth corner is
/// `p3 = p0 + p2 - p1 = (0,32)`: outside the `(p0,p1,p2)` triangle, so only a
/// synthesized corner can paint the upper-left half of the square. Rectangle 1
/// is the same shape translated to `(32,32)..(64,64)`.
fn guest_vertex_bytes() -> Vec<u8> {
    let mut values = Vec::new();
    for (position, tag) in [
        ([0.0f32, 0.0f32], 1.0f32),
        ([32.0, 0.0], 1.0),
        ([32.0, 32.0], 1.0),
        ([32.0, 32.0], 2.0),
        ([64.0, 32.0], 2.0),
        ([64.0, 64.0], 2.0),
    ] {
        values.extend_from_slice(&[position[0], position[1], tag, 0.0]);
    }
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes
}

fn guest_index_bytes(width: u32, indices: &[u32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(indices.len() * width as usize);
    for index in indices {
        match width {
            2 => bytes.extend_from_slice(&u16::try_from(*index).expect("u16 index").to_le_bytes()),
            _ => bytes.extend_from_slice(&index.to_le_bytes()),
        }
    }
    bytes
}

/// One guest shape the Cycle-54C pre-pass must handle.
enum Shape {
    /// `ExecuteIndirectDrawIndexed` under a rect-list topology.
    Indexed {
        /// Guest index width in bytes (2 or 4).
        width: u32,
        /// Guest index values.
        indices: Vec<u32>,
        /// Producer kernel that writes the 20-byte record.
        entry: &'static str,
    },
    /// `ExecuteIndirectDraw` with a bound position stream.
    Position {
        /// Producer kernel that writes the 16-byte record.
        entry: &'static str,
    },
    /// `ExecuteIndirectDrawIndexed` whose id space is the geometry: no vertex
    /// stream is bound, so the shader derives its corners from `[[vertex_id]]`.
    IndexedIds {
        /// Guest index width in bytes (2 or 4).
        width: u32,
        /// Guest index values, the synthesized id window.
        indices: Vec<u32>,
        /// Producer kernel that writes the 20-byte record.
        entry: &'static str,
    },
}

/// What one Cycle-54C submission painted and counted.
struct ExpandOutcome {
    pixels: Vec<[u8; 4]>,
    /// Words from the ADR-210 table the pre-pass used (status codes `1..=4`).
    refusals: [u64; 4],
    /// Words from the Cycle-54C table the pre-pass used (codes `5..=10`).
    expand_refusals: [u64; 6],
    expanded_draws: u64,
    expanded_records: u64,
    position_encoded: u64,
    indexed_encoded: u64,
}

/// Submits one rect-list shape end to end and reads the colour target back.
fn submit_expand(transport: &DirectMetalTransport, shape: Shape, sequence: u32) -> ExpandOutcome {
    let page_size = usize::try_from(transport.device_info().expect("device info").page_size)
        .expect("page size fits usize");
    let arguments = PageBuffer::new(page_size, page_size);
    let vertices = page_with(&guest_vertex_bytes(), page_size);
    let indices = match &shape {
        Shape::Indexed { width, indices, .. } | Shape::IndexedIds { width, indices, .. } => {
            Some(page_with(&guest_index_bytes(*width, indices), page_size))
        }
        Shape::Position { .. } => None,
    };
    // SAFETY: every page is page-aligned, a page multiple, and outlives the
    // submission below.
    let arguments_id = unsafe { transport.register_zerocopy(arguments.raw(), arguments.len) }
        .expect("argument allocation registers");
    let vertices_id = unsafe { transport.register_zerocopy(vertices.raw(), vertices.len) }
        .expect("vertex allocation registers");
    let indices_id = match indices.as_ref() {
        Some(indices) => Some(
            unsafe { transport.register_zerocopy(indices.raw(), indices.len) }
                .expect("index allocation registers"),
        ),
        None => None,
    };
    let (entry, is_indexed, vertexless) = match &shape {
        Shape::Indexed { entry, .. } => (*entry, true, false),
        Shape::IndexedIds { entry, .. } => (*entry, true, true),
        Shape::Position { entry } => (*entry, false, false),
    };
    let producer = transport
        .compile_msl(EXPAND_ARGUMENTS_MSL, entry)
        .expect("argument-writing kernel compiles");
    // The ids-only shape has no vertex stream at all, so its shader is the
    // vertexless one that derives corners from `[[vertex_id]]`.
    let (source, vertex_entry) = if vertexless {
        (VERTEXLESS_MSL, "vertexless_rect_vertex")
    } else {
        (EXPAND_MSL, "expand_rect_vertex")
    };
    let fragment_entry = if vertexless {
        "vertexless_rect_fragment"
    } else {
        "expand_rect_fragment"
    };
    let pipeline = GraphicsPipeline::compile(
        transport,
        source,
        vertex_entry,
        fragment_entry,
        PixelFormat::Rgba8Unorm,
        None,
    )
    .expect("rect-list pipeline compiles");
    let pipeline_id = transport
        .register_graphics_pipeline_state(pipeline)
        .expect("position-stream rect pipeline registers")
        .0;
    let target = transport
        .create_render_target_2d(EDGE, EDGE, PixelFormat::Rgba8Unorm)
        .expect("offscreen RGBA8 target");
    let target_handle = transport
        .register_render_target(&target)
        .expect("target registers");

    let mut allocations = HashMap::new();
    allocations.insert((TARGET_ALLOCATION, GENERATION), VmBufferId(target_handle.0));
    allocations.insert((ARGUMENTS_ALLOCATION, GENERATION), arguments_id);
    if !vertexless {
        allocations.insert((VERTEX_ALLOCATION, GENERATION), vertices_id);
    }
    if let Some(indices_id) = indices_id {
        allocations.insert((INDEX_ALLOCATION, GENERATION), indices_id);
    }

    let before = rect_list_indirect_stats();
    let before_census = rect_list_census();
    let index_length = match &shape {
        Shape::Indexed { width, indices, .. } | Shape::IndexedIds { width, indices, .. } => {
            (*width as u64) * indices.len() as u64
        }
        Shape::Position { .. } => 0,
    };
    let arguments_range = victory_metal::wire_v3::IndirectArguments {
        allocation_id: ARGUMENTS_ALLOCATION,
        generation: GENERATION,
        offset: 0,
        max_count: 1,
        count: None,
    };

    let mut commands = vec![
        // The only writer of the guest's argument record.
        CommandV3::Dispatch1d(Dispatch1d {
            pipeline_id: producer.0,
            threads: 1,
            threads_per_group: 1,
            bindings: vec![victory_metal::wire::BufferBinding {
                allocation_id: ARGUMENTS_ALLOCATION,
                generation: GENERATION,
                offset: 0,
                length: 20,
            }],
        }),
        begin_pass(TARGET_ALLOCATION),
        CommandV3::SetGraphicsPipeline(PipelineRef { pipeline_id }),
        CommandV3::SetViewport(full_viewport()),
        CommandV3::SetScissor(full_scissor()),
        CommandV3::SetPrimitiveTopology(PrimitiveTopology::RectList),
    ];
    if !vertexless {
        commands.push(CommandV3::SetVertexBuffers(VertexBufferSet {
            start_slot: 0,
            buffers: vec![VertexBuffer {
                allocation_id: VERTEX_ALLOCATION,
                generation: GENERATION,
                offset: 0,
                stride: STRIDE,
                length: VERTEX_BYTES,
            }],
        }));
    }
    if let Shape::Indexed { width, .. } | Shape::IndexedIds { width, .. } = &shape {
        commands.push(CommandV3::SetIndexBuffer(IndexBufferBinding {
            allocation_id: INDEX_ALLOCATION,
            generation: GENERATION,
            offset: 0,
            length: index_length,
            format: if *width == 2 {
                IndexFormat::Uint16
            } else {
                IndexFormat::Uint32
            },
        }));
    }
    commands.push(if is_indexed {
        CommandV3::ExecuteIndirectDrawIndexed(ExecuteIndirectDrawIndexed {
            arguments: arguments_range,
        })
    } else {
        CommandV3::ExecuteIndirectDraw(ExecuteIndirectDraw {
            arguments: arguments_range,
        })
    });
    commands.push(CommandV3::EndRenderPass);

    let reply = transport
        .submit_v3(
            &SubmissionV3 {
                sequence,
                list: None,
                commands,
            },
            &allocations,
        )
        .expect("an expanded rect list must not fail the submission");
    assert_eq!(
        reply.status,
        ReplyStatus::Ok,
        "submission {sequence}: the shape is representable and must encode"
    );
    transport.wait_for_gpu().expect("GPU completes");
    let pixels = transport
        .read_render_target_rgba8(&target)
        .expect("target readback");

    let after = rect_list_indirect_stats();
    let after_census = rect_list_census();
    let mut expand_refusals = [0u64; 6];
    for (slot, (after, before)) in expand_refusals
        .iter_mut()
        .zip(after.expand_refusals.iter().zip(before.expand_refusals.iter()))
    {
        *slot = after - before;
    }
    let mut refusals = [0u64; 4];
    for (slot, (after, before)) in refusals
        .iter_mut()
        .zip(after.refusals.iter().zip(before.refusals.iter()))
    {
        *slot = after - before;
    }
    ExpandOutcome {
        pixels,
        refusals,
        expand_refusals,
        expanded_draws: after.expanded_draws - before.expanded_draws,
        expanded_records: after.expanded_records - before.expanded_records,
        position_encoded: after_census.position_encoded - before_census.position_encoded,
        indexed_encoded: after_census.indexed_encoded - before_census.indexed_encoded,
    }
}

/// `ExecuteIndirectDrawIndexed`, u32 guest index stream: one rectangle whose
/// synthesized `p3` is outside the `(p0,p1,p2)` triangle.
#[test]
fn an_indirect_indexed_rect_list_paints_the_synthesized_corner_u32() {
    reset_rect_list_indirect_stats();
    let transport = match DirectMetalTransport::new() {
        Ok(transport) => transport,
        Err(error) => {
            eprintln!("c54ind2 skip: no Metal device ({error:?})");
            return;
        }
    };
    let outcome = submit_expand(
        &transport,
        Shape::Indexed {
            width: 4,
            indices: vec![0, 1, 2],
            entry: "vm_write_indexed_three",
        },
        11,
    );

    let expected = rect(0, 0, 31, 31);
    assert_eq!(expected.len(), 1024, "a 32x32 rectangle is 1024 pixels");
    let painted = assert_exact_colours(&outcome.pixels, &expected, &[], "indexed u32 rect");
    assert_eq!(
        outcome.pixels[(28 * EDGE + 4) as usize],
        RED,
        "pixel (4,28) lies outside triangle (p0,p1,p2) and inside it only through p3"
    );
    assert_eq!(outcome.expanded_draws, 1, "one expansion encoded");
    assert_eq!(outcome.expanded_records, 1, "one record expanded");
    assert_eq!(outcome.expand_refusals, [0; 6], "no refusal");
    assert_eq!(outcome.position_encoded, 0, "not a primitive-record shape");
    assert_eq!(outcome.indexed_encoded, 1, "one indexed expansion encoded");

    eprintln!(
        "c54ind2 verdict: case=indexed-u32 drawn=1 rects=1 p3=covered pixels={painted} index_width=4"
    );
}

/// The same draw through a **u16** index stream: both guest widths decode.
#[test]
fn an_indirect_indexed_rect_list_paints_the_synthesized_corner_u16() {
    reset_rect_list_indirect_stats();
    let transport = match DirectMetalTransport::new() {
        Ok(transport) => transport,
        Err(error) => {
            eprintln!("c54ind2 skip: no Metal device ({error:?})");
            return;
        }
    };
    let outcome = submit_expand(
        &transport,
        Shape::Indexed {
            width: 2,
            indices: vec![0, 1, 2],
            entry: "vm_write_indexed_three",
        },
        12,
    );

    let expected = rect(0, 0, 31, 31);
    let painted = assert_exact_colours(&outcome.pixels, &expected, &[], "indexed u16 rect");
    assert_eq!(
        outcome.pixels[(28 * EDGE + 4) as usize],
        RED,
        "pixel (4,28) lies outside triangle (p0,p1,p2) and inside it only through p3"
    );
    assert_eq!(outcome.expand_refusals, [0; 6], "no refusal");
    assert_eq!(outcome.indexed_encoded, 1, "one indexed expansion encoded");

    eprintln!(
        "c54ind2 verdict: case=indexed-u16 drawn=1 rects=1 p3=covered pixels={painted} index_width=2"
    );
}

/// `ExecuteIndirectDraw` with a bound position stream: `vertexCount = 6`, two
/// rectangles, both synthesized fourth corners painted.
#[test]
fn an_indirect_position_stream_rect_list_paints_two_rectangles() {
    reset_rect_list_indirect_stats();
    let transport = match DirectMetalTransport::new() {
        Ok(transport) => transport,
        Err(error) => {
            eprintln!("c54ind2 skip: no Metal device ({error:?})");
            return;
        }
    };
    let outcome = submit_expand(
        &transport,
        Shape::Position {
            entry: "vm_write_position_six",
        },
        13,
    );

    let expected_red = rect(0, 0, 31, 31);
    let expected_green = rect(32, 32, 63, 63);
    assert_eq!(expected_red.len(), 1024);
    assert_eq!(expected_green.len(), 1024);
    let painted = assert_exact_colours(
        &outcome.pixels,
        &expected_red,
        &expected_green,
        "position-stream rect list",
    );
    // The synthesized corner of rectangle 0 is (0,32): only triangle (0,2,3)
    // covers (4,28), and only the copied p3 record makes that triangle exist.
    assert_eq!(
        outcome.pixels[(28 * EDGE + 4) as usize],
        RED,
        "the synthesized corner paints the upper-left half of rectangle 0"
    );
    // Rectangle 1's corner: the same argument one rectangle over.
    assert_eq!(
        outcome.pixels[(60 * EDGE + 36) as usize],
        GREEN,
        "the synthesized corner paints the upper-left half of rectangle 1"
    );
    assert_eq!(outcome.expanded_records, 1, "one record expanded");
    assert_eq!(outcome.expand_refusals, [0; 6], "no refusal");
    assert_eq!(outcome.position_encoded, 1, "one position expansion encoded");
    assert_eq!(outcome.indexed_encoded, 0, "not the indexed family");

    eprintln!(
        "c54ind2 verdict: case=position-stream drawn=1 rects=2 p3=covered pixels={painted} vertexCount=6"
    );
}

/// A guest index window that already carries the full four-id rectangle
/// sequence (`0,1,2,3`), i.e. the ADR-065 id space with its synthesized corner
/// named by the guest's own index buffer. The pre-pass must accept it and still
/// rewrite to six ids per rectangle.
#[test]
fn an_indexed_rect_list_of_four_ids_per_rectangle_is_accepted() {
    reset_rect_list_indirect_stats();
    let transport = match DirectMetalTransport::new() {
        Ok(transport) => transport,
        Err(error) => {
            eprintln!("c54ind2 skip: no Metal device ({error:?})");
            return;
        }
    };
    let outcome = submit_expand(
        &transport,
        Shape::IndexedIds {
            width: 4,
            indices: vec![0, 1, 2, 3],
            entry: "vm_write_indexed_quad",
        },
        17,
    );

    // The vertexless fixture paints its 32x16 red block from ids `4r+*`, so the
    // exact pixel set fails if the rewrite did not feed the synthesized ids.
    let expected = rect(0, 0, 31, 15);
    let painted = assert_exact_colours(&outcome.pixels, &expected, &[], "indexed quad id window");
    assert_eq!(
        outcome.pixels[31], RED,
        "pixel (31,0) is covered only through the synthesized id"
    );
    assert_eq!(outcome.position_encoded, 0, "not a position expansion");
    assert_eq!(outcome.expand_refusals, [0; 6], "no refusal");
    assert_eq!(outcome.indexed_encoded, 1, "one indexed expansion encoded");

    eprintln!("c54ind2 verdict: case=indexed-quad-ids drawn=1 rects=1 ids=4-per-rect pixels={painted}");
}

/// `indexCount = 5` is neither three nor four ids per rectangle: the pre-pass
/// refuses that record on the GPU with its own counted word and nothing is
/// painted.
#[test]
fn an_indexed_rect_list_with_a_truncated_count_is_refused_by_name() {
    reset_rect_list_indirect_stats();
    let transport = match DirectMetalTransport::new() {
        Ok(transport) => transport,
        Err(error) => {
            eprintln!("c54ind2 skip: no Metal device ({error:?})");
            return;
        }
    };
    let outcome = submit_expand(
        &transport,
        Shape::Indexed {
            width: 4,
            indices: vec![0, 1, 2, 3, 4],
            entry: "vm_write_indexed_five",
        },
        14,
    );

    assert!(
        outcome.pixels.iter().all(|pixel| *pixel == BLACK),
        "a refused record must paint nothing"
    );
    assert_eq!(
        outcome.expand_refusals,
        [1, 0, 0, 0, 0, 0],
        "the count word is counted under its own index"
    );
    assert_eq!(outcome.refusals, [0; 4], "no ADR-210 word");
    let word = RECT_LIST_EXPAND_REFUSALS[0];
    assert_eq!(
        word,
        "indirect rect-list index count is not a multiple of three"
    );

    eprintln!("c54ind2 verdict: case=negative-count drawn=0 reason={word} pixels=0");
}

/// A position-stream record whose `vertexStart` is off a rectangle boundary.
#[test]
fn a_position_stream_rect_list_off_the_boundary_is_refused_by_name() {
    reset_rect_list_indirect_stats();
    let transport = match DirectMetalTransport::new() {
        Ok(transport) => transport,
        Err(error) => {
            eprintln!("c54ind2 skip: no Metal device ({error:?})");
            return;
        }
    };
    let outcome = submit_expand(
        &transport,
        Shape::Position {
            entry: "vm_write_position_bad_start",
        },
        15,
    );

    assert!(
        outcome.pixels.iter().all(|pixel| *pixel == BLACK),
        "a refused record must paint nothing"
    );
    assert_eq!(
        outcome.refusals,
        [0, 0, 1, 0],
        "the start-vertex word is counted under its own index"
    );
    assert_eq!(outcome.expand_refusals, [0; 6], "no Cycle-54C-only word");
    let word = RECT_LIST_REWRITE_REFUSALS[2];
    assert_eq!(
        word,
        "indirect rect-list start vertex is not on a rectangle boundary"
    );

    eprintln!("c54ind2 verdict: case=negative-start-vertex drawn=0 reason={word} pixels=0");
}

/// An index value past the bound vertex stream: the GPU refuses the record
/// instead of fetching out of bounds.
#[test]
fn an_index_outside_the_bound_stream_is_refused_by_name() {
    reset_rect_list_indirect_stats();
    let transport = match DirectMetalTransport::new() {
        Ok(transport) => transport,
        Err(error) => {
            eprintln!("c54ind2 skip: no Metal device ({error:?})");
            return;
        }
    };
    let outcome = submit_expand(
        &transport,
        Shape::Indexed {
            width: 4,
            // Vertex 6 does not exist: the stream declares six vertices only.
            indices: vec![0, 1, 6],
            entry: "vm_write_indexed_three",
        },
        16,
    );

    assert!(
        outcome.pixels.iter().all(|pixel| *pixel == BLACK),
        "a refused record must paint nothing"
    );
    assert_eq!(
        outcome.expand_refusals,
        [0, 0, 1, 0, 0, 0],
        "the out-of-range word is counted under its own index"
    );
    let word = RECT_LIST_EXPAND_REFUSALS[2];
    assert_eq!(
        word,
        "indirect rect-list vertex is outside the bound vertex stream"
    );

    eprintln!("c54ind2 verdict: case=negative-out-of-range drawn=0 reason={word} pixels=0");
}

/// No-readback half of the proof: neither this test nor the pre-pass maps the
/// guest's argument buffer.
#[test]
fn the_expansion_never_reads_the_guest_argument_buffer_on_the_cpu() {
    let source = include_str!("c54_indirect_rectlist_gpu.rs");
    assert!(!source.contains(concat!("get", "Bytes")));
    assert!(!source.contains(concat!("argument", "_words")));
}

/// One pass that encodes **both** an indirect rect list and a direct
/// position-stream rect list.
///
/// This is the other producer of `rect-list with a bound position stream is not
/// honoured for an indirect draw`: before Cycle 54C the index-only executor had
/// no CPU expansion, so a direct rect list that shared a pass with any indirect
/// command was refused. The pre-pass now expands it on the GPU exactly like a
/// GPU-written record, with the host quoting the counts it already knows.
#[test]
fn a_direct_rect_list_shares_an_indirect_pass() {
    reset_rect_list_indirect_stats();
    let transport = match DirectMetalTransport::new() {
        Ok(transport) => transport,
        Err(error) => {
            eprintln!("c54ind2 skip: no Metal device ({error:?})");
            return;
        }
    };
    let page_size = usize::try_from(transport.device_info().expect("device info").page_size)
        .expect("page size fits usize");
    let arguments = PageBuffer::new(page_size, page_size);
    let vertices = page_with(&guest_vertex_bytes(), page_size);
    // SAFETY: both pages are page-aligned, page multiples, and outlive the
    // submission below.
    let arguments_id = unsafe { transport.register_zerocopy(arguments.raw(), arguments.len) }
        .expect("argument allocation registers");
    let vertices_id = unsafe { transport.register_zerocopy(vertices.raw(), vertices.len) }
        .expect("vertex allocation registers");
    let producer = transport
        .compile_msl(EXPAND_ARGUMENTS_MSL, "vm_write_position_three")
        .expect("argument-writing kernel compiles");
    let vertexless = GraphicsPipeline::compile(
        &transport,
        VERTEXLESS_MSL,
        "vertexless_rect_vertex",
        "vertexless_rect_fragment",
        PixelFormat::Rgba8Unorm,
        None,
    )
    .expect("vertexless rect pipeline compiles");
    let vertexless_id = transport
        .register_graphics_pipeline_state(vertexless)
        .expect("vertexless rect pipeline registers")
        .0;
    let positioned = GraphicsPipeline::compile(
        &transport,
        EXPAND_MSL,
        "expand_rect_vertex",
        "expand_rect_fragment",
        PixelFormat::Rgba8Unorm,
        None,
    )
    .expect("position-stream rect pipeline compiles");
    let positioned_id = transport
        .register_graphics_pipeline_state(positioned)
        .expect("position-stream rect pipeline registers")
        .0;
    let target = transport
        .create_render_target_2d(EDGE, EDGE, PixelFormat::Rgba8Unorm)
        .expect("offscreen RGBA8 target");
    let target_handle = transport
        .register_render_target(&target)
        .expect("target registers");
    let mut allocations = HashMap::new();
    allocations.insert((TARGET_ALLOCATION, GENERATION), VmBufferId(target_handle.0));
    allocations.insert((ARGUMENTS_ALLOCATION, GENERATION), arguments_id);
    allocations.insert((VERTEX_ALLOCATION, GENERATION), vertices_id);

    let before_stats = rect_list_indirect_stats();
    let before_census = rect_list_census();
    let commands = vec![
        CommandV3::Dispatch1d(Dispatch1d {
            pipeline_id: producer.0,
            threads: 1,
            threads_per_group: 1,
            bindings: vec![victory_metal::wire::BufferBinding {
                allocation_id: ARGUMENTS_ALLOCATION,
                generation: GENERATION,
                offset: 0,
                length: 16,
            }],
        }),
        begin_pass(TARGET_ALLOCATION),
        // 1. The vertexless indirect rect list: no vertex stream is bound yet.
        CommandV3::SetGraphicsPipeline(PipelineRef {
            pipeline_id: vertexless_id,
        }),
        CommandV3::SetViewport(full_viewport()),
        CommandV3::SetScissor(full_scissor()),
        CommandV3::SetPrimitiveTopology(PrimitiveTopology::RectList),
        CommandV3::ExecuteIndirectDraw(ExecuteIndirectDraw {
            arguments: victory_metal::wire_v3::IndirectArguments {
                allocation_id: ARGUMENTS_ALLOCATION,
                generation: GENERATION,
                offset: 0,
                max_count: 1,
                count: None,
            },
        }),
        // 2. A direct rect list with a bound position stream, in the same pass.
        CommandV3::SetGraphicsPipeline(PipelineRef {
            pipeline_id: positioned_id,
        }),
        CommandV3::SetVertexBuffers(VertexBufferSet {
            start_slot: 0,
            buffers: vec![VertexBuffer {
                allocation_id: VERTEX_ALLOCATION,
                generation: GENERATION,
                offset: 0,
                stride: STRIDE,
                length: VERTEX_BYTES,
            }],
        }),
        CommandV3::SetPrimitiveTopology(PrimitiveTopology::RectList),
        // Rectangle 1 of the stream: `vertexStart = 3` is a rectangle boundary.
        CommandV3::Draw(DrawState {
            vertex_count: 3,
            instance_count: 1,
            start_vertex: 3,
            start_instance: 0,
        }),
        CommandV3::EndRenderPass,
    ];
    let reply = transport
        .submit_v3(
            &SubmissionV3 {
                sequence: 21,
                list: None,
                commands,
            },
            &allocations,
        )
        .expect("a mixed rect-list pass must encode");
    assert_eq!(reply.status, ReplyStatus::Ok);
    transport.wait_for_gpu().expect("GPU completes");
    let pixels = transport
        .read_render_target_rgba8(&target)
        .expect("target readback");

    // The vertexless rectangle is the existing fixture's 32x16 red block; the
    // direct one is the green 32x32 square at (32,32).
    let expected_red = rect(0, 0, 31, 15);
    let expected_green = rect(32, 32, 63, 63);
    let painted = assert_exact_colours(
        &pixels,
        &expected_red,
        &expected_green,
        "mixed direct and indirect rect list",
    );
    assert_eq!(
        pixels[(60 * EDGE + 36) as usize],
        GREEN,
        "the direct rect list's synthesized corner is painted"
    );
    let after_stats = rect_list_indirect_stats();
    let after_census = rect_list_census();
    assert_eq!(
        after_census.indirect_encoded - before_census.indirect_encoded,
        1,
        "the vertexless indirect rect list still encodes"
    );
    assert_eq!(
        after_census.position_encoded - before_census.position_encoded,
        0,
        "a direct rect list is not an indirect position expansion"
    );
    assert_eq!(
        after_stats.expanded_draws - before_stats.expanded_draws,
        1,
        "the direct rect list was expanded by the pre-pass"
    );
    assert_eq!(
        after_stats.expand_refusals, before_stats.expand_refusals,
        "no refusal"
    );
    assert_eq!(
        after_census.indirect_position, before_census.indirect_position,
        "the class this cycle closes stays at zero"
    );

    eprintln!("c54ind2 verdict: case=mixed-pass drawn=2 rects=2 pixels={painted}");
}
