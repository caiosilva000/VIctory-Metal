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
    RECT_LIST_REWRITE_REFUSALS, RectListIndirectStats, rect_list_indirect_stats,
    reset_rect_list_indirect_stats,
};
use victory_metal::macos::render::{GraphicsPipeline, PixelFormat};
use victory_metal::wire::Dispatch1d;
use victory_metal::wire::ReplyStatus;
use victory_metal::wire_v3::{
    BeginRenderPass, ColorAttachment, CommandV3, ExecuteIndirectDraw, IndirectArguments, LoadOp,
    PipelineRef, PrimitiveTopology, ScissorRect as WireScissor, StoreOp, SubmissionV3,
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
