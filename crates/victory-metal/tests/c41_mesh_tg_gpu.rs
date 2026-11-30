//! Cycle 41 hardware proof for the mesh threadgroup maximum.
//!
//! A `DispatchMesh` names group counts; the per-stage `threadsPerMeshThreadgroup`
//! comes from the registered pipeline state and is a *draw* size. The
//! descriptor's `maxTotalThreadsPerMeshThreadgroup` is a different number: when
//! it is left at `0`, Metal uses the mesh function's own
//! `[[max_total_threads_per_threadgroup(N)]]`, and when it is written it must
//! equal that declaration. Writing the draw size there denied the whole
//! pipeline whenever the two disagreed, with
//! `Kernel specified max total threads per threadgroup (128) must match compute
//! pipeline specified max total threads per threadgroup (32)` — 253 distinct
//! mesh pipelines per live boot.
//!
//! This proof has three cases:
//!
//! 1. a kernel that declares **128** total threads with a **32**-thread draw
//!    registers through the content-hashed registration path (the live one) and
//!    draws its triangle;
//! 2. the historical failure is reproduced exactly: an *explicit* descriptor
//!    maximum of 32 over a 128-declaring kernel is refused by Metal with that
//!    message, so the message is a descriptor/declaration disagreement and not a
//!    shader defect;
//! 3. the negative control: a kernel that declares 32 with a **128**-thread draw
//!    is still refused, by name, naming both numbers — an oversized draw is
//!    never clamped.
//!
//! `MTL_DEBUG_LAYER=1` is set before the device exists; Metal API Validation is
//! an out-of-process reporter, so "validation clean" means the layer was in
//! force, every call succeeded, and the read-back pixels are the ones the
//! encoded draws must produce. No case is skipped: a host without a device or
//! without the Metal command-line tools fails.
//!
//! Run with:
//! ```text
//! MTL_DEBUG_LAYER=1 cargo test -p victory-metal --target aarch64-apple-darwin \
//!     --test c41_mesh_tg_gpu -- --test-threads=1 --nocapture
//! ```

#![cfg(target_os = "macos")]

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use victory_metal::VmBufferId;
use victory_metal::macos::device::{DirectMetalTransport, PipelineAbi};
use victory_metal::macos::mesh::{MeshError, MeshPipeline, MeshPipelineSpec};
use victory_metal::macos::registry::{PipelineStage, PipelineState, TextureFormat};
use victory_metal::macos::render::PixelFormat;
use victory_metal::wire::{DispatchMesh, ReplyStatus};
use victory_metal::wire_v3::{
    BeginRenderPass, ColorAttachment, CommandV3, LoadOp, PipelineRef, StoreOp, SubmissionV3,
};

const EDGE: u32 = 16;
const GENERATION: u32 = 1;
/// The draw the live title uses by default (`DEFAULT_MESH_THREADGROUP`).
const DRAW_THREADS: u32 = 32;
/// The threadgroup total the translated mesh kernel declares.
const DECLARED_THREADS: u32 = 128;
/// The drawn colour: exact in unorm8.
const DRAWN: [u8; 4] = [0, 255, 0, 255];
const CLEARED: [u8; 4] = [0, 0, 0, 255];

/// One centred triangle, emitted by thread 0 of `c41_mesh128` / `c41_mesh32`.
///
/// The declaration is the pipeline's threadgroup bound; the draw's
/// `threadsPerMeshThreadgroup` is what `DispatchMesh` asks for. They are
/// deliberately different so the two numbers cannot be confused again.
const MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct C41MeshOut {
    float4 position [[position]];
};

static void c41_emit_triangle(thread mesh<C41MeshOut, void, 3, 1, topology::triangle> &out,
                              uint tid) {
    if (tid == 0) {
        C41MeshOut v;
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

[[mesh]]
[[max_total_threads_per_threadgroup(128)]]
void c41_mesh128(mesh<C41MeshOut, void, 3, 1, topology::triangle> out,
                 uint tid [[thread_index_in_threadgroup]]) {
    c41_emit_triangle(out, tid);
}

[[mesh]]
[[max_total_threads_per_threadgroup(32)]]
void c41_mesh32(mesh<C41MeshOut, void, 3, 1, topology::triangle> out,
                uint tid [[thread_index_in_threadgroup]]) {
    c41_emit_triangle(out, tid);
}

fragment float4 c41_fragment() {
    return float4(0.0, 1.0, 0.0, 1.0);
}
"#;

fn tool_path(name: &str) -> PathBuf {
    let output = Command::new("xcrun")
        .args(["-f", name])
        .output()
        .unwrap_or_else(|error| panic!("xcrun -f {name} failed: {error}"));
    assert!(
        output.status.success(),
        "xcrun -f {name} failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let text = String::from_utf8_lossy(&output.stdout).trim().to_string();
    assert!(!text.is_empty(), "xcrun -f {name} printed no path");
    PathBuf::from(text)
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

/// Compiles `MSL` into a real `.metallib` the registration path can load.
fn compile_metallib(dir: &Path) -> Vec<u8> {
    let metal = tool_path("metal");
    let metallib = tool_path("metallib");
    let source = dir.join("c41_mesh.metal");
    let air = dir.join("c41_mesh.air");
    let library = dir.join("c41_mesh.metallib");
    fs::write(&source, MSL).expect("write MSL source");

    let compiled = Command::new(metal)
        .args(["-c"])
        .arg(&source)
        .args(["-o"])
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
        .args(["-o"])
        .arg(&library)
        .output()
        .expect("spawn metallib");
    assert!(
        linked.status.success(),
        "metallib failed: {}",
        String::from_utf8_lossy(&linked.stderr)
    );
    fs::read(&library).expect("read the compiled metallib")
}

fn color_attachment(allocation_id: u64) -> ColorAttachment {
    ColorAttachment {
        view_format: 0,
        allocation_id,
        generation: GENERATION,
        mip_level: 0,
        slice: 0,
        load: LoadOp::Clear,
        store: StoreOp::Store,
        clear_color: [0.0, 0.0, 0.0, 1.0],
    }
}

fn submit(
    transport: &DirectMetalTransport,
    sequence: u32,
    commands: Vec<CommandV3>,
    target: u64,
) {
    let allocations: HashMap<(u64, u32), VmBufferId> =
        [(target, GENERATION)].into_iter().map(|(id, generation)| ((id, generation), VmBufferId(id))).collect();
    let reply = transport
        .submit_v3(
            &SubmissionV3 {
                sequence,
                list: None,
                commands,
            },
            &allocations,
        )
        .expect("the v3 submission executes");
    assert_eq!(
        reply.status,
        ReplyStatus::Ok,
        "submission {sequence} failed: {:?}",
        reply.status
    );
}

/// Draws one `DispatchMesh` with the pipeline's recorded threadgroup sizes and
/// checks the triangle landed.
fn draw_and_assert(
    transport: &DirectMetalTransport,
    pipeline: u64,
    target: &victory_metal::macos::render::RenderTarget,
    target_id: u64,
    sequence: u32,
) {
    submit(
        transport,
        sequence,
        vec![
            CommandV3::BeginRenderPass(BeginRenderPass {
                colors: vec![color_attachment(target_id)],
                depth_stencil: None,
            }),
            CommandV3::SetMeshPipeline(PipelineRef {
                pipeline_id: pipeline,
            }),
            CommandV3::DispatchMesh(DispatchMesh {
                pipeline_id: pipeline,
                group_counts: [1, 1, 1],
                bindings: Vec::new(),
            }),
            CommandV3::EndRenderPass,
        ],
        target_id,
    );
    let pixels = transport
        .read_render_target_rgba8(target)
        .expect("the colour target reads back");
    let centre = pixels[((EDGE / 2) * EDGE + EDGE / 2) as usize];
    let corner = pixels[0];
    let drawn = pixels.iter().filter(|pixel| **pixel == DRAWN).count();
    let cleared = pixels.iter().filter(|pixel| **pixel == CLEARED).count();
    assert_eq!(
        centre, DRAWN,
        "the mesh triangle covers the target centre: centre={centre:?}"
    );
    assert_eq!(
        corner, CLEARED,
        "the pass clear survives outside the mesh: corner={corner:?}"
    );
    assert!(
        drawn > 0 && drawn + cleared == pixels.len(),
        "the target is only the mesh's drawn pixels and the pass clear: \
         drawn={drawn} cleared={cleared}"
    );
}

fn mesh_state(mesh_threadgroup: [u32; 3]) -> Vec<u8> {
    PipelineState {
        color_formats: vec![TextureFormat::Rgba8Unorm],
        depth_format: None,
        fragment_entry: Some("c41_fragment".to_string()),
        object_entry: None,
        mesh_threadgroup,
        object_threadgroup: [1, 1, 1],
        ..Default::default()
    }
    .encode(PipelineStage::Mesh)
}

/// The three cases run in one test so the GPU is strictly serial.
#[test]
fn c41_mesh_threadgroup_declaration_is_authoritative() {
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
    let dir = TempDir::new("c41-mesh-tg");
    let metallib = compile_metallib(dir.path());
    assert!(!metallib.is_empty(), "the metallib has bytes");

    // ------------------------------------------------------------ case 1
    //
    // The live shape: the state carries the draw's [32, 1, 1] and the kernel
    // declares 128. The descriptor maximum is not written, so Metal resolves it
    // from the declaration and the pipeline exists.
    const DRAW_HANDLE: u64 = 0xC41;
    let draw_state = mesh_state([DRAW_THREADS, 1, 1]);
    transport
        .register_content_hashed_mesh_pipeline(
            DRAW_HANDLE,
            &metallib,
            "c41_mesh128",
            &draw_state,
            PipelineAbi::mesh(None, None, None),
        )
        .expect(
            "a kernel that declares 128 total threads must register with a 32-thread draw: the \
             draw size is not the descriptor maximum",
        );
    let target = transport
        .create_render_target_2d(EDGE, EDGE, PixelFormat::Rgba8Unorm)
        .expect("the colour target is created");
    let target_id = transport
        .register_render_target(&target)
        .expect("the colour target registers")
        .0;
    draw_and_assert(&transport, DRAW_HANDLE, &target, target_id, 1);
    println!(
        "c41mesh verdict: case=declared-128-draw-32 path=content-hashed pipeline={DRAW_HANDLE} \
         validation=clean dispatched=true pixels=drawn"
    );

    // ------------------------------------------------------------ case 2
    //
    // Reproduce the historical refusal with the same 128-declaring kernel: an
    // explicit descriptor maximum of 32 disagrees with the declaration, and
    // Metal denies the whole pipeline. This is the message every live boot
    // carried; it is a descriptor/declaration disagreement, not a shader defect.
    let explicit = MeshPipelineSpec {
        max_total_threads_per_mesh_threadgroup: DRAW_THREADS as usize,
        ..MeshPipelineSpec::new(
            vec![PixelFormat::Rgba8Unorm],
            None,
            [DRAW_THREADS, 1, 1],
        )
    };
    let error = MeshPipeline::compile_msl(
        &transport,
        MSL,
        "c41_mesh128",
        None,
        "c41_fragment",
        &explicit,
    )
    .err()
    .expect("an explicit 32-thread descriptor maximum over a 128-thread kernel is refused");
    let message = error.to_string();
    let historical = "Kernel specified max total threads per threadgroup (128) must match compute \
                      pipeline specified max total threads per threadgroup (32)";
    assert!(
        message.contains(historical),
        "the base failure is reproduced verbatim: {message}"
    );
    assert!(
        matches!(error, MeshError::Create(_)),
        "the refusal is Metal's own creation error: {error:?}"
    );
    println!("c41mesh verdict: case=explicit-32-over-declared-128 refused=true message=reproduced");

    // ------------------------------------------------------------ case 3
    //
    // The negative control: a 32-declaring kernel with a 128-thread draw is
    // still refused, by name, naming both numbers. It is never clamped.
    const OVERSIZED_HANDLE: u64 = 0xC43;
    let oversized = mesh_state([DECLARED_THREADS, 1, 1]);
    let error = transport
        .register_content_hashed_mesh_pipeline(
            OVERSIZED_HANDLE,
            &metallib,
            "c41_mesh32",
            &oversized,
            PipelineAbi::mesh(None, None, None),
        )
        .err()
        .expect("a 128-thread draw over a 32-thread declaration is refused");
    let message = error.to_string();
    for expected in [
        "128",
        "32",
        "declared",
        "max total threads per mesh threadgroup",
    ] {
        assert!(
            message.contains(expected),
            "the negative control names `{expected}`: {message}"
        );
    }
    assert!(
        !message.contains("Kernel specified"),
        "the refusal is the host's own, not Metal's guess: {message}"
    );
    println!(
        "c41mesh verdict: case=declared-32-draw-128 refused=true named=true message={message}"
    );

    // ------------------------------------------------------------ case 4
    //
    // The same shape through the legacy mesh constructor, which used to write
    // the draw product into the descriptor maximum as well.
    let spec = MeshPipelineSpec::new(
        vec![PixelFormat::Rgba8Unorm],
        None,
        [DRAW_THREADS, 1, 1],
    );
    let legacy = transport
        .register_mesh_pipeline_msl(MSL, "c41_mesh128", None, "c41_fragment", &spec)
        .expect("the legacy mesh constructor uses the declaration too");
    let legacy_target = transport
        .create_render_target_2d(EDGE, EDGE, PixelFormat::Rgba8Unorm)
        .expect("the second colour target is created");
    let legacy_target_id = transport
        .register_render_target(&legacy_target)
        .expect("the second colour target registers")
        .0;
    draw_and_assert(&transport, legacy.0, &legacy_target, legacy_target_id, 2);
    println!(
        "c41mesh verdict: case=declared-128-draw-32 path=legacy pipeline={} validation=clean \
         dispatched=true pixels=drawn",
        legacy.0
    );
}
