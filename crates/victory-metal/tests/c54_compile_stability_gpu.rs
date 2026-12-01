//! Cycle 54b hardware stress: many Metal pipeline creations from many threads.
//!
//! Boot `c54-boot169b` crossed the consent page and then the host died with
//! SIGSEGV inside Apple's Metal compiler (`MTLCompilerFSCache::getElementImpl`)
//! while creating **mesh** pipelines:
//!
//! ```text
//! AGX::Compiler::compileProgram<AGX::MeshProgramKey, ...>
//! createMeshProgramAnalysis<MTLMeshRenderPipelineDescriptor>
//! -[AGXG16XFamilyDevice newRenderPipelineStateWithMeshDescriptor:...]
//! registry::build_mesh_pso -> registry::create_mesh_pso_stages
//! registry::StagedPipelineLayout::compile
//! device::DirectMetalTransport::register_content_hashed_mesh_pipeline_stages
//! ```
//!
//! The same signature recurs in four crash reports from different cycles, so it
//! is a latent host defect rather than a regression. This test reproduces the
//! *shape* the title uses: several guest sockets' worth of threads (the daemon
//! measured `peak=9` in-flight pipeline requests) each registering many
//! content-hashed pipelines with **one metallib per stage**, including mesh
//! pipelines with a separate fragment library and fragment-less depth-only mesh
//! pipelines, plus graphics and compute, while the persistent binary archive is
//! enabled exactly as the host enables it.
//!
//! It asserts the outcome a healthy host gives:
//!
//! * every registration either succeeds or fails with a *named* refusal,
//! * the process survives the whole burst,
//! * the Metal compilation gate admits one creation at a time
//!   (`gate_peak=1`, `gate_violations=0`), counted by the host itself.
//!
//! Run it under the repository GPU lock (it creates hundreds of real pipeline
//! states):
//!
//! ```text
//! .swarm/bin/gpu-lock --lock /tmp/victory-gpu.lock --wait 2400 -- \
//!   .swarm/bin/timeout-guard 300 \
//!   cargo test -p victory-metal --target aarch64-apple-darwin \
//!     --test c54_compile_stability_gpu -- --test-threads=1 --nocapture
//! ```
//!
//! Re-run with `MTL_DEBUG_LAYER=1` in the environment before the device exists
//! (`MTL_DEBUG_LAYER=1 cargo test …`); the verdict line reports whether the
//! layer was in force.

#![cfg(target_os = "macos")]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use victory_metal::macos::device::{DirectMetalTransport, PipelineAbi};
use victory_metal::macos::registry::{
    self, FunctionRole, PipelineStage, PipelineState, StageLibrary, TextureFormat,
};
use victory_metal::wire_v3::{CullMode, FillMode, FrontFaceWinding, RasterizerState};

/// Threads that register at once. The daemon measured `peak=9` in-flight
/// pipeline requests on the boot that died, so the stress uses nine.
const THREADS: usize = 9;
/// Per thread. Four families so the mesh path is not the only compiler user.
const MESH_PER_THREAD: usize = 8;
const DEPTH_ONLY_MESH_PER_THREAD: usize = 3;
const GRAPHICS_PER_THREAD: usize = 6;
const COMPUTE_PER_THREAD: usize = 4;
/// Per-stage metallib variants. Each registration loads its own `MTLLibrary`
/// from these bytes; the title's own stages are all distinct, so two variants
/// per stage keep the library set from collapsing to one object.
const VARIANTS: usize = 2;

/// Mesh stage. Declares 64 total threads, so a 32-thread draw is legal.
fn mesh_source(variant: usize) -> String {
    format!(
        r#"
#include <metal_stdlib>
using namespace metal;

struct C54MeshOut {{
    float4 position [[position]];
}};

[[mesh]]
[[max_total_threads_per_threadgroup(64)]]
void c54_mesh(mesh<C54MeshOut, void, 3, 1, topology::triangle> out,
              uint tid [[thread_index_in_threadgroup]]) {{
    if (tid == 0) {{
        float s = {scale};
        C54MeshOut v;
        v.position = float4(-0.5 * s, -0.5 * s, 0.5, 1.0);
        out.set_vertex(0, v);
        v.position = float4(0.5 * s, -0.5 * s, 0.5, 1.0);
        out.set_vertex(1, v);
        v.position = float4(0.0, 0.5 * s, 0.5, 1.0);
        out.set_vertex(2, v);
        out.set_index(0, 0);
        out.set_index(1, 1);
        out.set_index(2, 2);
        out.set_primitive_count(1);
    }}
}}
"#,
        scale = if variant == 0 { "1.0" } else { "0.5" }
    )
}

/// Fragment stage, in its own library: the mesh path that died resolves the
/// fragment entry in a separate metallib from the mesh entry.
fn fragment_source(variant: usize) -> String {
    format!(
        r#"
#include <metal_stdlib>
using namespace metal;

fragment float4 c54_fragment() {{
    return float4(0.{variant}5, 0.5, 0.75, 1.0);
}}
"#
    )
}

/// Vertex stage for the graphics family.
fn vertex_source(variant: usize) -> String {
    format!(
        r#"
#include <metal_stdlib>
using namespace metal;

struct C54VertexOut {{
    float4 position [[position]];
}};

vertex C54VertexOut c54_vertex(uint vid [[vertex_id]]) {{
    float2 p = float2((vid == 2) ? 1.0 : -1.0, (vid == 1) ? 1.0 : -1.0);
    C54VertexOut out;
    out.position = float4(p * {scale}, 0.0, 1.0);
    return out;
}}
"#,
        scale = if variant == 0 { "1.0" } else { "0.5" }
    )
}

/// Compute stage.
fn compute_source(variant: usize) -> String {
    format!(
        r#"
#include <metal_stdlib>
using namespace metal;

kernel void c54_kernel(device uint* out [[buffer(0)]],
                       uint tid [[thread_position_in_grid]]) {{
    out[tid] = {value}u;
}}
"#,
        value = variant + 1
    )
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

/// Compiles one source into a real `.metallib` the registration path loads.
fn compile_metallib(dir: &Path, label: &str, source: &str) -> Vec<u8> {
    let metal = tool_path("metal");
    let metallib = tool_path("metallib");
    let source_path = dir.join(format!("{label}.metal"));
    let air = dir.join(format!("{label}.air"));
    let library = dir.join(format!("{label}.metallib"));
    fs::write(&source_path, source).expect("write MSL source");

    let compiled = Command::new(metal)
        .args(["-c"])
        .arg(&source_path)
        .args(["-o"])
        .arg(&air)
        .output()
        .expect("spawn metal");
    assert!(
        compiled.status.success(),
        "metal -c failed for {label}: {}",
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
        "metallib failed for {label}: {}",
        String::from_utf8_lossy(&linked.stderr)
    );
    fs::read(&library).expect("read the compiled metallib")
}

struct Libraries {
    mesh: Vec<Vec<u8>>,
    fragment: Vec<Vec<u8>>,
    vertex: Vec<Vec<u8>>,
    compute: Vec<Vec<u8>>,
}

fn libraries(dir: &Path) -> Libraries {
    let variants = |prefix: &str, source: &dyn Fn(usize) -> String| -> Vec<Vec<u8>> {
        (0..VARIANTS)
            .map(|variant| compile_metallib(dir, &format!("{prefix}{variant}"), &source(variant)))
            .collect()
    };
    Libraries {
        mesh: variants("mesh", &mesh_source),
        fragment: variants("frag", &fragment_source),
        vertex: variants("vert", &vertex_source),
        compute: variants("comp", &compute_source),
    }
}

fn mesh_state(thread: usize, slot: usize, depth_only: bool) -> PipelineState {
    let color = if (thread + slot) % 2 == 0 {
        TextureFormat::Rgba8Unorm
    } else {
        TextureFormat::Bgra8Unorm
    };
    PipelineState {
        color_formats: if depth_only { Vec::new() } else { vec![color] },
        depth_format: if depth_only {
            Some(TextureFormat::Depth32Float)
        } else {
            None
        },
        fragment_entry: if depth_only {
            None
        } else {
            Some("c54_fragment".to_string())
        },
        object_entry: None,
        mesh_threadgroup: [32, 1, 1],
        object_threadgroup: [1, 1, 1],
        // A distinct value per pipeline: the content key is distinct, and the
        // descriptor Metal sees carries a different payload bound.
        payload_memory_length: 64 + ((thread * 31 + slot) % 251) as u32,
        max_total_threadgroups_per_mesh_grid: if slot % 3 == 0 { 0 } else { 17 },
        ..PipelineState::default()
    }
}

fn graphics_state(thread: usize, slot: usize) -> PipelineState {
    PipelineState {
        color_formats: vec![if (thread + slot) % 2 == 0 {
            TextureFormat::Rgba8Unorm
        } else {
            TextureFormat::Bgra8Unorm
        }],
        depth_format: if slot % 3 == 0 {
            Some(TextureFormat::Depth32Float)
        } else {
            None
        },
        fragment_entry: Some("c54_fragment".to_string()),
        object_entry: None,
        // A distinct depth bias per pipeline keeps the content key distinct
        // (the title's pipelines differ by carried render state too).
        rasterizer: Some(RasterizerState {
            fill: FillMode::Solid,
            cull: CullMode::None,
            front_face: FrontFaceWinding::Clockwise,
            depth_bias: (thread * 37 + slot) as i32,
            slope_scaled_depth_bias: 0.0,
            depth_bias_clamp: 0.0,
            depth_clip: true,
        }),
        ..PipelineState::default()
    }
}

/// One pass of one thread: registers its own slice of the burst.
fn register_thread(
    transport: &DirectMetalTransport,
    libs: &Libraries,
    thread: usize,
    inflight: &AtomicUsize,
    peak: &AtomicUsize,
    failures: &AtomicUsize,
) -> (usize, usize) {
    let mut pipelines = 0usize;
    let mut mesh = 0usize;
    let at = inflight.fetch_add(1, Ordering::SeqCst) + 1;
    peak.fetch_max(at, Ordering::SeqCst);

    let mut next_handle = 0xC54_0000u64 + (thread as u64) * 0x1000;

    for slot in 0..MESH_PER_THREAD {
        let variant = (thread + slot) % VARIANTS;
        let state = mesh_state(thread, slot, false).encode(PipelineStage::Mesh);
        let stages = [
            StageLibrary {
                role: FunctionRole::Mesh,
                metallib: &libs.mesh[variant],
                entry: "c54_mesh",
            },
            StageLibrary {
                role: FunctionRole::Fragment,
                metallib: &libs.fragment[variant],
                entry: "c54_fragment",
            },
        ];
        next_handle += 1;
        match transport.register_content_hashed_mesh_pipeline_stages(
            next_handle,
            &stages,
            &state,
            PipelineAbi::mesh(None, None, None),
        ) {
            Ok(()) => {
                pipelines += 1;
                mesh += 1;
            }
            Err(error) => {
                let seen = failures.fetch_add(1, Ordering::SeqCst) + 1;
                if seen <= 4 {
                    eprintln!("c54cs registration refused (mesh slot {slot}): {error}");
                }
            }
        }
    }

    for slot in 0..DEPTH_ONLY_MESH_PER_THREAD {
        let variant = (thread + slot + 1) % VARIANTS;
        let state = mesh_state(thread, slot, true).encode(PipelineStage::Mesh);
        let stages = [StageLibrary {
            role: FunctionRole::Mesh,
            metallib: &libs.mesh[variant],
            entry: "c54_mesh",
        }];
        next_handle += 1;
        match transport.register_content_hashed_mesh_pipeline_stages(
            next_handle,
            &stages,
            &state,
            PipelineAbi::mesh(None, None, None),
        ) {
            Ok(()) => {
                pipelines += 1;
                mesh += 1;
            }
            Err(error) => {
                let seen = failures.fetch_add(1, Ordering::SeqCst) + 1;
                if seen <= 4 {
                    eprintln!("c54cs registration refused (depth-only mesh slot {slot}): {error}");
                }
            }
        }
    }

    for slot in 0..GRAPHICS_PER_THREAD {
        let variant = (thread + slot) % VARIANTS;
        let state = graphics_state(thread, slot).encode(PipelineStage::Graphics);
        let stages = [
            StageLibrary {
                role: FunctionRole::Vertex,
                metallib: &libs.vertex[variant],
                entry: "c54_vertex",
            },
            StageLibrary {
                role: FunctionRole::Fragment,
                metallib: &libs.fragment[variant],
                entry: "c54_fragment",
            },
        ];
        next_handle += 1;
        if let Err(error) = transport.register_content_hashed_graphics_pipeline_stages(
            next_handle,
            &stages,
            &state,
            PipelineAbi::graphics(None, None),
        ) {
            let seen = failures.fetch_add(1, Ordering::SeqCst) + 1;
            if seen <= 4 {
                eprintln!("c54cs registration refused (graphics slot {slot}): {error}");
            }
        } else {
            pipelines += 1;
        }
    }

    for slot in 0..COMPUTE_PER_THREAD {
        let variant = (thread + slot) % VARIANTS;
        // A short, distinct state: the compute registration hashes it into the
        // content key, so every pipeline is a separate creation.
        let state = vec![thread as u8, slot as u8, 0x22, 0x33];
        let stages = [StageLibrary {
            role: FunctionRole::Kernel,
            metallib: &libs.compute[variant],
            entry: "c54_kernel",
        }];
        next_handle += 1;
        if let Err(error) = transport.register_content_hashed_compute_pipeline_stages(
            next_handle,
            &stages,
            &state,
            PipelineAbi::default(),
        ) {
            let seen = failures.fetch_add(1, Ordering::SeqCst) + 1;
            if seen <= 4 {
                eprintln!("c54cs registration refused (compute slot {slot}): {error}");
            }
        } else {
            pipelines += 1;
        }
    }

    inflight.fetch_sub(1, Ordering::SeqCst);
    (pipelines, mesh)
}

#[test]
fn c54_compile_stability_runs_many_pipelines_from_many_threads() {
    // The archive is enabled with the same knobs the daemon uses. The path is a
    // throwaway directory unless the caller already chose one, so a run never
    // touches the real `~/Library/Caches` archive.
    let dir = TempDir::new("c54-compile-stability");
    if std::env::var_os("VICTORY_METAL_BINARY_ARCHIVE").is_none() {
        let path = dir.path().join("c54-pso-archive.metallib");
        // SAFETY: the test binary owns its own process; no other thread reads
        // the environment before the device exists.
        unsafe {
            std::env::set_var("VICTORY_METAL_BINARY_ARCHIVE", &path);
        }
    }
    if std::env::var_os("VICTORY_METAL_BINARY_ARCHIVE_RECORD").is_none() {
        // Recording also exercises the archive's add/save path, which is a
        // separate Metal compiler entry point.
        unsafe { std::env::set_var("VICTORY_METAL_BINARY_ARCHIVE_RECORD", "1") };
    }
    let debug_layer = std::env::var("MTL_DEBUG_LAYER").unwrap_or_default() == "1";

    let transport = DirectMetalTransport::new().expect("a Metal device must open");
    registry::initialize_binary_archive(&transport);
    let libs = libraries(dir.path());

    let inflight = AtomicUsize::new(0);
    let peak = AtomicUsize::new(0);
    let pipelines = AtomicUsize::new(0);
    let mesh = AtomicUsize::new(0);
    let failures = AtomicUsize::new(0);
    let started = std::time::Instant::now();

    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(THREADS);
        for thread in 0..THREADS {
            let transport = &transport;
            let libs = &libs;
            let inflight = &inflight;
            let peak = &peak;
            let pipelines = &pipelines;
            let mesh = &mesh;
            let failures = &failures;
            handles.push(scope.spawn(move || {
                let (thread_pipelines, thread_mesh) =
                    register_thread(transport, libs, thread, inflight, peak, failures);
                pipelines.fetch_add(thread_pipelines, Ordering::SeqCst);
                mesh.fetch_add(thread_mesh, Ordering::SeqCst);
            }));
        }
        for handle in handles {
            handle.join().expect("a registration thread panicked");
        }
    });

    let elapsed = started.elapsed();
    registry::flush_binary_archive();
    let gate = registry::compile_gate_report();

    let pipelines = pipelines.load(Ordering::SeqCst);
    let mesh = mesh.load(Ordering::SeqCst);
    let peak = peak.load(Ordering::SeqCst);
    let failures = failures.load(Ordering::SeqCst);
    let expected = THREADS * (MESH_PER_THREAD + DEPTH_ONLY_MESH_PER_THREAD);
    assert!(
        mesh >= expected / 2,
        "the burst reached the mesh path: mesh={mesh} expected near {expected}"
    );
    assert_eq!(
        failures, 0,
        "every registration either succeeded or would have been refused by name"
    );
    assert!(
        pipelines > 0,
        "the burst created pipelines: pipelines={pipelines}"
    );
    println!(
        "c54cs verdict: pipelines={pipelines} mesh={mesh} threads={THREADS} \
         peak_inflight={peak} outcome=survived"
    );
    println!(
        "c54cs detail: families=mesh:{MESH_PER_THREAD} depth_only:{DEPTH_ONLY_MESH_PER_THREAD} \
         graphics:{GRAPHICS_PER_THREAD} compute:{COMPUTE_PER_THREAD} per_thread={} \
         libraries={} debug_layer={debug_layer} elapsed_ms={}",
        MESH_PER_THREAD + DEPTH_ONLY_MESH_PER_THREAD + GRAPHICS_PER_THREAD + COMPUTE_PER_THREAD,
        VARIANTS * 4,
        elapsed.as_millis(),
    );
    println!(
        "c54cs gate: sessions={} nested={} peak_active={} cap={} violations={} timeouts={} \
         max_wait_us={} waited_ms={} libraries_outside_session={} functions_outside_session={} \
         urgent={} speculative={} yields={}",
        gate.sessions,
        gate.nested,
        gate.peak_active,
        gate.cap,
        gate.violations,
        gate.timeouts,
        gate.max_wait_us,
        gate.waited_us / 1_000,
        gate.libraries_outside_session,
        gate.functions_outside_session,
        gate.urgent,
        gate.speculative,
        gate.yields,
    );
    // The invariant the fix installs: never more than the named cap inside the
    // Metal compiler, no bounded wait expired, and every creation joined the
    // same admission point (sessions cover all 189 registrations plus the
    // depth-only work).
    assert_eq!(
        gate.violations, 0,
        "no more than the cap of threads were inside the Metal compiler at once"
    );
    assert!(
        gate.peak_active <= gate.cap,
        "the gate admitted at most its named cap: peak_active={} cap={}",
        gate.peak_active,
        gate.cap
    );
    assert_eq!(gate.timeouts, 0, "no bounded wait expired");
    // The whole compile is inside one session: no stage library was loaded and
    // no function was resolved outside the admission point.
    assert_eq!(
        gate.libraries_outside_session, 0,
        "every stage library load ran inside a compile session"
    );
    assert_eq!(
        gate.functions_outside_session, 0,
        "every function lookup ran inside a compile session"
    );
    assert!(
        gate.sessions >= pipelines,
        "every creation passed the admission point: sessions={} pipelines={pipelines}",
        gate.sessions
    );
}
