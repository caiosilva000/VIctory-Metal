//! Cycle 58: the compile floor is measured, not assumed.
//!
//! Boots #189/#190 showed 14,499 pipeline registrations producing 13,366 Metal
//! pipeline states: 1,133 reused an exact raw key, and the worst first bind
//! waited 1,361 ms while the slowest single Metal compile was 40 ms. The two
//! claims this test file establishes on real Metal are:
//!
//! 1. registrations whose raw keys differ but whose *Metal-visible* content is
//!    identical compile exactly once (the canonical dedup), and
//! 2. the shutdown `pipeline_census` line reports that reuse from live traffic,
//!    with the archive decision visible on the same line.
//!
//! The default (non-ignored) test only formats the census. The GPU proof is
//! `#[ignore]`-gated and runs under the repository GPU lock:
//!
//! ```text
//! .swarm/bin/gpu-lock --lock /tmp/victory-gpu.lock --wait 2400 -- \
//!   env MTL_DEBUG_LAYER=1 "CARGO_TARGET_AARCH64_APPLE_DARWIN_RUNNER=$PWD/.swarm/bin/timeout-guard 60" \
//!   cargo test --locked -p victory-metal --target aarch64-apple-darwin \
//!     --test c58_compile_floor -- --ignored --test-threads=1
//! ```

#![cfg(target_os = "macos")]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use victory_metal::macos::device::{DirectMetalTransport, PipelineAbi};
use victory_metal::macos::registry::{
    FunctionRole, PipelineStage, PipelineState, StageLibrary, TextureFormat,
};

fn census_field(name: &str) -> u64 {
    let line = victory_metal::pipeline_census::report();
    line.split_whitespace()
        .find_map(|token| token.strip_prefix(&format!("{name}=")))
        .and_then(|value| value.parse().ok())
        .unwrap_or_else(|| panic!("{name} is missing from `{line}`"))
}

#[test]
fn the_census_line_is_well_formed_and_names_the_archive_decision() {
    let line = victory_metal::pipeline_census::report();
    for key in [
        "registrations=",
        "raw_distinct=",
        "canonical_distinct=",
        "duplicate_fraction=",
        "reused_by_key=",
        "canonical_reuse=",
        "compute_state_only=",
        "created=",
        "stages=[graphics=",
    ] {
        assert!(line.contains(key), "census line lacks `{key}`: {line}");
    }
    let archive = victory_metal::macos::registry::binary_archive_census();
    for key in [
        "archive_loaded=",
        "archive_record=",
        "archive_indexed=",
        "archive_hits=",
        "archive_misses=",
        "archive_bypassed=",
        "archive_threshold_ms=",
    ] {
        assert!(
            archive.contains(key),
            "archive census lacks `{key}`: {archive}"
        );
    }
    // Cycle 58 keeps the recorder opt-in (ADR-186/ADR-196); a default boot
    // must say so rather than silently recording.
    assert!(
        archive.contains("archive_record=false"),
        "the default archive policy must stay visible: {archive}"
    );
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
    PathBuf::from(String::from_utf8_lossy(&output.stdout).trim().to_string())
}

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

const GRAPHICS_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

vertex float4 c58_vertex(uint vid [[vertex_id]]) {
    return float4(0.0, 0.0, 0.0, 1.0);
}

fragment float4 c58_fragment() {
    return float4(1.0, 0.0, 0.0, 1.0);
}
"#;

/// A graphics state whose only raw difference is the version framing: `VPS1`
/// and `VPS2` carrying no render-state section decode to the same state.
fn state_pair() -> (Vec<u8>, Vec<u8>) {
    let state = PipelineState {
        color_formats: vec![TextureFormat::Rgba8Unorm],
        fragment_entry: Some("c58_fragment".to_string()),
        ..PipelineState::default()
    }
    .encode(PipelineStage::Graphics);
    let mut vps2 = state.clone();
    vps2[..4].copy_from_slice(b"VPS2");
    vps2.push(0);
    assert_eq!(
        PipelineState::decode_for(&state, PipelineStage::Graphics).unwrap(),
        PipelineState::decode_for(&vps2, PipelineStage::Graphics).unwrap()
    );
    (state, vps2)
}

#[test]
#[ignore = "real Metal pipeline compiles; run under the GPU lock"]
fn canonical_content_compiles_once_on_real_metal() {
    let dir = TempDir::new("c58-canonical");
    let library = compile_metallib(dir.path(), "c58", GRAPHICS_MSL);
    let (state_a, state_b) = state_pair();
    let stages = [
        StageLibrary {
            role: FunctionRole::Vertex,
            metallib: &library,
            entry: "c58_vertex",
        },
        StageLibrary {
            role: FunctionRole::Fragment,
            metallib: &library,
            entry: "c58_fragment",
        },
    ];

    let transport = DirectMetalTransport::new().expect("Metal device should open");
    let created_before = census_field("created");
    let canonical_before = census_field("canonical_reuse");

    transport
        .register_content_hashed_graphics_pipeline_stages(
            0xC58_0001,
            &stages,
            &state_a,
            PipelineAbi::default(),
        )
        .expect("the first graphics pipeline compiles");
    transport
        .register_content_hashed_graphics_pipeline_stages(
            0xC58_0002,
            &stages,
            &state_b,
            PipelineAbi::default(),
        )
        .expect("the canonical duplicate reuses the compiled object");

    assert_eq!(
        census_field("created") - created_before,
        1,
        "two raw keys with one Metal-visible content must compile once"
    );
    assert_eq!(
        census_field("canonical_reuse") - canonical_before,
        1,
        "the second registration must be counted as a canonical reuse"
    );

    // A different decoded descriptor is a different compile identity.
    let other = PipelineState {
        color_formats: vec![TextureFormat::Bgra8Unorm],
        fragment_entry: Some("c58_fragment".to_string()),
        ..PipelineState::default()
    }
    .encode(PipelineStage::Graphics);
    transport
        .register_content_hashed_graphics_pipeline_stages(
            0xC58_0003,
            &stages,
            &other,
            PipelineAbi::default(),
        )
        .expect("a different descriptor compiles again");
    assert_eq!(
        census_field("created") - created_before,
        2,
        "a different decoded descriptor never dedups"
    );
    eprintln!(
        "victory-metal-host: {} {}",
        victory_metal::pipeline_census::report(),
        victory_metal::macos::registry::binary_archive_census()
    );
}
