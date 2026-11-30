//! Cycle 40: a pre-Cycle-37 shader-cache entry can never be served.
//!
//! Cycle 37 changed what a wave64 compute program emits (`emit`, "WaveSize"):
//! the sound 32-lane-halves lowering is tried first and the console's
//! `WaveSize(64)` only survives where a cross-half read needs the whole wave.
//! The emitted DXIL is part of the cached `TranslatedShader`, so an entry
//! written before that change would hand the host DXIL the current converter no
//! longer produces — and the host's refusal of it would look like a live
//! emitter bug.
//!
//! `victory-gpu::shader_cache` already prevents it without a key-version bump:
//! the folder it reads is `blake3(key)[..16]` where `key` mixes
//! `victory_shader::SOURCE_HASH` (every file under `crates/victory-shader/src`,
//! including `emit/lower/halves.rs`), the entry encoding (the
//! `shader_cache.rs` text) and the host wave width. This test earns that
//! answer:
//!
//! * it recomputes `SOURCE_HASH` from the translator's sources with the build
//!   script's own algorithm and requires the compiled constant to match, so a
//!   change under `src/emit/` provably changes the translator identity;
//! * it reproduces the folder derivation and shows the folder Boot #94's guest
//!   wrote (`26e9b9b89b63b0c8`, from its launch log) is not the folder this
//!   build writes, so no entry from that build is even opened.
//!
//! Counts and hashes only: no title bytes, shader text or asset paths.

#![cfg(target_os = "macos")]

use std::hash::{DefaultHasher, Hasher};
use std::path::{Path, PathBuf};

use victory_shader::SOURCE_HASH;

/// The folder Boot #94's guest opened (`shader cache dir=...\shaders\<hex>`),
/// written by a build whose emitter predates Cycle 37.
const BOOT94_FOLDER: &str = "26e9b9b89b63b0c8";

fn workspace_root() -> PathBuf {
    // `CARGO_MANIFEST_DIR` is `crates/victory-metal`; the workspace is two up.
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("the workspace root")
        .to_path_buf()
}

fn shader_crate() -> PathBuf {
    workspace_root().join("crates/victory-shader")
}

fn sources(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let path = entry.path();
        if path.is_dir() {
            sources(&path, out);
        } else {
            out.push(path);
        }
    }
}

/// `crates/victory-shader/build.rs`'s own hash: this crate's sources, manifest
/// and build script, the workspace lock file, and the compiler's version.
/// `halves` replaces the bytes of `src/emit/lower/halves.rs`.
fn source_hash_with_halves(halves: &[u8]) -> String {
    let dir = shader_crate();
    let halves_path = dir.join("src/emit/lower/halves.rs");
    let mut files = vec![
        dir.join("Cargo.toml"),
        dir.join("build.rs"),
        dir.join("../../Cargo.lock"),
    ];
    sources(&dir.join("src"), &mut files);
    files.sort();
    let mut h = DefaultHasher::new();
    let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    let version = std::process::Command::new(rustc).arg("-vV").output();
    h.write(&version.map(|o| o.stdout).unwrap_or_default());
    for f in &files {
        let name = f
            .strip_prefix(&dir)
            .unwrap_or(f)
            .to_string_lossy()
            .replace('\\', "/");
        h.write(name.as_bytes());
        let contents = if f == &halves_path {
            halves.to_vec()
        } else {
            std::fs::read(f).unwrap_or_default()
        };
        h.write(&contents);
    }
    format!("{:016x}", h.finish())
}

fn halves_source() -> Vec<u8> {
    std::fs::read(shader_crate().join("src/emit/lower/halves.rs"))
        .expect("the halves lowering is in the source tree")
}

/// `victory-gpu::shader_cache::key`, reproduced with the same inputs: the
/// translator identity, the entry encoding's hash, the loop limit and the host
/// wave width.
fn cache_folder(translator: &str) -> String {
    let encoding = std::fs::read(workspace_root().join("crates/victory-gpu/src/shader_cache.rs"))
        .expect("the entry encoding is this repository's shader_cache.rs");
    let limit = victory_shader::emit::loop_limit();
    // Hosts of 32-lane waves: the Metal backend this boot runs on.
    let wave32 = true;
    let mut h = blake3::Hasher::new();
    h.update(translator.as_bytes());
    h.update(blake3::hash(&encoding).as_bytes());
    h.update(&limit.to_le_bytes());
    h.update(&[u8::from(wave32)]);
    let digest = h.finalize();
    blake3::Hash::from(*digest.as_bytes()).to_hex().to_string()[..16].to_string()
}

/// The translator identity is the emitter's source tree: the build script
/// walks `crates/victory-shader/src` recursively and hashes every file.
#[test]
fn the_translator_identity_covers_the_emitter_sources() {
    let halves = halves_source();
    let recomputed = source_hash_with_halves(&halves);
    assert_eq!(
        recomputed, SOURCE_HASH,
        "SOURCE_HASH must be the build script's hash of crates/victory-shader/src"
    );
    assert_ne!(
        recomputed, "0000000000000000",
        "a hash of nothing is not an identity"
    );

    // Changing one emitter byte changes the identity. `emit/lower/halves.rs`
    // is the Cycle 37 lowering; an edit there is exactly what must move it.
    let mut changed = halves.clone();
    changed.push(b'\n');
    assert_ne!(
        source_hash_with_halves(&halves),
        source_hash_with_halves(&changed),
        "an emitter edit must change SOURCE_HASH"
    );
}

/// The cache folder is a function of the translator identity, so a pre-Cycle-37
/// entry lives in a folder this build never opens.
#[test]
fn a_pre_cycle_37_entry_lives_in_a_folder_this_build_never_opens() {
    let folder = cache_folder(SOURCE_HASH);
    println!(
        "c40cache: translator={SOURCE_HASH} folder={folder} boot94={BOOT94_FOLDER}"
    );
    assert_ne!(
        folder, BOOT94_FOLDER,
        "Boot #94's guest folder must not be the folder this build reads"
    );
    assert_ne!(
        folder,
        cache_folder("pre-cycle-37-emitter"),
        "a different translator identity must move the folder"
    );
    // The entry encoding is part of the key too: a changed payload shape
    // (version 4 is the C37 record) is invalidated even for the same translator.
    let shader_cache = std::fs::read_to_string(
        workspace_root().join("crates/victory-gpu/src/shader_cache.rs"),
    )
    .expect("the entry encoding is this repository's shader_cache.rs");
    assert!(
        shader_cache.contains("h.update(translator.as_bytes())")
            && shader_cache.contains("h.update(blake3::hash(encoding).as_bytes())")
            && shader_cache.contains("h.update(&limit.to_le_bytes())")
            && shader_cache.contains("h.update(&[u8::from(wave32)])"),
        "the folder derivation must keep all four key parts"
    );
    assert!(
        shader_cache.contains("version 4 the zero-stub class breakdown (task C37)"),
        "the payload version that the C37 record shape bumped is documented"
    );
}
