//! Cycle 57: the 56-68 KB compute container class must be converted once, and
//! every later lookup must be a cache hit.
//!
//! The title's own container bytes may not be read or copied here, so the
//! replay uses a synthetic container: what is measured is the cache identity
//! and the probe reason, which are the same for any container. The real
//! 63,720-byte timings are read from the recorded guest logs (see the Cycle 57
//! report): cold 1,098 ms, warm 2 ms.
//!
//! One process writes the entry, the next process reads it: that is the warm
//! boot the acceptance criterion is about.

#![cfg(windows)]

use std::path::PathBuf;
use std::time::Instant;

use victory_gpu::shader_cache::{CacheProbe, host_shader_probed, use_shader_cache};

const PHASE: &str = "VICTORY_TEST_C57_CACHE_PHASE";
const DIR: &str = "VICTORY_SHADER_CACHE_DIR";

fn container() -> Vec<u8> {
    // A complete but unsupported console container: the lowering refuses it,
    // and the refusal is what the cache stores. Its identity and probe reason
    // are the same facts a real container's entry has.
    b"synthetic compute container for Cycle 57 (56-68 KB class identity)".to_vec()
}

#[test]
fn a_second_conversion_is_a_cache_hit_in_one_process_and_across_processes() {
    if let Some(phase) = std::env::var_os(PHASE) {
        let dir = std::env::var_os(DIR).expect("the parent sets the cache directory");
        let cache = use_shader_cache(PathBuf::from(&dir));
        let container = container();

        let started = Instant::now();
        let (first, first_probe) = host_shader_probed(&container);
        let first_us = started.elapsed().as_micros();
        assert!(first.is_err(), "the synthetic container is refused");

        let started = Instant::now();
        let (second, second_probe) = host_shader_probed(&container);
        let second_us = started.elapsed().as_micros();
        assert!(second.is_err());
        assert_eq!(
            first.as_ref().err(),
            second.as_ref().err(),
            "a hit republishes the same refusal a miss made"
        );

        println!(
            "c57-cache phase={} dir={} first_probe={} first_us={} second_probe={} second_us={}",
            phase.to_string_lossy(),
            cache
                .as_ref()
                .map(|path| path.display().to_string())
                .unwrap_or_else(|| "none".to_owned()),
            first_probe.name(),
            first_us,
            second_probe.name(),
            second_us,
        );

        if phase == "disabled" {
            assert_eq!(first_probe, CacheProbe::Disabled);
            assert_eq!(second_probe, CacheProbe::Disabled);
            return;
        }
        // In one process the first lookup converts and the second is a hit.
        assert_eq!(second_probe, CacheProbe::Hit, "in-process replay");
        if phase == "write" {
            assert_eq!(first_probe, CacheProbe::MissKey, "the entry was new");
        } else {
            // A later process sees the entry the earlier one wrote: no
            // per-process or per-boot input in the key.
            assert_eq!(first_probe, CacheProbe::Hit, "cross-process replay");
        }
        return;
    }

    let cache = tempfile::tempdir().expect("a cache directory");
    for phase in ["write", "read"] {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "a_second_conversion_is_a_cache_hit_in_one_process_and_across_processes",
                "--nocapture",
            ])
            .env(PHASE, phase)
            .env(DIR, cache.path())
            .output()
            .expect("the test binary runs");
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(output.status.success(), "{stdout}\n{}", String::from_utf8_lossy(&output.stderr));
        assert!(stdout.contains("1 passed"), "{stdout}");
        assert!(stdout.contains("c57-cache"), "the measurement is printed:\n{stdout}");
    }
}

#[test]
fn a_disabled_cache_reports_disabled_rather_than_a_miss_key() {
    if std::env::var_os(PHASE).is_some() {
        return;
    }
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "a_second_conversion_is_a_cache_hit_in_one_process_and_across_processes",
            "--nocapture",
        ])
        .env(PHASE, "disabled")
        .env(DIR, "none")
        .output()
        .expect("the test binary runs");
    let stdout = String::from_utf8_lossy(&output.stdout);
    // The child asserts hit/miss itself; here only that `none` opens no cache.
    assert!(output.status.success(), "{stdout}");
    let Some(line) = stdout.lines().find(|line| line.starts_with("c57-cache")) else {
        panic!("no measurement line:\n{stdout}");
    };
    assert!(
        line.contains("first_probe=disabled"),
        "VICTORY_SHADER_CACHE_DIR=none must name a disabled cache: {line}"
    );
}
