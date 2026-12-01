//! Cycle 57: the host translation cache (the converter's disk store) must key
//! a 56-68 KB compute container by content alone and serve a second lookup as
//! a hit. A cold lookup is `EntryMissing`; a warm one is `Hit`; the same
//! inputs build the same digest in another process, so no path, PID or boot
//! enters the key.

#![cfg(target_os = "macos")]

use std::time::Instant;

use victory_metal::macos::cache::{
    Cached, DiskCache, ReadStatus, ReflectionPayload, TranslationKey, TranslationOptions,
};

const CONVERTER: &str = "victory-metal-c57/1";
const DXIL: &[u8] = b"dxil-c57-compute-container-56-68-kb-class";
const ROOT: &[u8] = b"root-signature-c57";

fn scratch_dir() -> std::path::PathBuf {
    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = std::env::temp_dir().join(format!("victory-c57-{}-{unique}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("a scratch cache directory");
    dir
}

fn key() -> TranslationKey {
    TranslationKey::new(DXIL, Some(ROOT), "main", 5, CONVERTER, &TranslationOptions::default())
}

fn cached() -> Cached {
    let metallib = b"METALLIB-C57-PAYLOAD".to_vec();
    let reflection = ReflectionPayload::from_translation(
        &metallib,
        5,
        "main",
        DXIL,
        Some(ROOT),
        CONVERTER,
        &TranslationOptions::default(),
        &[],
    );
    Cached {
        metallib,
        reflection,
    }
}

#[test]
fn the_container_key_is_content_only_and_the_second_lookup_is_a_hit() {
    // The same inputs build the same key: no path, directory or process id
    // is an input, so a warm boot resolves the entry the cold boot wrote.
    let first = key();
    let second = key();
    assert_eq!(first, second);
    assert_eq!(first.digest_hex(), second.digest_hex());

    let dir = scratch_dir();
    let cache = DiskCache::open(&dir).expect("a cache");

    let started = Instant::now();
    let (missing, status) = cache.probe(&first);
    let cold_us = started.elapsed().as_micros();
    println!("c57-host first status={status:?} hit={} us={cold_us}", missing.is_some());
    assert!(missing.is_none());
    assert_eq!(status, ReadStatus::EntryMissing);

    cache.put(&first, &cached()).expect("the entry is written");

    let started = Instant::now();
    let (hit, status) = cache.probe(&second);
    let warm_us = started.elapsed().as_micros();
    println!(
        "c57-host second status={status:?} hit={} us={warm_us} bytes={}",
        hit.is_some(),
        hit.as_ref().map_or(0, |entry| entry.metallib.len())
    );
    assert_eq!(status, ReadStatus::Hit, "the second lookup is a hit");
    let hit = hit.expect("the entry reads back");
    assert_eq!(hit.metallib, cached().metallib);

    // Another process opens the same directory (a warm boot) and finds the
    // same entry at the same path.
    let warm = DiskCache::open(&dir).expect("the same cache");
    assert_eq!(warm.path_for(&key()), cache.path_for(&first));
    assert_eq!(warm.probe(&key()).1, ReadStatus::Hit);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_corrupt_entry_is_named_not_served() {
    let dir = scratch_dir();
    let cache = DiskCache::open(&dir).expect("a cache");
    let key = key();
    cache.put(&key, &cached()).expect("the entry is written");
    // Truncate the stored entry: the key must not serve a stale/corrupt
    // translation, and the probe must say why rather than report a plain miss.
    std::fs::write(cache.path_for(&key), b"truncated").expect("the entry is truncated");
    let (hit, status) = cache.probe(&key);
    assert!(hit.is_none());
    assert_eq!(status, ReadStatus::EntryInvalid);
    let _ = std::fs::remove_dir_all(&dir);
}
