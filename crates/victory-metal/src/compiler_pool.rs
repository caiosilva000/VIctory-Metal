//! Bounded multi-process Rosetta IRConverter worker pool (ADR-014).
//!
//! Apple's `libmetalirconverter.dylib` is `x86_64`-only, so DXIL translation
//! runs in `victory-irconverter` child processes under Rosetta 2. That call is
//! serial and dominates first-run shader stalls; this module keeps a bounded
//! pool of those processes and dispatches independent jobs to them, while a
//! content-hashed disk cache (see [`crate::macos::cache`]) absorbs repeat
//! translations on warm runs.
//!
//! # Sizing and configuration
//!
//! [`PoolConfig::from_env`] reads:
//!
//! | variable | meaning | default |
//! |---|---|---|
//! | `VICTORY_SHADER_WORKERS` | child processes, clamped to `1..=8` | `4` |
//! | `VICTORY_SHADER_QUEUE_DEPTH` | jobs accepted but not completed | `64` |
//! | `VICTORY_SHADER_JOB_TIMEOUT_MS` | per-job wall-clock timeout | `30000` |
//!
//! Invalid values (non-numeric, empty, out of range) fall back to the default
//! instead of panicking. The macOS host defaults to half the available cores,
//! clamped to two through eight workers. `VICTORY_METAL_METALLIB_CACHE_DIR`
//! selects the disk cache directory, with `VICTORY_METAL_SHADER_CACHE` as an alias.
//!
//! # Worker protocol
//!
//! Each worker is a child process started as
//! `victory-irconverter --stdio --converter <libmetalirconverter.dylib>` (see
//! [`pool_stdio_enabled`]) and driven over stdin/stdout with length-prefixed
//! frames. The converter is resolved once, when the pool is built, from
//! `VICTORY_METAL_IRCONVERTER` and then `D3DMETAL_RES`; every child is started
//! with that explicit path, because `--stdio` without `--converter` is a usage
//! error and the child would exit before reading a job. A pool built by
//! [`CompilerPool::from_env`] (the host) refuses a job with a named
//! "no converter library" error instead of spawning such a worker; a worker
//! that really dies is reported as [`PoolError::WorkerExited`] with its bounded
//! stderr captured for the diagnostic, never silently replaced by the one-shot
//! path. The protocol version is implicit in the header tokens.
//!
//! Request, pool -> worker stdin:
//!
//! ```text
//! "VMJOB" SP <seq> SP <job-id> SP <stage> SP <entry-len> SP <dxil-len> LF
//! <entry: entry-len raw bytes><dxil: dxil-len raw bytes>
//! ```
//!
//! Response, worker -> pool stdout. Version 2 carries the converter reflection
//! JSON next to the metallib; version 1 (the metallib only) is still accepted
//! by [`CompilerPool::compile`] so an older worker keeps working:
//!
//! ```text
//! "VMRES"  SP <seq> SP <job-id> SP <status> SP <payload-len> LF
//! <payload: payload-len raw bytes>
//!
//! "VMRES2" SP <seq> SP <job-id> SP <status> SP <metallib-len> SP <reflection-len> LF
//! <metallib: metallib-len raw bytes><reflection: reflection-len raw bytes>
//! ```
//!
//! `<seq>` and `<job-id>` are decimal `u64`, `<stage>` is a decimal `u32`,
//! and the length fields are decimal byte counts. `<seq>` is the pool's
//! internal monotonic sequence number and is what the pool uses for routing
//! and cancellation; `<job-id>` is the caller's id. `status == 0` means the
//! payload is the serialized metallib (and, for `VMRES2`, its reflection JSON);
//! any other status means the payload is a UTF-8 diagnostic. The worker must
//! echo both numbers: the pool rejects a mismatched sequence or caller id as
//! [`PoolError::SequenceMismatch`] or [`PoolError::IdMismatch`] instead of
//! accepting another caller's bytes.
//!
//! The pool asks for the version 2 answer by setting
//! `VICTORY_IRCONVERTER_STDIO_REFLECTION=1` on each child. A worker that
//! predates it ignores the variable and answers `VMRES`; the request frame is
//! unchanged, so such a worker keeps serving [`CompilerPool::compile`].
//!
//! [`CompilerPool::compile_with_reflection`] needs the reflection, so a
//! version 1 answer is an explicit [`PoolError::Protocol`] for that call
//! rather than a silently empty ABI. It is never upgraded by guessing: the
//! pool reaps that answer path and the next job gets a fresh worker, which may
//! be a newer binary.
//!
//! # MSC fallback
//!
//! When a legacy job fails because of the shader itself — the supervisor
//! answered a nonzero `VMRES2` status (including a conversion child that died
//! by signal) or the worker died before answering — the pool retries that job
//! through `metal-shaderconverter` (see [`crate::macos::msc::MscTool`]). The
//! fallback receives the same complete DXIL container, entry point and stage
//! and must return a metallib plus a non-empty reflection JSON, so the pool's
//! `VMRES2` payload shape is unchanged. A successful legacy job is never
//! retried, and environmental failures (missing converter library, timeout,
//! protocol mismatch) are not treated as shader failures. [`PoolStats`] counts
//! each path, [`CompilerPool::last_translation`] records the last job's path
//! plus both bounded, path-scrubbed failure reasons, and
//! [`CompiledShader::translation`] names the path that answered.
//!
//! Requests and responses are strictly alternating on one pipe pair, so the
//! pool never needs a worker-side scheduler. A worker that exits, closes its
//! stdout or violates the frame layout is reported as an explicit error, its
//! process is reaped with its exit code or signal and stderr tail, and the slot
//! is respawned for the next job. A `--stdio` supervisor that answers a
//! complete nonzero frame stays alive and keeps serving: a failed conversion is
//! not a restart. A caller that exceeds `job_timeout` cancels its job, kills
//! the worker and receives [`PoolError::Timeout`], and the pool remains usable.
//!
//! # Cache
//!
//! [`CompilerPool::compile`] consults the content-hashed disk cache first. The
//! key is [`crate::macos::cache::TranslationKey`] built from the job's DXIL,
//! stage and entry point plus the pool converter version; a hit returns the
//! stored metallib without starting or waking any worker, a miss fills the
//! cache after the worker replies.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::{BufRead, BufReader, Read, Write};
#[cfg(unix)]
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStderr, ChildStdin, ChildStdout, Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

#[cfg(target_os = "macos")]
use crate::macos::msc;

/// Largest worker count the pool will ever start.
pub const MAX_WORKERS: usize = 8;

/// Default worker count when `VICTORY_SHADER_WORKERS` is unset or invalid.
pub const DEFAULT_WORKERS: usize = 4;

/// Default number of accepted-but-incomplete jobs.
pub const DEFAULT_QUEUE_DEPTH: usize = 64;

/// Default per-job timeout.
pub const DEFAULT_JOB_TIMEOUT_MS: u64 = 30_000;

/// Largest accepted DXIL input, matching the converter's own limit.
pub const MAX_JOB_DXIL_BYTES: usize = 16 * 1024 * 1024;

/// Largest accepted entry-point name, matching the converter's own limit.
pub const MAX_JOB_ENTRY_BYTES: usize = 256;

/// Largest accepted worker payload, matching the serialized metallib limit.
pub const MAX_RESULT_BYTES: usize = 64 * 1024 * 1024;

/// Largest accepted reflection JSON from a worker.
///
/// Matches the cache module's 4 MiB reflection bound; the literal keeps the
/// pool compiling for the Win64 guest, where the `macos` module is not built.
/// A larger document is refused instead of being truncated into an unusable
/// ABI.
pub const MAX_REFLECTION_OUTPUT_BYTES: usize = 4 * 1024 * 1024;

/// Version of the reflection channel a `--stdio` worker produces.
///
/// Mixed into [`POOL_CONVERTER_VERSION`] so a metallib cached before the pool
/// asked for reflection is a different key and can never be served to
/// [`CompilerPool::compile_with_reflection`] as if it carried a layout.
pub const POOL_REFLECTION_PRODUCER_VERSION: &str = "reflection-json-1";

/// Largest worker stderr text kept for a diagnostic.
///
/// A worker's usage text or converter error fits comfortably; the bound keeps
/// one host log line and one error message finite. The tail is kept (the
/// reason a worker died is the end of its stderr), not the first bytes.
pub const MAX_WORKER_STDERR_BYTES: usize = 4096;

/// Raw bytes the stderr reader retains before escaping.
///
/// The reported text is still capped at [`MAX_WORKER_STDERR_BYTES`]; this
/// larger window keeps a crash line that follows a long startup banner, and
/// [`escape_worker_stderr`] keeps the *tail* of it, because a worker's last
/// words are the reason it died.
const MAX_WORKER_STDERR_CAPTURE_BYTES: usize = MAX_WORKER_STDERR_BYTES * 4;

/// Longest worker stderr text that may enter telemetry.
///
/// Longer text stays behind [`CompilerPool::last_worker_stderr`] and the host
/// log; [`CompilerPool::worker_stderr_for_telemetry`] is `None` for it so a
/// telemetry document never carries an unbounded or path-bearing line.
pub const MAX_WORKER_STDERR_TELEMETRY_CHARS: usize = 200;

/// Stable identity of the refusal returned when no converter library resolves.
///
/// It is carried as the source of [`PoolError::Spawn`] so the pool's variant
/// set, and therefore every existing consumer of [`PoolError`], stays
/// unchanged. A pool in this state never spawns a worker: `--stdio` without
/// `--converter` is a usage error, and that child would exit before reading a
/// single job.
pub const NO_CONVERTER_LIBRARY: &str =
    "no converter library (set VICTORY_METAL_IRCONVERTER or D3DMETAL_RES)";

/// Environment flag that records the *untruncated* legacy failure reason.
///
/// The default combined telemetry line shortens each side so it stays one
/// line; a live diagnosis of a converter refusal needs the whole diagnostic.
/// When this is set to a non-empty value other than `0`, the pool also logs
/// the path-scrubbed legacy reason at [`MAX_WORKER_STDERR_BYTES`] under the
/// stable field `legacy_failure_full`. Unset leaves the log byte-for-byte
/// unchanged.
pub const FULL_REASON_ENV: &str = "VICTORY_CONVERTER_REASON_FULL";

/// Placeholder that replaces an absolute path in reported worker stderr.
const REDACTED_PATH: &str = "<path>";

/// Version mixed into the pool's cache key.
pub const POOL_CONVERTER_VERSION: &str = concat!(
    "victory-metal/",
    env!("CARGO_PKG_VERSION"),
    "/shader-pool-2/reflection-json-1"
);

/// Argument that makes a `victory-irconverter` worker print
/// [`translation_source_identity`] and exit.
pub const TRANSLATION_IDENTITY_ARG: &str = "--translation-identity";

/// The sources that decide what a `victory-irconverter` worker emits for a job.
///
/// Cycle 52: the cache key used to mix the BLAKE3 of the whole worker binary.
/// That binary links the entire `victory-metal` library, so an unrelated
/// render or registry change produced a new key for every one of ~20,000
/// translations and the next boot re-translated all of them (Boot #153: 3,305
/// worker dispatches, 135.9 s; #154: 1,353, 109.5 s), which put a 30 s guest
/// frame over its watchdog. The worker's output depends on its own front end,
/// the converter bridge, the cache/reflection encoding, the pool protocol, the
/// ABI structs and the locked dependency set; those bytes are the identity.
const TRANSLATION_SOURCES: [&[u8]; 6] = [
    include_bytes!("bin/victory-irconverter.rs"),
    include_bytes!("macos/irconverter.rs"),
    include_bytes!("macos/cache.rs"),
    include_bytes!("compiler_pool.rs"),
    include_bytes!("abi.rs"),
    include_bytes!("../../../Cargo.lock"),
];

/// Source-derived identity of the translation a worker built from this tree
/// performs, as lowercase hex.
///
/// A worker reports the same value through [`TRANSLATION_IDENTITY_ARG`]; the
/// host only uses it as the cache identity when the two agree, and otherwise
/// keeps hashing the worker binary.
pub fn translation_source_identity() -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"victory-metal/translation-sources/v1");
    for source in TRANSLATION_SOURCES {
        hasher.update(&(source.len() as u64).to_le_bytes());
        hasher.update(source);
    }
    hasher.finalize().to_hex().to_string()
}

/// Asks a worker binary for its translation identity, bounded to `timeout`.
fn worker_translation_identity(program: &Path, timeout: Duration) -> Option<String> {
    let mut child = Command::new(program)
        .arg(TRANSLATION_IDENTITY_ARG)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    let deadline = Instant::now() + timeout;
    loop {
        match child.try_wait() {
            Ok(Some(status)) if status.success() => break,
            Ok(Some(_)) | Err(_) => return None,
            Ok(None) if Instant::now() >= deadline => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
            Ok(None) => thread::sleep(Duration::from_millis(5)),
        }
    }
    let mut text = String::new();
    child.stdout.take()?.take(256).read_to_string(&mut text).ok()?;
    let text = text.trim();
    (text.len() == 64 && text.bytes().all(|byte| byte.is_ascii_hexdigit())).then(|| text.to_string())
}

/// The identity mixed into the cache key for the worker at `program`.
///
/// `src-<hex>` when the worker reports the same source identity as this host,
/// so a rebuild that does not touch translation keeps every cached entry;
/// otherwise the BLAKE3 of the worker binary (the pre-Cycle 52 identity), and
/// `None` when the binary cannot be read.
pub fn worker_cache_identity(program: &Path) -> Option<String> {
    let expected = translation_source_identity();
    if worker_translation_identity(program, Duration::from_secs(20)).as_deref()
        == Some(expected.as_str())
    {
        return Some(format!("src-{expected}"));
    }
    std::fs::read(program)
        .ok()
        .map(|bytes| blake3::hash(&bytes).to_hex().to_string())
}

#[cfg(unix)]
unsafe extern "C" {
    /// POSIX `kill(2)`; a negative pid targets a process group.
    fn kill(pid: i32, signal: i32) -> i32;
}

#[cfg(unix)]
const SIGKILL: i32 = 9;

const PROTOCOL_MAGIC_JOB: &str = "VMJOB";
const PROTOCOL_MAGIC_RESULT: &str = "VMRES";
const PROTOCOL_MAGIC_RESULT_V2: &str = "VMRES2";
const MAX_FRAME_HEADER_BYTES: usize = 4096;
/// Argument that selects the worker's persistent framed protocol.
const STDIO_ARG: &str = "--stdio";
/// Argument that names the x86_64 IRConverter library to the worker.
const CONVERTER_ARG: &str = "--converter";
/// Environment switch that makes a worker answer `VMRES2` (metallib plus
/// reflection) instead of the original metallib-only `VMRES`.
///
/// It is an environment variable rather than a request header or CLI flag so
/// an unchanged worker binary keeps working (it ignores the variable and
/// answers `VMRES`, which [`CompilerPool::compile`] still accepts), while the
/// request frame itself stays byte-for-byte identical.
const REFLECTION_FRAMES_ENV: &str = "VICTORY_IRCONVERTER_STDIO_REFLECTION";

/// Whether this build starts workers in persistent `--stdio` mode.
///
/// It is always true: the pool no longer has a one-shot fallback, so a worker
/// that does not understand `--stdio` fails explicitly instead of being driven
/// once per job. Tests use this to assert the transport.
pub const fn pool_stdio_enabled() -> bool {
    true
}

/// Converter library passed to every `--stdio` worker.
///
/// Resolved the same way the launcher does, in this order: the
/// `VICTORY_METAL_IRCONVERTER` file itself, then
/// `D3DMETAL_RES/libmetalirconverter.dylib`. The pool resolves it once, at
/// construction, so every child of this pool is started with the same
/// explicit `--converter` and a later environment change cannot split the
/// worker set. `None` means nothing resolves; a pool that requires a
/// converter refuses the job instead of spawning a worker that can only exit
/// on a usage error.
fn converter_from_env() -> Option<PathBuf> {
    std::env::var_os("VICTORY_METAL_IRCONVERTER")
        .map(PathBuf::from)
        .filter(|path| path.is_file())
        .or_else(|| {
            std::env::var_os("D3DMETAL_RES")
                .map(|root| PathBuf::from(root).join("libmetalirconverter.dylib"))
                .filter(|path| path.is_file())
        })
}

/// Pool sizing, timeout and cache configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PoolConfig {
    /// Child processes to keep, clamped to `1..=8` by [`CompilerPool::new`].
    pub workers: usize,
    /// Jobs accepted but not yet completed before [`CompilerPool::compile`]
    /// blocks. Must be at least 1.
    pub queue_depth: usize,
    /// Per-job wall-clock timeout.
    pub job_timeout: Duration,
    /// Disk cache directory; `None` disables the cache.
    pub cache_dir: Option<PathBuf>,
    /// Converter/protocol version mixed into the cache key.
    pub converter_version: String,
}

impl Default for PoolConfig {
    fn default() -> Self {
        Self {
            workers: DEFAULT_WORKERS,
            queue_depth: DEFAULT_QUEUE_DEPTH,
            job_timeout: Duration::from_millis(DEFAULT_JOB_TIMEOUT_MS),
            cache_dir: default_cache_dir(),
            converter_version: POOL_CONVERTER_VERSION.to_string(),
        }
    }
}

impl PoolConfig {
    /// Reads the pool configuration from the documented environment
    /// variables, falling back to defaults for missing or invalid values.
    pub fn from_env() -> Self {
        let mut config = Self::default();
        if let Ok(raw) = std::env::var("VICTORY_SHADER_WORKERS") {
            config.workers = clamp_workers(Some(&raw));
        }
        if let Ok(raw) = std::env::var("VICTORY_SHADER_QUEUE_DEPTH") {
            config.queue_depth = parse_bounded(Some(&raw), DEFAULT_QUEUE_DEPTH, 1, 4096);
        }
        if let Ok(raw) = std::env::var("VICTORY_SHADER_JOB_TIMEOUT_MS") {
            let millis = parse_bounded(
                Some(&raw),
                DEFAULT_JOB_TIMEOUT_MS as usize,
                1,
                60 * 60 * 1000,
            );
            config.job_timeout =
                Duration::from_millis(u64::try_from(millis).unwrap_or(DEFAULT_JOB_TIMEOUT_MS));
        }
        config
    }
}

/// Clamps `VICTORY_SHADER_WORKERS` to `1..=8`, defaulting on invalid input.
pub fn clamp_workers(raw: Option<&str>) -> usize {
    parse_bounded(raw, DEFAULT_WORKERS, 1, MAX_WORKERS)
}

fn parse_bounded(raw: Option<&str>, default: usize, min: usize, max: usize) -> usize {
    raw.and_then(|text| text.trim().parse::<usize>().ok())
        .map(|value| value.clamp(min, max))
        .unwrap_or(default)
}

/// Default disk cache directory for the persistent compiler pool.
pub fn default_cache_dir() -> Option<PathBuf> {
    std::env::var_os("VICTORY_METAL_METALLIB_CACHE_DIR")
        .or_else(|| std::env::var_os("VICTORY_METAL_SHADER_CACHE"))
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("HOME")
                .map(|home| PathBuf::from(home).join("Library/Caches/victory-metal/metallib-v1"))
        })
        .or_else(|| Some(std::env::temp_dir().join("victory-metal-metallib-v1")))
}

/// One translation request handed to [`CompilerPool::compile`].
///
/// `id` is the caller's job id. It is echoed in the wire frame and validated on
/// the response, so a result is never attributed to another caller's id.
#[derive(Debug, Clone, Copy)]
pub struct CompileJob<'a> {
    /// Caller-chosen job id, echoed and validated by the worker protocol.
    pub id: u64,
    /// Shader stage reported by the converter (`8` is compute).
    pub stage: u32,
    /// Entry point named in the DXIL module.
    pub entry: &'a str,
    /// Raw DXIL bytes.
    pub dxil: &'a [u8],
}

/// One translated job with the converter's reflection JSON.
///
/// The metallib is what the host opens; the reflection is the
/// `IRShaderReflectionCopyJSONString` document the guest turns into the
/// per-stage `PipelineAbi` (`TopLevelArgumentBuffer`, `UsedResources`, stage
/// and entry point). It is never fabricated from the metallib.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompiledShader {
    /// Serialized metallib bytes.
    pub metallib: Vec<u8>,
    /// Converter reflection JSON; non-empty for a successful translation.
    pub reflection: Vec<u8>,
    /// Which translation path answered this job.
    pub translation: TranslationPath,
}

/// Which path produced a translated shader.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TranslationPath {
    /// The x86_64 `libmetalirconverter.dylib` worker (the primary path).
    Legacy,
    /// The `metal-shaderconverter` fallback, after the legacy path failed.
    Msc,
    /// A previously stored result; the path that first produced it is not
    /// re-run on a warm hit.
    Cache,
}

impl std::fmt::Display for TranslationPath {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Legacy => "legacy",
            Self::Msc => "msc",
            Self::Cache => "cache",
        })
    }
}

/// Last job's translation outcome, bounded and path-scrubbed.
///
/// `legacy_failure` is present when the primary path failed and the fallback
/// was attempted. `msc_failure` is present when that attempt also failed, so
/// telemetry can report both reasons instead of only the first one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TranslationReport {
    /// Caller job id.
    pub job_id: u64,
    /// Declared shader stage (`1` vertex, `2` pixel, `5` mesh, `6` object,
    /// `8` compute).
    pub stage: u32,
    /// Path that answered (or the path whose failure was reported).
    pub path: TranslationPath,
    /// Bounded legacy failure reason, when the fallback ran.
    pub legacy_failure: Option<String>,
    /// Bounded MSC failure reason, when the fallback also failed.
    pub msc_failure: Option<String>,
}

/// Pool statistics snapshot.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PoolStats {
    /// Total [`CompilerPool::compile`] calls.
    pub jobs: u64,
    /// Jobs answered from the disk cache.
    pub cache_hits: u64,
    /// Jobs that had to run in a worker.
    pub cache_misses: u64,
    /// Worker processes started (a restarted worker counts again).
    pub worker_starts: u64,
    /// Workers reaped after a crash, timeout or protocol desync.
    ///
    /// A conversion the supervisor reports as failed (`VMRES2` with a nonzero
    /// status) is not a restart: the supervisor stayed in step and serves the
    /// next job.
    pub worker_restarts: u64,
    /// Jobs that completed successfully, including cache hits.
    pub completed: u64,
    /// Jobs that returned an error.
    pub errors: u64,
    /// Callers currently dispatched to or waiting for a worker.
    pub in_flight: usize,
    /// Jobs actually run inside a worker (cache hits excluded).
    pub worker_jobs: u64,
    /// Sum of worker job wall times, including the first job's process start.
    pub worker_job_micros_total: u64,
    /// Longest single worker job wall time.
    pub worker_job_micros_max: u64,
    /// Jobs answered successfully by the legacy x86_64 converter worker.
    pub legacy_translations: u64,
    /// MSC invocations actually spawned (successful or not).
    pub msc_attempts: u64,
    /// Jobs answered successfully by the MSC fallback.
    pub msc_translations: u64,
    /// MSC fallbacks that ran and failed.
    pub msc_failures: u64,
    /// Legacy failures whose fallback could not run because no usable MSC
    /// executable resolved.
    pub msc_unavailable: u64,
    /// Disk-cache probes whose `.vce` entry was absent.
    pub disk_entry_missing: u64,
    /// Disk-cache probes whose `.vce` entry existed but failed validation.
    pub disk_entry_invalid: u64,
    /// Disk-cache probes whose `.vce` entry was stored for another key digest.
    pub disk_entry_key_mismatch: u64,
    /// Warm entries whose reflection sidecar was absent (never counted as a
    /// served ABI).
    pub disk_reflection_missing: u64,
    /// Warm entries whose reflection sidecar existed but did not validate
    /// against the metallib.
    pub disk_reflection_invalid: u64,
    /// In-process memo answers that avoided both a disk read and a worker.
    pub memo_hits: u64,
    /// Memo probes that had no usable entry and fell through to disk/worker.
    pub memo_misses: u64,
    /// Memo entries dropped to stay inside the memo's byte/entry bound.
    pub memo_evictions: u64,
}

/// Per-worker lifetime counters and wall-time instrumentation.
///
/// `first_job_micros` includes process start and the Rosetta/dylib warm-up;
/// `subsequent_job_micros_total / subsequent_jobs` is the steady-state cost.
/// A persistent `--stdio` worker should show a first job far slower than the
/// average of the rest, which is the amortisation the pool exists for.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WorkerTiming {
    /// Jobs answered by this worker slot (across respawns).
    pub jobs: u64,
    /// Wall time of the first job after the slot's first spawn.
    pub first_job_micros: u64,
    /// Jobs after the first one.
    pub subsequent_jobs: u64,
    /// Sum of wall times for the jobs after the first one.
    pub subsequent_job_micros_total: u64,
}

impl WorkerTiming {
    /// Average wall time of jobs after the first, when there is one.
    pub fn subsequent_avg_micros(&self) -> Option<u64> {
        (self.subsequent_jobs > 0).then(|| self.subsequent_job_micros_total / self.subsequent_jobs)
    }
}

/// Upper bound on memoized translated shaders (entries).
///
/// Cycle 48 measured 15,960 disk-cache hits and 2,232 worker translations in
/// one boot over a translation working set whose mean entry is 44,475 bytes.
/// 4,096 entries covers the hot repeat set (the `compile_with_reflection` path
/// re-registers the same content many times) without pinning an unbounded
/// process image; the byte bound below is the real limiter for large entries.
pub const MEMO_MAX_ENTRIES: usize = 4096;

/// Upper bound on memoized bytes (192 MiB).
///
/// 4,096 entries at the measured 44,475-byte mean is about 178 MiB, so this
/// byte bound lets the entry cap bind for typical shaders while still refusing
/// a working set of unusually large metallibs. Exceeding either bound evicts
/// the least-recently-used entry.
pub const MEMO_MAX_BYTES: usize = 192 * 1024 * 1024;

/// Why a disk-cache probe did not serve a translated shader.
///
/// [`PoolStats`] counts each variant, so a boot can prove whether misses are
/// evicted entries, corrupt entries or missing/invalid reflection sidecars
/// instead of guessing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CacheProbeStatus {
    /// A validated entry (and, for the reflection path, its sidecar) answered.
    Hit,
    /// No `.vce` file for the content key.
    EntryMissing,
    /// The `.vce` file exists but fails validation.
    EntryInvalid,
    /// The `.vce` file belongs to another key digest.
    EntryKeyMismatch,
    /// The entry is valid but its reflection sidecar is absent.
    ReflectionMissing,
    /// The entry is valid but its reflection sidecar does not match it.
    ReflectionInvalid,
}

/// One memoized translation: the metallib and the converter reflection JSON.
struct MemoEntry {
    metallib: Vec<u8>,
    reflection: Vec<u8>,
    generation: u64,
    bytes: usize,
}

#[derive(Default)]
struct MemoInner {
    entries: HashMap<[u8; 32], MemoEntry>,
    /// Insertion access order, oldest generation first, for O(log n) eviction.
    order: BTreeMap<u64, [u8; 32]>,
    bytes: usize,
    next_generation: u64,
}

/// Bounded in-process memo of translated shaders, keyed by the disk cache's
/// content digest.
///
/// A repeat registration inside one boot must not read disk or wake a worker.
/// The memo is keyed by the same [`crate::macos::cache::TranslationKey`] digest
/// the `.vce` entry uses, holds `(metallib, reflection)`, and is bounded by
/// [`MEMO_MAX_ENTRIES`] and [`MEMO_MAX_BYTES`]. It is per-process only: a fresh
/// boot starts empty and warms from the disk cache.
struct ShaderMemo {
    inner: Mutex<MemoInner>,
    max_entries: usize,
    max_bytes: usize,
}

impl ShaderMemo {
    fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            inner: Mutex::new(MemoInner::default()),
            max_entries: max_entries.max(1),
            max_bytes: max_bytes.max(1),
        }
    }

    /// Returns a clone of a memoized shader and marks it most-recently-used.
    fn get(&self, key: &[u8; 32]) -> Option<(Vec<u8>, Vec<u8>)> {
        let mut inner = self.inner.lock().ok()?;
        let generation = inner.entries.get(key)?.generation;
        inner.order.remove(&generation);
        let next = inner.next_generation;
        inner.next_generation = inner.next_generation.wrapping_add(1);
        if let Some(entry) = inner.entries.get_mut(key) {
            entry.generation = next;
        }
        inner.order.insert(next, *key);
        let entry = inner.entries.get(key)?;
        Some((entry.metallib.clone(), entry.reflection.clone()))
    }

    /// Inserts a translated shader, evicting least-recently-used entries to stay
    /// inside the bounds. Returns the number of entries evicted.
    fn insert(&self, key: [u8; 32], metallib: &[u8], reflection: &[u8]) -> u64 {
        let bytes = metallib.len() + reflection.len() + std::mem::size_of::<MemoEntry>();
        let Ok(mut inner) = self.inner.lock() else {
            return 0;
        };
        if let Some(old) = inner.entries.remove(&key) {
            inner.order.remove(&old.generation);
            inner.bytes = inner.bytes.saturating_sub(old.bytes);
        }
        let generation = inner.next_generation;
        inner.next_generation = inner.next_generation.wrapping_add(1);
        inner.entries.insert(
            key,
            MemoEntry {
                metallib: metallib.to_vec(),
                reflection: reflection.to_vec(),
                generation,
                bytes,
            },
        );
        inner.order.insert(generation, key);
        inner.bytes = inner.bytes.saturating_add(bytes);
        let mut evicted = 0u64;
        while (inner.bytes > self.max_bytes || inner.entries.len() > self.max_entries)
            && inner.entries.len() > 1
        {
            let Some((&generation, &victim)) = inner.order.iter().next() else {
                break;
            };
            inner.order.remove(&generation);
            if let Some(entry) = inner.entries.remove(&victim) {
                inner.bytes = inner.bytes.saturating_sub(entry.bytes);
                evicted = evicted.saturating_add(1);
            }
        }
        evicted
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.inner.lock().map(|inner| inner.entries.len()).unwrap_or(0)
    }
}

/// How a worker process ended, as observed by reaping it.
///
/// A `--stdio` supervisor that survives a failed conversion answers a complete
/// nonzero frame and is *not* reaped; this type describes the cases where the
/// pool lost the process (crash, killed on timeout, protocol desync). On Unix
/// a signal is distinguished from an exit code so the diagnostic can say
/// `signal 11 (SIGSEGV)` rather than inventing a status.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkerExit {
    /// Normal exit with this code.
    Code(i32),
    /// Killed by this Unix signal number.
    Signal(i32),
    /// The pool could not collect a status (the child was already reaped).
    Unknown,
}

impl WorkerExit {
    fn from_status(status: ExitStatus) -> Self {
        #[cfg(unix)]
        {
            use std::os::unix::process::ExitStatusExt;
            if let Some(signal) = status.signal() {
                return Self::Signal(signal);
            }
        }
        match status.code() {
            Some(code) => Self::Code(code),
            None => Self::Unknown,
        }
    }
}

impl std::fmt::Display for WorkerExit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Code(code) => write!(f, "exit code {code}"),
            Self::Signal(signal) => match signal_name(*signal) {
                Some(name) => write!(f, "signal {signal} ({name})"),
                None => write!(f, "signal {signal}"),
            },
            Self::Unknown => f.write_str("unknown exit status"),
        }
    }
}

/// Names the signals a converter process most often dies from.
fn signal_name(signal: i32) -> Option<&'static str> {
    match signal {
        1 => Some("SIGHUP"),
        2 => Some("SIGINT"),
        3 => Some("SIGQUIT"),
        4 => Some("SIGILL"),
        5 => Some("SIGTRAP"),
        6 => Some("SIGABRT"),
        8 => Some("SIGFPE"),
        9 => Some("SIGKILL"),
        10 => Some("SIGBUS"),
        11 => Some("SIGSEGV"),
        12 => Some("SIGSYS"),
        13 => Some("SIGPIPE"),
        14 => Some("SIGALRM"),
        15 => Some("SIGTERM"),
        _ => None,
    }
}

/// Everything the pool knows about a worker it lost.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkerDeath {
    /// Exit code, signal or unknown status.
    pub exit: WorkerExit,
    /// Bounded, escaped stderr tail; empty when nothing was captured.
    pub stderr: String,
}

impl std::fmt::Display for WorkerDeath {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.exit)?;
        if !self.stderr.is_empty() {
            write!(f, "; worker stderr: {}", self.stderr)?;
        }
        Ok(())
    }
}

/// Explicit pool failure. Every variant is terminal for the affected job only.
#[derive(Debug, thiserror::Error)]
pub enum PoolError {
    /// No worker program was configured and the cache missed.
    #[error("shader pool has no worker program configured")]
    NoWorkerProgram,
    /// The job itself is outside the accepted bounds.
    #[error("invalid shader job: {0}")]
    InvalidJob(&'static str),
    /// The worker process could not be started.
    #[error("failed to spawn shader worker {program}: {source}")]
    Spawn {
        /// Program that failed to spawn.
        program: PathBuf,
        /// Underlying spawn error.
        source: std::io::Error,
    },
    /// Writing the request frame failed.
    #[error("failed to send job {job_id} to the shader worker: {source}")]
    WorkerWrite {
        /// Job whose frame failed.
        job_id: u64,
        /// Underlying IO error.
        source: std::io::Error,
    },
    /// Reading the response frame failed.
    #[error("failed to read the shader worker response for job {job_id}: {source}")]
    WorkerRead {
        /// Job whose response failed.
        job_id: u64,
        /// Underlying IO error.
        source: std::io::Error,
    },
    /// The worker closed stdout before answering, including a crash.
    #[error("shader worker exited before answering job {job_id}: {death}")]
    WorkerExited {
        /// Job that lost its worker.
        job_id: u64,
        /// Exit code or signal plus the captured stderr tail.
        death: WorkerDeath,
    },
    /// The response sequence number did not match the dispatched request.
    #[error("shader worker answered sequence {expected} as sequence {got}")]
    SequenceMismatch {
        /// Sequence sent with the request.
        expected: u64,
        /// Sequence echoed by the worker.
        got: u64,
    },
    /// The response caller id did not match the request id.
    #[error("shader worker answered job {expected} as job {got}")]
    IdMismatch {
        /// Id sent with the request.
        expected: u64,
        /// Id echoed by the worker.
        got: u64,
    },
    /// The worker reported a failed translation.
    #[error("shader worker failed job {job_id} with status {status}: {message}")]
    WorkerFailed {
        /// Job that failed.
        job_id: u64,
        /// Worker status code.
        status: u32,
        /// Worker diagnostic.
        message: String,
    },
    /// The response frame did not follow protocol version 1.
    #[error("shader worker protocol error for job {job_id}: {detail}")]
    Protocol {
        /// Job whose response was malformed.
        job_id: u64,
        /// What was wrong.
        detail: String,
    },
    /// The caller's job exceeded the configured timeout; its worker was killed.
    #[error("shader job {job_id} timed out after {timeout_ms} ms")]
    Timeout {
        /// Job that timed out.
        job_id: u64,
        /// Configured timeout.
        timeout_ms: u64,
    },
    /// The pool has shut down (its worker queues are closed).
    #[error("shader pool is closed")]
    Closed,
}

impl PoolError {
    /// Whether this error is the pool's "no converter library" refusal.
    ///
    /// The refusal is a [`PoolError::Spawn`] whose source is
    /// [`NO_CONVERTER_LIBRARY`], so the error message names the missing input
    /// while the variant set every existing consumer matches stays unchanged.
    pub fn is_no_converter_library(&self) -> bool {
        matches!(
            self,
            PoolError::Spawn { source, .. }
                if source.kind() == std::io::ErrorKind::NotFound
                    && source.to_string().contains(NO_CONVERTER_LIBRARY)
        )
    }
}

/// One answer from a worker: the metallib and, for protocol version 2, the
/// reflection JSON.
struct WorkerReply {
    metallib: Vec<u8>,
    reflection: Option<Vec<u8>>,
}

struct JobFrame {
    seq: u64,
    id: u64,
    stage: u32,
    entry: String,
    dxil: Vec<u8>,
    reply: SyncSender<Result<WorkerReply, PoolError>>,
}

#[derive(Default)]
struct AtomicStats {
    jobs: AtomicU64,
    cache_hits: AtomicU64,
    cache_misses: AtomicU64,
    worker_starts: AtomicU64,
    worker_restarts: AtomicU64,
    completed: AtomicU64,
    errors: AtomicU64,
    in_flight: AtomicUsize,
    worker_jobs: AtomicU64,
    worker_job_micros_total: AtomicU64,
    worker_job_micros_max: AtomicU64,
    legacy_translations: AtomicU64,
    msc_attempts: AtomicU64,
    msc_translations: AtomicU64,
    msc_failures: AtomicU64,
    msc_unavailable: AtomicU64,
    disk_entry_missing: AtomicU64,
    disk_entry_invalid: AtomicU64,
    disk_entry_key_mismatch: AtomicU64,
    disk_reflection_missing: AtomicU64,
    disk_reflection_invalid: AtomicU64,
    memo_hits: AtomicU64,
    memo_misses: AtomicU64,
    memo_evictions: AtomicU64,
}

impl AtomicStats {
    /// Counts a disk-cache probe outcome, except a hit (the caller counts hits).
    fn record_cache_probe(&self, status: CacheProbeStatus) {
        let counter = match status {
            CacheProbeStatus::Hit => return,
            CacheProbeStatus::EntryMissing => &self.disk_entry_missing,
            CacheProbeStatus::EntryInvalid => &self.disk_entry_invalid,
            CacheProbeStatus::EntryKeyMismatch => &self.disk_entry_key_mismatch,
            CacheProbeStatus::ReflectionMissing => &self.disk_reflection_missing,
            CacheProbeStatus::ReflectionInvalid => &self.disk_reflection_invalid,
        };
        counter.fetch_add(1, Ordering::Relaxed);
    }
}

/// How this pool can reach the Metal Shader Converter fallback.
///
/// `Disabled` is used by tests and by targets without the macOS framework;
/// `Unavailable` records a named reason so a legacy failure can still explain
/// that the second path was absent. Only `Tool` can spawn a process.
enum MscBinding {
    /// No fallback configured; legacy behaviour is byte-for-byte unchanged.
    Disabled,
    /// A resolved `metal-shaderconverter` executable.
    #[cfg(target_os = "macos")]
    Tool(msc::MscTool),
    /// A fallback was expected but nothing usable resolved.
    Unavailable(String),
}

impl MscBinding {
    /// Whether a legacy failure should record a fallback attempt/absence.
    fn is_attemptable(&self) -> bool {
        !matches!(self, Self::Disabled)
    }

    /// Resolves the host's fallback once, at pool construction.
    ///
    /// A macOS host always records *why* MSC is unusable so a legacy failure
    /// can name both paths. Other targets have no `metal-shaderconverter`
    /// wrapper and stay legacy-only.
    fn from_environment() -> Self {
        #[cfg(target_os = "macos")]
        {
            match msc::MscTool::resolve() {
                Ok(tool) => Self::Tool(tool),
                Err(err) => Self::Unavailable(err.to_string()),
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            Self::Disabled
        }
    }
}

/// Bounded, lazily spawned worker pool with a content-hashed disk cache.
///
/// Clone-free and shareable across threads (`&self`); one dispatcher thread per
/// configured worker receives jobs through its own bounded queue, and the
/// worker process is spawned on that thread's first job. Dropping the pool
/// closes the queues, kills live children and joins the threads.
pub struct CompilerPool {
    config: PoolConfig,
    program: Option<PathBuf>,
    /// Converter library every child of this pool is started with, resolved
    /// once from the environment.
    converter: Option<PathBuf>,
    /// Second translation path, resolved once at construction.
    msc: MscBinding,
    /// Last job's path and bounded failure reasons, for telemetry.
    last_translation: Arc<Mutex<Option<TranslationReport>>>,
    cache: Option<cache_bridge::Slot>,
    /// In-process memo of translated shaders, keyed by the disk cache digest.
    memo: ShaderMemo,
    slots: Vec<Arc<WorkerSlot>>,
    senders: Vec<SyncSender<JobFrame>>,
    handles: Vec<JoinHandle<()>>,
    gate: Gate,
    stats: Arc<AtomicStats>,
    /// Bounded stderr of the last worker that failed a job.
    last_stderr: Arc<Mutex<Option<String>>>,
    next_worker: AtomicUsize,
    next_seq: AtomicU64,
}

impl CompilerPool {
    /// Builds a pool. `worker_program` is the child executable that speaks the
    /// documented frame protocol (normally the `victory-irconverter` binary);
    /// `None` leaves the pool cache-only.
    ///
    /// The MSC fallback is resolved from the environment once, here. A machine
    /// without `metal-shaderconverter` is a normal state: legacy failures keep
    /// their original error and record a named "MSC unavailable" reason in the
    /// diagnostic channel.
    pub fn new(config: PoolConfig, worker_program: Option<PathBuf>) -> Self {
        Self::build(
            config,
            worker_program,
            converter_from_env(),
            false,
            MscBinding::from_environment(),
        )
    }

    /// Builds a pool with an explicit MSC fallback decision.
    ///
    /// `Some(path)` names exactly the tool to use (stub or private install);
    /// `None` disables the fallback. Tests use this so they never depend on the
    /// host's installation or mutate process-global environment variables.
    #[cfg(target_os = "macos")]
    pub fn new_with_msc(
        config: PoolConfig,
        worker_program: Option<PathBuf>,
        msc_tool: Option<PathBuf>,
    ) -> Self {
        let msc = match msc_tool {
            Some(path) => match msc::MscTool::from_path(path) {
                Ok(tool) => MscBinding::Tool(tool),
                Err(err) => MscBinding::Unavailable(err.to_string()),
            },
            None => MscBinding::Disabled,
        };
        Self::build(config, worker_program, converter_from_env(), false, msc)
    }

    /// Builds the pool, resolving the converter once and passing it on.
    fn build(
        config: PoolConfig,
        worker_program: Option<PathBuf>,
        converter: Option<PathBuf>,
        require_converter: bool,
        msc: MscBinding,
    ) -> Self {
        let workers = config.workers.clamp(1, MAX_WORKERS);
        let queue_depth = config.queue_depth.max(1);
        let stats = Arc::new(AtomicStats::default());
        let last_stderr = Arc::new(Mutex::new(None));
        let cache = config
            .cache_dir
            .as_deref()
            .and_then(cache_bridge::Slot::open);

        let mut slots = Vec::with_capacity(workers);
        let mut senders = Vec::with_capacity(workers);
        let mut handles = Vec::with_capacity(workers);
        for index in 0..workers {
            let slot = Arc::new(WorkerSlot::default());
            let (tx, rx) = mpsc::sync_channel(queue_depth);
            match worker_program.clone() {
                Some(program) => {
                    let thread_stats = stats.clone();
                    let thread_slot = Arc::clone(&slot);
                    let thread_converter = converter.clone();
                    let thread_stderr = Arc::clone(&last_stderr);
                    let name = format!("victory-shader-pool-{index}");
                    match thread::Builder::new().name(name).spawn(move || {
                        worker_loop(
                            program,
                            thread_converter,
                            require_converter,
                            thread_slot,
                            rx,
                            thread_stats,
                            thread_stderr,
                        );
                    }) {
                        Ok(handle) => {
                            slots.push(slot);
                            senders.push(tx);
                            handles.push(handle);
                        }
                        Err(err) => {
                            tracing::warn!(
                                error = %err,
                                worker = index,
                                "shader pool could not start a dispatcher thread"
                            );
                        }
                    }
                }
                None => {
                    // Cache-only pool: no dispatcher is needed.
                }
            }
        }

        Self {
            config: PoolConfig {
                workers,
                queue_depth,
                ..config
            },
            program: worker_program,
            converter,
            msc,
            last_translation: Arc::new(Mutex::new(None)),
            cache,
            memo: ShaderMemo::new(MEMO_MAX_ENTRIES, MEMO_MAX_BYTES),
            slots,
            senders,
            handles,
            gate: Gate::new(queue_depth),
            stats,
            last_stderr,
            next_worker: AtomicUsize::new(0),
            next_seq: AtomicU64::new(0),
        }
    }

    /// Configured worker count after clamping.
    pub fn workers(&self) -> usize {
        self.config.workers
    }

    /// Worker program, when one is configured.
    pub fn worker_program(&self) -> Option<&Path> {
        self.program.as_deref()
    }

    /// Converter library every child of this pool is started with, when one
    /// resolved at construction.
    pub fn converter(&self) -> Option<&Path> {
        self.converter.as_deref()
    }

    /// Resolved `metal-shaderconverter` fallback executable, when usable.
    pub fn msc_tool_path(&self) -> Option<&Path> {
        match &self.msc {
            #[cfg(target_os = "macos")]
            MscBinding::Tool(tool) => Some(tool.path()),
            _ => None,
        }
    }

    /// Last job's translation path and bounded failure reasons.
    ///
    /// A successful legacy job reports `Legacy` with no failures, a successful
    /// fallback reports `Msc` plus `legacy_failure`, and a fallback that also
    /// failed reports both reasons. The strings are already escaped, bounded
    /// and path-scrubbed, so they are safe for telemetry.
    pub fn last_translation(&self) -> Option<TranslationReport> {
        self.last_translation
            .lock()
            .ok()
            .and_then(|report| report.clone())
    }

    /// The bounded, escaped stderr of the last worker that failed a job.
    ///
    /// The text is at most [`MAX_WORKER_STDERR_BYTES`], has control characters
    /// replaced, and has absolute paths redacted to `<path>`: it is safe to put
    /// on one diagnostic line. A worker that exited before answering carries
    /// the same tail in [`PoolError::WorkerExited`]; a `--stdio` supervisor
    /// that answered a nonzero frame contributes its bounded reason (which
    /// already includes the conversion child's exit status and stderr tail).
    /// This accessor keeps the last one for telemetry and the host log.
    pub fn last_worker_stderr(&self) -> Option<String> {
        self.last_stderr.lock().ok().and_then(|text| text.clone())
    }

    /// [`CompilerPool::last_worker_stderr`] only when it is short enough for
    /// telemetry (at most [`MAX_WORKER_STDERR_TELEMETRY_CHARS`] characters).
    pub fn worker_stderr_for_telemetry(&self) -> Option<String> {
        telemetry_stderr(self.last_worker_stderr().as_deref())
    }

    /// Builds a pool from [`PoolConfig::from_env`], resolving the worker from
    /// `VICTORY_IRCONVERTER_WORKER` or the `victory-irconverter` sibling of
    /// the current executable. A pool with neither is cache-only.
    ///
    /// This is the host's pool: it requires the converter library, because
    /// every `--stdio` job needs one and a child spawned without it exits on a
    /// usage error before reading the job.
    pub fn from_env() -> Self {
        let program = std::env::var_os("VICTORY_IRCONVERTER_WORKER")
            .map(PathBuf::from)
            .filter(|path| path.is_file())
            .or_else(|| {
                let exe = std::env::current_exe().ok()?;
                let sibling = exe.parent()?.join("victory-irconverter");
                sibling.is_file().then_some(sibling)
            });
        let converter = converter_from_env();
        let msc = MscBinding::from_environment();
        let config = PoolConfig::from_env();
        #[cfg(target_os = "macos")]
        let config = {
            let mut config = config;
            if std::env::var_os("VICTORY_SHADER_WORKERS").is_none() {
                config.workers = std::thread::available_parallelism()
                    .map_or(DEFAULT_WORKERS, |cores| (cores.get() / 2).clamp(2, MAX_WORKERS));
            }
            config.converter_version.push_str(":atomic-reflection-1");
            let msc_path = match &msc {
                MscBinding::Tool(tool) => Some(tool.path()),
                _ => None,
            };
            config.converter_version.push(':');
            match program.as_deref() {
                Some(path) => match worker_cache_identity(path) {
                    Some(identity) => config.converter_version.push_str(&identity),
                    None => config.cache_dir = None,
                },
                None => config.converter_version.push_str("absent"),
            }
            for path in [converter.as_deref(), msc_path] {
                config.converter_version.push(':');
                match path {
                    Some(path) => match std::fs::read(path) {
                        Ok(bytes) => config.converter_version.push_str(&blake3::hash(&bytes).to_hex()),
                        Err(_) => config.cache_dir = None,
                    },
                    None => config.converter_version.push_str("absent"),
                }
            }
            eprintln!(
                "victory-metal-host: translation_cache_identity worker={}",
                if config.converter_version.contains(":src-") { "source" } else { "binary" }
            );
            config
        };
        Self::build(config, program, converter, true, msc)
    }

    /// Cache directory actually in use, when caching is enabled and openable.
    pub fn cache_dir(&self) -> Option<&Path> {
        self.cache.as_ref().map(|cache| cache.dir())
    }

    /// Current statistics snapshot.
    pub fn stats(&self) -> PoolStats {
        let load = |counter: &AtomicU64| counter.load(Ordering::Relaxed);
        PoolStats {
            jobs: load(&self.stats.jobs),
            cache_hits: load(&self.stats.cache_hits),
            cache_misses: load(&self.stats.cache_misses),
            worker_starts: load(&self.stats.worker_starts),
            worker_restarts: load(&self.stats.worker_restarts),
            completed: load(&self.stats.completed),
            errors: load(&self.stats.errors),
            in_flight: self.stats.in_flight.load(Ordering::Relaxed),
            worker_jobs: load(&self.stats.worker_jobs),
            worker_job_micros_total: load(&self.stats.worker_job_micros_total),
            worker_job_micros_max: load(&self.stats.worker_job_micros_max),
            legacy_translations: load(&self.stats.legacy_translations),
            msc_attempts: load(&self.stats.msc_attempts),
            msc_translations: load(&self.stats.msc_translations),
            msc_failures: load(&self.stats.msc_failures),
            msc_unavailable: load(&self.stats.msc_unavailable),
            disk_entry_missing: load(&self.stats.disk_entry_missing),
            disk_entry_invalid: load(&self.stats.disk_entry_invalid),
            disk_entry_key_mismatch: load(&self.stats.disk_entry_key_mismatch),
            disk_reflection_missing: load(&self.stats.disk_reflection_missing),
            disk_reflection_invalid: load(&self.stats.disk_reflection_invalid),
            memo_hits: load(&self.stats.memo_hits),
            memo_misses: load(&self.stats.memo_misses),
            memo_evictions: load(&self.stats.memo_evictions),
        }
    }

    /// Jobs answered by each worker slot, in slot order.
    ///
    /// A cache hit does not touch a worker, so the counts do not move on a warm
    /// run. The counts span respawns in the same slot.
    pub fn worker_job_counts(&self) -> Vec<u64> {
        self.slots
            .iter()
            .map(|slot| slot.jobs_served.load(Ordering::Relaxed))
            .collect()
    }

    /// Per-slot job counts and wall-time instrumentation.
    pub fn worker_timings(&self) -> Vec<WorkerTiming> {
        self.slots
            .iter()
            .map(|slot| WorkerTiming {
                jobs: slot.jobs_served.load(Ordering::Relaxed),
                first_job_micros: slot.first_job_micros.load(Ordering::Relaxed),
                subsequent_jobs: slot.subsequent_jobs.load(Ordering::Relaxed),
                subsequent_job_micros_total: slot
                    .subsequent_job_micros_total
                    .load(Ordering::Relaxed),
            })
            .collect()
    }

    /// Compiles one job, consulting the disk cache before any worker runs.
    ///
    /// The returned bytes are either the cached metallib or the worker's
    /// payload for exactly `job.id`. Concurrency is bounded by
    /// [`PoolConfig::queue_depth`]; callers beyond the bound block until a
    /// queued job completes.
    ///
    /// This is the metallib-only API. It still accepts a protocol version 1
    /// worker (`VMRES`), so a caller that needs no reflection keeps working
    /// against an older binary.
    pub fn compile(&self, job: &CompileJob<'_>) -> Result<Vec<u8>, PoolError> {
        self.validate(job)?;
        self.stats.jobs.fetch_add(1, Ordering::Relaxed);

        let cache_key = self
            .cache
            .as_ref()
            .map(|_| cache_bridge::Slot::key(job, &self.config.converter_version));
        if let (Some(cache), Some(key)) = (&self.cache, &cache_key) {
            if let Some(metallib) = cache.get(key) {
                self.stats.cache_hits.fetch_add(1, Ordering::Relaxed);
                self.stats.completed.fetch_add(1, Ordering::Relaxed);
                return Ok(metallib);
            }
            self.stats.cache_misses.fetch_add(1, Ordering::Relaxed);
        }

        let reply = match self.dispatch_translation(job) {
            Ok((reply, _path)) => reply,
            Err(err) => {
                self.stats.errors.fetch_add(1, Ordering::Relaxed);
                return Err(err);
            }
        };
        if let (Some(cache), Some(key)) = (&self.cache, &cache_key) {
            cache.put(key, job, &reply.metallib, &self.config.converter_version);
        }
        self.stats.completed.fetch_add(1, Ordering::Relaxed);
        Ok(reply.metallib)
    }

    /// Compiles one job and returns the converter reflection JSON with it.
    ///
    /// The reflection is required, not optional: a warm cache entry that has
    /// no reflection sidecar is a miss (the worker re-runs and fills it), and a
    /// worker that answers the metallib-only `VMRES` frame is an explicit
    /// [`PoolError::Protocol`] instead of a pipeline registered with an empty
    /// ABI. The cache key mixes [`POOL_REFLECTION_PRODUCER_VERSION`], so a
    /// metallib cached before the pool asked for reflection is a different
    /// entry and cannot be served here.
    pub fn compile_with_reflection(
        &self,
        job: &CompileJob<'_>,
    ) -> Result<CompiledShader, PoolError> {
        self.validate(job)?;
        self.stats.jobs.fetch_add(1, Ordering::Relaxed);

        let cache_key = self
            .cache
            .as_ref()
            .map(|_| {
                let _key = crate::pipeline_timing::Scope::new(
                    crate::pipeline_timing::Bucket::TranslateKey,
                );
                cache_bridge::Slot::key(job, &self.config.converter_version)
            });
        let memo_key = cache_key.as_ref().map(cache_bridge::Key::digest);

        // In-process memo before any disk or worker work: a repeated
        // registration of the same content must not touch either.
        if let Some(key) = memo_key {
            if let Some((metallib, reflection)) = self.memo.get(&key) {
                self.stats.memo_hits.fetch_add(1, Ordering::Relaxed);
                self.stats.cache_hits.fetch_add(1, Ordering::Relaxed);
                self.stats.completed.fetch_add(1, Ordering::Relaxed);
                return Ok(CompiledShader {
                    metallib,
                    reflection,
                    translation: TranslationPath::Cache,
                });
            }
            self.stats.memo_misses.fetch_add(1, Ordering::Relaxed);
        }

        if let (Some(cache), Some(key)) = (&self.cache, &cache_key) {
            let (hit, status) = {
                let _cache = crate::pipeline_timing::Scope::new(
                    crate::pipeline_timing::Bucket::TranslateCache,
                );
                cache.get_with_reflection_status(key)
            };
            self.stats.record_cache_probe(status);
            if let Some((metallib, reflection)) = hit {
                self.stats.cache_hits.fetch_add(1, Ordering::Relaxed);
                self.stats.completed.fetch_add(1, Ordering::Relaxed);
                if let Some(key) = memo_key {
                    self.stats
                        .memo_evictions
                        .fetch_add(self.memo.insert(key, &metallib, &reflection), Ordering::Relaxed);
                }
                return Ok(CompiledShader {
                    metallib,
                    reflection,
                    translation: TranslationPath::Cache,
                });
            }
            // A metallib without a reflection sidecar is stale for this call;
            // count a miss so the warm ratio never claims a served ABI.
            self.stats.cache_misses.fetch_add(1, Ordering::Relaxed);
        }

        let (reply, translation) = match {
            let _worker = crate::pipeline_timing::Scope::new(
                crate::pipeline_timing::Bucket::TranslateWorker,
            );
            self.dispatch_translation(job)
        } {
            Ok(answer) => answer,
            Err(err) => {
                self.stats.errors.fetch_add(1, Ordering::Relaxed);
                return Err(err);
            }
        };
        let Some(reflection) = reply.reflection else {
            self.stats.errors.fetch_add(1, Ordering::Relaxed);
            return Err(PoolError::Protocol {
                job_id: job.id,
                detail: format!(
                    "worker answered a metallib-only VMRES frame; reflection is required for a \
                     pipeline ABI (worker protocol {POOL_REFLECTION_PRODUCER_VERSION} expected)"
                ),
            });
        };
        if reflection.is_empty() {
            self.stats.errors.fetch_add(1, Ordering::Relaxed);
            return Err(PoolError::Protocol {
                job_id: job.id,
                detail: "worker answered an empty reflection".to_string(),
            });
        }
        if let (Some(cache), Some(key)) = (&self.cache, &cache_key) {
            cache.put(key, job, &reply.metallib, &self.config.converter_version);
            cache.put_reflection(key, &reply.metallib, &reflection);
        }
        if let Some(key) = memo_key {
            self.stats.memo_evictions.fetch_add(
                self.memo.insert(key, &reply.metallib, &reflection),
                Ordering::Relaxed,
            );
        }
        self.stats.completed.fetch_add(1, Ordering::Relaxed);
        Ok(CompiledShader {
            metallib: reply.metallib,
            reflection,
            translation,
        })
    }

    /// Runs the legacy dispatch and, only when it failed in a way a shader can
    /// cause (a nonzero worker status or a dead worker), retries through MSC.
    ///
    /// A working legacy path is never replaced: the first attempt must have
    /// failed before any MSC process exists. A fallback that also fails keeps
    /// the original [`PoolError`] variant for every existing consumer, while
    /// both bounded reasons are recorded in [`CompilerPool::last_translation`]
    /// and the diagnostic channel [`CompilerPool::last_worker_stderr`].
    fn dispatch_translation(
        &self,
        job: &CompileJob<'_>,
    ) -> Result<(WorkerReply, TranslationPath), PoolError> {
        match self.dispatch(job) {
            Ok(reply) => {
                self.stats
                    .legacy_translations
                    .fetch_add(1, Ordering::Relaxed);
                self.remember_translation(job, TranslationPath::Legacy, None, None);
                Ok((reply, TranslationPath::Legacy))
            }
            Err(err) if fallback_eligible(&err) && self.msc.is_attemptable() => {
                let legacy = bounded_legacy_failure(&err);
                match self.msc_translate(job) {
                    Ok(reply) => {
                        self.stats.msc_translations.fetch_add(1, Ordering::Relaxed);
                        self.remember_translation(
                            job,
                            TranslationPath::Msc,
                            Some(legacy.clone()),
                            None,
                        );
                        tracing::info!(
                            job_id = job.id,
                            stage = job.stage,
                            translation_path = "msc",
                            legacy_failure = %legacy,
                            "shader translated by the MSC fallback after the legacy path failed"
                        );
                        Ok((reply, TranslationPath::Msc))
                    }
                    Err(msc_failure) => {
                        self.stats.msc_failures.fetch_add(1, Ordering::Relaxed);
                        if let Some(full) =
                            full_legacy_reason(full_reason_requested(), &legacy)
                        {
                            tracing::warn!(
                                job_id = job.id,
                                stage = job.stage,
                                legacy_failure_full = %full,
                                "legacy shader translation failed: full path-scrubbed reason"
                            );
                        }
                        let combined = combined_fallback_reason(&legacy, &msc_failure);
                        record_worker_stderr(&self.last_stderr, &combined);
                        self.remember_translation(
                            job,
                            TranslationPath::Legacy,
                            Some(legacy),
                            Some(msc_failure.clone()),
                        );
                        tracing::warn!(
                            job_id = job.id,
                            stage = job.stage,
                            reason = %combined,
                            "legacy shader translation failed and the MSC fallback did not recover"
                        );
                        Err(err)
                    }
                }
            }
            Err(err) => {
                let legacy = bounded_legacy_failure(&err);
                if let Some(full) = full_legacy_reason(full_reason_requested(), &legacy) {
                    tracing::warn!(
                        job_id = job.id,
                        stage = job.stage,
                        legacy_failure_full = %full,
                        "legacy shader translation failed: full path-scrubbed reason"
                    );
                }
                Err(err)
            }
        }
    }

    /// Retries one job through the resolved MSC executable.
    ///
    /// The request is the same complete DXIL container, entry point and stage
    /// the legacy worker received; a returned metallib is always paired with
    /// the tool's non-empty reflection JSON.
    #[cfg(target_os = "macos")]
    fn msc_translate(&self, job: &CompileJob<'_>) -> Result<WorkerReply, String> {
        match &self.msc {
            MscBinding::Tool(tool) => {
                self.stats.msc_attempts.fetch_add(1, Ordering::Relaxed);
                let request = msc::MscRequest {
                    dxil: job.dxil,
                    entry: job.entry,
                    stage: job.stage,
                    timeout: self.config.job_timeout,
                };
                tool.convert(&request)
                    .map(|output| WorkerReply {
                        metallib: output.metallib,
                        reflection: Some(output.reflection),
                    })
                    .map_err(|err| err.to_string())
            }
            MscBinding::Unavailable(reason) => {
                self.stats.msc_unavailable.fetch_add(1, Ordering::Relaxed);
                Err(reason.clone())
            }
            MscBinding::Disabled => Err("MSC fallback is disabled".to_string()),
        }
    }

    #[cfg(not(target_os = "macos"))]
    fn msc_translate(&self, _job: &CompileJob<'_>) -> Result<WorkerReply, String> {
        self.stats.msc_unavailable.fetch_add(1, Ordering::Relaxed);
        Err("MSC unavailable: this target has no metal-shaderconverter fallback".to_string())
    }

    fn remember_translation(
        &self,
        job: &CompileJob<'_>,
        path: TranslationPath,
        legacy_failure: Option<String>,
        msc_failure: Option<String>,
    ) {
        let report = TranslationReport {
            job_id: job.id,
            stage: job.stage,
            path,
            legacy_failure: legacy_failure
                .as_deref()
                .map(|reason| escape_worker_stderr(reason.as_bytes(), false)),
            msc_failure: msc_failure
                .as_deref()
                .map(|reason| escape_worker_stderr(reason.as_bytes(), false)),
        };
        if let Ok(mut slot) = self.last_translation.lock() {
            *slot = Some(report);
        }
    }

    /// Sends one validated job to a worker and waits for its reply.
    ///
    /// Cache policy and stats live in the public entry points; this function
    /// only owns dispatch, the queue gate, cancellation and timeout.
    fn dispatch(&self, job: &CompileJob<'_>) -> Result<WorkerReply, PoolError> {
        if self.program.is_none() || self.senders.is_empty() {
            return Err(PoolError::NoWorkerProgram);
        }
        let Some(_gate) = self.gate.acquire() else {
            return Err(PoolError::Closed);
        };

        let index = self.pick_worker();
        let slot = self.slots[index].clone();
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        let seq = self.next_seq.fetch_add(1, Ordering::Relaxed);
        let frame = JobFrame {
            seq,
            id: job.id,
            stage: job.stage,
            entry: job.entry.to_string(),
            dxil: job.dxil.to_vec(),
            reply: reply_tx,
        };

        slot.in_flight.fetch_add(1, Ordering::Relaxed);
        self.stats.in_flight.fetch_add(1, Ordering::Relaxed);
        let sent = self.senders[index].send(frame);
        if sent.is_err() {
            slot.in_flight.fetch_sub(1, Ordering::Relaxed);
            self.stats.in_flight.fetch_sub(1, Ordering::Relaxed);
            return Err(PoolError::Closed);
        }

        let waited = reply_rx.recv_timeout(self.config.job_timeout);
        slot.in_flight.fetch_sub(1, Ordering::Relaxed);
        self.stats.in_flight.fetch_sub(1, Ordering::Relaxed);

        match waited {
            Ok(reply) => reply,
            Err(RecvTimeoutError::Timeout) => {
                slot.cancel(seq);
                Err(PoolError::Timeout {
                    job_id: job.id,
                    timeout_ms: self.config.job_timeout.as_millis() as u64,
                })
            }
            Err(RecvTimeoutError::Disconnected) => Err(PoolError::Closed),
        }
    }

    fn validate(&self, job: &CompileJob<'_>) -> Result<(), PoolError> {
        if job.entry.is_empty() {
            return Err(PoolError::InvalidJob("entry point is empty"));
        }
        if job.entry.len() > MAX_JOB_ENTRY_BYTES {
            return Err(PoolError::InvalidJob("entry point exceeds 256 bytes"));
        }
        if job.dxil.is_empty() {
            return Err(PoolError::InvalidJob("DXIL input is empty"));
        }
        if job.dxil.len() > MAX_JOB_DXIL_BYTES {
            return Err(PoolError::InvalidJob("DXIL input exceeds 16 MiB"));
        }
        Ok(())
    }

    fn pick_worker(&self) -> usize {
        let count = self.slots.len();
        let start = self.next_worker.fetch_add(1, Ordering::Relaxed) % count;
        let mut best = start;
        let mut best_load = usize::MAX;
        for offset in 0..count {
            let index = (start + offset) % count;
            let load = self.slots[index].in_flight.load(Ordering::Relaxed);
            if load < best_load {
                best = index;
                best_load = load;
            }
        }
        best
    }

    /// Emits one bounded cache-diagnostic line at shutdown, when any job ran.
    ///
    /// Cycle 48 needs the read-path counters to name *why* a warm boot missed.
    /// The host's JSON telemetry lives in `victory_metal_host.rs` (outside this
    /// task's write scope); this single structured line puts the same numbers in
    /// the boot log without a per-call log. Field names are stable so the next
    /// boot can be compared field by field.
    fn log_cache_diagnostics(&self) {
        let stats = self.stats();
        if stats.jobs == 0 {
            return;
        }
        tracing::info!(
            pool_jobs = stats.jobs,
            pool_cache_hits = stats.cache_hits,
            pool_cache_misses = stats.cache_misses,
            memo_hits = stats.memo_hits,
            memo_misses = stats.memo_misses,
            memo_evictions = stats.memo_evictions,
            disk_entry_missing = stats.disk_entry_missing,
            disk_entry_invalid = stats.disk_entry_invalid,
            disk_entry_key_mismatch = stats.disk_entry_key_mismatch,
            disk_reflection_missing = stats.disk_reflection_missing,
            disk_reflection_invalid = stats.disk_reflection_invalid,
            "shader pool cache diagnostics"
        );
    }
}

impl Drop for CompilerPool {
    fn drop(&mut self) {
        self.log_cache_diagnostics();
        // Closing the queues ends every dispatcher loop.
        self.senders.clear();
        // Kill any live child so a blocked read cannot outlive the pool.
        for slot in &self.slots {
            slot.reap();
        }
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

#[derive(Default)]
struct WorkerSlot {
    in_flight: AtomicUsize,
    jobs_served: AtomicU64,
    first_job_micros: AtomicU64,
    subsequent_jobs: AtomicU64,
    subsequent_job_micros_total: AtomicU64,
    child: Mutex<Option<Child>>,
    poisoned: Mutex<HashSet<u64>>,
}

impl WorkerSlot {
    /// Records one completed worker job. Only the slot's dispatcher thread
    /// calls this, so the first/rest split needs no compare-and-swap.
    fn record_job(&self, micros: u64) {
        if self.jobs_served.fetch_add(1, Ordering::Relaxed) == 0 {
            self.first_job_micros.store(micros, Ordering::Relaxed);
        } else {
            self.subsequent_jobs.fetch_add(1, Ordering::Relaxed);
            self.subsequent_job_micros_total
                .fetch_add(micros, Ordering::Relaxed);
        }
    }

    /// Marks `seq` as timed out and kills the worker so a blocked read
    /// returns and the dispatcher can respawn it.
    fn cancel(&self, seq: u64) {
        if let Ok(mut poisoned) = self.poisoned.lock() {
            poisoned.insert(seq);
        }
        self.reap();
    }

    /// Kills and reaps the worker, including descendants that inherited the
    /// worker's stdout pipe.
    fn reap(&self) {
        if let Ok(mut guard) = self.child.lock() {
            if let Some(mut child) = guard.take() {
                let _ = kill_worker(&mut child);
            }
        }
    }

    /// Kills and reaps the worker, returning how it ended.
    ///
    /// An already exited child is reaped as-is, so a worker that closed its
    /// stdout and then died reports its real exit code or signal. A child the
    /// pool has to kill (protocol desync, timeout) reports the kill.
    fn reap_status(&self) -> Option<ExitStatus> {
        let mut guard = self.child.lock().ok()?;
        let mut child = guard.take()?;
        kill_worker(&mut child)
    }
}

/// Kills a worker and its process group, then reaps it and reports its status.
///
/// Workers are started with `process_group(0)`, so a wrapper script's child
/// processes cannot keep the stdout pipe open after the direct child dies;
/// without the group kill a hung grandchild would make the pool's read block
/// past the job timeout. A worker that already exited keeps its own status
/// instead of being reported as `SIGKILL`.
fn kill_worker(child: &mut Child) -> Option<ExitStatus> {
    if let Ok(Some(status)) = child.try_wait() {
        return Some(status);
    }
    #[cfg(unix)]
    {
        if let Ok(pid) = i32::try_from(child.id()) {
            // SAFETY: `pid` is the live child's process id, and the child was
            // spawned into its own process group (`process_group(0)`), so the
            // negative pid names that group and SIGKILL has no Rust-side
            // preconditions. A failure (already-exited group) is ignored and
            // followed by the direct `kill`/`wait` below.
            unsafe {
                kill(-pid, SIGKILL);
            }
        }
    }
    let _ = child.kill();
    child.wait().ok()
}

/// Reads a worker's stderr into a bounded tail ring and sends the escaped
/// text back when the pipe closes.
///
/// The reader never blocks the worker: it drains the pipe for the whole child
/// lifetime and only keeps the last [`MAX_WORKER_STDERR_CAPTURE_BYTES`] bytes,
/// because the reason a worker died is at the end of its stderr. The receiver
/// carries the escaped tail once, at EOF; a caller that already reaped the
/// child gets it immediately, so the pool reaps before reading when the child
/// closed stdout.
fn spawn_stderr_reader(mut pipe: ChildStderr) -> Receiver<String> {
    let (tx, rx) = mpsc::channel();
    let spawned = thread::Builder::new()
        .name("victory-shader-stderr".to_string())
        .spawn(move || {
            let mut ring: Vec<u8> = Vec::new();
            let mut truncated = false;
            let mut chunk = [0u8; 1024];
            loop {
                match pipe.read(&mut chunk) {
                    Ok(0) | Err(_) => break,
                    Ok(read) => {
                        ring.extend_from_slice(&chunk[..read]);
                        if ring.len() > MAX_WORKER_STDERR_CAPTURE_BYTES {
                            let overflow = ring.len() - MAX_WORKER_STDERR_CAPTURE_BYTES;
                            ring.drain(..overflow);
                            truncated = true;
                        }
                    }
                }
            }
            let _ = tx.send(escape_worker_stderr(&ring, truncated));
        });
    if let Err(err) = spawned {
        // Without a reader the job still fails explicitly; it just has no
        // captured reason. Dropping the closure also disconnects `rx`.
        tracing::warn!(error = %err, "shader pool could not start a worker stderr reader");
    }
    rx
}

/// Escapes a bounded worker-stderr tail into one line of diagnostics.
///
/// Newlines and tabs become spaces, other control characters `?`, runs of
/// spaces collapse, and absolute paths are replaced with [`REDACTED_PATH`], so
/// the text can be recorded without a host path breaking a `key=value` line or
/// leaking into telemetry.
fn escape_worker_stderr(raw: &[u8], truncated: bool) -> String {
    let lossy = String::from_utf8_lossy(raw);
    let mut cleaned = String::with_capacity(lossy.len());
    let mut last_space = false;
    for ch in lossy.chars() {
        let mapped = match ch {
            '\n' | '\r' | '\t' => ' ',
            ch if ch.is_control() => '?',
            ch => ch,
        };
        if mapped == ' ' {
            if !last_space && !cleaned.is_empty() {
                cleaned.push(' ');
            }
            last_space = true;
        } else {
            cleaned.push(mapped);
            last_space = false;
        }
    }
    let escaped = redact_absolute_paths(cleaned.trim_end());
    let suffix = " [truncated]";
    let room = MAX_WORKER_STDERR_BYTES.saturating_sub(suffix.len());
    // Scrub first, then bound: a long path token must not spend the budget and
    // hide the class behind it. A named class is kept ahead of the tail.
    // Two bytes are reserved for the `…` the elision inserts: it is one
    // character but three bytes, and the pool bound is bytes.
    let char_budget = room.saturating_sub(2);
    let mut out = elide_reason_with_class(&escaped, char_budget / 4, char_budget);
    if truncated || out.len() < escaped.len() {
        out.push_str(suffix);
    }
    out
}

/// Replaces every absolute path token with [`REDACTED_PATH`].
///
/// Shared with the converter payload scrubber (`macos::irconverter`) so the
/// payload is path-scrubbed *before* it is bounded: a payload that begins with
/// a long converter temp path must never spend its character budget on that
/// path and lose the class that follows it.
pub(crate) fn redact_absolute_paths(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for (index, token) in text.split(' ').enumerate() {
        if index > 0 {
            out.push(' ');
        }
        out.push_str(&redact_token(token));
    }
    out
}

/// Redacts an absolute path at the start of a token or after a `key=` prefix.
///
/// The punctuation *around* a path is part of the line, not part of the path:
/// a converter reason commonly reads `... failed: /tmp/x.dxil; msc: ...`, and
/// dropping the `;` glued `msc:` onto the path token. The trimmed prefix and
/// suffix are re-attached so the structure of the diagnostic survives
/// redaction.
fn redact_token(token: &str) -> String {
    let (prefix, value) = match token.split_once('=') {
        Some((prefix, value)) if !prefix.is_empty() => (Some(prefix), value),
        _ => (None, token),
    };
    let trim = |ch: char| {
        matches!(
            ch,
            '\'' | '"' | '`' | ',' | ';' | ':' | '(' | ')' | '[' | ']' | '<' | '>' | '.'
        )
    };
    let core = value.trim_matches(trim);
    if is_absolute_path(core) {
        let open = value.len() - value.trim_start_matches(trim).len();
        let close = value.len() - value.trim_end_matches(trim).len();
        let lead = &value[..open];
        let trail = &value[value.len() - close..];
        match prefix {
            Some(prefix) => format!("{prefix}={lead}{REDACTED_PATH}{trail}"),
            None => format!("{lead}{REDACTED_PATH}{trail}"),
        }
    } else {
        token.to_string()
    }
}

/// Whether `token` names an absolute POSIX or Windows path.
fn is_absolute_path(token: &str) -> bool {
    if token.starts_with('/') || token.starts_with("~/") {
        return true;
    }
    let bytes = token.as_bytes();
    bytes.len() >= 3
        && bytes[0].is_ascii_alphabetic()
        && bytes[1] == b':'
        && matches!(bytes[2], b'\\' | b'/')
}

/// [`MAX_WORKER_STDERR_TELEMETRY_CHARS`]-bounded view of captured stderr.
fn telemetry_stderr(text: Option<&str>) -> Option<String> {
    text.filter(|text| {
        !text.is_empty() && text.chars().count() <= MAX_WORKER_STDERR_TELEMETRY_CHARS
    })
    .map(str::to_string)
}

/// Records the most recent worker stderr for [`CompilerPool::last_worker_stderr`].
fn record_worker_stderr(sink: &Mutex<Option<String>>, text: &str) {
    if text.is_empty() {
        return;
    }
    if let Ok(mut slot) = sink.lock() {
        *slot = Some(text.to_string());
    }
}

/// Whether a failed legacy dispatch may be retried through MSC.
///
/// Only failures caused by the shader/converter qualify: a nonzero worker
/// answer (`status nonzero`, including a conversion child that died by signal)
/// or a worker that died before answering. Environmental/protocol failures
/// (no converter library, timeout, wrong sequence, closed pool) are not shader
/// failures and must not start a second translator.
fn fallback_eligible(error: &PoolError) -> bool {
    matches!(
        error,
        PoolError::WorkerFailed { .. } | PoolError::WorkerExited { .. }
    )
}

/// One bounded legacy failure reason, path-scrubbed for telemetry.
fn bounded_legacy_failure(error: &PoolError) -> String {
    let raw = match error {
        PoolError::WorkerFailed {
            status, message, ..
        } => format!("status {status}: {message}"),
        PoolError::WorkerExited { death, .. } => format!("worker exited: {death}"),
        other => other.to_string(),
    };
    escape_worker_stderr(raw.as_bytes(), false)
}

/// Whether [`FULL_REASON_ENV`] asks for the untruncated legacy reason.
pub(crate) fn full_reason_requested() -> bool {
    std::env::var_os(FULL_REASON_ENV)
        .is_some_and(|value| !value.is_empty() && value != std::ffi::OsStr::new("0"))
}

/// The full, path-scrubbed legacy reason for live diagnosis, when opted in.
///
/// `None` unless the flag is enabled. The returned text is the legacy failure
/// without the [`combined_fallback_reason`] head/tail elision, still escaped
/// and bounded by [`MAX_WORKER_STDERR_BYTES`] (the same bound the pool applies
/// to worker stderr), and marked `[truncated]` only if that bound cut it.
fn full_legacy_reason(enabled: bool, legacy: &str) -> Option<String> {
    enabled.then(|| escape_worker_stderr(legacy.as_bytes(), false))
}

/// The whole path-scrubbed legacy failure for one pool error.
///
/// Unlike [`CompilerPool::worker_stderr_for_telemetry`] this is not shortened
/// for a one-line telemetry field: it is the live-diagnosis view (bounded by
/// [`MAX_WORKER_STDERR_BYTES`]) that names the converter's own symbols. Callers
/// that print it must gate it on [`full_reason_requested`], so a default run's
/// log stays byte-for-byte unchanged.
pub fn full_failure_reason(error: &PoolError) -> String {
    full_legacy_reason(true, &bounded_legacy_failure(error)).unwrap_or_default()
}

/// Characters the legacy half of [`combined_fallback_reason`] keeps verbatim
/// before eliding to its class.
///
/// The head names the category (`status 1: conversion failed:`) and the stage;
/// the class is appended after a generic `IRCompilerAllocCompileAndLink`
/// prefix (`IRError code 6`, `IR contains unsupported instruction: ...`). The
/// head is exactly the category so the class marker gets the rest of the
/// budget: Cycle 37's largest compute refusal class reached the boot as the
/// bare word `IRCom…` because the cut kept the category and dropped the class.
const LEGACY_HEAD_CHARS: usize = 32;

/// Characters the `msc:` half keeps before eliding.
const MSC_HEAD_CHARS: usize = 72;

/// Combines both path outcomes into one short telemetry line.
///
/// The result is bounded by [`MAX_WORKER_STDERR_TELEMETRY_CHARS`] characters,
/// which is what keeps it inside `host_translation_reason` and one log line:
/// [`CompilerPool::worker_stderr_for_telemetry`] drops anything longer, so an
/// over-long "more detailed" line would lose the reason entirely.
///
/// The legacy half is *not* head-truncated: its category is at the front and
/// its class at the back, so both ends are kept and only the middle is
/// elided. Each side is already escaped and path-scrubbed by its producer; the
/// join is escaped again so the whole line keeps the one-line, `<path>`
/// contract.
fn combined_fallback_reason(legacy: &str, msc: &str) -> String {
    // Scrub before bounding: a long converter temp path must not consume the
    // character budget and hide the class behind it.
    let legacy = escape_worker_stderr(legacy.as_bytes(), false);
    let msc = escape_worker_stderr(msc.as_bytes(), false);
    let msc = truncate_chars_head(&msc, MSC_HEAD_CHARS);
    let overhead = "legacy: ".len() + "; msc: ".len() + msc.chars().count();
    let budget = MAX_WORKER_STDERR_TELEMETRY_CHARS.saturating_sub(overhead);
    let head = LEGACY_HEAD_CHARS.min(budget.saturating_sub(2));
    let legacy = elide_reason_with_class(&legacy, head, budget);
    escape_worker_stderr(format!("legacy: {legacy}; msc: {msc}").as_bytes(), false)
}

/// Converter class markers, most specific first.
///
/// Apple's `IRError` payload names the refusal after a generic
/// `IRCompilerAllocCompileAndLink failed (IRError code N)` prefix, and the
/// consumer appends a driver-helper census after it. A head/tail cut keeps the
/// generic prefix and the census and drops the class in the middle; these
/// markers let the bound keep the class instead.
const REASON_CLASS_MARKERS: [&str; 6] = [
    "IR contains unsupported instruction",
    "UnsupportedInstruction",
    "Wave size is not supported",
    "Undefined:",
    "IRError code",
    "IRCompilerAllocCompileAndLink",
];

/// Backs a character cut up to the start of the word it would split.
///
/// A head cut at an arbitrary character can end in `wor…`, which reads like a
/// truncated class. The cut lands at the previous space instead; a head that
/// already ends at a space (or the whole text) is unchanged.
fn word_boundary(chars: &[char], at: usize) -> usize {
    if at == 0 || at >= chars.len() || chars[at] == ' ' || chars[at - 1] == ' ' {
        return at;
    }
    chars[..at].iter().rposition(|&ch| ch == ' ').unwrap_or(at)
}

/// Bounds `text` to at most `max` characters, keeping its head and a named
/// converter class when one is present.
///
/// The head is the categorical part (`status 1: conversion failed:`) and the
/// class is somewhere after it. When a class marker is present past the head,
/// the marker and its text replace the tail: a census or long prose appended
/// after the class may not push the class out of the line. Without a marker
/// this is exactly [`elide_reason_middle`]: keep both ends and elide the
/// middle.
pub fn elide_reason_with_class(text: &str, head: usize, max: usize) -> String {
    let chars: Vec<char> = text.chars().collect();
    if chars.len() <= max {
        return text.to_string();
    }
    let mut head = head.min(max.saturating_sub(2));
    head = word_boundary(chars.as_slice(), head);
    let mut class_at = None;
    for marker in REASON_CLASS_MARKERS {
        let Some(byte) = text.rfind(marker) else {
            continue;
        };
        // Prefer the latest occurrence of the most specific marker, but do not
        // require it to be past the nominal head: a reason that *starts* with
        // the class must keep the whole class rather than a head cut.
        class_at = Some(byte);
        break;
    }
    if let Some(mut at) = class_at {
        // Keep the numeric class in front of the prose when it is close: the
        // specific marker names the instruction, the `IRError code` names the
        // converter's own category. Starting at the generic text would lose
        // the instruction; starting only at the instruction would lose the
        // code, so start at the nearest preceding code when it fits.
        if let Some(code_byte) = text[..at].rfind("IRError code") {
            if text[code_byte..at].chars().count() <= 160 {
                at = code_byte;
            }
        }
        let at = text[..at].chars().count();
        // A class that starts inside the nominal head is not elided at all:
        // shorten the head to the class start so the whole word is readable.
        head = head.min(at);
        let room = max.saturating_sub(head + 1);
        let class: String = chars[at..].iter().take(room).collect();
        let class = class.trim_end();
        if !class.is_empty() {
            if head == 0 {
                return format!("{class}…");
            }
            let head: String = chars[..head].iter().collect();
            return format!("{}…{}", head.trim_end(), class);
        }
    }
    elide_reason_middle(text, head, max)
}

/// Truncates `text` to at most `max` bytes on a character boundary.
///
/// The elision helpers count characters; a line with `…` is wider in bytes
/// than in characters, and the worker/wire bounds are bytes. This keeps the
/// final payload inside the byte contract without splitting a code point.
pub fn clamp_reason_bytes(text: &str, max: usize) -> String {
    if text.len() <= max {
        return text.to_string();
    }
    let mut end = max;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    text[..end].to_string()
}

/// Bounds `text` to at most `max` characters, keeping its head and its tail.
///
/// The head is the categorical part (`status 1: conversion failed:`) and the
/// tail is the class the converter appended, so neither end may be dropped.
/// The middle is replaced by a single `…`; the cut lands on character
/// boundaries, never inside a code point.
fn elide_reason_middle(text: &str, head: usize, max: usize) -> String {
    let chars: Vec<char> = text.chars().collect();
    if chars.len() <= max {
        return text.to_string();
    }
    let head = head.min(max.saturating_sub(2));
    let head = word_boundary(&chars, head);
    let tail_len = max.saturating_sub(head + 1);
    let tail_start = chars.len() - tail_len;
    // Do not begin the tail in the middle of a word when the next space is
    // close: a class word must be readable, not `IRCom…`-style debris.
    let mut tail_start = tail_start;
    if tail_start > 0
        && tail_start < chars.len()
        && chars[tail_start - 1] != ' '
        && chars[tail_start] != ' '
    {
        if let Some(space) = chars[tail_start..]
            .iter()
            .take(16)
            .position(|&ch| ch == ' ')
        {
            tail_start += space + 1;
        }
    }
    let head: String = chars[..head].iter().collect();
    let tail: String = chars[tail_start..].iter().collect();
    format!("{}…{}", head.trim_end(), tail)
}

/// Keeps the first `max` bytes of `text` without splitting a character.
///
/// The `msc:` half is head-truncated: its category ("MSC unavailable", "the
/// tool answered no metallib") is at the front and it has no appended class.
fn truncate_chars_head(text: &str, max: usize) -> String {
    if text.len() <= max {
        return text.to_string();
    }
    let mut end = max;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}…", &text[..end])
}

/// Appends captured stderr to a worker-reported failure, when it fits.
///
/// A status-failure payload is already a diagnostic; the stderr tail is added
/// only when the payload is short, so one error message stays bounded.
fn attach_stderr(error: PoolError, stderr: String) -> PoolError {
    match error {
        PoolError::WorkerFailed {
            job_id,
            status,
            message,
        } if message.len() <= MAX_WORKER_STDERR_BYTES => {
            let message = if message.is_empty() {
                stderr
            } else {
                format!("{message}; worker stderr: {stderr}")
            };
            PoolError::WorkerFailed {
                job_id,
                status,
                message,
            }
        }
        other => other,
    }
}

struct ChildIo {
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    /// Escaped stderr, delivered once when the worker's pipe closes.
    stderr: Option<Receiver<String>>,
}

impl ChildIo {
    /// Waits briefly for the stderr reader to reach EOF.
    ///
    /// A worker that exited has already closed the pipe, so this returns at
    /// once; the timeout only covers a descendant that escaped the
    /// process-group kill and kept the pipe open.
    fn take_stderr(&mut self) -> Option<String> {
        let reader = self.stderr.take()?;
        match reader.recv_timeout(Duration::from_millis(250)) {
            Ok(text) if !text.is_empty() => Some(text),
            _ => None,
        }
    }

    fn run(&mut self, job: &JobFrame) -> Result<WorkerReply, PoolError> {
        let header = format!(
            "{PROTOCOL_MAGIC_JOB} {} {} {} {} {}\n",
            job.seq,
            job.id,
            job.stage,
            job.entry.len(),
            job.dxil.len()
        );
        self.stdin
            .write_all(header.as_bytes())
            .and_then(|()| self.stdin.write_all(job.entry.as_bytes()))
            .and_then(|()| self.stdin.write_all(&job.dxil))
            .and_then(|()| self.stdin.flush())
            .map_err(|source| PoolError::WorkerWrite {
                job_id: job.id,
                source,
            })?;

        let mut line = Vec::new();
        let read =
            self.stdout
                .read_until(b'\n', &mut line)
                .map_err(|source| PoolError::WorkerRead {
                    job_id: job.id,
                    source,
                })?;
        if read == 0 {
            // The supervisor is gone or closed its stdout. The worker loop
            // reaps it and fills in the exit code/signal and stderr tail, so
            // the reason is not lost behind a bare "exited" message.
            return Err(PoolError::WorkerExited {
                job_id: job.id,
                death: WorkerDeath {
                    exit: WorkerExit::Unknown,
                    stderr: String::new(),
                },
            });
        }
        if line.len() > MAX_FRAME_HEADER_BYTES {
            return Err(PoolError::Protocol {
                job_id: job.id,
                detail: "response header exceeds 4096 bytes".to_string(),
            });
        }

        let text = std::str::from_utf8(&line).map_err(|_| PoolError::Protocol {
            job_id: job.id,
            detail: "response header is not UTF-8".to_string(),
        })?;
        let mut fields = text.split_ascii_whitespace();
        let with_reflection = match fields.next() {
            Some(PROTOCOL_MAGIC_RESULT) => false,
            Some(PROTOCOL_MAGIC_RESULT_V2) => true,
            _ => {
                return Err(PoolError::Protocol {
                    job_id: job.id,
                    detail: format!(
                        "expected `{PROTOCOL_MAGIC_RESULT} <seq> <id> <status> <len>` or \
                         `{PROTOCOL_MAGIC_RESULT_V2} <seq> <id> <status> <metallib-len> \
                         <reflection-len>`"
                    ),
                });
            }
        };
        let seq = fields.next();
        let id = fields.next();
        let status = fields.next();
        let metallib_len = fields.next();
        let reflection_len = if with_reflection { fields.next() } else { None };
        if fields.next().is_some() {
            return Err(PoolError::Protocol {
                job_id: job.id,
                detail: "response header has trailing fields".to_string(),
            });
        }
        let got_seq: u64 =
            seq.and_then(|value| value.parse().ok())
                .ok_or_else(|| PoolError::Protocol {
                    job_id: job.id,
                    detail: "response sequence is not a decimal u64".to_string(),
                })?;
        if got_seq != job.seq {
            return Err(PoolError::SequenceMismatch {
                expected: job.seq,
                got: got_seq,
            });
        }
        let got_id: u64 =
            id.and_then(|value| value.parse().ok())
                .ok_or_else(|| PoolError::Protocol {
                    job_id: job.id,
                    detail: "response id is not a decimal u64".to_string(),
                })?;
        if got_id != job.id {
            return Err(PoolError::IdMismatch {
                expected: job.id,
                got: got_id,
            });
        }
        let status: u32 =
            status
                .and_then(|value| value.parse().ok())
                .ok_or_else(|| PoolError::Protocol {
                    job_id: job.id,
                    detail: "response status is not a decimal u32".to_string(),
                })?;
        let metallib_len: usize = metallib_len
            .and_then(|value| value.parse().ok())
            .ok_or_else(|| PoolError::Protocol {
                job_id: job.id,
                detail: "response metallib length is not a decimal usize".to_string(),
            })?;
        if metallib_len > MAX_RESULT_BYTES {
            return Err(PoolError::Protocol {
                job_id: job.id,
                detail: format!("response payload of {metallib_len} bytes exceeds 64 MiB"),
            });
        }
        let reflection_len: usize = if with_reflection {
            reflection_len
                .and_then(|value| value.parse().ok())
                .ok_or_else(|| PoolError::Protocol {
                    job_id: job.id,
                    detail: "response reflection length is not a decimal usize".to_string(),
                })?
        } else {
            0
        };
        if reflection_len > MAX_REFLECTION_OUTPUT_BYTES {
            return Err(PoolError::Protocol {
                job_id: job.id,
                detail: format!(
                    "response reflection of {reflection_len} bytes exceeds \
                     {MAX_REFLECTION_OUTPUT_BYTES}"
                ),
            });
        }
        if status != 0 && reflection_len != 0 {
            return Err(PoolError::Protocol {
                job_id: job.id,
                detail: "failed response carries a reflection payload".to_string(),
            });
        }

        let mut payload = vec![0u8; metallib_len];
        self.stdout
            .read_exact(&mut payload)
            .map_err(|source| PoolError::WorkerRead {
                job_id: job.id,
                source,
            })?;
        let mut reflection = if reflection_len == 0 {
            None
        } else {
            let mut bytes = vec![0u8; reflection_len];
            self.stdout
                .read_exact(&mut bytes)
                .map_err(|source| PoolError::WorkerRead {
                    job_id: job.id,
                    source,
                })?;
            Some(bytes)
        };
        if status == 0 {
            Ok(WorkerReply {
                metallib: payload,
                reflection: reflection.take(),
            })
        } else {
            Err(PoolError::WorkerFailed {
                job_id: job.id,
                status,
                message: String::from_utf8_lossy(&payload).into_owned(),
            })
        }
    }
}

/// Builds the exact command one worker child is started with.
///
/// The pool always asks for the persistent `--stdio` transport and names the
/// converter explicitly: `--stdio` without `--converter` is a usage error, and
/// such a child exits before reading a frame. `--converter` is omitted only for
/// a program the pool was built to drive without one (the protocol fixtures).
fn worker_command(program: &Path, converter: Option<&Path>) -> Command {
    let mut command = Command::new(program);
    if pool_stdio_enabled() {
        command.arg(STDIO_ARG);
    }
    if let Some(converter) = converter {
        command.arg(CONVERTER_ARG).arg(converter);
    }
    // Ask for the reflection frame; a worker that predates it ignores the
    // variable and answers `VMRES`, which `compile` still accepts.
    command.env(REFLECTION_FRAMES_ENV, "1");
    command
}

/// The named refusal for a pool that cannot give its worker a converter.
fn no_converter_library(program: &Path, converter: Option<&Path>) -> PoolError {
    let detail = match converter {
        Some(path) => format!(
            "{NO_CONVERTER_LIBRARY}: {} is not a regular file",
            path.display()
        ),
        None => NO_CONVERTER_LIBRARY.to_string(),
    };
    PoolError::Spawn {
        program: program.to_path_buf(),
        source: std::io::Error::new(std::io::ErrorKind::NotFound, detail),
    }
}

/// Cheap startup self-check: the worker program must be a runnable file.
///
/// This is a filesystem check only. It sends no probe frame and starts no GPU
/// work, so a broken installation is a named [`PoolError::Spawn`] before the
/// pool pays for a child process.
fn validate_worker_program(program: &Path) -> Result<(), PoolError> {
    let metadata = std::fs::metadata(program).map_err(|source| PoolError::Spawn {
        program: program.to_path_buf(),
        source,
    })?;
    if !metadata.is_file() {
        return Err(PoolError::Spawn {
            program: program.to_path_buf(),
            source: std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "worker program is not a regular file",
            ),
        });
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if metadata.permissions().mode() & 0o111 == 0 {
            return Err(PoolError::Spawn {
                program: program.to_path_buf(),
                source: std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    "worker program is not executable",
                ),
            });
        }
    }
    Ok(())
}

fn spawn_child(
    program: &Path,
    converter: Option<&Path>,
    require_converter: bool,
    slot: &WorkerSlot,
) -> Result<ChildIo, PoolError> {
    validate_worker_program(program)?;
    let converter = match converter {
        Some(path) if path.is_file() => Some(path),
        Some(path) => return Err(no_converter_library(program, Some(path))),
        None if require_converter => return Err(no_converter_library(program, None)),
        None => None,
    };
    let mut command = worker_command(program, converter);
    command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(unix)]
    command.process_group(0);
    let mut child = command.spawn().map_err(|source| PoolError::Spawn {
        program: program.to_path_buf(),
        source,
    })?;
    let stdin = child.stdin.take();
    let stdout = child.stdout.take();
    let stderr = child.stderr.take().map(spawn_stderr_reader);
    let (Some(stdin), Some(stdout)) = (stdin, stdout) else {
        let _ = child.kill();
        let _ = child.wait();
        return Err(PoolError::Spawn {
            program: program.to_path_buf(),
            source: std::io::Error::other("worker stdio pipes were not created"),
        });
    };
    if let Ok(mut guard) = slot.child.lock() {
        *guard = Some(child);
    }
    Ok(ChildIo {
        stdin,
        stdout: BufReader::new(stdout),
        stderr,
    })
}

fn worker_loop(
    program: PathBuf,
    converter: Option<PathBuf>,
    require_converter: bool,
    slot: Arc<WorkerSlot>,
    jobs: Receiver<JobFrame>,
    stats: Arc<AtomicStats>,
    last_stderr: Arc<Mutex<Option<String>>>,
) {
    let mut io: Option<ChildIo> = None;
    while let Ok(job) = jobs.recv() {
        let cancelled = slot
            .poisoned
            .lock()
            .map(|mut poisoned| poisoned.remove(&job.seq))
            .unwrap_or(false);
        if cancelled {
            // The caller already returned a timeout; dropping the reply closes
            // its channel and no work is wasted on this job.
            slot.reap();
            io = None;
            continue;
        }
        // The first job of a slot includes process start and Rosetta/dylib
        // warm-up; later jobs reuse the same `--stdio` child.
        let started = Instant::now();
        if io.is_none() {
            match spawn_child(&program, converter.as_deref(), require_converter, &slot) {
                Ok(child) => {
                    stats.worker_starts.fetch_add(1, Ordering::Relaxed);
                    io = Some(child);
                }
                Err(err) => {
                    let _ = job.reply.send(Err(err));
                }
            }
        }
        let Some(child) = io.as_mut() else {
            continue;
        };
        let outcome = child.run(&job);
        let micros = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
        slot.record_job(micros);
        stats.worker_jobs.fetch_add(1, Ordering::Relaxed);
        stats
            .worker_job_micros_total
            .fetch_add(micros, Ordering::Relaxed);
        stats
            .worker_job_micros_max
            .fetch_max(micros, Ordering::Relaxed);
        // A late cancellation may have raced with the reply; drop it so the
        // caller's id/sequence can be reused by a later job.
        if let Ok(mut poisoned) = slot.poisoned.lock() {
            poisoned.remove(&job.seq);
        }
        match outcome {
            Ok(reply) => {
                let _ = job.reply.send(Ok(reply));
            }
            // A complete nonzero answer is a *conversion* failure, not a dead
            // worker: the supervisor stayed in step on stdin and serves the
            // next job. Reaping it here is what made Boot #17 show one process
            // start per job.
            Err(err @ PoolError::WorkerFailed { .. }) => {
                // Carry the supervisor's bounded reason (which includes the
                // conversion child's signal/exit and stderr tail) into the
                // same diagnostic channel as captured worker stderr, so the
                // host's `host_translation_reason` can say why the stage
                // failed instead of only "converter rejected the shader".
                if let PoolError::WorkerFailed { message, .. } = &err {
                    let detail = escape_worker_stderr(message.as_bytes(), false);
                    if !detail.is_empty() {
                        record_worker_stderr(&last_stderr, &detail);
                        tracing::warn!(
                            job_id = job.id,
                            worker_reason = %detail,
                            "shader worker rejected a job with a bounded reason"
                        );
                    }
                }
                let _ = job.reply.send(Err(err));
            }
            Err(err) => {
                // The pipeline is unusable (EOF, IO error, protocol desync).
                // Reap first so the stderr reader sees EOF and the child's real
                // exit code or signal is collected instead of being reported as
                // SIGKILL; then take the bounded tail.
                let exit = slot.reap_status().map(WorkerExit::from_status);
                let stderr = child.take_stderr();
                io = None;
                stats.worker_restarts.fetch_add(1, Ordering::Relaxed);
                if let Some(text) = &stderr {
                    record_worker_stderr(&last_stderr, text);
                    tracing::warn!(
                        job_id = job.id,
                        exit = %exit.unwrap_or(WorkerExit::Unknown),
                        worker_stderr = %text,
                        "shader worker failed a job and wrote to stderr"
                    );
                }
                let err = match err {
                    PoolError::WorkerExited { job_id, .. } => PoolError::WorkerExited {
                        job_id,
                        death: WorkerDeath {
                            exit: exit.unwrap_or(WorkerExit::Unknown),
                            stderr: stderr.unwrap_or_default(),
                        },
                    },
                    other => attach_stderr(other, stderr.unwrap_or_default()),
                };
                let _ = job.reply.send(Err(err));
            }
        }
    }
    slot.reap();
}

struct Gate {
    state: Mutex<usize>,
    available: Condvar,
    capacity: usize,
}

impl Gate {
    fn new(capacity: usize) -> Self {
        Self {
            state: Mutex::new(0),
            available: Condvar::new(),
            capacity,
        }
    }

    fn acquire(&self) -> Option<GateGuard<'_>> {
        let mut pending = self.state.lock().ok()?;
        while *pending >= self.capacity {
            pending = self.available.wait(pending).ok()?;
        }
        *pending += 1;
        Some(GateGuard { gate: self })
    }
}

struct GateGuard<'a> {
    gate: &'a Gate,
}

impl Drop for GateGuard<'_> {
    fn drop(&mut self) {
        if let Ok(mut pending) = self.gate.state.lock() {
            *pending = pending.saturating_sub(1);
        }
        self.gate.available.notify_one();
    }
}

#[cfg(target_os = "macos")]
mod cache_bridge {
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::{CacheProbeStatus, CompileJob};
    use crate::macos::cache::{
        Cached, DiskCache, ReadStatus, ReflectionPayload, TranslationKey, TranslationOptions,
        DEFAULT_MAX_TOTAL_BYTES, REFLECTION_SIDECAR_SUFFIX,
    };

    /// Environment override for the disk-cache size bound, in bytes.
    const CACHE_BYTES_ENV: &str = "VICTORY_METAL_METALLIB_CACHE_BYTES";
    /// Environment override for the disk-cache size bound, in MiB.
    const CACHE_MIB_ENV: &str = "VICTORY_METAL_METALLIB_CACHE_MIB";

    static REFLECTION_TEMP_SEQUENCE: AtomicU64 = AtomicU64::new(0);

    /// Content-hashed disk cache handle.
    pub(super) struct Slot(DiskCache);

    /// Cache key for one job.
    pub(super) struct Key(TranslationKey);

    impl Key {
        /// Digest used for the `.vce` file name and the in-process memo key.
        pub(super) fn digest(&self) -> [u8; 32] {
            self.0.digest()
        }
    }

    /// Disk-cache bound from the host environment, defaulting to the cache
    /// module's `DEFAULT_MAX_TOTAL_BYTES`.
    ///
    /// Cycle 48 proved the 256 MiB default too small for the measured working
    /// set (a fixed ~2,200 entries re-translated every boot); Cycle 52 raised the
    /// default to 3 GiB and a host can still change it without a rebuild.
    fn max_total_bytes_from_env() -> u64 {
        for (name, scale) in [(CACHE_BYTES_ENV, 1u64), (CACHE_MIB_ENV, 1024 * 1024)] {
            let Some(raw) = std::env::var_os(name) else {
                continue;
            };
            let Some(text) = raw.to_str() else {
                continue;
            };
            if let Ok(value) = text.trim().parse::<u64>() {
                if value > 0 {
                    return value.saturating_mul(scale);
                }
            }
        }
        DEFAULT_MAX_TOTAL_BYTES
    }

    impl Slot {
        pub(super) fn open(dir: &Path) -> Option<Self> {
            match DiskCache::with_max_total_bytes(dir, max_total_bytes_from_env()) {
                Ok(cache) => Some(Self(cache)),
                Err(err) => {
                    tracing::warn!(
                        error = %err,
                        dir = %dir.display(),
                        "shader pool disk cache disabled: cannot create directory"
                    );
                    None
                }
            }
        }

        pub(super) fn dir(&self) -> &Path {
            self.0.dir()
        }

        /// Key over the job's DXIL, stage, entry point and pool version. The
        /// absent root layout uses the cache module's fixed domain value.
        pub(super) fn key(job: &CompileJob<'_>, version: &str) -> Key {
            Key(TranslationKey::new(
                job.dxil,
                None,
                job.entry,
                job.stage,
                version,
                &TranslationOptions::default(),
            ))
        }

        pub(super) fn get(&self, key: &Key) -> Option<Vec<u8>> {
            self.0.get(&key.0).map(|cached| cached.metallib)
        }

        /// Reads a warm entry that has both the metallib and its reflection and
        /// names why it failed when it did not.
        ///
        /// The reflection sidecar is checksummed together with the metallib
        /// digest. A missing, corrupt or mismatched sidecar is a cache miss and
        /// is reported separately from an evicted entry.
        pub(super) fn get_with_reflection_status(
            &self,
            key: &Key,
        ) -> (Option<(Vec<u8>, Vec<u8>)>, CacheProbeStatus) {
            let (cached, status) = self.0.probe(&key.0);
            let Some(cached) = cached else {
                let mapped = match status {
                    ReadStatus::EntryMissing => CacheProbeStatus::EntryMissing,
                    ReadStatus::EntryKeyMismatch => CacheProbeStatus::EntryKeyMismatch,
                    ReadStatus::EntryInvalid | ReadStatus::Hit => CacheProbeStatus::EntryInvalid,
                };
                return (None, mapped);
            };
            let (reflection, reflection_status) =
                self.get_reflection_status(key, &cached.metallib);
            match reflection {
                Some(reflection) => (
                    Some((cached.metallib, reflection)),
                    reflection_status,
                ),
                None => (None, reflection_status),
            }
        }

        fn reflection_path(&self, key: &Key) -> PathBuf {
            self.0.dir().join(format!(
                "{}{}",
                key.0.digest_hex(),
                REFLECTION_SIDECAR_SUFFIX
            ))
        }

        fn get_reflection_status(
            &self,
            key: &Key,
            metallib: &[u8],
        ) -> (Option<Vec<u8>>, CacheProbeStatus) {
            use std::io::Read;
            let Ok(file) = std::fs::File::open(self.reflection_path(key)) else {
                return (None, CacheProbeStatus::ReflectionMissing);
            };
            let mut bytes = Vec::new();
            if file
                .take(super::MAX_REFLECTION_OUTPUT_BYTES as u64 + 33)
                .read_to_end(&mut bytes)
                .is_err()
            {
                return (None, CacheProbeStatus::ReflectionInvalid);
            }
            if bytes.len() <= 32 || bytes.len() > super::MAX_REFLECTION_OUTPUT_BYTES + 32 {
                return (None, CacheProbeStatus::ReflectionInvalid);
            }
            let (digest, json) = bytes.split_at(32);
            if digest == Self::reflection_digest(metallib, json).as_bytes() {
                (Some(json.to_vec()), CacheProbeStatus::Hit)
            } else {
                (None, CacheProbeStatus::ReflectionInvalid)
            }
        }

        fn reflection_digest(metallib: &[u8], reflection: &[u8]) -> blake3::Hash {
            let mut hash = blake3::Hasher::new();
            hash.update(blake3::hash(metallib).as_bytes());
            hash.update(reflection);
            hash.finalize()
        }

        /// Stores a checksummed reflection document bound to its metallib.
        pub(super) fn put_reflection(&self, key: &Key, metallib: &[u8], reflection: &[u8]) {
            if reflection.is_empty() || reflection.len() > super::MAX_REFLECTION_OUTPUT_BYTES {
                return;
            }
            let path = self.reflection_path(key);
            let sequence = REFLECTION_TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed);
            let temporary = self.0.dir().join(format!(
                ".{}.{}.{}.reflection.tmp", key.0.digest_hex(), std::process::id(), sequence,
            ));
            let mut bytes = Self::reflection_digest(metallib, reflection).as_bytes().to_vec();
            bytes.extend_from_slice(reflection);
            let written = std::fs::write(&temporary, bytes)
                .and_then(|()| std::fs::rename(&temporary, &path));
            if let Err(err) = written {
                let _ = std::fs::remove_file(&temporary);
                tracing::warn!(error = %err, "shader pool could not store converter reflection");
            }
        }

        pub(super) fn put(&self, key: &Key, job: &CompileJob<'_>, metallib: &[u8], version: &str) {
            let reflection = ReflectionPayload::from_translation(
                metallib,
                job.stage,
                job.entry,
                job.dxil,
                None,
                version,
                &TranslationOptions::default(),
                &[],
            );
            let cached = Cached {
                metallib: metallib.to_vec(),
                reflection,
            };
            if let Err(err) = self.0.put(&key.0, &cached) {
                tracing::warn!(
                    error = %err,
                    entry = job.entry,
                    "shader pool could not store a cache entry"
                );
            }
        }
    }
}

#[cfg(not(target_os = "macos"))]
mod cache_bridge {
    use std::path::Path;

    use super::{CacheProbeStatus, CompileJob};

    /// Non-macOS builds have no DXIL disk cache; the pool stays worker-only.
    pub(super) struct Slot;

    /// Placeholder key for the disabled cache.
    pub(super) struct Key;

    impl Key {
        /// No disk digest on a target without the cache.
        pub(super) fn digest(&self) -> [u8; 32] {
            [0u8; 32]
        }
    }

    impl Slot {
        pub(super) fn open(_dir: &Path) -> Option<Self> {
            None
        }

        pub(super) fn dir(&self) -> &Path {
            Path::new("")
        }

        pub(super) fn key(_job: &CompileJob<'_>, _version: &str) -> Key {
            Key
        }

        pub(super) fn get(&self, _key: &Key) -> Option<Vec<u8>> {
            None
        }

        pub(super) fn get_with_reflection_status(
            &self,
            _key: &Key,
        ) -> (Option<(Vec<u8>, Vec<u8>)>, CacheProbeStatus) {
            (None, CacheProbeStatus::EntryMissing)
        }

        pub(super) fn put_reflection(&self, _key: &Key, _metallib: &[u8], _reflection: &[u8]) {}

        pub(super) fn put(
            &self,
            _key: &Key,
            _job: &CompileJob<'_>,
            _metallib: &[u8],
            _version: &str,
        ) {
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn translation_source_identity_is_stable_hex() {
        let first = translation_source_identity();
        assert_eq!(first.len(), 64);
        assert!(first.bytes().all(|byte| byte.is_ascii_hexdigit()));
        assert_eq!(first, translation_source_identity());
    }

    #[cfg(unix)]
    #[test]
    fn worker_without_identity_falls_back_to_its_binary_hash() {
        // `/bin/echo` answers the identity argument with text that is not a
        // 64-digit identity, so the host keys the cache by the binary itself.
        let program = Path::new("/bin/echo");
        let expected = blake3::hash(&std::fs::read(program).unwrap())
            .to_hex()
            .to_string();
        assert_eq!(worker_cache_identity(program).as_deref(), Some(expected.as_str()));
        assert_eq!(
            worker_cache_identity(Path::new("/nonexistent/victory-irconverter")),
            None
        );
    }

    #[cfg(unix)]
    #[test]
    fn worker_reporting_the_host_identity_is_keyed_by_sources() {
        let dir = std::env::temp_dir().join(format!("victory-identity-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let script = dir.join("worker.sh");
        std::fs::write(
            &script,
            format!(
                "#!/bin/sh\n[ \"$1\" = \"{TRANSLATION_IDENTITY_ARG}\" ] && echo {}\n",
                translation_source_identity()
            ),
        )
        .unwrap();
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
        let identity = worker_cache_identity(&script);
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(
            identity,
            Some(format!("src-{}", translation_source_identity()))
        );
    }

    #[test]
    fn workers_are_driven_in_persistent_stdio_mode() {
        assert!(pool_stdio_enabled());
    }

    #[test]
    fn memo_evicts_the_least_recently_used_entry_to_its_bound() {
        let memo = ShaderMemo::new(2, usize::MAX);
        assert_eq!(memo.insert([1; 32], b"metallib-1", b"reflection-1"), 0);
        assert_eq!(memo.insert([2; 32], b"metallib-2", b"reflection-2"), 0);
        assert_eq!(memo.len(), 2);
        // Use key 1 so key 2 becomes the least-recently-used entry.
        assert!(memo.get(&[1; 32]).is_some());
        assert_eq!(memo.insert([3; 32], b"metallib-3", b"reflection-3"), 1);
        assert_eq!(memo.len(), 2);
        assert!(memo.get(&[2; 32]).is_none(), "LRU entry must be evicted");
        assert!(memo.get(&[1; 32]).is_some());
        assert!(memo.get(&[3; 32]).is_some());
    }

    #[test]
    fn memo_respects_its_byte_bound_but_keeps_one_entry() {
        let memo = ShaderMemo::new(1024, 8);
        assert_eq!(memo.insert([9; 32], b"0123456789", b""), 0);
        assert!(
            memo.get(&[9; 32]).is_some(),
            "a single oversized entry must survive rather than empty the memo"
        );
    }

    #[test]
    fn fresh_pool_reports_zero_worker_jobs_and_no_timings() {
        // A program is configured so the slots exist; no job is submitted, so
        // no child is ever spawned.
        let pool = CompilerPool::new(PoolConfig::default(), Some(PathBuf::from("/bin/false")));
        assert_eq!(pool.worker_job_counts().len(), pool.workers());
        assert!(pool.worker_job_counts().iter().all(|&jobs| jobs == 0));
        assert!(
            pool.worker_timings()
                .iter()
                .all(|timing| *timing == WorkerTiming::default())
        );
        let stats = pool.stats();
        assert_eq!(stats.worker_jobs, 0);
        assert_eq!(stats.worker_job_micros_total, 0);
        assert_eq!(stats.worker_job_micros_max, 0);
    }

    #[test]
    fn worker_env_is_clamped_and_invalid_values_default() {
        assert_eq!(clamp_workers(Some("99")), 8);
        assert_eq!(clamp_workers(Some("0")), 1);
        assert_eq!(clamp_workers(Some("8")), 8);
        assert_eq!(clamp_workers(Some("3")), 3);
        assert_eq!(clamp_workers(Some("not-a-number")), DEFAULT_WORKERS);
        assert_eq!(clamp_workers(Some("")), DEFAULT_WORKERS);
        assert_eq!(clamp_workers(None), DEFAULT_WORKERS);
    }

    #[test]
    fn queue_depth_and_timeout_are_bounded() {
        assert_eq!(parse_bounded(Some("0"), DEFAULT_QUEUE_DEPTH, 1, 4096), 1);
        assert_eq!(
            parse_bounded(Some("999999"), DEFAULT_QUEUE_DEPTH, 1, 4096),
            4096
        );
        assert_eq!(
            parse_bounded(Some("nope"), DEFAULT_QUEUE_DEPTH, 1, 4096),
            DEFAULT_QUEUE_DEPTH
        );
    }

    #[test]
    fn empty_pool_without_workers_or_cache_is_an_explicit_error() {
        let pool = CompilerPool::new(
            PoolConfig {
                workers: 2,
                cache_dir: None,
                ..PoolConfig::default()
            },
            None,
        );
        let err = pool
            .compile(&CompileJob {
                id: 1,
                stage: 8,
                entry: "main",
                dxil: b"dxil",
            })
            .expect_err("no worker and no cache must fail");
        assert!(matches!(err, PoolError::NoWorkerProgram));
        assert_eq!(pool.stats().errors, 1);
        assert_eq!(pool.stats().jobs, 1);
    }

    #[test]
    fn job_validation_rejects_empty_and_oversized_inputs() {
        let pool = CompilerPool::new(PoolConfig::default(), None);
        let oversized = vec![0u8; MAX_JOB_DXIL_BYTES + 1];
        for (entry, dxil) in [
            ("", &b"dxil"[..]),
            ("main", &b""[..]),
            ("main", &oversized[..]),
        ] {
            let err = pool
                .compile(&CompileJob {
                    id: 7,
                    stage: 8,
                    entry,
                    dxil,
                })
                .expect_err("invalid job must be rejected");
            assert!(matches!(err, PoolError::InvalidJob(_)));
        }
        assert_eq!(pool.stats().jobs, 0, "rejected jobs are not counted");
    }

    /// The exact command a worker child is started with.
    #[test]
    fn worker_command_names_the_stdio_transport_and_the_converter() {
        let command = worker_command(
            Path::new("/opt/victory/victory-irconverter"),
            Some(Path::new("/share/libmetalirconverter.dylib")),
        );
        assert_eq!(
            command.get_program(),
            std::ffi::OsStr::new("/opt/victory/victory-irconverter")
        );
        let args: Vec<String> = command
            .get_args()
            .map(|arg| arg.to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            args,
            ["--stdio", "--converter", "/share/libmetalirconverter.dylib"],
            "every job needs an explicit converter; --stdio alone is a usage error"
        );
        assert_eq!(
            command
                .get_envs()
                .find(|(key, _)| *key == REFLECTION_FRAMES_ENV),
            Some((
                std::ffi::OsStr::new(REFLECTION_FRAMES_ENV),
                Some(std::ffi::OsStr::new("1"))
            ))
        );

        let command = worker_command(Path::new("/opt/victory/pool-fixture.sh"), None);
        let args: Vec<String> = command
            .get_args()
            .map(|arg| arg.to_string_lossy().into_owned())
            .collect();
        assert_eq!(args, ["--stdio"]);
    }

    /// A pool that must convert never spawns a worker without a converter.
    #[test]
    fn a_pool_without_a_converter_refuses_the_job_without_spawning() {
        let program = std::env::current_exe().expect("the test executable exists");
        let pool = CompilerPool::build(
            PoolConfig {
                workers: 1,
                queue_depth: 1,
                cache_dir: None,
                ..PoolConfig::default()
            },
            Some(program),
            None,
            true,
            MscBinding::Disabled,
        );
        let err = pool
            .compile(&CompileJob {
                id: 9,
                stage: 1,
                entry: "main",
                dxil: b"dxil",
            })
            .expect_err("a pool with no converter library must refuse");
        assert!(err.is_no_converter_library(), "unexpected error: {err:?}");
        assert!(
            err.to_string().contains(NO_CONVERTER_LIBRARY),
            "the refusal must name the missing library: {err}"
        );
        let stats = pool.stats();
        assert_eq!(stats.worker_starts, 0, "no worker may be started");
        assert_eq!(stats.worker_jobs, 0, "no job may reach a worker");
        assert_eq!(stats.errors, 1);
        assert!(pool.last_worker_stderr().is_none());
    }

    /// A worker that exits before answering leaves its own reason behind.
    #[cfg(unix)]
    #[test]
    fn a_worker_that_exits_before_answering_reports_its_stderr() {
        use std::os::unix::fs::PermissionsExt;
        use std::sync::atomic::{AtomicU64, Ordering};

        static SEQUENCE: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "victory-pool-stderr-{}-{}",
            std::process::id(),
            SEQUENCE.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).expect("create the scratch directory");
        let program = dir.join("immediate-exit.sh");
        std::fs::write(
            &program,
            "#!/bin/sh\n\
             printf 'victory-irconverter: --converter /Users/someone/lib/libmetalirconverter.dylib is not a regular file\\n' >&2\n\
             exit 2\n",
        )
        .expect("write the failing worker");
        let mut permissions = std::fs::metadata(&program)
            .expect("stat the failing worker")
            .permissions();
        permissions.set_mode(0o755);
        std::fs::set_permissions(&program, permissions).expect("chmod the failing worker");

        let pool = CompilerPool::build(
            PoolConfig {
                workers: 1,
                queue_depth: 1,
                cache_dir: None,
                ..PoolConfig::default()
            },
            Some(program),
            None,
            false,
            MscBinding::Disabled,
        );
        let err = pool
            .compile(&CompileJob {
                id: 1,
                stage: 8,
                entry: "main",
                dxil: b"dxil",
            })
            .expect_err("a worker that exits before answering must fail the job");
        assert!(
            matches!(err, PoolError::WorkerExited { job_id: 1, .. }),
            "unexpected error: {err:?}"
        );
        let stderr = pool
            .last_worker_stderr()
            .expect("the exited worker's stderr must be captured");
        assert!(
            stderr.contains("--converter <path> is not a regular file"),
            "the captured stderr must keep the reason: {stderr}"
        );
        assert!(
            !stderr.contains("/Users"),
            "an absolute path must be redacted: {stderr}"
        );
        assert!(stderr.len() <= MAX_WORKER_STDERR_BYTES);
        let telemetry = pool.worker_stderr_for_telemetry();
        if stderr.chars().count() <= MAX_WORKER_STDERR_TELEMETRY_CHARS {
            assert_eq!(telemetry.as_deref(), Some(stderr.as_str()));
        } else {
            assert!(
                telemetry.is_none(),
                "long worker stderr must stay out of telemetry"
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn worker_stderr_is_escaped_and_paths_are_redacted() {
        let text = escape_worker_stderr(
            b"victory-irconverter: --converter /Users/x/lib.dylib\nis not\ta file\0",
            false,
        );
        assert_eq!(
            text,
            "victory-irconverter: --converter <path> is not a file?"
        );
        assert_eq!(
            escape_worker_stderr(b"converter=C:\\tools\\lib.dylib failed", false),
            "converter=<path> failed"
        );
        assert_eq!(escape_worker_stderr(b"", false), "");
    }

    #[test]
    fn worker_stderr_is_bounded_and_marks_the_tail() {
        let raw = vec![b'a'; MAX_WORKER_STDERR_BYTES + 512];
        let text = escape_worker_stderr(&raw, true);
        assert!(
            text.len() <= MAX_WORKER_STDERR_BYTES,
            "{} bytes",
            text.len()
        );
        assert!(text.ends_with(" [truncated]"), "{text}");
    }

    /// The opt-in flag keeps the whole scrubbed reason; the default drops it.
    #[test]
    fn full_reason_flag_keeps_the_whole_scrubbed_legacy_failure() {
        let raw = "status 1: conversion failed: /var/folders/title/shader.dxil \
                   compilation failed: IRCompiler: unsupported construct at line 42 \
                   (the tail the 70-character summary would drop)";
        assert_eq!(
            full_legacy_reason(false, raw),
            None,
            "the default must not emit a second reason"
        );
        let full = full_legacy_reason(true, raw).expect("the flag keeps the reason");
        assert!(
            full.contains("IRCompiler: unsupported construct at line 42"),
            "the full diagnostic must survive: {full}"
        );
        assert!(full.contains("the tail the 70-character summary would drop"));
        assert!(
            !full.contains("/var/folders"),
            "paths must be scrubbed: {full}"
        );
        assert!(
            !full.ends_with('…'),
            "the flag must not apply the 70-character cut: {full}"
        );
    }

    /// The flag still honours the pool's bound on an over-long reason.
    #[test]
    fn full_reason_flag_still_bounds_an_over_long_message() {
        let raw = format!("status 1: {}", "x".repeat(MAX_WORKER_STDERR_BYTES * 2));
        let full = full_legacy_reason(true, &raw).expect("the flag keeps the reason");
        assert!(
            full.len() <= MAX_WORKER_STDERR_BYTES,
            "{} bytes exceeds the pool bound",
            full.len()
        );
        assert!(
            full.ends_with(" [truncated]"),
            "the bound must be marked: {full}"
        );
    }

    /// The default combined line still applies its head cut.
    #[test]
    fn the_default_combined_line_still_shortens_the_legacy_side() {
        let legacy = format!("status 1: conversion failed: {}", "y".repeat(200));
        let combined = combined_fallback_reason(&legacy, "msc missing");
        assert!(combined.starts_with("legacy: status 1: conversion failed:"));
        assert!(
            combined.contains('…'),
            "the summary line must keep its head cut: {combined}"
        );
        assert!(
            combined.chars().count() <= MAX_WORKER_STDERR_TELEMETRY_CHARS,
            "the summary line must stay one telemetry line: {combined}"
        );
    }

    /// Cycle 40: the default line names the converter's refusal class.
    ///
    /// The legacy reason is `status N: conversion failed: <detail>` where the
    /// detail is the worker's `IRError` message; the class sits at the *end*
    /// (`IRError code 6`, then Apple's prose). A 70-character head cut kept
    /// the category and dropped the class, which is why Boot #94's 3,438
    /// compute refusals all read `IRCom…`. This test fails against that cut.
    #[test]
    fn the_default_combined_line_keeps_the_converter_class() {
        let legacy = "status 1: conversion failed: <path> compilation failed: \
                      IRCompilerAllocCompileAndLink failed (IRError code 6): \
                      Wave size is not supported. Must be 32.";
        let combined = combined_fallback_reason(
            legacy,
            "MSC unavailable: no metal-shaderconverter next to libmet",
        );
        assert!(
            combined.starts_with("legacy: status 1: conversion failed:"),
            "the category must stay at the front: {combined}"
        );
        assert!(
            combined.contains("IRError code 6"),
            "the numeric class must reach the line: {combined}"
        );
        assert!(
            combined.contains("Wave size is not supported. Must be 32."),
            "the converter's own class must reach the line: {combined}"
        );
        assert!(
            !combined.contains("IRCom…"),
            "the class word must not be cut to `IRCom…`: {combined}"
        );
        assert!(
            combined.contains("msc: MSC unavailable"),
            "the fallback outcome must stay named: {combined}"
        );
        assert!(
            combined.chars().count() <= MAX_WORKER_STDERR_TELEMETRY_CHARS,
            "{} characters exceeds the telemetry bound: {combined}",
            combined.chars().count()
        );
    }

    /// The bounded line also stays one path-scrubbed line for a long path,
    /// and it is short enough for `worker_stderr_for_telemetry`.
    #[test]
    fn the_default_combined_line_stays_bounded_and_path_scrubbed() {
        let path = format!("/var/folders/{}", "a".repeat(600));
        let legacy = format!(
            "status 1: conversion failed: {path} compilation failed: \
             IRCompilerAllocCompileAndLink failed (IRError code 3): \
             UnsupportedInstruction: unsupported construct\n\tat line 42"
        );
        let combined = combined_fallback_reason(&legacy, "MSC unavailable: no tool");
        assert!(
            combined.contains("UnsupportedInstruction: unsupported construct"),
            "the class must survive a long leading path: {combined}"
        );
        assert!(
            !combined.contains("/var/folders"),
            "the absolute path must be scrubbed: {combined}"
        );
        assert!(!combined.contains('\n') && !combined.contains('\t'));
        assert!(
            combined.chars().count() <= MAX_WORKER_STDERR_TELEMETRY_CHARS,
            "{} characters exceeds the telemetry bound: {combined}",
            combined.chars().count()
        );
        assert_eq!(
            telemetry_stderr(Some(&combined)),
            Some(combined.clone()),
            "the bounded line must be the one telemetry receives"
        );
    }

    /// The opt-in flag keeps the class untruncated even with a long path.
    #[test]
    fn the_full_reason_flag_keeps_the_class_past_a_long_path() {
        let path = format!("/var/folders/{}", "b".repeat(600));
        let legacy = format!(
            "status 1: conversion failed: {path} compilation failed: \
             IRCompilerAllocCompileAndLink failed (IRError code 6): \
             Wave size is not supported. Must be 32."
        );
        let full = full_legacy_reason(true, &legacy).expect("the flag keeps the reason");
        assert!(
            full.contains("Wave size is not supported. Must be 32."),
            "the class must survive the flag's bound: {full}"
        );
        assert!(
            !full.contains("/var/folders"),
            "paths must be scrubbed: {full}"
        );
        assert!(
            full.len() <= MAX_WORKER_STDERR_BYTES,
            "{} bytes",
            full.len()
        );
    }

    /// Cycle 42: a path token keeps the punctuation around it.
    ///
    /// At base `redact_token` replaced `/tmp/x.dxil;` with `<path>` and lost
    /// the `;`, so the fallback outcome was glued to the path token. The
    /// pinned form is the one Boot #101's reason uses.
    #[test]
    fn a_redacted_path_keeps_its_surrounding_punctuation() {
        assert_eq!(
            redact_absolute_paths("failed: /tmp/entry.dxil; msc: none"),
            "failed: <path>; msc: none"
        );
        assert_eq!(
            redact_absolute_paths("input=/tmp/entry.dxil, status=1"),
            "input=<path>, status=1"
        );
        assert_eq!(
            redact_absolute_paths("input=C:\\tmp\\entry.dxil; done"),
            "input=<path>; done"
        );
    }

    /// Cycle 42: the class is kept even when the consumer appends a census
    /// after it.
    ///
    /// At base the legacy half kept its head (the category) and its tail (the
    /// appended `xbox.*` census), so the `IRError` class in the middle was
    /// elided. This is the shape Boot #101's telemetry sample shows:
    /// `... shader/pipeline…,xbox...; msc: ...`.
    #[test]
    fn the_default_combined_line_keeps_a_class_before_a_long_census() {
        let class = "IR contains unsupported instruction: \"dx.op.attributeAtVertex.f32\".";
        let legacy = format!(
            "status 1: conversion failed: shader/pipeline compilation failed: \
             IRCompilerAllocCompileAndLink failed (IRError code 7): {class} \
             ; console driver-library helpers: {}",
            format!("xbox.load_{}", "x".repeat(300))
        );
        let combined = combined_fallback_reason(&legacy, "MSC unavailable: no tool");
        assert!(
            combined.contains(class),
            "the class must not be elided behind the census: {combined}"
        );
        assert!(
            !combined.contains(&"x".repeat(300)),
            "the census must not consume the line: {combined}"
        );
        assert!(
            combined.chars().count() <= MAX_WORKER_STDERR_TELEMETRY_CHARS,
            "{} characters exceeds the telemetry bound: {combined}",
            combined.chars().count()
        );
    }

    /// Cycle 42: a 600-character leading path and a `key=<path>` prefix are
    /// scrubbed before the budget, so the class still names itself.
    #[test]
    fn a_class_survives_a_long_leading_path_and_a_keyed_path() {
        let path = format!("/var/folders/{}", "c".repeat(600));
        for legacy in [
            format!(
                "status 1: conversion failed: {path} compilation failed: \
                 IRCompilerAllocCompileAndLink failed (IRError code 6): \
                 Wave size is not supported. Must be 32."
            ),
            format!(
                "status 1: conversion failed: iri={path} compilation failed: \
                 IRCompilerAllocCompileAndLink failed (IRError code 6): \
                 Wave size is not supported. Must be 32."
            ),
        ] {
            let combined = combined_fallback_reason(&legacy, "MSC unavailable: no tool");
            assert!(
                combined.contains("Wave size is not supported. Must be 32."),
                "the class must survive the path and the bound: {combined}"
            );
            assert!(
                !combined.contains("/var/folders"),
                "the absolute path must be scrubbed: {combined}"
            );
            assert!(
                combined.chars().count() <= MAX_WORKER_STDERR_TELEMETRY_CHARS,
                "{} characters exceeds the telemetry bound: {combined}",
                combined.chars().count()
            );
        }
    }

    /// Cycle 42: a class followed by a long tail is not cut away.
    ///
    /// At base `escape_error_payload` and `sanitize_reason` kept only one end;
    /// a class at the head with a 600-character tail survived, but a class at
    /// the tail with a long leading path did not. Both directions are pinned
    /// here through the shared class-aware elision.
    #[test]
    fn a_class_is_kept_when_a_long_tail_follows_it() {
        let class = "IR contains unsupported instruction: \"dx.op.attributeAtVertex.f32\".";
        let text = format!("{class} {}", "y".repeat(600));
        let elided = elide_reason_with_class(&text, 32, 200);
        assert!(elided.contains(class), "the class must survive: {elided}");
        assert!(elided.chars().count() <= 200, "{}", elided.chars().count());

        let leading = format!("/var/folders/{} compiled: {class}", "z".repeat(600));
        let scrubbed = redact_absolute_paths(&leading);
        let elided = elide_reason_with_class(&scrubbed, 32, 200);
        assert!(elided.contains(class), "the class must survive: {elided}");
        assert!(
            !elided.contains("/var/folders"),
            "the path must be scrubbed: {elided}"
        );
    }

    #[test]
    fn worker_stderr_keeps_the_crash_line_after_a_long_banner() {
        let banner = "victory-irconverter: serving --stdio with converter <path>\n";
        let mut raw = banner.as_bytes().to_vec();
        raw.extend(std::iter::repeat_n(b'.', MAX_WORKER_STDERR_BYTES * 3));
        raw.extend_from_slice(b"\nconverter child died: signal 11\n");
        let text = escape_worker_stderr(&raw, true);
        assert!(
            text.ends_with("converter child died: signal 11 [truncated]"),
            "the tail, not the banner, must survive: {text}"
        );
        assert!(
            text.len() <= MAX_WORKER_STDERR_BYTES,
            "{} bytes",
            text.len()
        );
    }

    #[test]
    fn worker_exit_names_codes_and_signals() {
        assert_eq!(WorkerExit::Code(9).to_string(), "exit code 9");
        assert_eq!(WorkerExit::Signal(11).to_string(), "signal 11 (SIGSEGV)");
        assert_eq!(WorkerExit::Signal(6).to_string(), "signal 6 (SIGABRT)");
        assert_eq!(WorkerExit::Signal(77).to_string(), "signal 77");
        assert_eq!(WorkerExit::Unknown.to_string(), "unknown exit status");
        let death = WorkerDeath {
            exit: WorkerExit::Signal(11),
            stderr: String::new(),
        };
        assert_eq!(death.to_string(), "signal 11 (SIGSEGV)");
    }

    #[test]
    fn worker_stderr_reaches_telemetry_only_when_short() {
        assert_eq!(telemetry_stderr(None), None);
        assert_eq!(telemetry_stderr(Some("")), None);
        assert_eq!(
            telemetry_stderr(Some("converter worker exited")),
            Some("converter worker exited".to_string())
        );
        let long = "x".repeat(MAX_WORKER_STDERR_TELEMETRY_CHARS + 1);
        assert_eq!(telemetry_stderr(Some(&long)), None);
    }

    /// MSC fallback contract, driven by POSIX stubs only.
    ///
    /// No real converter, MSC installation or GPU is required: the worker
    /// fixture speaks `VMJOB`/`VMRES2`, and the "MSC" fixtures are small `sh`
    /// programs that copy their input or fail. Tests pass unique scratch
    /// directories so the harness may run them in parallel.
    #[cfg(target_os = "macos")]
    mod msc_fallback {
        use std::os::unix::fs::PermissionsExt;
        use std::sync::atomic::{AtomicU64, Ordering};

        use super::*;

        static SEQUENCE: AtomicU64 = AtomicU64::new(0);

        struct Scratch(PathBuf);

        impl Scratch {
            fn new(label: &str) -> Self {
                let path = std::env::temp_dir().join(format!(
                    "victory-msc-fallback-{label}-{}-{}",
                    std::process::id(),
                    SEQUENCE.fetch_add(1, Ordering::Relaxed)
                ));
                let _ = std::fs::remove_dir_all(&path);
                std::fs::create_dir_all(&path).expect("create MSC fallback scratch dir");
                Self(path)
            }

            fn path(&self) -> &Path {
                &self.0
            }
        }

        impl Drop for Scratch {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        fn write_tool(dir: &Path, name: &str, body: &str) -> PathBuf {
            let path = dir.join(name);
            std::fs::write(&path, body).expect("write tool fixture");
            let mut permissions = std::fs::metadata(&path)
                .expect("stat tool fixture")
                .permissions();
            permissions.set_mode(0o755);
            std::fs::set_permissions(&path, permissions).expect("chmod tool fixture");
            path
        }

        /// Worker fixture. Modes by entry point:
        /// * `legacy` — success with a non-empty reflection (VMRES2);
        /// * `fail`   — nonzero status naming a converter-child SIGSEGV;
        /// * `die`    — exits before answering (worker death);
        /// everything is echoed as `entry ++ dxil` on success.
        fn legacy_worker(dir: &Path) -> PathBuf {
            write_tool(
                dir,
                "legacy-worker.sh",
                r#"#!/bin/sh
set -u
while IFS=' ' read -r magic seq id stage entry_len dxil_len; do
    [ "$magic" = "VMJOB" ] || exit 3
    scratch="${TMPDIR:-/tmp}/victory-msc-worker-$$"
    dd bs=1 count="$entry_len" of="$scratch.entry" 2>/dev/null
    dd bs=1 count="$dxil_len" of="$scratch.dxil" 2>/dev/null
    cat "$scratch.entry" "$scratch.dxil" > "$scratch.payload"
    exec 5<"$scratch.payload" 6<"$scratch.payload"
    rm -f "$scratch.entry" "$scratch.dxil" "$scratch.payload"
    entry=$(dd bs=1 count="$entry_len" <&5 2>/dev/null)
    case "$entry" in
        fail)
            msg='converter child died: signal 11 (SIGSEGV); converter stderr: /Users/private/crash.log'
            printf 'VMRES2 %s %s 1 %s 0\n%s' "$seq" "$id" "${#msg}" "$msg"
            ;;
        die)
            printf 'worker dying at /Users/private/secret.dylib\n' >&2
            exit 9
            ;;
        *)
            refl='{"EntryPoint":"main","ShaderType":"Vertex","TopLevelArgumentBuffer":[]}'
            printf 'VMRES2 %s %s 0 %s %s\n' "$seq" "$id" "$((entry_len + dxil_len))" "${#refl}"
            cat <&6
            printf '%s' "$refl"
            ;;
    esac
    exec 5<&- 6<&-
done
exit 0
"#,
            )
        }

        /// MSC stub that copies its DXIL input to the metallib output and
        /// writes a non-empty reflection JSON naming the entry point.
        fn msc_ok(dir: &Path) -> PathBuf {
            write_tool(
                dir,
                "metal-shaderconverter-ok.sh",
                r#"#!/bin/sh
set -u
input="$1"; shift
out=''; refl=''; entry=''
while [ $# -gt 0 ]; do
    case "$1" in
        -o) out="$2"; shift 2;;
        -e) entry="$2"; shift 2;;
        --reflection) refl="$2"; shift 2;;
        *) shift;;
    esac
done
cp "$input" "$out"
printf '{"EntryPoint":"%s","ShaderType":"Vertex","TopLevelArgumentBuffer":[]}' "$entry" > "$refl"
"#,
            )
        }

        fn msc_failing(dir: &Path) -> PathBuf {
            write_tool(
                dir,
                "metal-shaderconverter-fail.sh",
                "#!/bin/sh\n\
                 printf 'msc: conversion failed at /Users/private/msc.log\\n' >&2\n\
                 exit 1\n",
            )
        }

        fn msc_without_reflection(dir: &Path) -> PathBuf {
            write_tool(
                dir,
                "metal-shaderconverter-no-reflection.sh",
                r#"#!/bin/sh
set -u
input="$1"; shift
out=''; refl=''
while [ $# -gt 0 ]; do
    case "$1" in
        -o) out="$2"; shift 2;;
        --reflection) refl="$2"; shift 2;;
        *) shift;;
    esac
done
cp "$input" "$out"
: > "$refl"
"#,
            )
        }

        fn msc_hanging(dir: &Path) -> PathBuf {
            write_tool(
                dir,
                "metal-shaderconverter-hang.sh",
                "#!/bin/sh\nsleep 30\n",
            )
        }

        fn config(_dir: &Path) -> PoolConfig {
            PoolConfig {
                workers: 1,
                queue_depth: 4,
                job_timeout: Duration::from_secs(10),
                cache_dir: None,
                converter_version: "victory-metal-test/msc-fallback/1".to_string(),
            }
        }

        fn job<'a>(id: u64, entry: &'a str, dxil: &'a [u8]) -> CompileJob<'a> {
            CompileJob {
                id,
                stage: 1,
                entry,
                dxil,
            }
        }

        #[test]
        fn metallib_disk_cache_survives_restart_and_rejects_corruption() {
            let dir = Scratch::new("metallib-cache");
            let worker = legacy_worker(dir.path());
            let mut cfg = config(dir.path());
            cfg.cache_dir = Some(dir.path().join("cache"));
            let job = job(1, "legacy", b"cache-fixture");
            let pool = CompilerPool::new(cfg.clone(), Some(worker));
            let expected = pool.compile_with_reflection(&job).unwrap();
            assert_eq!(pool.stats().cache_misses, 1);
            drop(pool);

            let warm = CompilerPool::new(cfg.clone(), None);
            let actual = warm.compile_with_reflection(&job).unwrap();
            assert_eq!(actual.metallib, expected.metallib);
            assert_eq!(actual.reflection, expected.reflection);
            assert_eq!(warm.stats().cache_hits, 1);
            assert_eq!(warm.stats().worker_jobs, 0);
            let files = std::fs::read_dir(warm.cache_dir().unwrap()).unwrap()
                .map(|entry| entry.unwrap().path()).collect::<Vec<_>>();
            assert_eq!(files.len(), 2, "atomic writes leave no temporary files");
            let reflection = files.iter().find(|path| path.extension().is_some_and(|ext| ext == "json")).unwrap();
            let mut bytes = std::fs::read(reflection).unwrap();
            *bytes.last_mut().unwrap() ^= 1;
            std::fs::write(reflection, bytes).unwrap();

            // A fresh process (empty in-process memo) must re-read disk and see
            // the corrupt sidecar instead of trusting the previous read.
            let cold = CompilerPool::new(cfg, None);
            assert!(cold.compile_with_reflection(&job).is_err());
            assert_eq!(cold.stats().cache_misses, 1);
            assert_eq!(cold.stats().disk_reflection_invalid, 1);
        }

        #[test]
        fn repeat_registration_is_served_from_the_in_process_memo() {
            let dir = Scratch::new("memo");
            let worker = legacy_worker(dir.path());
            let mut cfg = config(dir.path());
            cfg.cache_dir = Some(dir.path().join("cache"));
            let pool = CompilerPool::new(cfg, Some(worker));
            let job = job(1, "legacy", b"memo-fixture");
            let first = pool
                .compile_with_reflection(&job)
                .expect("cold translation");
            assert_eq!(pool.stats().cache_misses, 1);
            assert_eq!(pool.stats().worker_jobs, 1);

            // Remove every on-disk artifact: a repeat must be answered by the
            // memo, not by a disk read, and must not dispatch a worker.
            for entry in std::fs::read_dir(pool.cache_dir().unwrap()).unwrap() {
                std::fs::remove_file(entry.unwrap().path()).unwrap();
            }

            let iterations = 1000u32;
            let start = std::time::Instant::now();
            for _ in 0..iterations {
                let second = pool
                    .compile_with_reflection(&job)
                    .expect("memo-served translation");
                assert_eq!(second.metallib, first.metallib);
                assert_eq!(second.reflection, first.reflection);
                assert_eq!(second.translation, TranslationPath::Cache);
            }
            let elapsed = start.elapsed();
            let per_hit = elapsed.as_secs_f64() * 1e6 / f64::from(iterations);
            println!("memo hit latency: {iterations} hits in {elapsed:?} ({per_hit:.2} us/hit)");
            assert!(
                per_hit < 50.0,
                "a memo hit must stay under 50 us, measured {per_hit:.2} us"
            );

            let stats = pool.stats();
            assert_eq!(stats.worker_jobs, 1, "only the cold call ran a worker");
            assert_eq!(stats.memo_hits, u64::from(iterations));
            assert_eq!(stats.cache_hits, u64::from(iterations));
            assert_eq!(stats.memo_misses, 1);
        }

        #[test]
        fn cache_miss_diagnostics_name_the_missing_layer() {
            let dir = Scratch::new("cache-diagnostics");
            let worker = legacy_worker(dir.path());
            let mut cfg = config(dir.path());
            cfg.cache_dir = Some(dir.path().join("cache"));
            let job = job(1, "legacy", b"diagnostics-fixture");

            let cold = CompilerPool::new(cfg.clone(), Some(worker.clone()));
            cold.compile_with_reflection(&job).expect("cold translation");
            drop(cold);

            let cache_dir = cfg.cache_dir.clone().expect("cache dir");
            let files: Vec<PathBuf> = std::fs::read_dir(&cache_dir)
                .expect("read cache dir")
                .map(|entry| entry.expect("entry").path())
                .collect();
            let sidecar = files
                .iter()
                .find(|path| path.to_string_lossy().ends_with(".reflection.json"))
                .expect("reflection sidecar")
                .clone();
            std::fs::remove_file(&sidecar).expect("remove sidecar");

            // A valid entry with no sidecar is a reflection miss, and the worker
            // refills the sidecar.
            let refill = CompilerPool::new(cfg.clone(), Some(worker.clone()));
            refill
                .compile_with_reflection(&job)
                .expect("worker refills the sidecar");
            let stats = refill.stats();
            assert_eq!(stats.disk_reflection_missing, 1);
            assert_eq!(stats.cache_misses, 1);
            drop(refill);

            // Remove the entry itself: the next fresh process sees a missing
            // entry, not a reflection problem.
            for entry in std::fs::read_dir(&cache_dir).expect("read cache dir") {
                let path = entry.expect("entry").path();
                if path.to_string_lossy().ends_with(".vce") {
                    std::fs::remove_file(&path).expect("remove entry");
                }
            }
            let fresh = CompilerPool::new(cfg, Some(worker));
            fresh
                .compile_with_reflection(&job)
                .expect("worker refills the entry");
            let stats = fresh.stats();
            assert_eq!(stats.disk_entry_missing, 1);
            assert_eq!(stats.cache_misses, 1);
        }

        #[test]
        fn a_working_legacy_path_never_calls_msc() {
            let dir = Scratch::new("legacy-wins");
            let worker = legacy_worker(dir.path());
            let msc = msc_ok(dir.path());
            let pool = CompilerPool::new_with_msc(config(dir.path()), Some(worker), Some(msc));

            let dxil = b"dxil-bytes-for-legacy";
            let compiled = pool
                .compile_with_reflection(&job(1, "legacy", dxil))
                .expect("the legacy path must answer without MSC");
            assert_eq!(compiled.translation, TranslationPath::Legacy);
            let mut expected = b"legacy".to_vec();
            expected.extend_from_slice(dxil);
            assert_eq!(compiled.metallib, expected);
            assert!(!compiled.reflection.is_empty());

            let stats = pool.stats();
            assert_eq!(stats.legacy_translations, 1);
            assert_eq!(
                stats.msc_attempts, 0,
                "MSC must never run when the legacy path answered"
            );
            assert_eq!(stats.msc_translations, 0);
            let report = pool.last_translation().expect("legacy report");
            assert_eq!(report.path, TranslationPath::Legacy);
            assert!(report.legacy_failure.is_none());
        }

        #[test]
        fn a_failed_legacy_job_falls_back_to_msc_and_records_both_paths() {
            let dir = Scratch::new("fallback");
            let worker = legacy_worker(dir.path());
            let msc = msc_ok(dir.path());
            let pool = CompilerPool::new_with_msc(config(dir.path()), Some(worker), Some(msc));

            for (id, entry, dxil) in [
                (
                    1u64,
                    "fail",
                    &b"container-bytes-for-a-crashing-converter"[..],
                ),
                (2, "die", &b"container-bytes-for-a-dead-worker"[..]),
            ] {
                let compiled = pool
                    .compile_with_reflection(&job(id, entry, dxil))
                    .expect("MSC must recover a job the legacy path failed");
                assert_eq!(compiled.translation, TranslationPath::Msc);
                assert_eq!(
                    compiled.metallib, dxil,
                    "MSC must receive the complete container the legacy path got"
                );
                assert!(compiled.reflection.starts_with(b"{"));

                let report = pool.last_translation().expect("fallback report");
                assert_eq!(report.job_id, id);
                assert_eq!(report.path, TranslationPath::Msc);
                let legacy = report.legacy_failure.expect("legacy reason");
                assert!(
                    legacy.contains("signal 11") || legacy.contains("exit code 9"),
                    "legacy reason must name the failure: {legacy}"
                );
                assert!(
                    !legacy.contains("/Users"),
                    "legacy reason must be path-scrubbed: {legacy}"
                );
                assert!(report.msc_failure.is_none());
            }

            let stats = pool.stats();
            assert_eq!(stats.msc_attempts, 2);
            assert_eq!(stats.msc_translations, 2);
            assert_eq!(stats.msc_failures, 0);
            assert_eq!(stats.errors, 0, "a recovered job is not a pool error");
        }

        #[test]
        fn a_failed_fallback_reports_both_bounded_reasons_and_keeps_the_error() {
            let dir = Scratch::new("both-fail");
            let worker = legacy_worker(dir.path());
            let msc = msc_failing(dir.path());
            let pool = CompilerPool::new_with_msc(config(dir.path()), Some(worker), Some(msc));

            let err = pool
                .compile_with_reflection(&job(7, "fail", b"dxil"))
                .expect_err("both translators failed");
            assert!(
                matches!(
                    err,
                    PoolError::WorkerFailed {
                        job_id: 7,
                        status: 1,
                        ..
                    }
                ),
                "the legacy error variant must stay unchanged: {err:?}"
            );

            let reason = pool
                .last_worker_stderr()
                .expect("both reasons must reach the diagnostic channel");
            assert!(reason.contains("legacy:"), "{reason}");
            assert!(reason.contains("msc:"), "{reason}");
            assert!(reason.contains("signal 11"), "{reason}");
            assert!(reason.contains("exit code 1"), "{reason}");
            assert!(
                !reason.contains("/Users"),
                "paths must be scrubbed: {reason}"
            );
            assert!(
                reason.chars().count() <= MAX_WORKER_STDERR_TELEMETRY_CHARS,
                "both reasons must fit one telemetry line: {reason}"
            );
            assert_eq!(
                pool.worker_stderr_for_telemetry().as_deref(),
                Some(reason.as_str())
            );

            let report = pool.last_translation().expect("failure report");
            assert!(report.legacy_failure.is_some());
            assert!(report.msc_failure.is_some());
            let stats = pool.stats();
            assert_eq!(stats.msc_attempts, 1);
            assert_eq!(stats.msc_failures, 1);
            assert_eq!(stats.msc_translations, 0);
            assert_eq!(stats.errors, 1);
        }

        #[test]
        fn an_unavailable_msc_is_a_named_reason_not_a_panic() {
            let dir = Scratch::new("unavailable");
            let worker = legacy_worker(dir.path());
            let missing = dir.path().join("metal-shaderconverter-does-not-exist");
            let pool = CompilerPool::new_with_msc(config(dir.path()), Some(worker), Some(missing));
            assert!(pool.msc_tool_path().is_none());

            let err = pool
                .compile_with_reflection(&job(3, "fail", b"dxil"))
                .expect_err("the legacy failure must still be reported");
            assert!(matches!(err, PoolError::WorkerFailed { status: 1, .. }));
            let reason = pool
                .last_worker_stderr()
                .expect("the missing MSC must be named");
            assert!(
                reason.contains("MSC unavailable"),
                "the absence must be a named reason: {reason}"
            );
            assert!(reason.contains("signal 11"), "{reason}");
            assert_eq!(pool.stats().msc_unavailable, 1);
        }

        #[test]
        fn a_fallback_without_reflection_is_a_named_failure() {
            let dir = Scratch::new("no-reflection");
            let worker = legacy_worker(dir.path());
            let msc = msc_without_reflection(dir.path());
            let pool = CompilerPool::new_with_msc(config(dir.path()), Some(worker), Some(msc));

            let err = pool
                .compile_with_reflection(&job(4, "fail", b"dxil"))
                .expect_err("an empty reflection is not a usable translation");
            assert!(matches!(err, PoolError::WorkerFailed { status: 1, .. }));
            let reason = pool.last_worker_stderr().expect("both reasons");
            assert!(reason.contains("reflection"), "{reason}");
            assert!(reason.contains("empty"), "{reason}");
            assert_eq!(pool.stats().msc_failures, 1);
        }

        #[test]
        fn a_hung_msc_is_killed_and_reported() {
            let dir = Scratch::new("hang");
            let worker = legacy_worker(dir.path());
            let msc = msc_hanging(dir.path());
            let pool = CompilerPool::new_with_msc(
                PoolConfig {
                    job_timeout: Duration::from_millis(1000),
                    ..config(dir.path())
                },
                Some(worker),
                Some(msc),
            );

            let started = std::time::Instant::now();
            let err = pool
                .compile_with_reflection(&job(5, "fail", b"dxil"))
                .expect_err("a hung MSC must not hang the job");
            assert!(matches!(err, PoolError::WorkerFailed { status: 1, .. }));
            let reason = pool.last_worker_stderr().expect("both reasons");
            assert!(reason.contains("did not finish"), "{reason}");
            assert!(
                started.elapsed() < Duration::from_secs(5),
                "the MSC deadline must bound the job"
            );
            assert_eq!(pool.stats().msc_failures, 1);
        }
    }
}
