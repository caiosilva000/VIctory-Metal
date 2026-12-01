//! Where a heavy container's translation time goes (task C59).
//!
//! An optional, `#[ignore]`d harness: it reads shader containers from the
//! directory named by `VICTORY_SHADER_PROFILE_DIR` and reports the wall time of
//! every stage `emit::translate` runs, so a slow class of containers can be
//! attributed to a stage instead of guessed at. Nothing is read unless the
//! variable is set, so the normal suite never touches a corpus, and no
//! container bytes are written anywhere.
//!
//! ```sh
//! VICTORY_SHADER_PROFILE_DIR=/path/to/containers \
//! VICTORY_SHADER_PROFILE_FILTER=56000:80000 \
//! VICTORY_SHADER_PROFILE_LIMIT=80 \
//!   cargo test --profile diag -p victory-shader --test c59_translate_profile \
//!     -- --ignored --nocapture
//! ```
//!
//! Build the same test for `x86_64-apple-darwin` and run it to measure what a
//! Rosetta-hosted guest pays for the same translation: the stage split is the
//! same code, so the difference between the two runs is the translation
//! penalty of the emulated ISA, not of a different algorithm.
//!
//! `VICTORY_SHADER_PROFILE_FILTER=min_bytes:max_bytes` narrows the corpus by
//! container size; `VICTORY_SHADER_PROFILE_LIMIT=n` keeps the n smallest;
//! `VICTORY_SHADER_PROFILE_REPEAT=n` repeats each translation and reports the
//! best time.

use std::alloc::{GlobalAlloc, Layout, System};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// Counts allocations and bytes so a translation's allocator traffic can be
/// stated instead of inferred: under Wine on Rosetta the same translation takes
/// an order of magnitude longer than the same code built for macOS, and the
/// heap is the difference that is measurable from here.
struct Counting;

static ALLOCATIONS: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);

// SAFETY: it forwards every call to the system allocator unchanged and only
// adds relaxed counters.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        BYTES.fetch_add(layout.size() as u64, Ordering::Relaxed);
        // SAFETY: the caller's layout is passed through unchanged.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: the pointer and layout came from `alloc` above.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        BYTES.fetch_add(size as u64, Ordering::Relaxed);
        // SAFETY: the caller's arguments are passed through unchanged.
        unsafe { System.realloc(ptr, layout, size) }
    }
}

#[global_allocator]
static ALLOC: Counting = Counting;

fn allocations() -> (u64, u64) {
    (ALLOCATIONS.load(Ordering::Relaxed), BYTES.load(Ordering::Relaxed))
}

use victory_shader::emit::{self, Options};
use victory_shader::{native_programs, HwStage};

/// Allocation traffic between two samples of the counters: what one stage of
/// a translation cost the heap, counted rather than inferred from its time.
#[derive(Default, Clone, Copy)]
struct Alloc {
    count: u64,
    bytes: u64,
}

fn alloc_since((count, bytes): (u64, u64)) -> Alloc {
    let (now_count, now_bytes) = allocations();
    Alloc {
        count: now_count - count,
        bytes: now_bytes - bytes,
    }
}

/// The stages a translation allocates in, in the order they run.
const PARSE: usize = 0;
const NATIVE: usize = 1;
const PATCHED: usize = 2;
const IR: usize = 3;
const STRUCTURE: usize = 4;
const TRACK: usize = 5;
const IO: usize = 6;
const EMIT: usize = 7;
const STAGES: usize = 8;
const STAGE_NAMES: [&str; STAGES] = [
    "parse", "native", "patched", "ir", "structure", "track", "io", "emit",
];

/// One container's measurement, in microseconds.
#[derive(Default, Clone)]
struct Timings {
    bytes: usize,
    blocks: usize,
    insts: usize,
    allocations: u64,
    allocated_bytes: u64,
    parse: u64,
    native: u64,
    patched: u64,
    ir: u64,
    structure: u64,
    track: u64,
    io: u64,
    emit: u64,
    total: u64,
    /// Allocations and bytes per stage, in the order the stages run.
    alloc: [Alloc; STAGES],
    /// A digest of the translated payload and its statistics: two runs of two
    /// builds agree only when they produced the same translation.
    digest: u64,
}

/// FNV-1a over the emitted program, so a faster translator can be shown to
/// produce the same bytes as the one it replaced.
fn digest_of(translated: &emit::TranslatedShader) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    let mut feed = |bytes: &[u8]| {
        for byte in bytes {
            hash ^= u64::from(*byte);
            hash = hash.wrapping_mul(0x100_0000_01b3);
        }
    };
    feed(&(translated.host.dxil.len() as u64).to_le_bytes());
    feed(&translated.host.dxil);
    feed(&(translated.host.user_data.len() as u64).to_le_bytes());
    feed(&(translated.host.samplers.len() as u64).to_le_bytes());
    if let Ok(stats) = &translated.stats {
        feed(format!("{stats:?}").as_bytes());
    }
    hash
}

impl Timings {
    fn accounted(&self) -> u64 {
        self.parse
            + self.native
            + self.patched
            + self.ir
            + self.structure
            + self.track
            + self.io
            + self.emit
    }
}

fn stage_tag(stage: HwStage) -> &'static str {
    match stage {
        HwStage::Vs => "vs",
        HwStage::Ps => "ps",
        HwStage::Cs => "cs",
        HwStage::Ms => "ms",
        HwStage::As => "as",
        HwStage::Gs => "gs",
        HwStage::Hs => "hs",
        HwStage::Ls => "ls",
        HwStage::Es => "es",
    }
}

fn micros(d: Duration) -> u64 {
    d.as_micros() as u64
}

/// The options to translate with: the guest's own (`runtime`), the ones this
/// guest actually resolves under Wine (`wine`, which is `runtime` with the
/// atomic locks' rounds on, as `shader_cache::runtime_options` decides when
/// `VICTORY_ATOMIC_LOCK_ROUNDS` is unset), or the translator's defaults. A
/// wave64 compute program's lowering cascade only runs under the guest's
/// options, and the rounds alone change the emitted program, so the tail has
/// to be measured with the real set.
fn options() -> (Options, &'static str) {
    match std::env::var("VICTORY_SHADER_PROFILE_OPTIONS").as_deref() {
        Ok("wine") => (
            Options {
                view_marks: true,
                atomic_locks: true,
                atomic_lock_rounds: true,
                atomic_umax: false,
                bias_as_gradients: true,
                host_wave32: true,
                narrow_waves: true,
                bvh_no_hit: false,
                wave64_two_slot: false,
            },
            "wine",
        ),
        Ok("runtime") => (
            Options {
                view_marks: true,
                atomic_locks: true,
                atomic_lock_rounds: false,
                atomic_umax: true,
                bias_as_gradients: true,
                host_wave32: true,
                narrow_waves: true,
                bvh_no_hit: false,
                wave64_two_slot: false,
            },
            "runtime",
        ),
        _ => (Options::default(), "default"),
    }
}

/// Measures one translation, or the reason it does not translate.
fn measure(bytes: &[u8], repeat: usize) -> Result<(Timings, &'static str), String> {
    let mut best: Option<(Timings, &'static str)> = None;
    for _ in 0..repeat.max(1) {
        let measured = time_one(bytes)?;
        if best.as_ref().is_none_or(|b| measured.0.total < b.0.total) {
            best = Some(measured);
        }
    }
    best.ok_or_else(|| "no measurement".to_string())
}

fn time_one(bytes: &[u8]) -> Result<(Timings, &'static str), String> {
    let mut t = Timings {
        bytes: bytes.len(),
        ..Timings::default()
    };
    let started = Instant::now();

    let (allocations_before, bytes_before) = allocations();
    let mark = allocations();
    let begin = Instant::now();
    let c = victory_shader::Container::parse(bytes).map_err(|e| format!("parse: {e}"))?;
    t.parse = micros(begin.elapsed());
    t.alloc[PARSE] = alloc_since(mark);

    let dxil = c
        .part(victory_shader::FourCC::DXIL)
        .or(c.part(victory_shader::FourCC::ACCC))
        .ok_or_else(|| "no DXIL part".to_string())?;

    let mark = allocations();
    let begin = Instant::now();
    let native = native_programs(dxil.data)
        .map_err(|e| format!("native: {e}"))?
        .into_iter()
        .find(|p| {
            matches!(
                p.stage,
                HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms | HwStage::As
            )
        })
        .ok_or_else(|| "no supported program in the container".to_string())?;
    t.native = micros(begin.elapsed());
    t.alloc[NATIVE] = alloc_since(mark);
    let stage = stage_tag(native.stage);

    let mark = allocations();
    let begin = Instant::now();
    let code = native.patched_code();
    t.patched = micros(begin.elapsed());
    t.alloc[PATCHED] = alloc_since(mark);

    // The two halves of `range::build`, measured apart: the decoder, CFG and
    // SSA construction, then the dominator/loop/structured-form pass.
    let mark = allocations();
    let begin = Instant::now();
    let p = victory_shader::ir::build(&code, native.wave64, native.vgprs)
        .map_err(|e| format!("ir: {e}"))?;
    t.ir = micros(begin.elapsed());
    t.alloc[IR] = alloc_since(mark);
    t.blocks = p.blocks.len();
    t.insts = p.blocks.iter().map(|b| b.insts.len()).sum();

    let mark = allocations();
    let begin = Instant::now();
    let st = victory_shader::structure::structure(&p);
    t.structure = micros(begin.elapsed());
    t.alloc[STRUCTURE] = alloc_since(mark);

    let mark = allocations();
    let begin = Instant::now();
    let res = victory_shader::resource::track(&p, &native.layout, native.stage, st.as_ref().ok())
        .map_err(|e| format!("track: {e}"))?;
    t.track = micros(begin.elapsed());
    t.alloc[TRACK] = alloc_since(mark);

    let mark = allocations();
    let begin = Instant::now();
    let io = victory_shader::io::raise(&p, &native).map_err(|e| format!("io: {e}"))?;
    t.io = micros(begin.elapsed());
    t.alloc[IO] = alloc_since(mark);

    let st = st.map_err(|e| format!("structure: {e}"))?;

    // Everything after the earlier stages ran: lowering to DXIL, the bitcode
    // writer and the container's own assembly.
    let mark = allocations();
    let begin = Instant::now();
    let translated =
        emit::emit_shader(&c, &native, &p, &st, &io, &res, options().0)
            .map_err(|e| format!("emit: {e}"))?;
    t.emit = micros(begin.elapsed());
    t.alloc[EMIT] = alloc_since(mark);
    t.digest = digest_of(&translated);

    t.total = micros(started.elapsed());
    let (allocations_after, bytes_after) = allocations();
    t.allocations = allocations_after - allocations_before;
    t.allocated_bytes = bytes_after - bytes_before;
    Ok((t, stage))
}

fn corpus() -> Vec<PathBuf> {
    let Ok(dir) = std::env::var("VICTORY_SHADER_PROFILE_DIR") else {
        return Vec::new();
    };
    let mut files = Vec::new();
    collect(Path::new(&dir), &mut files);
    files.sort();
    let filter = std::env::var("VICTORY_SHADER_PROFILE_FILTER").ok();
    let range = filter.and_then(|f| {
        let (lo, hi) = f.split_once(':')?;
        Some((lo.parse::<usize>().ok()?, hi.parse::<usize>().ok()?))
    });
    if let Some((lo, hi)) = range {
        files.retain(|path| {
            std::fs::metadata(path)
                .map(|m| (m.len() as usize) >= lo && (m.len() as usize) <= hi)
                .unwrap_or(false)
        });
    }
    if let Some(limit) = std::env::var("VICTORY_SHADER_PROFILE_LIMIT")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
    {
        files.truncate(limit);
    }
    files
}

fn collect(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect(&path, out);
        } else if path.extension().is_some_and(|e| e == "bin") {
            out.push(path);
        }
    }
}

fn percentile(sorted: &[u64], p: f64) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    let index = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[index.min(sorted.len() - 1)]
}

#[test]
#[ignore = "profiling harness: needs VICTORY_SHADER_PROFILE_DIR"]
fn heavy_container_translation_is_attributed_to_a_stage() {
    let files = corpus();
    if files.is_empty() {
        eprintln!("VICTORY_SHADER_PROFILE_DIR unset or empty: nothing to profile");
        return;
    }
    let repeat = std::env::var("VICTORY_SHADER_PROFILE_REPEAT")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(1);

    let mut measured = Vec::new();
    let mut refused = 0usize;
    for path in &files {
        let Ok(bytes) = std::fs::read(path) else {
            continue;
        };
        match measure(&bytes, repeat) {
            Ok((t, stage)) => measured.push((t, stage)),
            Err(reason) => {
                refused += 1;
                if refused <= 5 {
                    eprintln!("refused {}: {reason}", path.display());
                }
            }
        }
    }
    if measured.is_empty() {
        eprintln!("no container translated ({refused} refused)");
        return;
    }

    let mut stages: Vec<&str> = measured.iter().map(|(_, s)| *s).collect();
    stages.sort_unstable();
    stages.dedup();
    for stage in stages {
        let mut set: Vec<Timings> = measured
            .iter()
            .filter(|(_, s)| *s == stage)
            .map(|(t, _)| t.clone())
            .collect();
        set.sort_by_key(|t| t.total);
        let mut totals: Vec<u64> = set.iter().map(|t| t.total).collect();
        totals.sort_unstable();
        let sum = |f: fn(&Timings) -> u64| set.iter().map(f).sum::<u64>();
        let n = set.len() as u64;
        let mean = |f: fn(&Timings) -> u64| if n == 0 { 0 } else { sum(f) / n };
        eprintln!(
            "\nstage={stage} n={n} refused={refused}\n  \
             total us: p50={} p95={} max={}\n  \
             mean us: parse={} native={} patched={} ir={} structure={} track={} io={} emit={} \
             (accounted={} of total={})\n  \
             mean share: ir={}% structure={}% emit={}%\n  \
             mean allocations: {} per translation, {} bytes",
            percentile(&totals, 0.50),
            percentile(&totals, 0.95),
            totals.last().copied().unwrap_or(0),
            mean(|t| t.parse),
            mean(|t| t.native),
            mean(|t| t.patched),
            mean(|t| t.ir),
            mean(|t| t.structure),
            mean(|t| t.track),
            mean(|t| t.io),
            mean(|t| t.emit),
            mean(Timings::accounted),
            mean(|t| t.total),
            100 * mean(|t| t.ir) / mean(|t| t.total),
            100 * mean(|t| t.structure) / mean(|t| t.total),
            100 * mean(|t| t.emit) / mean(|t| t.total),
            mean(|t| t.allocations),
            mean(|t| t.allocated_bytes),
        );
        let stage_alloc: Vec<String> = (0..STAGES)
            .map(|s| {
                let (count, bytes) = set.iter().fold((0u64, 0u64), |(c, b), t| {
                    (c + t.alloc[s].count, b + t.alloc[s].bytes)
                });
                format!("{}={} ({} B)", STAGE_NAMES[s], count / n.max(1), bytes / n.max(1))
            })
            .collect();
        eprintln!("  mean allocations by stage: {}", stage_alloc.join(" "));
        eprintln!("  slowest five (bytes, blocks, insts, total, ir, structure, emit):");
        for t in set.iter().rev().take(5) {
            eprintln!(
                "    {} B, {} blocks, {} insts, total={} ir={} structure={} emit={}",
                t.bytes, t.blocks, t.insts, t.total, t.ir, t.structure, t.emit
            );
        }
    }
    eprintln!(
        "\ntranslated {} of {} containers ({refused} refused)",
        measured.len(),
        files.len()
    );
    // Two builds that agree here produce byte-identical translations over the
    // whole corpus, so a faster translator can prove it changed nothing.
    let corpus_digest = measured.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, (t, _)| {
        let mut h = h;
        for byte in t.digest.to_le_bytes().iter().chain(t.bytes.to_le_bytes().iter()) {
            h ^= u64::from(*byte);
            h = h.wrapping_mul(0x100_0000_01b3);
        }
        h
    });
    eprintln!(
        "corpus digest: {corpus_digest:#018x} ({} containers, options={})",
        measured.len(),
        options().1
    );
}
