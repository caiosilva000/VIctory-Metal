//! Cycle 57: where the seconds of a structurally representative console
//! compute container's conversion go, and the one term that is ours.
//!
//! The measured class is the 74-78 KB console compute/mesh container of boot
//! #185/#186. The boot's own timeline separates the guest-side translation
//! (`shader translated stage="compute" ... ms=209` for the 74,508-byte
//! container) from the bind's whole wall time (`first_bind slow ... total_ms`
//! 2.4-3.9 s, `ipc_ms=3`, `slot_ms=0`). This harness rebuilds the *shape*
//! offline with synthetic GFX10 words only (no title bytes, no title files),
//! so each term can be timed on its own:
//!
//! 1. the console ISA front end: `Container::parse`, `native_programs`,
//!    `ir::build`, `structure::structure`, `resource::track`, `io::raise`;
//! 2. the console-ISA lowering plus the bitcode/DXIL container assembly: one
//!    `emit::emit_with` call on the prepared program;
//! 3. the whole translator (`emit::translate_shader`), which repeats 1 then 2;
//! 4. the host converter (`victory-irconverter`, x86_64/Rosetta), when the
//!    worker binary and Apple's `libmetalirconverter.dylib` are available
//!    (`VICTORY_IRCONVERTER_WORKER`, `VICTORY_METAL_IRCONVERTER`), as the
//!    emitter's own converter test does.
//!
//! # The term that is ours
//!
//! A phi whose incoming value has no DXIL form makes the lowering redo the
//! whole program with that value missing. A wide cascade — many joins reading
//! the same unrepresentable value — used to cost one full re-lowering per join.
//! `the_retry_cascade_is_batched` rebuilds such a shape from a modelled
//! whole-wave section followed by one unmodelled step: every join then reads a
//! value the section simulation does not follow, so the pre-fix lowering redid
//! the program once per join. The fix collects every failing join one pass
//! names and drops them together (the failing set only grows as `bad` grows, so
//! the fixpoint is unchanged); the emitted bytes are identical, and the pinned
//! digests below prove it for the fixture corpus.
//!
//! # Fixed work counts
//!
//! `n` (adds) and `diamonds` (joins) are the work counts; the benchmark prints
//! the same figure before and after the fix so a later change is a diff of
//! these lines, not a one-shot timing.

use std::time::{Duration, Instant};

use victory_shader::emit::{self, Options};
use victory_shader::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use victory_shader::{dxbc, io, ir, resource, structure, Container, FourCC};

/// `s_endpgm`.
const S_ENDPGM: u32 = 0xBF81_0000;
/// `s_waitcnt lgkmcnt(0)`.
const S_WAITCNT_LGKM: u32 = 0xBF8C_C07F;
/// `s_waitcnt vmcnt(0) lgkmcnt(0)`.
const S_WAITCNT_ALL: u32 = 0xBF8C_0000;

/// `s[40:43]`: the raw UAV at table dword 16 (s0 is the table's address).
const PROLOGUE: [u32; 5] = [
    0xBE84_0300, // s_mov_b32 s4, s0
    0xBE85_0380, // s_mov_b32 s5, 0
    0xF408_0A02,
    0xFA00_0040, // s_load_dwordx4 s[40:43], s[4:5], 0x40
    S_WAITCNT_LGKM,
];

/// `buffer_store_dword v<vdata>, v16, s[40:43], 0 offen`.
const fn store(vdata: u8) -> [u32; 2] {
    [0xE070_1000, 0x800A_0010 | (vdata as u32) << 8]
}

/// `v_lshlrev_b32 v16, 2, v0`: the UAV row of this lane.
const V_LSHLREV_V16_2_V0: u32 = 0x3420_0083;

/// VOP2 `v_add_nc_u32` is opcode 0x25; a VGPR in `src1` is `0x100 | reg`.
const V_ADD_NC_U32: u32 = 0x25;

/// `v_add_nc_u32 vdst, va, vb`.
const fn v_add(vdst: u32, va: u32, vb: u32) -> u32 {
    (V_ADD_NC_U32 << 25) | (vdst << 17) | (va << 9) | (0x100 | vb)
}

/// VOP1 `v_mov_b32`: opcode 1 (bits 16:9), `src` 0-127 an SGPR, `0x100|reg` a
/// VGPR.
const fn v_mov(vdst: u32, src: u32) -> u32 {
    0x7E00_0000 | (vdst << 17) | (1 << 9) | src
}

/// `s_and_saveexec_b64 s[0:1], vcc`.
const SAVE_EXEC: u32 = 0xBE80_246A;
/// `s_mov_b64 exec, s[0:1]`.
const RESTORE_EXEC: u32 = 0xBEFE_0400;
/// `v_cmp_gt_u32 vcc, k, v0`: the lanes below `k`.
const fn cmp_below(k: u32) -> u32 {
    0x7D88_0000 | (128 + k)
}
/// `s_cbranch_execz +n`.
const fn skip(n: u32) -> u32 {
    0xBF88_0000 | n
}

/// The straight-line program: `n` dependent adds over eight VGPRs, every
/// result feeding the next, rooted by the UAV store of the last one.
fn chain_words(n: u32) -> Vec<u32> {
    let mut words = PROLOGUE.to_vec();
    words.push(V_LSHLREV_V16_2_V0);
    let mut dst = 1u32;
    for _ in 0..n {
        let (a, b) = (1 + (dst % 8), 1 + ((dst + 1) % 8));
        words.push(v_add(dst, a, b));
        dst = 1 + (dst + 1) % 8;
    }
    words.extend(store(dst as u8));
    words.push(S_WAITCNT_ALL);
    words.push(S_ENDPGM);
    words
}

/// `branches` uniform forward branches, each skipping one add.
fn branchy_words(branches: u32) -> Vec<u32> {
    let mut words = PROLOGUE.to_vec();
    words.push(V_LSHLREV_V16_2_V0);
    let mut dst = 1u32;
    for i in 0..branches {
        words.push(0xBF0A_0000 | (i % 8) << 8 | ((i + 1) % 8)); // s_cmp_lt_u32 s, s
        words.push(skip(1)); // s_cbranch_scc1 +1
        words.push(v_add(dst, dst, 0));
        dst = 1 + (dst % 8);
    }
    words.extend(store(dst as u8));
    words.push(S_WAITCNT_ALL);
    words.push(S_ENDPGM);
    words
}

/// The console compiler's whole-wave reduction (the shape `emit/wave.rs`
/// models), followed by one step it does not (`v_lshlrev_b32 v4, 2, v4`), then
/// `diamonds` joins that merge the unmodelled value with itself. Every join
/// reads a value with no DXIL form, so the pre-fix lowering re-lowered the
/// whole program once per join.
fn section_words(diamonds: u32) -> Vec<u32> {
    let mut w = PROLOGUE.to_vec();
    w.push(V_LSHLREV_V16_2_V0);
    w.push(v_mov(3, 0x100)); // v3 = v0
    w.push(0xBE8C_25C1); // s_or_saveexec_b64 s[12:13], -1
    w.push(0xD501_0001);
    w.push(0x0032_0680); // v_cndmask_b32 v1, 0x80, v3, s[12:13]
    for control in [0x161u32, 0x162, 0x164, 0x168] {
        w.push(0x4A02_02FA); // v_add_nc_u32 v1, v1, v1
        w.push(0xFF00_0001 | control << 8); // v_add_u32 v1, v1, v1 dpp
    }
    w.push(0xD778_0002);
    w.push(0x0201_0101); // v_permlanex16_b32 v2, v1, 0, 0
    w.push(0x3408_0882); // v_lshlrev_b32 v4, 2, v4: a step the simulation does not follow
    w.push(0xD760_000F);
    w.push(0x0001_4101); // v_readlane_b32 s15, v1, 32
    w.push(0xBEFE_040C); // s_mov_b64 exec, s[12:13]
    w.push(0x7E02_020F); // v_mov_b32 v1, s15
    for _ in 0..diamonds {
        w.push(v_mov(3, 0x104)); // v3 = v4 (the unmodelled value)
        w.push(cmp_below(40));
        w.push(SAVE_EXEC);
        w.push(skip(1));
        w.push(v_mov(3, 0x104)); // v3 = v4 in the region: the join's phi
        w.push(RESTORE_EXEC);
        w.push(v_mov(2, 0x103)); // read the join
    }
    w.extend(store(2));
    w.push(S_WAITCNT_ALL);
    w.push(S_ENDPGM);
    w
}

// ----- the console container encoding --------------------------------------

fn put_u32(out: &mut [u8], at: usize, value: u32) {
    out[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

fn put_u64(out: &mut [u8], at: usize, value: u64) {
    out[at..at + 8].copy_from_slice(&value.to_le_bytes());
}

/// Adler-32 of `data`, as zlib trailers store it (big-endian).
fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for &byte in data {
        a = (a + u32::from(byte)) % 65521;
        b = (b + a) % 65521;
    }
    (b << 16) | a
}

/// A zlib stream of stored (uncompressed) deflate blocks: the container
/// decoder inflates with `miniz_oxide`, which accepts them.
fn zlib_stored(data: &[u8]) -> Vec<u8> {
    let mut out = vec![0x78, 0x01];
    if data.is_empty() {
        out.extend([0x01, 0x00, 0x00, 0xFF, 0xFF]);
    }
    let mut chunks = data.chunks(65_535).peekable();
    while let Some(chunk) = chunks.next() {
        let final_block = chunks.peek().is_none();
        out.push(u8::from(final_block));
        let len = chunk.len() as u16;
        out.extend(len.to_le_bytes());
        out.extend((!len).to_le_bytes());
        out.extend_from_slice(chunk);
    }
    out.extend(adler32(data).to_be_bytes());
    out
}

const FSSM_PAYLOAD_HEADER: usize = 0x68;
const RECORD_SIZE: usize = 0x54;
const RECORD_FLAGS: usize = 0x14;
const RECORD_REGS: usize = 0x50;
const RECORD_LAYOUT: usize = 0x28;
const RECORD_USED: usize = 0x30;
const RECORD_COUNTS: usize = 0x38;
const FLAG_WAVE32: u32 = 1 << 5;
const CS_RSRC2: usize = 0x24;
const CS_THREADS: usize = 0x28;
/// The compute stage data covers the graphics pixel table; a compute program
/// only reads its first `0x34` bytes.
const STAGE_DATA: usize = 0x14c + 8 * (4 + 10 * 10 * 4);
const SLOT_CS: usize = 0x60;

/// One `FSSM` blob with one compute program at the compute slot.
fn fssm_blob(native: &NativeProgram) -> Vec<u8> {
    let record_at = FSSM_PAYLOAD_HEADER;
    let stage_at = record_at + RECORD_SIZE;
    let code_at = stage_at + STAGE_DATA;
    let mut payload = vec![0u8; FSSM_PAYLOAD_HEADER];
    put_u64(&mut payload, 0, 6); // graphics slot count
    for at in [0x08usize, 0x10, 0x18, 0x20, 0x28, 0x30, 0x48, 0x60] {
        put_u64(&mut payload, at, 0xDEAD_BEEF_DEAD_BEEF); // absent stage
    }
    put_u64(&mut payload, SLOT_CS, record_at as u64);
    payload.resize(code_at, 0);
    put_u64(&mut payload, record_at, code_at as u64);
    put_u64(&mut payload, record_at + 8, native.code.len() as u64);
    put_u32(
        &mut payload,
        record_at + RECORD_FLAGS,
        if native.wave64 { 0 } else { FLAG_WAVE32 },
    );
    put_u32(
        &mut payload,
        record_at + RECORD_REGS,
        u32::from(native.vgprs),
    );
    match &native.io {
        StageIo::Cs(cs) => {
            put_u32(&mut payload, stage_at + CS_RSRC2, cs.rsrc2);
            for (i, n) in cs.threads.iter().enumerate() {
                put_u32(&mut payload, stage_at + CS_THREADS + 4 * i, *n);
            }
        }
        other => panic!("unsupported fixture I/O {other:?}"),
    }
    payload.truncate(code_at);
    payload.extend_from_slice(&native.code);
    // The record's root table and used-resource table (`native.rs`
    // `RootParam`/`UsedResource`): 20 bytes an entry, after the code.
    let table_at = payload.len();
    for p in &native.layout {
        let root = match p.root {
            RootType::Constants => 0,
            RootType::Descriptor => 1,
            RootType::Table => 3,
            RootType::ImmediateSampler => 4,
            RootType::ResourceHeap => 5,
            RootType::SamplerHeap => 6,
            RootType::Other(x) => x,
        };
        for value in [root, p.table_offset_dwords, p.sgprs, p.base_register] {
            payload.extend_from_slice(&value.to_le_bytes());
        }
        payload.extend_from_slice(&[p.user_data, p.slot, 0, 0]);
    }
    put_u64(&mut payload, record_at + RECORD_LAYOUT, table_at as u64);
    put_u32(
        &mut payload,
        record_at + RECORD_COUNTS,
        native.layout.len() as u32,
    );
    let used_at = payload.len();
    for u in &native.used {
        let kind = match u.kind {
            ResourceType::Srv => 0,
            ResourceType::Sampler => 1,
            ResourceType::Cbv => 2,
            ResourceType::Uav => 3,
            _ => 255,
        };
        payload.push(kind);
        payload.extend_from_slice(&[0, 0, 0]);
        for value in [u.table_offset_dwords, u.lower_bound, u.stride] {
            payload.extend_from_slice(&value.to_le_bytes());
        }
        payload.extend_from_slice(&[u.dwords, u.user_data, u.slot, 0]);
    }
    put_u64(&mut payload, record_at + RECORD_USED, used_at as u64);
    put_u32(
        &mut payload,
        record_at + RECORD_COUNTS + 4,
        native.used.len() as u32,
    );

    let mut fssm = b"FSSM".to_vec();
    fssm.extend(0x101u32.to_le_bytes());
    fssm.extend((payload.len() as u64).to_le_bytes());
    fssm.extend(payload);
    fssm
}

/// `DXIL` part data: `XDAT` index with one `XBCH`-packed `FSSM` blob.
fn xdat_part(native: &NativeProgram) -> Vec<u8> {
    let fssm = fssm_blob(native);
    let packed = zlib_stored(&fssm);
    let mut blob = b"XBCH".to_vec();
    blob.extend(3u32.to_le_bytes());
    blob.extend((packed.len() as u64).to_le_bytes());
    blob.extend((fssm.len() as u64).to_le_bytes());
    blob.extend(packed);

    let mut out = vec![0u8; 0x18];
    out.extend_from_slice(b"XDAT");
    out.extend(1u32.to_le_bytes());
    out.extend(0x24u32.to_le_bytes());
    let offset = (out.len() + 12) as u32;
    out.extend(0x0Du32.to_le_bytes()); // KIND_NATIVE
    out.extend(offset.to_le_bytes());
    out.extend((blob.len() as u32).to_le_bytes());
    out.extend(blob);
    out
}

/// A `DXBC` container from parts, as the console hands one over.
fn build_container(parts: &[(FourCC, Vec<u8>)]) -> Vec<u8> {
    let table = 0x20 + 4 * parts.len();
    let total = table + parts.iter().map(|(_, d)| 8 + d.len()).sum::<usize>();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"DXBC");
    out.extend_from_slice(&[0; 16]);
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(parts.len() as u32).to_le_bytes());
    let mut offset = table;
    for (_, data) in parts {
        out.extend_from_slice(&(offset as u32).to_le_bytes());
        offset += 8 + data.len();
    }
    for (fourcc, data) in parts {
        out.extend_from_slice(&fourcc.0);
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(data);
    }
    out
}

fn native_program(words: Vec<u32>, wave64: bool) -> NativeProgram {
    NativeProgram {
        stage: HwStage::Cs,
        wave64,
        vgprs: 32,
        layout: vec![RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 16,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 0,
            slot: 0,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 4 << 1,
            threads: [64, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

fn container_of(native: &NativeProgram) -> Vec<u8> {
    build_container(&[(FourCC::DXIL, xdat_part(native))])
}

// ----- the phase split ------------------------------------------------------

fn time<T>(f: impl FnOnce() -> T) -> (T, Duration) {
    let start = Instant::now();
    let value = f();
    (value, start.elapsed())
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

/// The front end and the lowering, timed separately on the same bytes.
struct Split {
    parse: Duration,
    unpack: Duration,
    ir: Duration,
    structure: Duration,
    track: Duration,
    raise: Duration,
    emit: Duration,
    translate: Duration,
}

impl Split {
    fn front(&self) -> Duration {
        self.parse + self.unpack + self.ir + self.structure + self.track + self.raise
    }
}

fn measure(words: Vec<u32>, wave64: bool, options: Options) -> (usize, usize, Split) {
    let bytes = container_of(&native_program(words, wave64));
    let (parsed, parse) = time(|| Container::parse(&bytes).expect("parse"));
    let (native, unpack) = time(|| {
        let dxil = parsed.part(FourCC::DXIL).expect("the DXIL part");
        victory_shader::native_programs(dxil.data)
            .expect("unpack")
            .into_iter()
            .find(|p| p.stage == HwStage::Cs)
            .expect("a compute program")
    });
    let code = native.patched_code();
    let (built, ir) = time(|| ir::build(&code, native.wave64, native.vgprs).expect("ir::build"));
    let (st, structure) = time(|| structure::structure(&built).expect("structure"));
    let (res, track) =
        time(|| resource::track(&built, &native.layout, native.stage, Some(&st)).expect("track"));
    let (raised, raise) = time(|| io::raise(&built, &native).expect("io::raise"));
    let c = Container::parse(&bytes).expect("parse for emit");
    let (host, emit) =
        time(|| emit::emit_with(&c, &native, &built, &st, &raised, &res, options).expect("emit"));
    let (_, translate) = time(|| emit::translate_shader(&bytes, options).expect("translate"));
    (
        bytes.len(),
        host.dxil.len(),
        Split {
            parse,
            unpack,
            ir,
            structure,
            track,
            raise,
            emit,
            translate,
        },
    )
}

#[test]
fn the_phase_split_of_the_representative_container() {
    // The 74-78 KB anchor: the stored-block container grows ~4 B per console
    // word, so 18,000 words land in the measured class. The smaller points
    // show the per-instruction cost is flat (no superlinear term in size).
    for n in [4_000u32, 8_000, 18_000] {
        let (container_bytes, dxil_bytes, s) = measure(chain_words(n), false, Options::default());
        println!(
            "c57convert n={n} container={container_bytes}B dxil={dxil_bytes}B \
             front={:.3}ms parse={:.3} unpack={:.3} ir={:.3} structure={:.3} \
             track={:.3} raise={:.3} emit={:.3}ms translate={:.3}ms emit_per_kword={:.3}ms",
            ms(s.front()),
            ms(s.parse),
            ms(s.unpack),
            ms(s.ir),
            ms(s.structure),
            ms(s.track),
            ms(s.raise),
            ms(s.emit),
            ms(s.translate),
            ms(s.emit) / (f64::from(n) / 1000.0)
        );
    }
    let (container_bytes, _, _) = measure(chain_words(18_000), false, Options::default());
    assert!(
        (74_000..=79_000).contains(&container_bytes),
        "the anchor is the measured 74-78 KB container class: {container_bytes} B"
    );
}

// ----- the retry cascade, and the fix ---------------------------------------

/// The pre-fix wall times of the cascade on this host (debug profile, Apple
/// M4 Max), measured with the base tree (`31f7a686`) before the retry
/// batching landed. Each join redid the whole lowering once; the fix does it
/// twice. These are the recorded figures the benchmark diffs against.
const CASCADE_40_BEFORE_MS: f64 = 63.759;
const CASCADE_160_BEFORE_MS: f64 = 1039.228;

fn batch_cascade(diamonds: u32) -> (Duration, usize) {
    let native = native_program(section_words(diamonds), true);
    let bytes = container_of(&native);
    let (out, took) = time(|| {
        emit::translate_shader(
            &bytes,
            Options {
                host_wave32: true,
                ..Options::default()
            },
        )
    });
    match out {
        Ok(h) => (took, h.host.dxil.len()),
        Err(e) => (took, e.to_string().len()),
    }
}

#[test]
fn the_retry_cascade_is_batched() {
    // The shape is refused (the unmodelled section value reaches the store),
    // and it must stay refused with the same word: batching changes how many
    // passes find the failing joins, never which joins fail.
    let native = native_program(section_words(5), true);
    let error = emit::translate_shader(
        &container_of(&native),
        Options {
            host_wave32: true,
            ..Options::default()
        },
    )
    .expect_err("the unmodelled section value reaches the store");
    assert!(
        error
            .to_string()
            .contains("a whole-wave section step the simulation does not follow"),
        "the refusal is unchanged: {error}"
    );
    for diamonds in [1u32, 5, 10, 20, 40, 80, 160] {
        let (took, _) = batch_cascade(diamonds);
        println!(
            "c57convert cascade diamonds={diamonds} translate={:.3}ms",
            ms(took)
        );
    }
    // One pass names every join, so the cost grows with the program, not with
    // the joins. The base tree was quadratic (40 joins 63.8 ms, 160 joins
    // 1039.2 ms); a linear fix at 160 stays near four times its 40-join cost.
    let (small, _) = batch_cascade(40);
    let (large, _) = batch_cascade(160);
    println!(
        "c57convert cascade160 before={CASCADE_160_BEFORE_MS:.3}ms after={:.3}ms",
        ms(large)
    );
    assert!(
        ms(large) < 6.0 * ms(small) + 10.0,
        "linear in the work, not quadratic: 40 joins {:.2} ms, 160 joins {:.2} ms",
        ms(small),
        ms(large)
    );
}

// ----- the benchmark --------------------------------------------------------

#[test]
fn the_benchmark_prints_the_fixed_work_count() {
    const N: u32 = 4_000;
    const DIAMONDS: u32 = 40;
    let bytes = container_of(&native_program(chain_words(N), false));
    // Warm every allocator and code path once.
    let _ = emit::translate_shader(&bytes, Options::default()).expect("warm");
    let runs = 5;
    let mut best = Duration::MAX;
    for _ in 0..runs {
        let (_, took) = time(|| emit::translate_shader(&bytes, Options::default()).expect("run"));
        best = best.min(took);
    }
    let (cascade, _) = batch_cascade(DIAMONDS);
    println!(
        "c57convert bench chain n={N} words runs={runs} best={:.3}ms container={}B",
        ms(best),
        bytes.len()
    );
    println!(
        "c57convert bench cascade diamonds={DIAMONDS} before={CASCADE_40_BEFORE_MS:.3}ms \
         after={:.3}ms",
        ms(cascade)
    );
    assert!(
        best < Duration::from_secs(5),
        "the fixture translates: {best:?}"
    );
}

// ----- equivalence: pinned digests -----------------------------------------

/// FNV-1a 64, for a digest that needs no dependency.
fn fnv(data: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in data {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h
}

/// Every fixture shape's full emitted container digest, pinned. The change
/// only batches which phis a pass reports; it must not move a byte.
#[test]
fn every_fixture_digest_is_pinned() {
    let cases: Vec<(&str, Vec<u32>, Options)> = vec![
        ("chain-1", chain_words(1), Options::default()),
        ("chain-64", chain_words(64), Options::default()),
        ("chain-1000", chain_words(1000), Options::default()),
        ("branchy-200", branchy_words(200), Options::default()),
        (
            "section-5",
            section_words(5),
            Options {
                host_wave32: true,
                ..Options::default()
            },
        ),
        (
            "section-10",
            section_words(10),
            Options {
                host_wave32: true,
                ..Options::default()
            },
        ),
    ];
    let mut rows = Vec::new();
    for (name, words, options) in cases {
        let wave64 = name.starts_with("section");
        let bytes = container_of(&native_program(words, wave64));
        let out = emit::translate_shader(&bytes, options);
        let digest = match &out {
            Ok(h) => fnv(&h.host.dxil),
            Err(e) => {
                // A refusal is part of the fixture's identity too.
                eprintln!("c57convert digest {name} refused: {e}");
                0
            }
        };
        rows.push((name, out.is_ok(), digest));
    }
    for (name, ok, digest) in &rows {
        println!("c57convert digest {name} ok={ok} fnv={digest:#018x}");
    }
    // Pinned: the same bytes as the base tree (`31f7a686`) for every accepted
    // fixture, and the same named refusal (with its offset) for the two the
    // section step refuses.
    assert_eq!(
        rows,
        vec![
            ("chain-1", true, 0x084700b5649011cf),
            ("chain-64", true, 0xf7a7699cd56dd347),
            ("chain-1000", true, 0xa73d1741a8559571),
            ("branchy-200", true, 0x40c6867525a1a8d8),
            ("section-5", false, 0),
            ("section-10", false, 0),
        ]
    );
    // The refusal the batching must not move: the same words, at the same
    // store offsets as the base tree.
    for (diamonds, offset) in [(5u32, "0xf0"), (10, "0x17c")] {
        let words = native_program(section_words(diamonds), true);
        let error = emit::translate_shader(
            &container_of(&words),
            Options {
                host_wave32: true,
                ..Options::default()
            },
        )
        .expect_err("the unmodelled section value reaches the store");
        assert!(
            error.to_string().contains(offset)
                && error
                    .to_string()
                    .contains("a whole-wave section step the simulation does not follow"),
            "diamonds={diamonds}: {error}"
        );
    }
}

// ----- the host converter, when the x86_64 worker is present ----------------

fn converter_worker() -> Option<std::path::PathBuf> {
    if let Some(path) = std::env::var_os("VICTORY_IRCONVERTER_WORKER") {
        let path = std::path::PathBuf::from(path);
        return path.is_file().then_some(path);
    }
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()?
        .parent()?;
    let target = std::env::var_os("CARGO_TARGET_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| root.join("target"));
    let path = target.join("x86_64-apple-darwin/debug/victory-irconverter");
    path.is_file().then_some(path)
}

fn converter_library() -> Option<std::path::PathBuf> {
    if let Some(path) = std::env::var_os("VICTORY_METAL_IRCONVERTER") {
        let path = std::path::PathBuf::from(path);
        return path.is_file().then_some(path);
    }
    if let Some(root) = std::env::var_os("D3DMETAL_RES") {
        let path = std::path::PathBuf::from(root).join("libmetalirconverter.dylib");
        if path.is_file() {
            return Some(path);
        }
    }
    let path = std::path::PathBuf::from(std::env::var_os("HOME")?).join(
        "Library/Caches/victory-macos/target/wine-cx/lib/external/\
         D3DMetal.framework/Versions/A/Resources/libmetalirconverter.dylib",
    );
    path.is_file().then_some(path)
}

/// The host converter call (DXIL -> serialized metallib) on the same 74-78 KB
/// class, including the x86_64 worker's own process start. Skipped when the
/// worker or Apple's converter library is absent.
#[test]
#[cfg(target_os = "macos")]
fn the_host_converter_call_is_measured_when_the_worker_exists() {
    let (Some(worker), Some(library)) = (converter_worker(), converter_library()) else {
        println!(
            "c57convert converter=skipped (no x86_64 victory-irconverter or libmetalirconverter)"
        );
        return;
    };
    let host = emit::translate_shader(
        &container_of(&native_program(chain_words(18_000), false)),
        Options::default(),
    )
    .expect("translate");
    let dir = std::env::temp_dir().join(format!("victory-c57-convert-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("temp directory");
    let input = dir.join("cs.dxil");
    let output = dir.join("cs.metallib");
    std::fs::write(&input, &host.host.dxil).expect("write the host DXIL");
    let start = Instant::now();
    let status = std::process::Command::new(&worker)
        .arg("--converter")
        .arg(&library)
        .arg("--entry")
        .arg("main")
        .arg(&input)
        .arg(&output)
        .status()
        .expect("run victory-irconverter");
    let took = start.elapsed();
    let bytes = std::fs::metadata(&output).map(|m| m.len()).unwrap_or(0);
    let _ = std::fs::remove_dir_all(&dir);
    println!(
        "c57convert converter=ok dxil={}B metallib={bytes}B wall={:.1}ms",
        host.host.dxil.len(),
        ms(took)
    );
    assert!(status.success(), "the converter refused the host DXIL");
    assert!(bytes > 0, "the converter wrote no metallib");
}

/// The fixture is the shape it claims: the decoder sees the dependency chain,
/// and the emitted container is a real DXIL module.
#[test]
fn the_fixture_is_the_claimed_shape() {
    let words = chain_words(8);
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let decoded = victory_shader::gfx10::decode(&code).expect("the fixture decodes");
    let adds = decoded
        .iter()
        .filter(|i| i.name() == Some("v_add_nc_u32"))
        .count();
    assert_eq!(adds, 8, "eight adds");
    let host = emit::translate_shader(
        &container_of(&native_program(chain_words(8), false)),
        Options::default(),
    )
    .expect("translate");
    assert!(host.host.dxil.windows(4).any(|w| w == b"DXIL"));
    let parsed = dxbc::Container::parse(&host.host.dxil).expect("the emitted container parses");
    assert!(parsed.part(FourCC::DXIL).is_some());
}
