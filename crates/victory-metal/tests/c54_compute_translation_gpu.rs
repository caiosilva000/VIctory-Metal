//! Cycle 54 (C54-COMPUTE-DXIL): a **compute** console container reaches the
//! translation path, and what it lifts to is accepted by the real IRConverter.
//!
//! Boot #168 (`.swarm/logs/c53-boot168/`) had 169 compute PSOs refused and
//! 132,330 compute dispatches with them, on the word
//! `DXIL translation failed: the compute stage's console container carries no
//! real DXIL module (a bitcode size below 512 bytes is a stub) and it did not
//! translate`. The container family is not the gap: the `DXIL` part carries the
//! console's own GFX10 compute program in the `FSSM` payload's compute slot
//! (`payload + 0x60`, program header kind 5), `victory_shader::native_programs`
//! reads it, and the emitter's compute lowering runs on it. This harness holds
//! that to the bytes: it builds the smallest container of that family (stub
//! bitcode, one compute-slot record), translates it, and takes the result
//! through the same x86_64 `ProcessWorker` the runtime registers through.
//!
//! The container is **constructed**, not captured: no title shader bytes are in
//! the repository. The fields are the ones the parsers read and nothing else:
//! `DXBC` header and one part offset; a `DXIL` part holding the program header
//! (kind 5, SM 6.6), the `XDAT` table with one kind-0x0d entry, the
//! `XBCH`-wrapped (real zlib) `FSSM` payload, and a 4-byte stub bitcode where a
//! stripped container keeps one; one FSSM record in the compute slot with its
//! code/size/flags/VGPRs dwords and the compute stage data (`COMPUTE_PGM_RSRC2`
//! and the 64-thread group). The GFX10 code itself is synthetic (the same two
//! one-console-wave LDS shapes `victory_shader`'s own lowering tests use).
//!
//! Verdicts print as `c54dxil verdict: case=<name> status=<n>`: `0` converts,
//! `1` is a refusal (the converter's own text follows), `skip` means no
//! converter worker/library was available on this machine. No GPU device is
//! opened: the converter is a process, so this is a CPU proof through the real
//! translate + converter chain rather than a Metal-dispatch proof.
//!
//! Run it under the GPU lock anyway (the converter worker is one x86_64
//! process and other GPU suites must not race it):
//!
//! ```text
//! .swarm/bin/gpu-lock --lock /tmp/victory-gpu.lock --wait 2400 -- \
//!   .swarm/bin/timeout-guard 300 cargo test -p victory-metal \
//!   --target aarch64-apple-darwin --test c54_compute_translation_gpu
//! ```

#![cfg(target_os = "macos")]

use std::path::PathBuf;

use victory_metal::macos::cache::TranslationOptions;
use victory_metal::macos::irconverter::{ProcessWorker, translate_dxil_with};
use victory_shader::emit::{Options, translate_shader};
use victory_shader::native::StageIo;
use victory_shader::{Container, FourCC, HwStage, native_programs};

/// The converter's compute stage code (`IRObjectGetMetalIRShaderStage`).
const CS_STAGE: u32 = 8;

const V_LSHLREV_V1_2_V0: u32 = 0x3402_0082; // v_lshlrev_b32 v1, 2, v0
const SAVE_EXEC: u32 = 0xBE80_047E; // s_mov_b64 s[0:1], exec
const CMPX_V0_EQ_0: u32 = 0x7DA4_0080; // v_cmpx_eq_u32 exec, 0, v0
const RESTORE_EXEC: u32 = 0xBEFE_0400; // s_mov_b64 exec, s[0:1]
const DS_WRITE_V1_V0: [u32; 2] = [0xD834_0000, 0x0000_0001]; // ds_write_b32 v1, v0
const DS_READ_V2_V1_4: [u32; 2] = [0xD8D8_0004, 0x0200_0001]; // ds_read_b32 v2, v1 offset:4
const S_ENDPGM: u32 = 0xBF81_0000;

/// `s_cbranch_execz` over the next `words` words.
const fn skip(words: u32) -> u32 {
    0xBF88_0000 | words
}

/// A one-console-wave LDS write and read with **no** divergence between them:
/// the group barrier both host halves need can be placed, so the halves
/// lowering admits this program.
fn synced_lds() -> Vec<u32> {
    let mut w = vec![V_LSHLREV_V1_2_V0];
    w.extend(DS_WRITE_V1_V0);
    w.extend(DS_READ_V2_V1_4);
    w.push(S_ENDPGM);
    w
}

/// The same accesses under a per-lane branch: no lane-wide point exists for
/// the barrier, so the halves lowering refuses it by name. That refusal is the
/// shape the boot's 60 `LDS one console wave64 shares without barriers`
/// compute warnings had; it is kept, not translated wrong.
fn divergent_lds() -> Vec<u32> {
    let mut w = vec![V_LSHLREV_V1_2_V0, SAVE_EXEC, CMPX_V0_EQ_0, skip(4)];
    w.extend(DS_WRITE_V1_V0);
    w.extend(DS_READ_V2_V1_4);
    w.push(RESTORE_EXEC);
    w.push(S_ENDPGM);
    w
}

/// A console `DXBC` container of the refused family: stub `DXIL` bitcode beside
/// the `XDAT`-indexed GFX10 compute program in the FSSM compute slot.
fn console_compute(code: &[u32]) -> Vec<u8> {
    const RECORD: usize = 0x54;
    const STAGE_DATA: usize = 0x40;
    const SLOT_CS: usize = 0x60;
    const ABSENT: u64 = 0xDEAD_BEEF_DEAD_BEEF;
    let words = |w: &[u32]| w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();

    // FSSM payload: six graphics slots, then the compute record at +0x60.
    let mut payload = 6u64.to_le_bytes().to_vec();
    payload.resize(SLOT_CS + 8, 0);
    for at in [0x08, 0x10, 0x18, 0x20, 0x28, 0x30, 0x48, 0x60] {
        payload[at..at + 8].copy_from_slice(&ABSENT.to_le_bytes());
    }
    let record = payload.len();
    payload[SLOT_CS..SLOT_CS + 8].copy_from_slice(&(record as u64).to_le_bytes());
    let code_at = record + RECORD + STAGE_DATA;
    payload.extend_from_slice(&(code_at as u64).to_le_bytes());
    payload.extend_from_slice(&(code.len() as u64 * 4).to_le_bytes());
    payload.resize(record + 0x48, 0); // flags at +0x14 stay 0: wave64
    payload.extend_from_slice(&512u32.to_le_bytes()); // +0x4c LDS bytes
    payload.extend_from_slice(&32u32.to_le_bytes()); // +0x50 VGPRs used
    payload.resize(record + RECORD, 0);
    // Stage data: COMPUTE_PGM_RSRC2 at +0x24 (one 512-byte LDS granule), the
    // 64-thread group at +0x28.
    payload.resize(record + RECORD + STAGE_DATA, 0);
    let rsrc2 = 1u32 << 15 | 2 << 1;
    let at = record + RECORD;
    payload[at + 0x24..at + 0x28].copy_from_slice(&rsrc2.to_le_bytes());
    for (i, n) in [64u32, 1, 1].into_iter().enumerate() {
        let at = at + 0x28 + 4 * i;
        payload[at..at + 4].copy_from_slice(&n.to_le_bytes());
    }
    payload.extend(words(code));

    let mut fssm = b"FSSM".to_vec();
    fssm.extend_from_slice(&0x101u32.to_le_bytes());
    fssm.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    fssm.extend_from_slice(&payload);

    let stream = miniz_oxide::deflate::compress_to_vec_zlib(&fssm, 6);
    let mut xbch = b"XBCH".to_vec();
    xbch.extend_from_slice(&3u32.to_le_bytes());
    xbch.extend_from_slice(&(stream.len() as u64).to_le_bytes());
    xbch.extend_from_slice(&(fssm.len() as u64).to_le_bytes());
    xbch.extend_from_slice(&stream);

    // The `DXIL` part: program header (kind 5, SM 6.6), the XDAT table, the
    // blob, then the 4-byte stub a stripped container keeps as its bitcode.
    let mut part = vec![0u8; 0x18];
    part[..4].copy_from_slice(&(5u32 << 16 | 6 << 4 | 6).to_le_bytes());
    part[8..12].copy_from_slice(b"DXIL");
    part[0x0c..0x10].copy_from_slice(&1u32.to_le_bytes());
    part.extend_from_slice(b"XDAT");
    part.extend_from_slice(&1u32.to_le_bytes());
    part.extend_from_slice(&0x24u32.to_le_bytes());
    let entry = part.len();
    part.extend_from_slice(&[0u8; 12]);
    let blob_at = part.len();
    part.extend_from_slice(&xbch);
    let stub_at = part.len();
    part.extend_from_slice(&[0x42, 0x43, 0xC0, 0xDE]);
    // The size dword counts whole dwords (the deflated blob is any length).
    while part.len() % 4 != 0 {
        part.push(0);
    }
    part[entry..entry + 4].copy_from_slice(&0x0du32.to_le_bytes());
    part[entry + 4..entry + 8].copy_from_slice(&(blob_at as u32).to_le_bytes());
    part[entry + 8..entry + 12].copy_from_slice(&(xbch.len() as u32).to_le_bytes());
    part[0x10..0x14].copy_from_slice(&((stub_at - 8) as u32).to_le_bytes());
    part[0x14..0x18].copy_from_slice(&4u32.to_le_bytes());
    let dwords = (part.len() / 4) as u32;
    part[4..8].copy_from_slice(&dwords.to_le_bytes());

    let total = 0x20 + 4 + 8 + part.len();
    let mut out = b"DXBC".to_vec();
    out.extend_from_slice(&[0; 16]);
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&0x24u32.to_le_bytes());
    out.extend_from_slice(&FourCC::DXIL.0);
    out.extend_from_slice(&(part.len() as u32).to_le_bytes());
    out.extend_from_slice(&part);
    assert_eq!(out.len(), total);
    out
}

/// The options the Windows guest translates compute with under Wine: the host
/// is queried as 32-lane (`host_wave32`) and D3DMetal is believed to run a
/// wave64 program in 32-lane waves (`narrow_waves`), so the halves lowering is
/// active (ADR-025a pairs them).
fn wine_options() -> Options {
    Options {
        narrow_waves: true,
        host_wave32: true,
        ..Options::default()
    }
}

/// The x86_64 Rosetta converter worker and the x86_64 IRConverter library.
fn converter_paths() -> Result<(PathBuf, PathBuf), String> {
    let worker = std::env::var_os("VICTORY_IRCONVERTER_WORKER")
        .map(PathBuf::from)
        .filter(|p| p.is_file())
        .or_else(|| {
            let p = workspace_root()?.join("target/x86_64-apple-darwin/debug/victory-irconverter");
            p.is_file().then_some(p)
        })
        .ok_or_else(|| {
            "no x86_64 victory-irconverter worker: build it with \
             `cargo build -p victory-metal --bin victory-irconverter \
             --target x86_64-apple-darwin` or set VICTORY_IRCONVERTER_WORKER"
                .to_string()
        })?;
    let library = std::env::var_os("VICTORY_METAL_IRCONVERTER")
        .map(PathBuf::from)
        .filter(|p| p.is_file())
        .or_else(|| {
            std::env::var_os("D3DMETAL_RES")
                .map(|root| PathBuf::from(root).join("libmetalirconverter.dylib"))
                .filter(|p| p.is_file())
        })
        .or_else(|| {
            let p = PathBuf::from(std::env::var_os("HOME")?).join(
                "Library/Caches/victory-macos/target/wine-cx/lib/external/\
                 D3DMetal.framework/Versions/A/Resources/libmetalirconverter.dylib",
            );
            p.is_file().then_some(p)
        })
        .ok_or_else(|| {
            "no libmetalirconverter.dylib (set VICTORY_METAL_IRCONVERTER or D3DMETAL_RES)"
                .to_string()
        })?;
    Ok((worker, library))
}

fn workspace_root() -> Option<PathBuf> {
    // `CARGO_MANIFEST_DIR` is `crates/victory-metal`; the workspace is two up.
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .map(PathBuf::from)
}

/// Converts one translated compute container with the real converter.
///
/// `Ok` is status 0; `Err` is the converter's own diagnostic.
fn convert(worker: &PathBuf, library: &PathBuf, dxil: &[u8]) -> Result<(), String> {
    let worker = ProcessWorker::new(worker.clone(), library.clone());
    translate_dxil_with(
        None,
        &worker,
        dxil,
        "main",
        CS_STAGE,
        None,
        &TranslationOptions::default(),
        &[],
    )
    .map(|outcome| outcome.metallib)
    .map(|_| ())
    .map_err(|error| error.to_string())
}

/// The container is read as a compute container before anything is lowered:
/// program header kind 5, one `HwStage::Cs` record in the compute slot, a
/// 4-byte stub bitcode.
#[test]
fn the_container_carries_a_console_compute_program() {
    let raw = console_compute(&synced_lds());
    let c = Container::parse(&raw).expect("c54dxil: the constructed container parses");
    let part = c.part(FourCC::DXIL).expect("c54dxil: a DXIL part");
    let programs = native_programs(part.data).expect("c54dxil: the XDAT/FSSM blob decodes");
    assert_eq!(programs.len(), 1, "c54dxil: one program in the part");
    let threads = match &programs[0].io {
        StageIo::Cs(cs) => cs.threads,
        other => panic!("c54dxil: a compute record, got {other:?}"),
    };
    assert_eq!(
        (programs[0].stage, programs[0].wave64, threads),
        (HwStage::Cs, true, [64, 1, 1]),
        "c54dxil: compute slot at payload + 0x60, kind 5, wave64, 64 threads"
    );
    assert_eq!(
        victory_shader::dxil::DxilProgram::parse(part.data)
            .expect("c54dxil: a program header")
            .bitcode
            .len(),
        4,
        "c54dxil: the bitcode is a 4-byte stub, so nothing was passed through"
    );
    println!("c54dxil verdict: case=container status=0");
}

/// A genuinely unlowerable compute container still refuses by name (never a
/// zero stub, never a dropped dispatch).
#[test]
fn an_unlowerable_compute_container_refuses_by_name() {
    let word = translate_shader(&console_compute(&divergent_lds()), wine_options())
        .expect_err("c54dxil: a divergent one-wave LDS has no barrier to place")
        .to_string();
    assert!(
        word.contains("LDS one console wave64 shares without barriers"),
        "c54dxil: the measured family, got {word}"
    );
    println!("c54dxil verdict: case=refused status=1 ({word})");
}

/// The positive end of the chain: a compute container the halves lowering
/// admits is translated by `victory_shader` and the **real** IRConverter
/// accepts the result (status 0).
#[test]
fn a_lowerable_compute_container_converts() {
    let raw = console_compute(&synced_lds());
    let translated = match translate_shader(&raw, wine_options()) {
        Ok(translated) => translated,
        Err(error) => panic!("c54dxil: the synced one-wave LDS program must lower: {error}"),
    };
    let dxil = translated.host.dxil;
    assert!(
        victory_shader::dxil::DxilProgram::parse(
            Container::parse(&dxil)
                .expect("c54dxil: the translation is a container")
                .part(FourCC::DXIL)
                .expect("c54dxil: with a DXIL part")
                .data
        )
        .expect("c54dxil: and a program header")
        .bitcode
        .len()
            >= 512,
        "c54dxil: the emitter writes a real module, not a stub"
    );

    let (worker, library) = match converter_paths() {
        Ok(paths) => paths,
        Err(reason) => {
            eprintln!("c54dxil verdict: case=convert status=skip ({reason})");
            return;
        }
    };
    match convert(&worker, &library, &dxil) {
        Ok(()) => println!("c54dxil verdict: case=convert status=0"),
        Err(error) => panic!("c54dxil: IRConverter refused the compute module: {error}"),
    }
}

/// A container with no program indexed is refused by the lowering itself, so
/// the pipeline's own named refusal is what a registration reaches.
#[test]
fn a_container_without_a_program_is_refused() {
    let mut raw = console_compute(&synced_lds());
    let xdat = raw
        .windows(4)
        .position(|w| w == b"XDAT")
        .expect("c54dxil: the part has an XDAT table");
    raw[xdat + 12..xdat + 16].copy_from_slice(&0x0au32.to_le_bytes());
    let word = translate_shader(&raw, wine_options())
        .expect_err("c54dxil: no native program means no translation")
        .to_string();
    assert!(
        word.contains("without a vertex, pixel, compute, mesh or amplification program"),
        "c54dxil: the lowering's named refusal, got {word}"
    );
    println!("c54dxil verdict: case=no-program status=1 ({word})");
}
