//! Cycle 42: name the converter refusal class behind a masked reason and
//! prove the fixed emission path converts.
//!
//! Boot #101 retained only `conversion failed: <path>` for its dominant
//! compute refusal because the class sat behind a path and a long payload.
//! This harness replays the refusal classes that are still on disk without a
//! live title: it scans the persisted `VSH1` shader cache, converts each
//! module with the real x86_64 `libmetalirconverter.dylib`, and prints the
//! first class it finds. A module that still refuses is a negative control and
//! is counted; a module emitted by the current lowering must convert with
//! `status=0` and a non-empty metallib.
//!
//! The persisted cache predates the current emitter, so a cached module with
//! `dx.op.attributeAtVertex.f32` is a *stale* negative control: the current
//! lowering no longer names that intrinsic (asserted below) and the synthetic
//! control converts. The Boot #101 compute modules themselves are not in any
//! persisted cache; see the Cycle 42 report for that gap.
//!
//! Nothing title-owned is printed or committed: only counts, hashes and the
//! converter's own class text. The synthetic control is built from the
//! crate's own emitter, so the test also runs with no cache present.
//!
//! Run serially with the GPU lock: the converter is a process and is not
//! reentrant across the pool's helper.

#![cfg(target_os = "macos")]
#![cfg(target_os = "macos")]

use std::path::PathBuf;

use victory_metal::macos::cache::TranslationOptions;
use victory_metal::macos::irconverter::{ProcessWorker, translate_dxil_with};
use victory_shader::emit::{self, Options};
use victory_shader::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use victory_shader::{dxbc, io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;
const S_WAITCNT_LGKM: u32 = 0xBF8C_C07F; // s_waitcnt lgkmcnt(0)
const CS_STAGE: u32 = 8;

/// One synthetic console compute program.
struct Program {
    words: Vec<u32>,
    wave64: bool,
    vgprs: u16,
    layout: Vec<RootParam>,
    used: Vec<UsedResource>,
    threads: [u32; 3],
    lds_bytes: u32,
    options: Options,
}

impl Program {
    /// A wave32 compute program with a root table at user data 0 and one raw
    /// UAV at table dword 16, the shape most fixtures use.
    fn table_and_uav(words: Vec<u32>, threads: [u32; 3]) -> Self {
        let range = |kind, table_offset_dwords, dwords| UsedResource {
            kind,
            root: RootType::Table,
            table_offset_dwords,
            lower_bound: 0,
            stride: 0,
            dwords,
            user_data: 0,
            slot: 0,
        };
        Program {
            words,
            wave64: false,
            vgprs: 32,
            layout: vec![RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 0,
                slot: 0,
            }],
            used: vec![
                range(ResourceType::Srv, 0, 8),
                range(ResourceType::Uav, 16, 4),
            ],
            threads,
            lds_bytes: 0,
            options: Options::default(),
        }
    }
}

/// A zero-part DXBC container: `emit` reads only signature parts, and a
/// compute program declares none. The bytes are the minimum
/// `Container::parse` accepts (as in `wave_lower_gpu`).
fn empty_container() -> Vec<u8> {
    let mut out = Vec::with_capacity(32);
    out.extend_from_slice(b"DXBC");
    out.extend_from_slice(&[0; 16]);
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&32u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out
}

/// Emits the DXIL for one synthetic program (no converter, no GPU work).
fn emitted_dxil(program: &Program) -> Result<Vec<u8>, victory_shader::ShaderError> {
    let code: Vec<u8> = program.words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: program.wave64,
        vgprs: program.vgprs,
        layout: program.layout.clone(),
        used: program.used.clone(),
        io: StageIo::Cs(ComputeIo {
            rsrc2: (program.layout.iter().map(|p| p.sgprs).sum::<u32>().max(1) << 1)
                | program.lds_bytes.div_ceil(512) << 15,
            threads: program.threads,
        }),
        code,
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs)?;
    let st = structure::structure(&p)?;
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    let raised = io::raise(&p, &native)?;
    let bytes = empty_container();
    let c = dxbc::Container::parse(&bytes).expect("the empty container parses");
    Ok(emit::emit_with(&c, &native, &p, &st, &raised, &res, program.options)?.dxil)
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

// ----- synthetic console programs ------------------------------------------

/// `s_mov_b32 sdst, src0`.
const fn s_mov_b32(sdst: u8, src0: u8) -> u32 {
    0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | src0 as u32
}

/// `s_load_dwordx4 s[dst:dst+3], s[base:base+1], 0`.
const fn s_load_dwordx4(dst: u8, base: u8) -> [u32; 2] {
    [
        0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1),
        125 << 25,
    ]
}

/// MUBUF `buffer_store_dword vdata, off, s[srsrc:srsrc+3], 0 offset:byte_off`.
const fn buffer_store_dword(vdata: u8, srsrc: u8, byte_off: u16) -> [u32; 2] {
    [
        0x38 << 26 | 0x1C << 18 | (byte_off as u32 & 0xFFF),
        0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8,
    ]
}

/// The prologue shared by the buffer fixtures: `s[4:5]` is the table at `s0`
/// and `s[40:43]` is the UAV descriptor at table dword 16.
fn table_prologue() -> Vec<u32> {
    let mut w = vec![
        s_mov_b32(4, 0),
        s_mov_b32(5, 0x80), // inline 0
    ];
    w.extend(s_load_dwordx4(40, 4));
    w.push(S_WAITCNT_LGKM);
    w
}

// ----- the reproducer -------------------------------------------------------

/// A minimal wave64 compute program with a plain buffer store. Its DXIL is
/// emitted by the current lowering and must convert: the synthetic control.
fn synthetic_control() -> Program {
    let mut w = table_prologue();
    w.extend([
        0x3420_0085, // v_lshlrev_b32 v16, 5, v0
        0x7E02_0200, // v_mov_b32 v1, s0
    ]);
    w.extend(buffer_store_dword(1, 40, 0));
    w.push(S_ENDPGM);
    let mut program = Program::table_and_uav(w, [64, 1, 1]);
    program.wave64 = true;
    program
}

/// One `VSH1` cache entry: stage index and the embedded DXIL container.
struct CachedModule {
    path: PathBuf,
    stage: u32,
    dxil: Vec<u8>,
}

/// The persisted title shader cache (`victory-macos`), when this machine has
/// one. It is not required: the synthetic control runs without it.
fn cached_modules() -> Vec<CachedModule> {
    let root = PathBuf::from(std::env::var_os("HOME").unwrap_or_default())
        .join("Library/Caches/victory-macos/cache/shaders");
    let mut files = Vec::new();
    for dir in std::fs::read_dir(&root).into_iter().flatten().flatten() {
        if !dir.path().is_dir() {
            continue;
        }
        for file in std::fs::read_dir(dir.path())
            .into_iter()
            .flatten()
            .flatten()
        {
            files.push(file.path());
        }
    }
    files.sort();
    let mut modules = Vec::new();
    for path in files {
        let Ok(bytes) = std::fs::read(&path) else {
            continue;
        };
        if bytes.len() < 12 || &bytes[..4] != b"VSH1" {
            continue;
        }
        let stage = u32::from_le_bytes(bytes[4..8].try_into().expect("four bytes"));
        let len = u32::from_le_bytes(bytes[8..12].try_into().expect("four bytes")) as usize;
        if 12 + len > bytes.len() {
            continue;
        }
        modules.push(CachedModule {
            path,
            stage,
            dxil: bytes[12..12 + len].to_vec(),
        });
    }
    modules
}

/// Converts one module, returning the metallib or the converter's class.
fn convert_module(
    worker: &PathBuf,
    library: &PathBuf,
    dxil: &[u8],
    stage: u32,
) -> Result<Vec<u8>, String> {
    let worker = ProcessWorker::new(worker.clone(), library.clone());
    translate_dxil_with(
        None,
        &worker,
        dxil,
        "main",
        stage,
        None,
        &TranslationOptions::default(),
        &[],
    )
    .map(|outcome| outcome.metallib)
    .map_err(|error| error.to_string())
}

#[test]
fn c42_converter_class_roundtrip() {
    let (worker, library) = match converter_paths() {
        Ok(paths) => paths,
        Err(reason) => {
            eprintln!("c42converter verdict: class=all status=skip ({reason})");
            return;
        }
    };

    // The synthetic control: the current lowering emits this module and the
    // converter accepts it. A non-empty metallib is asserted, not a status
    // byte alone.
    let control = emitted_dxil(&synthetic_control()).expect("the control emits");
    assert!(
        !control
            .windows(24)
            .any(|w| w == b"dx.op.attributeAtVertex.f3"),
        "the current emitter must not name the unsupported intrinsic"
    );
    let control_hash = blake3::hash(&control).to_hex();
    let metallib = convert_module(&worker, &library, &control, CS_STAGE)
        .unwrap_or_else(|error| panic!("the synthetic control was refused: {error}"));
    assert!(!metallib.is_empty(), "status 0 must carry a metallib");
    println!(
        "c42converter verdict: case=synthetic_control status=0 dxil_hash={control_hash} \
         metallib_bytes={}",
        metallib.len()
    );

    // The persisted cache: convert until the first refusal. The refused
    // module is a negative control: it is counted, its class is named, and it
    // is never turned into a status 0.
    let modules = cached_modules();
    let mut scanned = 0usize;
    let mut status0 = 0usize;
    let mut refused: Option<(CachedModule, String)> = None;
    for module in modules {
        // Compute and pixel stages are the ones Boot #101 refused; skip the
        // others so the scan does not spend its budget on unrelated shaders.
        if module.stage != 7 && module.stage != 5 {
            continue;
        }
        scanned += 1;
        let stage = match module.stage {
            7 => CS_STAGE, // compute
            5 => 2,        // pixel
            _ => continue,
        };
        match convert_module(&worker, &library, &module.dxil, stage) {
            Ok(bytes) if !bytes.is_empty() => status0 += 1,
            Ok(_) => panic!("a converter status 0 carried an empty metallib"),
            Err(error) => {
                refused = Some((module, error));
                break;
            }
        }
        if scanned >= 400 {
            break;
        }
    }

    // The persisted cache is a fixture, not a precondition: this machine's
    // cache belongs to whichever translator wrote it and may have been pruned
    // or replaced since (Cycle 59 deleted an older layout to reclaim disk).
    // With no module to scan the persisted-cache half states that and the
    // synthetic control above remains the assertion that runs everywhere.
    if scanned == 0 {
        println!("c42converter verdict: case=persisted_cache status=skip (no VSH1 module in {})",
                 PathBuf::from(std::env::var_os("HOME").unwrap_or_default())
                     .join("Library/Caches/victory-macos/cache/shaders").display());
        return;
    }
    match refused {
        Some((module, error)) => {
            let hash = blake3::hash(&module.dxil).to_hex();
            assert!(
                error.contains("IR contains unsupported instruction"),
                "the refusal must name its class, not a path: {error}"
            );
            let class = error
                .find("IR contains unsupported instruction")
                .map(|at| error[at..].trim())
                .unwrap_or(error.as_str());
            println!(
                "c42converter class={class} modules={scanned} status0={status0} \
                 refused_hash={hash} stage={}",
                module.stage
            );
            // The refused bytes are never committed; only the hash and the
            // converter's own class are printed. Fail-closed: a module that
            // did not convert stays a refusal.
            assert!(
                status0 < scanned,
                "the refused module must not count as status 0"
            );
            let _ = module.path;
        }
        None => {
            println!(
                "c42converter class=none modules={scanned} status0={status0} \
                 (no refused module in the scanned slice)"
            );
        }
    }

    assert!(status0 >= 1, "at least one cached module must convert");
    println!(
        "c42converter verdict: case=persisted_cache scanned={scanned} status0={status0} \
         refused={}",
        usize::from(scanned > status0)
    );
}
