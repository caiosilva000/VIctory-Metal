//! Cycle 42: a module that names a console driver-library helper (`xbox.*`)
//! converts through the console-ISA translation.
//!
//! Boot #102d's dominant compute refusal is Apple's AIR link naming an
//! undefined `xbox.*` symbol. The module Apple is given is the title's own
//! DXIL, which calls a helper the console driver links and this host has no
//! definition for. The same container also carries the console GFX10 program
//! (`XDAT`), and `victory_shader::emit` lowers that program to standard DXIL,
//! which names no helper. `select_stage_program` therefore prefers the
//! emitter's translation for exactly this class
//! ([`victory_shader::xbox_helpers::needs_console_isa`]).
//!
//! This harness synthesizes the whole shape without any console payload: a
//! console compute program is emitted by the crate's own emitter, one of the
//! emitted module's `dx.op.*` declarations is renamed to an `xbox.*` name of
//! the same length (the `rename_symbol` fixture precedent), and the resulting
//! module is wrapped in an `XDAT` container beside that console program. Two
//! outcomes are measured with the real x86_64 `libmetalirconverter.dylib`:
//!
//! * forwarded as is (what the old selection did), the module is refused;
//! * translated from its console ISA (what the new selection does), it
//!   converts with `status=0` and a non-empty metallib.
//!
//! A clean module is the positive control: the converter still returns
//! `status=0`, so the harness proves both answers come from the bytes, not
//! from a blanket setting. Nothing title-owned is read, printed or committed.
//!
//! Run serially, under the GPU lock: every case starts the x86_64 converter
//! process.

#![cfg(target_os = "macos")]

use std::path::PathBuf;

use victory_metal::macos::cache::TranslationOptions;
use victory_metal::macos::irconverter::{ProcessWorker, translate_dxil_with};
use victory_shader::emit::{self, Options};
use victory_shader::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use victory_shader::{dxbc, io, ir, resource, structure, xbox_helpers};

const S_ENDPGM: u32 = 0xBF81_0000;
const S_WAITCNT_LGKM: u32 = 0xBF8C_C07F; // s_waitcnt lgkmcnt(0)
const CS_STAGE: u32 = 8;

/// One synthetic console compute program.
struct Program {
    words: Vec<u32>,
    vgprs: u16,
    layout: Vec<RootParam>,
    used: Vec<UsedResource>,
    threads: [u32; 3],
}

impl Program {
    /// A root table at user data 0 and one raw UAV at table dword 16.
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
        Self {
            words,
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
        }
    }
}

/// A zero-part DXBC container: `emit` reads only signature parts, and a
/// compute program declares none.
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

fn native_of(program: &Program) -> NativeProgram {
    let code: Vec<u8> = program.words.iter().flat_map(|w| w.to_le_bytes()).collect();
    NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: program.vgprs,
        layout: program.layout.clone(),
        used: program.used.clone(),
        io: StageIo::Cs(ComputeIo {
            rsrc2: (program.layout.iter().map(|p| p.sgprs).sum::<u32>().max(1) << 1),
            threads: program.threads,
        }),
        code,
    }
}

/// Emits the DXIL container for one synthetic program (no converter, no GPU).
fn emitted_dxil(program: &Program) -> Result<Vec<u8>, victory_shader::ShaderError> {
    let native = native_of(program);
    let p = ir::build(&native.code, native.wave64, native.vgprs)?;
    let st = structure::structure(&p)?;
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    let raised = io::raise(&p, &native)?;
    let bytes = empty_container();
    let c = dxbc::Container::parse(&bytes).expect("the empty container parses");
    Ok(emit::emit_with(&c, &native, &p, &st, &raised, &res, Options::default())?.dxil)
}

// ----- synthetic console programs ------------------------------------------

const fn s_mov_b32(sdst: u8, src0: u8) -> u32 {
    0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | src0 as u32
}

const fn s_load_dwordx4(dst: u8, base: u8) -> [u32; 2] {
    [
        0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1),
        125 << 25,
    ]
}

const fn buffer_store_dword(vdata: u8, srsrc: u8, byte_off: u16) -> [u32; 2] {
    [
        0x38 << 26 | 0x1C << 18 | (byte_off as u32 & 0xFFF),
        0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8,
    ]
}

/// The prologue: `s[4:5]` is the table at s0 and `s[40:43]` the UAV
/// descriptor at table dword 16.
fn table_prologue() -> Vec<u32> {
    let mut w = vec![s_mov_b32(4, 0), s_mov_b32(5, 0x80)];
    w.extend(s_load_dwordx4(40, 4));
    w.push(S_WAITCNT_LGKM);
    w
}

/// A wave32 compute program with one buffer store: the console half of the
/// fixture.
fn console_program() -> Program {
    let mut w = table_prologue();
    w.extend([
        0x3420_0085, // v_lshlrev_b32 v16, 5, v0
        0x7E02_0200, // v_mov_b32 v1, s0
    ]);
    w.extend(buffer_store_dword(1, 40, 0));
    w.push(S_ENDPGM);
    Program::table_and_uav(w, [64, 1, 1])
}

// ----- the console container ----------------------------------------------

/// `DXIL` part data: program header, an `XDAT` index naming one packed native
/// compute program, then the module's own bitcode.
///
/// The layout is the documented one (`victory_shader::native`): the record is
/// in the compute slot (`0x60`) and its stage data starts at `record + 0x54`.
/// Only the fields the parser reads are written; everything else is zero.
fn console_part(program: &Program, bitcode: &[u8]) -> Vec<u8> {
    const SLOT_COUNT: u64 = 6;
    const ABSENT: u64 = 0xDEAD_BEEF_DEAD_BEEF;
    const XDAT_OFFSET: usize = 0x18;
    const NATIVE_KIND: u32 = 0x0d;
    const RECORD_SIZE: usize = 0x54;
    const CS_SLOT: usize = 0x60;
    const CS_STAGE_DATA: usize = 0x34;

    let native = native_of(program);
    let mut payload = SLOT_COUNT.to_le_bytes().to_vec();
    payload.resize(0x68, 0);
    for at in [0x08, 0x10, 0x18, 0x20, 0x28, 0x30, 0x48, 0x60] {
        payload[at..at + 8].copy_from_slice(&ABSENT.to_le_bytes());
    }
    let record = payload.len();
    payload[CS_SLOT..CS_SLOT + 8].copy_from_slice(&(record as u64).to_le_bytes());
    let code_at = record + RECORD_SIZE + CS_STAGE_DATA;
    payload.extend_from_slice(&(code_at as u64).to_le_bytes());
    payload.extend_from_slice(&(native.code.len() as u64).to_le_bytes());
    payload.extend_from_slice(&[0; 4]);
    payload.extend_from_slice(&0u32.to_le_bytes()); // wave32
    payload.resize(record + 0x50, 0);
    payload.extend_from_slice(&(u32::from(native.vgprs) | 31 << 20).to_le_bytes());
    payload.resize(record + RECORD_SIZE + CS_STAGE_DATA, 0);
    let cs = match &native.io {
        StageIo::Cs(cs) => cs,
        _ => unreachable!("the fixture is compute"),
    };
    payload[record + RECORD_SIZE + 0x24..][..4].copy_from_slice(&cs.rsrc2.to_le_bytes());
    for (i, size) in cs.threads.iter().enumerate() {
        payload[record + RECORD_SIZE + 0x28 + 4 * i..][..4].copy_from_slice(&size.to_le_bytes());
    }
    payload.extend_from_slice(&native.code);
    if !native.layout.is_empty() {
        // The record's root table (`native::RootParam`): root type, table
        // offset, SGPR count, first register, first user-data dword, slot.
        let table_at = payload.len() as u64;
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
        payload[record + 0x28..][..8].copy_from_slice(&table_at.to_le_bytes());
        payload[record + 0x38..][..4].copy_from_slice(&(native.layout.len() as u32).to_le_bytes());
    }

    let mut fssm = b"FSSM".to_vec();
    fssm.extend_from_slice(&0x101u32.to_le_bytes());
    fssm.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    fssm.extend_from_slice(&payload);
    let stream = miniz_oxide::deflate::compress_to_vec_zlib(&fssm, 6);
    let mut blob = b"XBCH".to_vec();
    blob.extend_from_slice(&3u32.to_le_bytes());
    blob.extend_from_slice(&(stream.len() as u64).to_le_bytes());
    blob.extend_from_slice(&(fssm.len() as u64).to_le_bytes());
    blob.extend_from_slice(&stream);

    let mut part = vec![0u8; XDAT_OFFSET];
    let version = (5u32 << 16) | (6 << 4) | 8;
    part[..4].copy_from_slice(&version.to_le_bytes());
    part[8..12].copy_from_slice(b"DXIL");
    part.extend_from_slice(b"XDAT");
    part.extend_from_slice(&1u32.to_le_bytes());
    part.extend_from_slice(&0x24u32.to_le_bytes());
    let blob_at = part.len() + 12;
    for value in [
        NATIVE_KIND,
        blob_at as u32,
        u32::try_from(blob.len()).expect("blob fits"),
    ] {
        part.extend_from_slice(&value.to_le_bytes());
    }
    part.extend_from_slice(&blob);
    let bitcode_at = part.len();
    part.extend_from_slice(bitcode);
    let while_at = part.len();
    part.resize(while_at.next_multiple_of(4), 0);
    part[16..20].copy_from_slice(&((bitcode_at - 8) as u32).to_le_bytes());
    part[20..24].copy_from_slice(&(bitcode.len() as u32).to_le_bytes());
    let dwords = u32::try_from(part.len() / 4).expect("part fits");
    part[4..8].copy_from_slice(&dwords.to_le_bytes());
    part
}

/// A complete console container: one `DXIL` part carrying the native program
/// and the module's bitcode.
fn console_container(program: &Program, module: &[u8]) -> Vec<u8> {
    let bitcode = xbox_helpers::bitcode_of(module)
        .expect("the emitted module carries bitcode")
        .to_vec();
    let part = console_part(program, &bitcode);
    // The shader crate's container builder is test-only; this is the same
    // header/table it writes, with one part.
    const HEADER: usize = 0x20;
    let total = HEADER + 4 + 8 + part.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"DXBC");
    out.extend_from_slice(&[0; 16]);
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&(HEADER as u32 + 4).to_le_bytes());
    out.extend_from_slice(b"DXIL");
    out.extend_from_slice(&(part.len() as u32).to_le_bytes());
    out.extend_from_slice(&part);
    out
}

/// Renames one `dx.op.*` declaration of `module` to `target` padded with `_`
/// to the declaration's length, returning the helper-naming module.
fn renamed_to_helper(module: &[u8], target: &str) -> (Vec<u8>, String) {
    let mut module = module.to_vec();
    let (offset, len) = {
        let bitcode = xbox_helpers::bitcode_of(&module).expect("bitcode");
        (
            bitcode.as_ptr() as usize - module.as_ptr() as usize,
            bitcode.len(),
        )
    };
    let victim = xbox_helpers::declared(&module[offset..offset + len], "dx.op.")
        .into_iter()
        .filter(|name| name.name.len() >= target.len())
        .min_by_key(|name| name.name.len())
        .unwrap_or_else(|| panic!("no dx.op declaration of at least {} bytes", target.len()))
        .name;
    let padded = format!("{target:_<width$}", width = victim.len());
    let hits = xbox_helpers::rename_symbol(&mut module[offset..offset + len], &victim, &padded)
        .expect("same-length rename");
    assert!(hits > 0, "the rename found no {victim}");
    (module, padded)
}

// ----- converter -----------------------------------------------------------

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
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .map(PathBuf::from)
}

/// Converts one DXIL container with the real converter; the error text is the
/// converter's own diagnostic.
fn convert(worker: &PathBuf, library: &PathBuf, dxil: &[u8]) -> Result<Vec<u8>, String> {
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
    .map_err(|error| error.to_string())
}

/// The converter's own class, named from its bounded text: the AIR link's
/// undefined-symbol text when it is reached, the fixture's intrinsic-shape
/// crash when the renamed declaration makes the DXIL front end stop first
/// (a documented limitation of the rename fixture), else the first line.
fn refusal_class(error: &str) -> &'static str {
    if error.contains("xbox.") && error.contains("Undefined") {
        "undefined-symbol"
    } else if error.contains("SIGSEGV") || error.contains("signal: 11") {
        "segv"
    } else if error.contains("conversion failed") {
        "conversion-failed"
    } else {
        "refused"
    }
}

// ----- tests ---------------------------------------------------------------

#[test]
fn a_helper_naming_module_converts_through_the_console_isa() {
    let (worker, library) = match converter_paths() {
        Ok(paths) => paths,
        Err(reason) => {
            eprintln!("c42xbox verdict: case=converter status=skip ({reason})");
            eprintln!("c42xbox total=0 status0=0 refused=0");
            return;
        }
    };

    let program = console_program();
    let clean = emitted_dxil(&program).expect("the console program emits");
    assert!(
        !xbox_helpers::needs_console_isa(&clean),
        "the emitter must not name a helper"
    );

    // The positive control: the emitter's module converts as is.
    let clean_metallib = convert(&worker, &library, &clean).expect("the clean module converts");
    assert!(!clean_metallib.is_empty(), "status 0 must carry a metallib");
    eprintln!("c42xbox verdict: case=clean_control symbol=n status=0");

    // The class: the same module with one declaration renamed to `xbox.BFI`,
    // wrapped beside its console program. This is the shape the title's
    // module has (real DXIL that calls a helper, plus the GFX10 program).
    let (helper_module, symbol) = renamed_to_helper(&clean, "xbox.BFI");
    assert!(
        xbox_helpers::helpers(&helper_module)
            .iter()
            .any(|name| name.name.starts_with(&symbol))
    );
    let container = console_container(&program, &helper_module);
    assert!(
        xbox_helpers::needs_console_isa(&container),
        "the container's DXIL part names {symbol}"
    );

    // Old selection: hand the helper-naming module to the converter. It stays
    // a refusal; the census names the symbol whether or not the converter's
    // bounded text does.
    match convert(&worker, &library, &container) {
        Ok(bytes) => panic!(
            "a module calling an undefined helper converted ({} bytes); the class is real",
            bytes.len()
        ),
        Err(error) => {
            let named = xbox_helpers::helpers(&container)
                .iter()
                .any(|name| name.name.starts_with(&symbol));
            assert!(named, "the census must name {symbol}");
            eprintln!(
                "c42xbox verdict: case=helper_forwarded symbol=y status=1 converter={} \
                 census={symbol}",
                refusal_class(&error)
            );
        }
    }

    // New selection: translate the same container from its console ISA, then
    // convert that. The emitted module names no helper and converts.
    let translated = emit::translate(&container).expect("the console ISA translates");
    assert!(
        xbox_helpers::helpers(&translated.dxil).is_empty(),
        "the translation must name no helper"
    );
    let metallib = convert(&worker, &library, &translated.dxil)
        .unwrap_or_else(|error| panic!("the translated module was refused: {error}"));
    assert!(!metallib.is_empty(), "status 0 must carry a metallib");
    eprintln!(
        "c42xbox verdict: case=synthetic_isa symbol=y status=0 dxil_bytes={} metallib_bytes={}",
        translated.dxil.len(),
        metallib.len()
    );

    eprintln!("c42xbox total=3 status0=2 refused=1");
    println!("c42xbox symbol={symbol}");
}

/// Negative control: a module with a helper and no console program has no ISA
/// translation to fall back to, and stays a refusal. The census still names
/// the symbol, so a boot can count the class.
#[test]
fn a_helper_module_without_console_isa_stays_a_named_refusal() {
    let (worker, library) = match converter_paths() {
        Ok(paths) => paths,
        Err(reason) => {
            eprintln!("c42xbox verdict: case=no_isa status=skip ({reason})");
            return;
        }
    };
    let clean = emitted_dxil(&console_program()).expect("emit");
    let (helper_module, symbol) = renamed_to_helper(&clean, "xbox.BFI");
    assert!(xbox_helpers::needs_console_isa(&helper_module));
    // No XDAT: `emit::translate` refuses, so the selection keeps the module as
    // it is and the converter's link is the refusal.
    assert!(
        emit::translate(&helper_module).is_err(),
        "a module without a console program must not translate"
    );
    match convert(&worker, &library, &helper_module) {
        Ok(bytes) => panic!(
            "a helper-naming module without a console program converted ({} bytes)",
            bytes.len()
        ),
        Err(error) => {
            let census = xbox_helpers::helpers(&helper_module)
                .into_iter()
                .find(|name| name.name.starts_with(&symbol))
                .map(|name| name.name)
                .expect("the census names the symbol");
            eprintln!(
                "c42xbox verdict: case=no_isa_control symbol=y status=1 refused={}",
                refusal_class(&error)
            );
            eprintln!("c42xbox total=1 status0=0 refused=1");
            println!("c42xbox symbol={census}");
        }
    }
}
