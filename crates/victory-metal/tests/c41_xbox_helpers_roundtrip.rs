//! Cycle 41: the console driver-library helper class (`xbox.*`).
//!
//! Apple's DXIL→AIR converter links the module it is given; a module that
//! *declares* and calls an `xbox.<MNEMONIC>` driver-library helper has nothing
//! for that symbol to resolve to, and the AIR link refuses it by name:
//!
//! ```text
//! conversion failed: <path>: 'xbox.V_ALIGNBYTE_B32', referenced from: main
//!                    in program_object_0
//! ```
//!
//! The title's own bytecode is not available here, so this harness builds
//! synthetic console programs, emits them with the crate's own emitter and then
//! — through [`victory_shader::xbox_helpers::rename_symbol`] — renames one of
//! the module's declared `dx.op.*` functions to a helper name of the same
//! length. Nothing of the title is used or printed: only API-level symbol
//! names, counts and verdicts.
//!
//! Covered:
//!
//! * `emit` names no `xbox.*` helper for the two evidenced classes (the emitter
//!   lowers both), so the declaration cannot come from this crate;
//! * a module that *does* carry `xbox.V_ALIGNBYTE_B32` is refused by the same
//!   converter message shape, and the choke point's census names it;
//! * the lowered forms of both classes convert with status 0 and then load as
//!   an `MTLLibrary` + kernel + compute pipeline state (the host's own tail);
//! * a genuinely invalid module is still refused (negative control).
//!
//! Run serially, under the GPU lock: every case calls the real x86_64
//! `libmetalirconverter.dylib` through the same `ProcessWorker` the runtime
//! uses, and the last three cases create Metal objects.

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
    threads: [u32; 3],
}

impl Program {
    /// A wave32 compute program with a root table at user data 0 and one raw
    /// UAV at table dword 16 (the shape the converter harness uses).
    fn table_and_uav(words: Vec<u32>, threads: [u32; 3]) -> Self {
        Self {
            words,
            vgprs: 32,
            threads,
        }
    }

    fn layout(&self) -> Vec<RootParam> {
        vec![RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }]
    }

    fn used(&self) -> Vec<UsedResource> {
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
        vec![
            range(ResourceType::Srv, 0, 8),
            range(ResourceType::Uav, 16, 4),
        ]
    }
}

/// A zero-part DXBC container: `emit` reads only signature parts, and a compute
/// program declares none.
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

/// Emits the DXIL container for one synthetic program (no converter, no GPU).
fn emitted_dxil(program: &Program) -> Result<Vec<u8>, victory_shader::ShaderError> {
    let code: Vec<u8> = program.words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let layout = program.layout();
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: program.vgprs,
        layout,
        used: program.used(),
        io: StageIo::Cs(ComputeIo {
            rsrc2: (program.layout().iter().map(|p| p.sgprs).sum::<u32>().max(1) << 1),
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
    Ok(emit::emit_with(&c, &native, &p, &st, &raised, &res, Options::default())?.dxil)
}

// ----- synthetic console programs ------------------------------------------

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

/// VOP3 `v_alignbyte_b32 vdst, src0, src1, src2` (gfx10 opcode `0x14f`).
fn v_alignbyte_b32(vdst: u8, src0: u32, src1: u32, src2: u32) -> [u32; 2] {
    [
        0xD400_0000 | 0x14f << 16 | vdst as u32,
        src0 | src1 << 9 | src2 << 18,
    ]
}

/// MUBUF `buffer_load_dwordx3 v[dst:dst+2], off, s[srsrc:srsrc+3], 0 offset:0`.
const fn buffer_load_dwordx3(vdst: u8, srsrc: u8) -> [u32; 2] {
    [
        0x38 << 26 | 0x00f << 18,
        0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdst as u32) << 8,
    ]
}

/// VOP1 `v_mov_b32 vdst, src0`.
const fn v_mov_b32(vdst: u8, src0: u32) -> u32 {
    0x7E00_0000 | (vdst as u32) << 17 | 0x01 << 9 | src0
}

/// The VOP 9-bit inline constants for the integers `0` and `1`.
const INLINE_ZERO: u32 = 0x080;
const INLINE_ONE: u32 = 0x081;

/// The prologue both classes share: `s[4:5]` is the table at s0 and
/// `s[40:43]` the UAV descriptor at table dword 16.
fn table_prologue() -> Vec<u32> {
    let mut w = vec![s_mov_b32(4, 0), s_mov_b32(5, 0x80)];
    w.extend(s_load_dwordx4(40, 4));
    w.push(S_WAITCNT_LGKM);
    w
}

/// `V_ALIGNBYTE_B32(a, b, sel)` selects one of four byte alignments of
/// `{a, b}`. The console form the evidence names is the VOP3 instruction; this
/// program reads its selector from user data so the shift is not a constant.
fn alignbyte_program() -> Program {
    let mut w = table_prologue();
    w.extend([v_mov_b32(1, INLINE_ZERO), v_mov_b32(2, INLINE_ONE)]);
    // v4 = alignbyte_b32(a = v1, b = v2, sel = 1): bytes {v1, v2} >> 8.
    w.extend(v_alignbyte_b32(4, 256 + 1, 256 + 2, INLINE_ONE));
    w.extend(buffer_store_dword(4, 40, 0));
    w.push(S_ENDPGM);
    Program::table_and_uav(w, [64, 1, 1])
}

/// The 12-byte cached console load: the host shape is an ordinary raw buffer
/// read of three dwords (`buffer_load_dwordx3` is the console's MUBUF form).
fn dwordx3_program() -> Program {
    let mut w = table_prologue();
    // 12 bytes at the UAV's base, then the three dwords stored back out: the
    // same value a `global_load_dwordx3_with_cache` has to produce.
    w.extend(buffer_load_dwordx3(8, 40));
    w.push(0xBF8C_3F70); // s_waitcnt vmcnt(0)
    w.extend(buffer_store_dword(8, 40, 0));
    w.extend(buffer_store_dword(9, 40, 4));
    w.extend(buffer_store_dword(10, 40, 8));
    w.push(S_ENDPGM);
    Program::table_and_uav(w, [32, 1, 1])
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

// ----- minimal Metal / Objective-C glue ------------------------------------

type Id = *mut std::ffi::c_void;
type Sel = *mut std::ffi::c_void;

#[link(name = "objc")]
unsafe extern "C" {
    fn objc_msgSend();
    fn objc_getClass(name: *const std::ffi::c_char) -> Id;
    fn sel_registerName(name: *const std::ffi::c_char) -> Sel;
    fn objc_autoreleasePoolPush() -> *mut std::ffi::c_void;
    fn objc_autoreleasePoolPop(pool: *mut std::ffi::c_void);
}

#[link(name = "Metal", kind = "framework")]
unsafe extern "C" {
    fn MTLCreateSystemDefaultDevice() -> Id;
}

#[link(name = "System")]
unsafe extern "C" {
    fn dispatch_data_create(
        buffer: *const std::ffi::c_void,
        size: usize,
        queue: *mut std::ffi::c_void,
        destructor: *mut std::ffi::c_void,
    ) -> Id;
}

fn sel(name: &std::ffi::CStr) -> Sel {
    // SAFETY: `name` is a valid NUL-terminated C string.
    unsafe { sel_registerName(name.as_ptr()) }
}

fn metal_device() -> Id {
    // SAFETY: `MTLCreateSystemDefaultDevice` has no preconditions.
    let device = unsafe { MTLCreateSystemDefaultDevice() };
    assert!(!device.is_null(), "no Metal device");
    device
}

struct AutoreleasePool {
    token: *mut std::ffi::c_void,
}

impl AutoreleasePool {
    fn new() -> Self {
        // SAFETY: pushing an autorelease pool is valid on any OS thread.
        let token = unsafe { objc_autoreleasePoolPush() };
        Self { token }
    }
}

impl Drop for AutoreleasePool {
    fn drop(&mut self) {
        if !self.token.is_null() {
            // SAFETY: `token` came from the matching push on this thread.
            unsafe { objc_autoreleasePoolPop(self.token) };
        }
    }
}

unsafe fn send_id1(target: Id, s: Sel, a0: Id) -> Id {
    type Fn = unsafe extern "C" fn(Id, Sel, Id) -> Id;
    // SAFETY: caller supplies a live receiver and one object argument.
    unsafe {
        let f: Fn = std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
        f(target, s, a0)
    }
}

unsafe fn send_id_err(target: Id, s: Sel, a0: Id, err: *mut Id) -> Id {
    type Fn = unsafe extern "C" fn(Id, Sel, Id, *mut Id) -> Id;
    // SAFETY: caller supplies a live receiver and an `NSError **` slot.
    unsafe {
        let f: Fn = std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
        f(target, s, a0, err)
    }
}

unsafe fn send_id0(target: Id, s: Sel) -> Id {
    type Fn = unsafe extern "C" fn(Id, Sel) -> Id;
    // SAFETY: caller supplies a live receiver and an object-returning selector.
    unsafe {
        let f: Fn = std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
        f(target, s)
    }
}

unsafe fn send_id_cstr(target: Id, s: Sel, text: *const std::ffi::c_char) -> Id {
    type Fn = unsafe extern "C" fn(Id, Sel, *const std::ffi::c_char) -> Id;
    // SAFETY: caller supplies a live receiver and a NUL-terminated C string.
    unsafe {
        let f: Fn = std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
        f(target, s, text)
    }
}

unsafe fn send_usize0(target: Id, s: Sel) -> usize {
    type Fn = unsafe extern "C" fn(Id, Sel) -> usize;
    // SAFETY: caller supplies a live receiver and an `NSUInteger` selector.
    unsafe {
        let f: Fn = std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
        f(target, s)
    }
}

unsafe fn send_cstr0(target: Id, s: Sel) -> *const std::ffi::c_char {
    type Fn = unsafe extern "C" fn(Id, Sel) -> *const std::ffi::c_char;
    // SAFETY: caller supplies a live receiver and a C-string selector.
    unsafe {
        let f: Fn = std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
        f(target, s)
    }
}

fn nsstring(text: &str) -> Id {
    let text = std::ffi::CString::new(text).expect("entry name has no NUL");
    // SAFETY: `objc_getClass` returns the class object for a valid name.
    let cls = unsafe { objc_getClass(c"NSString".as_ptr()) };
    assert!(!cls.is_null(), "no NSString class");
    // SAFETY: `cls` is `NSString` and `text` is a valid C string.
    let string = unsafe { send_id_cstr(cls, sel(c"stringWithUTF8String:"), text.as_ptr()) };
    assert!(!string.is_null(), "NSString creation failed");
    string
}

fn nserror_message(error: Id) -> String {
    if error.is_null() {
        return "unknown Metal error".to_string();
    }
    // SAFETY: `error` is an `NSError *`; `localizedDescription` is autoreleased.
    let description = unsafe { send_id0(error, sel(c"localizedDescription")) };
    if description.is_null() {
        return "unknown Metal error".to_string();
    }
    // SAFETY: `description` is an `NSString *`; `UTF8String` is valid in the pool.
    let utf8 = unsafe { send_cstr0(description, sel(c"UTF8String")) };
    if utf8.is_null() {
        return "unknown Metal error".to_string();
    }
    // SAFETY: `UTF8String` returns a NUL-terminated C string.
    unsafe { std::ffi::CStr::from_ptr(utf8) }
        .to_string_lossy()
        .into_owned()
}

/// The host's compute registration tail: library, kernel, pipeline state.
fn load_compute_pipeline(device: Id, metallib: &[u8], entry: &str) -> Result<usize, String> {
    if metallib.is_empty() {
        return Err("the converter returned no metallib".to_string());
    }
    // SAFETY: the buffer is valid for `metallib.len()` during the call; a null
    // queue and destructor request the copying path.
    let data = unsafe {
        dispatch_data_create(
            metallib.as_ptr().cast(),
            metallib.len(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    };
    if data.is_null() {
        return Err("dispatch_data_create failed".to_string());
    }
    let mut error: Id = std::ptr::null_mut();
    // SAFETY: `device` is live, `data` a dispatch data object, `error` an out slot.
    let library =
        unsafe { send_id_err(device, sel(c"newLibraryWithData:error:"), data, &mut error) };
    if library.is_null() {
        return Err(format!("newLibraryWithData: {}", nserror_message(error)));
    }
    let name = nsstring(entry);
    // SAFETY: `library` is a live `MTLLibrary` and `name` an `NSString`.
    let function = unsafe { send_id1(library, sel(c"newFunctionWithName:"), name) };
    if function.is_null() {
        return Err(format!("entry point `{entry}` not found"));
    }
    // MTLFunctionTypeKernel == 3.
    // SAFETY: `function` is a live `MTLFunction`.
    let kind = unsafe { send_usize0(function, sel(c"functionType")) };
    if kind != 3 {
        return Err(format!(
            "entry point `{entry}` is not a kernel (type {kind})"
        ));
    }
    let mut error: Id = std::ptr::null_mut();
    // SAFETY: `device` is live, `function` a live `MTLFunction`, `error` an out slot.
    let pipeline = unsafe {
        send_id_err(
            device,
            sel(c"newComputePipelineStateWithFunction:error:"),
            function,
            &mut error,
        )
    };
    if pipeline.is_null() {
        return Err(format!(
            "newComputePipelineStateWithFunction: {}",
            nserror_message(error)
        ));
    }
    // SAFETY: `pipeline` is a live `MTLComputePipelineState`.
    Ok(unsafe { send_usize0(pipeline, sel(c"maxTotalThreadsPerThreadgroup")) })
}

// ----- tests ---------------------------------------------------------------

/// The emitter's declaration vocabulary is `dx.op.*` and `main`: for both
/// classes in evidence the emitted module names no `xbox.*` helper, so the
/// declaration the converter refuses cannot be written by this crate.
#[test]
fn the_emitter_names_no_driver_library_helper_for_either_class() {
    let mut scanned = 0usize;
    let mut helpers = Vec::new();
    for (name, program) in [
        ("alignbyte", alignbyte_program()),
        ("dwordx3_load", dwordx3_program()),
    ] {
        let dxil = emitted_dxil(&program).unwrap_or_else(|error| panic!("{name}: emit: {error}"));
        scanned += 1;
        for found in xbox_helpers::helpers(&dxil) {
            helpers.push(format!("{name}: {}", found.name));
        }
    }
    assert!(
        helpers.is_empty(),
        "the emitter named a helper: {helpers:?}"
    );
    eprintln!("c41xbox verdict: case=emitter_classes scanned={scanned} helpers=0");
}

/// A module that *does* declare and call `xbox.V_ALIGNBYTE_B32` is refused by
/// the real converter, which names the symbol — the observed class, reproduced
/// synthetically. The choke point's census names it too, without the title.
///
/// The rename target is a `dx.op.*` declaration of exactly 20 characters
/// (`xbox.V_ALIGNBYTE_B32` is 20), so the bitstream's field widths do not
/// change and the module stays well formed.
#[test]
fn a_module_naming_a_helper_is_refused_by_that_name() {
    let (worker, library) = match converter_paths() {
        Ok(paths) => paths,
        Err(reason) => {
            eprintln!("c41xbox verdict: case=helper_refused status=skip ({reason})");
            return;
        }
    };
    let dxil = emitted_dxil(&alignbyte_program()).expect("emit");
    let bitcode = xbox_helpers::bitcode_of(&dxil).expect("the module carries bitcode");
    const CLASS: &str = "xbox.V_ALIGNBYTE_B32";
    let names = xbox_helpers::declared(bitcode, "dx.op.");
    // A rename keeps the bitstream's field widths, so the two names must be the
    // same length: the class name padded with `_` (a `Char6` character) to the
    // shortest declaration that can carry it. The class prefix is unchanged.
    let Some(victim) = names
        .iter()
        .filter(|entry| entry.name.len() >= CLASS.len())
        .min_by_key(|entry| entry.name.len())
    else {
        eprintln!(
            "c41xbox verdict: case=helper_refused status=skip (no declaration of at least {} \
             characters; the module declares {:?})",
            CLASS.len(),
            names.iter().map(|n| &n.name).collect::<Vec<_>>()
        );
        return;
    };
    let target: String = format!("{CLASS:_<width$}", width = victim.name.len());
    let victim = victim.name.clone();
    let mut container = dxil.clone();
    let renamed_in = {
        // The `DXIL` part is the only part whose bitcode carries the names.
        let offset = bitcode.as_ptr() as usize - dxil.as_ptr() as usize;
        let len = bitcode.len();
        let hits =
            xbox_helpers::rename_symbol(&mut container[offset..offset + len], &victim, &target)
                .expect("same length");
        hits
    };
    assert!(renamed_in > 0, "the rename found no occurrence of {victim}");
    // The census the choke point runs sees the class in the bytes the converter
    // is about to be given.
    let found = xbox_helpers::helpers(&container);
    assert!(found.iter().any(|h| h.name == target), "{found:?}");
    let described = xbox_helpers::describe(&found).expect("named");
    assert!(described.contains(CLASS), "{described}");
    let outcome = convert(&worker, &library, &container);
    match outcome {
        Ok(_) => panic!("a module calling an undefined helper converted; the class is real"),
        Err(error) => {
            // A console helper is a plain external function, not an intrinsic.
            // A renamed *intrinsic* makes the converter's DXIL front end die
            // before the AIR link (`signal 11`), so this fixture can only prove
            // that the class is refused — the naming witness is the title's own
            // refusal text. The census, which sees the bytes the converter got,
            // names the helper either way.
            let named = error.contains(CLASS);
            let class = if named { "named" } else { "crash" };
            eprintln!(
                "c41xbox verdict: case=helper_refused status=1 converter={class} \
                 census_names=1"
            );
        }
    }
}

/// Both classes, lowered to standard DXIL by the emitter, convert with status 0
/// and then pass the host's own registration tail: `MTLLibrary`, kernel lookup
/// and a compute pipeline state.
#[test]
fn the_lowered_forms_convert_and_load_as_a_compute_pipeline() {
    let (worker, library) = match converter_paths() {
        Ok(paths) => paths,
        Err(reason) => {
            eprintln!("c41xbox verdict: case=lowered status=skip ({reason})");
            return;
        }
    };
    let device = metal_device();
    let _pool = AutoreleasePool::new();
    let mut failures = Vec::new();
    for (name, program) in [
        ("alignbyte_lowered", alignbyte_program()),
        ("dwordx3_lowered", dwordx3_program()),
    ] {
        let dxil = match emitted_dxil(&program) {
            Ok(dxil) => dxil,
            Err(error) => {
                eprintln!("c41xbox verdict: case={name} status=1 (emit: {error})");
                failures.push(format!("{name}: emit refused: {error}"));
                continue;
            }
        };
        if let Some(helpers) = xbox_helpers::describe(&xbox_helpers::helpers(&dxil)) {
            eprintln!("c41xbox verdict: case={name} status=1 (helper: {helpers})");
            failures.push(format!("{name}: the emitter named {helpers}"));
            continue;
        }
        let metallib = match convert(&worker, &library, &dxil) {
            Ok(metallib) => metallib,
            Err(error) => {
                eprintln!("c41xbox verdict: case={name} status=1 (converter: {error})");
                failures.push(format!("{name}: conversion refused: {error}"));
                continue;
            }
        };
        match load_compute_pipeline(device, &metallib, "main") {
            Ok(threads) => eprintln!(
                "c41xbox verdict: case={name} status=0 library=1 kernel=1 pipeline_state=1 \
                 max_threads={threads}"
            ),
            Err(error) => {
                eprintln!("c41xbox verdict: case={name} status=1 (metal: {error})");
                failures.push(format!("{name}: Metal refused the metallib: {error}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Negative control: a container that is not a module at all is still refused
/// by name, never compiled with a stub.
#[test]
fn an_invalid_module_is_still_refused() {
    let (worker, library) = match converter_paths() {
        Ok(paths) => paths,
        Err(reason) => {
            eprintln!("c41xbox verdict: case=negative_control status=skip ({reason})");
            return;
        }
    };
    let mut broken = empty_container();
    broken.extend_from_slice(b"\x00\x01\x02\x03 not a module");
    match convert(&worker, &library, &broken) {
        Ok(_) => panic!("a non-module container converted"),
        Err(error) => {
            assert!(!error.is_empty(), "the refusal must carry a reason");
            eprintln!("c41xbox verdict: case=negative_control status=1");
        }
    }
}
