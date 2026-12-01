//! Hardware proof for the 38,400-byte mesh output class.
//!
//! The fixture declares 128 vertices whose Metal-aligned vertex is 300 bytes:
//! the 16-byte position, 17 full four-channel rows and one three-component row
//! (`16 + 17*16 + 12 = 300`, `128 * 300 = 38,400`). That is 5,632 bytes over
//! Metal's 32,768-byte mesh budget. The paired pixel stage reads only
//! `TEXCOORD0.x`, so the linked packer prunes the rows it provably never reads
//! and the pair fits.
//!
//! What this asserts on hardware:
//! - the standalone declaration is 38,400 bytes in Metal's aligned layout and
//!   the linked packer's carried footprint is under the budget;
//! - the same standalone mesh library is refused by Metal's mesh descriptor
//!   with `Total mesh size (38400) exceeds the maximum mesh size allowed
//!   (32768)`, so the class is real and not a synthetic count;
//! - the linked mesh + pixel metallibs create a mesh pipeline,
//!   `drawMeshThreadgroups` paints a 16x16 target, and every pixel carries the
//!   interpolated attribute value compared exactly.
//!
//! Run with:
//! ```text
//! VICTORY_IRCONVERTER_WORKER=<x86_64 victory-irconverter> \
//! VICTORY_METAL_IRCONVERTER=<libmetalirconverter.dylib> \
//! .swarm/bin/gpu-lock --lock /tmp/victory-gpu.lock --wait 2400 -- \
//! cargo test -p victory-metal --target aarch64-apple-darwin \
//!     --test c55_mesh_budget_gpu -- --ignored --test-threads=1 --nocapture
//! ```

#![cfg(target_os = "macos")]

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use victory_metal::MetalTransport;
use victory_metal::VmBufferId;
use victory_metal::macos::cache::TranslationOptions;
use victory_metal::macos::device::DirectMetalTransport;
use victory_metal::macos::irconverter::{ProcessWorker, translate_dxil_with};
use victory_metal::macos::mesh::{MeshPipeline, MeshPipelineSpec};
use victory_metal::macos::render::PixelFormat;
use victory_metal::wire::{self, ReplyStatus};
use victory_metal::wire_v3::{
    BeginRenderPass, ColorAttachment, CommandV3, LoadOp, PipelineRef, StoreOp, SubmissionV3,
};
use victory_shader::emit::{
    METAL_MESH_OUTPUT_BYTES, Options, mesh_output_layout, mesh_outputs, translate, translate_linked,
};
use victory_shader::native::{MeshIo, NativeProgram, PsInput, StageIo, Usage, VsOutput};
use victory_shader::{FourCC, HwStage};

// ----- fixture --------------------------------------------------------------

/// 128 vertices of 300 aligned bytes is exactly 38,400, the class under test.
const VERTICES: u32 = 128;
const PRIMITIVES: u32 = 128;
/// One 32-lane wave drives the fixture; the declared vertex maximum is what
/// makes the class over budget.
const THREADS: u32 = 128;
/// Mesh `exp prim` literal packing indices `(0, 1, 2)` in 10-bit fields.
const INDICES_0_1_2: u32 = 0x0020_0400;

/// A `DXBC` container from parts (the shader crate's builder is test-only).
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

/// One console signature row.
struct Row<'a> {
    name: &'a str,
    index: u32,
    /// D3D system value (`0` arbitrary, `1` position, `64` target).
    sv: u32,
    register: u32,
    /// Four-bit channel mask.
    mask: u8,
    /// Raw component type (`3`: float32).
    raw: u32,
}

/// `OSG1`/`PSG1`/`ISG1` bytes: count, rows from offset 8, then the names.
fn signature_part(rows: &[Row<'_>]) -> Vec<u8> {
    let mut names = Vec::new();
    let mut offsets = Vec::with_capacity(rows.len());
    for row in rows {
        offsets.push((8 + 32 * rows.len() + names.len()) as u32);
        names.extend_from_slice(row.name.as_bytes());
        names.push(0);
    }
    let mut out = Vec::new();
    out.extend((rows.len() as u32).to_le_bytes());
    out.extend(8u32.to_le_bytes());
    for (row, &offset) in rows.iter().zip(&offsets) {
        out.extend(0u32.to_le_bytes()); // stream
        out.extend(offset.to_le_bytes());
        out.extend(row.index.to_le_bytes());
        out.extend(row.sv.to_le_bytes());
        out.extend(row.raw.to_le_bytes());
        out.extend(row.register.to_le_bytes());
        out.extend([row.mask, 0, 0, 0]);
        out.extend(0u32.to_le_bytes());
    }
    out.extend(names);
    out
}

/// The class's rows: 17 full rows and one three-component row.
fn class_rows() -> Vec<&'static [u8]> {
    let mut rows: Vec<&'static [u8]> = vec![&[4]; 17];
    rows.push(&[3]);
    rows
}

/// `OSG1` declaration of the class and the native export list that writes it:
/// the lane bit pattern `(4x - 1, 2y - 1, 0.5, 1)` per row.
fn class_outputs() -> (Vec<Row<'static>>, Vec<VsOutput>) {
    let rows = class_rows();
    let mut osg = vec![Row {
        name: "SV_Position",
        index: 0,
        sv: 1,
        register: 0,
        mask: 0xF,
        raw: 3,
    }];
    let mut outputs = Vec::new();
    let mut param = 0u32;
    let mut index = 0u32;
    for (row, widths) in (1..).zip(&rows) {
        let mut col = 0u8;
        for &cols in *widths {
            let mask = ((1u32 << cols) - 1) << col;
            osg.push(Row {
                name: "TEXCOORD",
                index,
                sv: 0,
                register: row,
                mask: mask as u8,
                raw: 3,
            });
            index += 1;
            col += cols;
        }
        outputs.push(VsOutput {
            usage: Usage::Generic,
            row: row as u8,
            param: param as u8,
            fp16: false,
            pack2: false,
        });
        param += 1;
    }
    (osg, outputs)
}

/// The mesh program's GFX10 code.
fn mesh_words() -> Vec<u32> {
    let rows = class_rows();
    let mut words: Vec<u32> = vec![
        0xD765_0001, // v_mbcnt_lo_u32_b32 v1, -1, 0
        0x0001_00C1,
        0x3604_0281, // v_and_b32 v2, 1, v1
        0x3606_0282, // v_and_b32 v3, 2, v1
        0x7E04_0D02, // v_cvt_f32_u32 v2, v2
        0x7E06_0D03, // v_cvt_f32_u32 v3, v3
        0x1008_04F6, // v_mul_f32 v4, 4.0, v2
        0x0608_08F3, // v_add_f32 v4, -1.0, v4
        0x100A_06F4, // v_mul_f32 v5, 2.0, v3
        0x060A_0AF3, // v_add_f32 v5, -1.0, v5
        0x7E0C_02F0, // v_mov_b32 v6, 0.5
        0x7E0E_02F2, // v_mov_b32 v7, 1.0
        0x7E12_02FF, // v_mov_b32 v9, TRIANGLE
        INDICES_0_1_2,
    ];
    for (row, widths) in (1..).zip(&rows) {
        let col: u8 = widths.iter().sum();
        let mask = ((1u32 << col) - 1) | ((32 + (row - 1)) << 4);
        words.extend([0xF800_0000 | mask, 0x0706_0504]);
    }
    words.extend([
        0xF800_0941, // exp prim v9, off, off, off done
        0x0000_0009,
        0xF800_08CF, // exp pos0 v4, v5, v6, v7 done
        0x0706_0504,
        0xBF81_0000, // s_endpgm
    ]);
    words
}

/// Pixel program reading `TEXCOORD0.x` and writing it to all four channels.
fn pixel_words() -> Vec<u32> {
    let p1 =
        |vdst: u32, attr: u32, ch: u32| 0xC800_0000u32 | (vdst << 18) | (attr << 10) | (ch << 8);
    let p2 =
        |vdst: u32, attr: u32, ch: u32| 0xC801_0001u32 | (vdst << 18) | (attr << 10) | (ch << 8);
    vec![
        p1(2, 0, 0),
        p2(2, 0, 0),
        0xF800_180F,
        0x0202_0202, // exp mrt0, v2, v2, v2, v2 done vm
        0xBF81_0000,
    ]
}

// ----- console container encoding ------------------------------------------

fn put_u16(out: &mut [u8], at: usize, value: u16) {
    out[at..at + 2].copy_from_slice(&value.to_le_bytes());
}

fn put_u32(out: &mut [u8], at: usize, value: u32) {
    out[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

fn put_u64(out: &mut [u8], at: usize, value: u64) {
    out[at..at + 8].copy_from_slice(&value.to_le_bytes());
}

fn usage_raw(usage: Usage) -> u8 {
    match usage {
        Usage::Generic => 6,
        Usage::ClipDistance => 7,
        Usage::Other(value) => value,
    }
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

/// A zlib stream of stored (uncompressed) deflate blocks.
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
const STAGE_DATA: usize = 0xFAC;
const PATCH_BYTES: usize = 4 + 10 * 10 * 4;

/// One `FSSM` blob with a single program at its stage's slot.
fn fssm_blob(native: &NativeProgram) -> Vec<u8> {
    let slot = match native.stage {
        HwStage::Ps => 0x30usize,
        HwStage::Ms => 0x48usize,
        other => panic!("unsupported fixture stage {other:?}"),
    };
    let record_at = FSSM_PAYLOAD_HEADER;
    let stage_at = record_at + RECORD_SIZE;
    let code_at = stage_at + STAGE_DATA;
    let mut payload = vec![0u8; FSSM_PAYLOAD_HEADER];
    put_u64(&mut payload, 0, 6); // graphics slot count
    for at in [0x08usize, 0x10, 0x18, 0x20, 0x28, 0x30, 0x48, 0x60] {
        put_u64(&mut payload, at, 0xDEAD_BEEF_DEAD_BEEF); // absent stage
    }
    put_u64(&mut payload, slot, record_at as u64);
    payload.resize(code_at, 0);
    put_u64(&mut payload, record_at, code_at as u64);
    put_u64(&mut payload, record_at + 8, native.code.len() as u64);
    put_u32(&mut payload, record_at + 0x14, 1 << 5);
    put_u32(&mut payload, record_at + 0x4c, 0);
    put_u32(&mut payload, record_at + 0x50, u32::from(native.vgprs));
    match &native.io {
        StageIo::Ms(ms) => {
            assert!(ms.outputs.len() <= 32);
            for (i, output) in ms.outputs.iter().enumerate() {
                let at = stage_at + 0xc8 + 6 * i;
                payload[at] = usage_raw(output.usage);
                payload[at + 1] = output.row;
                payload[at + 2] = output.param;
                payload[at + 3] = output.row;
                payload[at + 4] = 0;
                payload[at + 5] = u8::from(output.fp16) | (u8::from(output.pack2) << 1);
            }
            put_u32(&mut payload, stage_at + 0x188, ms.outputs.len() as u32);
            put_u32(&mut payload, stage_at + 0x194, ms.clip_cntl);
            let info = stage_at + 0x448;
            put_u16(&mut payload, info, ms.threads as u16);
            put_u16(&mut payload, info + 2, ms.max_vertices as u16);
            put_u16(&mut payload, info + 4, ms.max_primitives as u16);
            payload[info + 6] = 0;
            payload[info + 7] = ms.topology;
        }
        StageIo::Ps {
            inputs,
            input_addr,
            db_shader_control,
            ..
        } => {
            assert!(inputs.len() <= 32);
            for (i, input) in inputs.iter().enumerate() {
                let at = stage_at + 0x24 + 8 * i;
                payload[at] = usage_raw(input.usage);
                payload[at + 1] = input.row;
                payload[at + 2] = input.mask;
                payload[at + 3] = input.attr;
                payload[at + 4] = 0;
                payload[at + 5] = input.row2;
                payload[at + 6] = 0;
                payload[at + 7] = u8::from(input.flat)
                    | (u8::from(input.fp16) << 3)
                    | (u8::from(input.pack2) << 4);
            }
            put_u32(&mut payload, stage_at + 0x124, inputs.len() as u32);
            put_u32(&mut payload, stage_at + 0x134, *input_addr);
            put_u32(&mut payload, stage_at + 0x138, *db_shader_control);
            put_u32(&mut payload, stage_at + 0x148, 0);
            for mrt in 0..8 {
                put_u32(&mut payload, stage_at + 0x14c + mrt * PATCH_BYTES, u32::MAX);
            }
        }
        other => panic!("unsupported fixture I/O {other:?}"),
    }
    payload.truncate(code_at);
    payload.extend_from_slice(&native.code);

    let mut fssm = b"FSSM".to_vec();
    fssm.extend(0x101u32.to_le_bytes());
    fssm.extend((payload.len() as u64).to_le_bytes());
    fssm.extend(payload);
    fssm
}

/// `DXIL` part data: `XDAT` index with one XBCH-packed `FSSM` blob.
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

/// The mesh container and its paired pixel container.
struct Fixture {
    mesh: Vec<u8>,
    pixel: Vec<u8>,
}

impl Fixture {
    fn new() -> Self {
        let (osg, outputs) = class_outputs();
        let mesh_native = NativeProgram {
            stage: HwStage::Ms,
            wave64: false,
            vgprs: 10,
            layout: vec![],
            used: vec![],
            io: StageIo::Ms(MeshIo {
                outputs,
                clip_cntl: 0,
                threads: THREADS,
                max_vertices: VERTICES,
                max_primitives: PRIMITIVES,
                topology: 2,
                lds_bytes: 0,
            }),
            code: mesh_words().iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let mesh = build_container(&[
            (FourCC::DXIL, xdat_part(&mesh_native)),
            (FourCC::OSG1, signature_part(&osg)),
        ]);

        let pixel_native = NativeProgram {
            stage: HwStage::Ps,
            wave64: false,
            vgprs: 4,
            layout: vec![],
            used: vec![],
            io: StageIo::Ps {
                inputs: vec![PsInput {
                    usage: Usage::Generic,
                    row: 1,
                    mask: 0b0001,
                    attr: 0,
                    flat: false,
                    fp16: false,
                    pack2: false,
                    row2: 0,
                }],
                input_addr: 1 << 1,
                db_shader_control: 0,
                patches: vec![],
            },
            code: pixel_words().iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let isg = signature_part(&[Row {
            name: "TEXCOORD",
            index: 0,
            sv: 0,
            register: 1,
            mask: 0b0001,
            raw: 3,
        }]);
        let psg = signature_part(&[Row {
            name: "SV_Target",
            index: 0,
            sv: 64,
            register: 0,
            mask: 0xF,
            raw: 3,
        }]);
        let pixel = build_container(&[
            (FourCC::DXIL, xdat_part(&pixel_native)),
            (FourCC::ISG1, isg),
            (FourCC::OSG1, psg),
        ]);
        Self { mesh, pixel }
    }
}

// ----- IRConverter worker ---------------------------------------------------

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

fn resolve_var(name: &str) -> Option<PathBuf> {
    let raw = PathBuf::from(std::env::var_os(name)?);
    if raw.is_absolute() {
        return raw.is_file().then_some(raw);
    }
    let mut candidates = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join(&raw));
    }
    candidates.push(workspace_root().join(&raw));
    candidates.into_iter().find(|path| path.is_file())
}

fn converter_paths() -> Result<(PathBuf, PathBuf), String> {
    let worker = resolve_var("VICTORY_IRCONVERTER_WORKER")
        .or_else(|| {
            let path =
                workspace_root().join("target/x86_64-apple-darwin/debug/victory-irconverter");
            path.is_file().then_some(path)
        })
        .ok_or_else(|| {
            "no x86_64 victory-irconverter worker: build it with \
             `cargo build -p victory-metal --bin victory-irconverter \
             --target x86_64-apple-darwin` or set VICTORY_IRCONVERTER_WORKER"
                .to_string()
        })?;
    let library = resolve_var("VICTORY_METAL_IRCONVERTER")
        .or_else(|| {
            std::env::var_os("D3DMETAL_RES")
                .map(|root| PathBuf::from(root).join("libmetalirconverter.dylib"))
                .filter(|path| path.is_file())
        })
        .or_else(|| {
            std::env::var("HOME").ok().and_then(|home| {
                let path = PathBuf::from(home).join(
                    "Library/Caches/victory-macos/target/wine-cx/lib/external/\
                     D3DMetal.framework/Versions/A/Resources/libmetalirconverter.dylib",
                );
                path.is_file().then_some(path)
            })
        })
        .ok_or_else(|| {
            "no libmetalirconverter.dylib (set VICTORY_METAL_IRCONVERTER or D3DMETAL_RES)"
                .to_string()
        })?;
    Ok((worker, library))
}

fn convert(worker: &Path, library: &Path, dxil: &[u8], label: &str) -> Result<Vec<u8>, String> {
    let worker = ProcessWorker::new(worker.to_path_buf(), library.to_path_buf());
    match translate_dxil_with(
        None,
        &worker,
        dxil,
        "main",
        0,
        None,
        &TranslationOptions::default(),
        &[],
    ) {
        Ok(outcome) if !outcome.metallib.is_empty() => Ok(outcome.metallib),
        Ok(_) => Err(format!("{label}: IRConverter returned an empty metallib")),
        Err(error) => Err(format!("{label}: {error}")),
    }
}

// ----- tests ----------------------------------------------------------------

/// The expected RGBA8 value of `TEXCOORD0.x` at a pixel centre.
fn expected_column(column: u32) -> u8 {
    let ndc = (column as f32 + 0.5) / 16.0 * 2.0 - 1.0;
    (ndc.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// Hardware proof: the 38,400-byte class's linked pair is created on the device,
/// draws, and carries the interpolated attribute exactly.
#[test]
#[ignore = "hardware: needs the x86_64 IRConverter worker and an exclusive Metal device"]
fn the_38400_class_is_packed_and_drawn_on_the_device() {
    let fixture = Fixture::new();
    let standalone = translate(&fixture.mesh).expect("standalone mesh translates");

    // The declared class: 128 vertices x 300 aligned bytes = 38,400.
    let declared = mesh_output_layout(&standalone.dxil)
        .expect("the emitted mesh container parses")
        .expect("a mesh output declaration");
    assert_eq!(
        declared.aligned_before, 38_400,
        "the class's declared aligned footprint"
    );
    assert!(declared.aligned_before > METAL_MESH_OUTPUT_BYTES);

    // The linked packer prunes the rows the pixel never reads.
    let (linked_mesh, linked_pixel) =
        translate_linked(&fixture.mesh, Some(&fixture.pixel), Options::default())
            .expect("the linked packer translates the 38,400-byte pair");
    let linked_pixel = linked_pixel.expect("a paired pixel stage");
    let linked = mesh_outputs(&linked_mesh.dxil).expect("the linked mesh declares outputs");
    let linked_bytes = linked.bytes();
    assert!(
        linked_bytes <= METAL_MESH_OUTPUT_BYTES,
        "the carried footprint {linked_bytes} fits the budget"
    );
    let linked_layout = mesh_output_layout(&linked_mesh.dxil)
        .expect("the linked container parses")
        .expect("a mesh output declaration");
    assert_eq!(linked_layout.aligned_before, linked_bytes);
    eprintln!(
        "budget: declared {declared} B aligned -> {linked} B carried \
         ({vertices} vertices, {components} components, limit {METAL_MESH_OUTPUT_BYTES})",
        declared = declared.aligned_before,
        linked = linked_bytes,
        vertices = linked.vertices,
        components = linked.vertex_components,
    );

    // Both linked stages through Apple's IRConverter.
    let (worker, library) = converter_paths().expect("IRConverter worker and library");
    let mesh_lib = convert(&worker, &library, &linked_mesh.dxil, "mesh").expect("mesh conversion");
    let pixel_lib =
        convert(&worker, &library, &linked_pixel.dxil, "pixel").expect("pixel conversion");
    eprintln!(
        "IRConverter: mesh {} B, pixel {} B; x86_64 worker={}",
        mesh_lib.len(),
        pixel_lib.len(),
        worker.display()
    );

    // The standalone 38,400-byte declaration is a real Metal refusal.
    let standalone_lib =
        convert(&worker, &library, &standalone.dxil, "standalone mesh").expect("mesh conversion");
    let transport = DirectMetalTransport::new().expect("Metal device should open");
    let refused = match MeshPipeline::from_metallibs(
        &transport,
        &standalone_lib,
        "main",
        None,
        &pixel_lib,
        "main",
        &MeshPipelineSpec {
            mesh_output_bytes: 0, // observe Metal, not the spec guard
            ..MeshPipelineSpec::new(vec![PixelFormat::Rgba8Unorm], None, [THREADS, 1, 1])
        },
    ) {
        Ok(_) => panic!("the 38,400-byte declaration must be refused by Metal"),
        Err(error) => error.to_string(),
    };
    eprintln!("GPU: standalone 38,400 B mesh refused: {refused}");
    assert!(
        refused.contains("Total mesh size (38400) exceeds the maximum mesh size allowed (32768)"),
        "expected Metal's own 32 KiB diagnostic, got: {refused}"
    );

    // The packed pair creates, registers and draws.
    let device = transport.device_info().expect("device info");
    let spec = MeshPipelineSpec {
        mesh_output_bytes: linked_bytes as usize,
        ..MeshPipelineSpec::new(vec![PixelFormat::Rgba8Unorm], None, [THREADS, 1, 1])
    };
    let pipeline = MeshPipeline::from_metallibs(
        &transport, &mesh_lib, "main", None, &pixel_lib, "main", &spec,
    )
    .expect("the packed 38,400-class mesh pipeline should be created");
    let pipeline_id = transport
        .register_mesh_pipeline(pipeline)
        .expect("mesh pipeline should register");

    const EDGE: u32 = 16;
    let target = transport
        .create_render_target_2d(EDGE, EDGE, PixelFormat::Rgba8Unorm)
        .expect("mesh render target should be created");
    let target_id = transport
        .register_render_target(&target)
        .expect("mesh render target should register");
    let mut allocations = HashMap::new();
    allocations.insert((1u64, 1u32), VmBufferId(target_id.0));

    let submission = SubmissionV3 {
        sequence: 1,
        list: None,
        commands: vec![
            CommandV3::BeginRenderPass(BeginRenderPass {
                colors: vec![ColorAttachment {
                    view_format: 0,
                    allocation_id: 1,
                    generation: 1,
                    mip_level: 0,
                    slice: 0,
                    load: LoadOp::Clear,
                    store: StoreOp::Store,
                    clear_color: [0.0, 0.0, 0.0, 1.0],
                }],
                depth_stencil: None,
            }),
            CommandV3::SetMeshPipeline(PipelineRef {
                pipeline_id: pipeline_id.0,
            }),
            CommandV3::DispatchMesh(wire::DispatchMesh {
                pipeline_id: pipeline_id.0,
                group_counts: [1, 1, 1],
                bindings: Vec::new(),
            }),
            CommandV3::EndRenderPass,
        ],
    };
    let (reply, stats) = transport
        .submit_v3_with_stats(&submission, &allocations)
        .expect("mesh submission should execute");
    assert_eq!(reply.status, ReplyStatus::Ok, "mesh submission status");
    assert_eq!(stats.command_buffers, 1, "one command buffer");
    assert_eq!(stats.render_encoders, 1, "one render encoder");

    let pixels = transport
        .read_render_target_rgba8(&target)
        .expect("mesh target should read back");
    assert_eq!(pixels.len(), (EDGE * EDGE) as usize);
    for column in 0..EDGE {
        let value = expected_column(column);
        for row in 0..EDGE {
            let index = (row * EDGE + column) as usize;
            assert_eq!(
                pixels[index],
                [value, value, value, value],
                "pixel ({column}, {row}) must carry TEXCOORD0.x = {value}"
            );
        }
    }
    eprintln!(
        "GPU: 38,400-class mesh packed to {linked_bytes} B drew {} px on {}",
        EDGE * EDGE,
        device.name_str()
    );
}
