//! Cycle 57: the live 38,400-byte mesh output class, before and after linking.
//!
//! The class is the world-load mesh pipeline whose translated declaration is
//! 38,400 bytes in Metal's aligned layout: 128 declared vertices of a 300-byte
//! vertex (the 16-byte position, 17 full four-channel rows and one
//! three-channel row, `16 + 17*16 + 12 = 300`, `128 * 300 = 38,400`). Metal
//! allows 32,768, so the standalone declaration is refused. ADR-221's linked
//! packer proves the class *can* be expressed under the budget when the paired
//! pixel stage never reads some rows.
//!
//! These are the CPU-side boundaries Cycle 58 measures without a boot:
//!
//! * the standalone declaration is 38,400 B (the number Metal reported in
//!   `.swarm/logs/c56-boot180/guest.log`);
//! * a pixel consumer reading 15 of the 17 full rows leaves exactly
//!   `128 * 256 = 32,768` B — the largest declaration Metal accepts — and every
//!   row it reads survives with its semantic, index and channel span;
//! * a consumer reading 16 full rows keeps `128 * 272 = 34,816` B, so the pair
//!   is refused with the link step's existing named reason instead of being
//!   truncated or dropped row by row. That is the live pair's shape: the boot's
//!   `translate_linked` attempt for mesh `1c451759513efb4c` refused with
//!   `mesh outputs required by the next stage exceed 32 KiB`.
//!
//! The containers are built here from public ISA words and signature rows
//! (never a title asset), exactly as the hardware test's fixture is.

use victory_shader::emit::{
    METAL_MESH_OUTPUT_BYTES, MeshPruneReason, Options, fits_mesh_output_budget, mesh_output_layout,
    mesh_outputs, mesh_pack_proof, translate, translate_linked,
};
use victory_shader::native::{MeshIo, NativeProgram, PsInput, StageIo, Usage, VsOutput};
use victory_shader::{FourCC, HwStage, ShaderError};

// ----- fixture --------------------------------------------------------------

/// The class: 128 vertices of 300 aligned bytes.
const VERTICES: u32 = 128;
const PRIMITIVES: u32 = 128;
const THREADS: u32 = 128;
/// Mesh `exp prim` literal packing indices `(0, 1, 2)`.
const INDICES_0_1_2: u32 = 0x0020_0400;

/// A `DXBC` container from parts (the crate's builder is test-only).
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

/// The mesh `OSG1` declaration and the native export list that writes it.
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

/// The mesh program's GFX10 code: one export per declared row, the position
/// last, exactly the shape the emitter lowers.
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

/// A pixel program reading four channels of each of the first `reads`
/// TEXCOORD rows. Every read is exported on its own, so the emitter cannot
/// drop one as dead code: the row is one the pixel stage genuinely observes.
fn pixel_words(reads: u32) -> Vec<u32> {
    let p1 = |vdst: u32, attr: u32, ch: u32| 0xC800_0000u32 | (vdst << 18) | (attr << 10) | (ch << 8);
    let p2 = |vdst: u32, attr: u32, ch: u32| 0xC801_0001u32 | (vdst << 18) | (attr << 10) | (ch << 8);
    let mut words = Vec::new();
    for attr in 0..reads {
        for ch in 0..4 {
            let vdst = 2 + ch;
            words.extend([p1(vdst, attr, ch), p2(vdst, attr, ch)]);
        }
        words.extend([0xF800_180F, 0x0504_0302]); // exp mrt0 v2, v3, v4, v5 done vm
    }
    words.push(0xBF81_0000); // s_endpgm
    words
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

/// The mesh container and a paired pixel container that reads `reads` rows.
struct Fixture {
    mesh: Vec<u8>,
    pixel: Vec<u8>,
}

impl Fixture {
    fn new(reads: u32) -> Self {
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

        let inputs: Vec<PsInput> = (0..reads)
            .map(|k| PsInput {
                usage: Usage::Generic,
                // TEXCOORD k lives in register row k + 1.
                row: (k + 1) as u8,
                mask: 0xF,
                attr: k as u8,
                flat: false,
                fp16: false,
                pack2: false,
                row2: 0,
            })
            .collect();
        let pixel_native = NativeProgram {
            stage: HwStage::Ps,
            wave64: false,
            vgprs: 8,
            layout: vec![],
            used: vec![],
            io: StageIo::Ps {
                inputs,
                input_addr: 1 << 1,
                db_shader_control: 0,
                patches: vec![],
            },
            code: pixel_words(reads)
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect(),
        };
        let isg = signature_part(
            &(0..reads)
                .map(|k| Row {
                    name: "TEXCOORD",
                    index: k,
                    sv: 0,
                    register: k + 1,
                    mask: 0xF,
                    raw: 3,
                })
                .collect::<Vec<_>>(),
        );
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

// ----- tests ----------------------------------------------------------------

/// The declared class: 128 vertices of 300 aligned bytes, 38,400 B standalone.
fn standalone() -> victory_shader::emit::HostShader {
    let fixture = Fixture::new(1);
    translate(&fixture.mesh).expect("the standalone mesh translates")
}

#[test]
fn the_live_shape_declares_38_400_bytes_standalone() {
    let ms = standalone();
    let layout = mesh_output_layout(&ms.dxil)
        .expect("the emitted container parses")
        .expect("a mesh output declaration");
    assert_eq!(layout.vertices, VERTICES);
    assert_eq!(layout.primitives, PRIMITIVES);
    assert_eq!(layout.aligned_before, 38_400);
    assert_eq!(layout.packed_before, 38_400);
    assert!(layout.aligned_before > METAL_MESH_OUTPUT_BYTES);
    assert!(!fits_mesh_output_budget(&ms.dxil).expect("the budget is measurable"));
    assert_eq!(
        mesh_outputs(&ms.dxil).map(|outputs| outputs.bytes()),
        Some(38_400)
    );
    eprintln!(
        "verdict: live shape standalone = {} B aligned / {} B packed at {} vertices \
         (limit {METAL_MESH_OUTPUT_BYTES}); refused standalone",
        layout.aligned_before, layout.packed_before, layout.vertices
    );
}

/// The boundary the class can reach when the pixel stage proves some rows
/// unread: 15 of the 17 full rows is exactly Metal's 32,768-byte limit.
#[test]
fn fifteen_read_rows_fit_the_live_shape_at_the_exact_limit() {
    let fixture = Fixture::new(15);
    let standalone = translate(&fixture.mesh).expect("the standalone mesh translates");
    let declared = mesh_output_layout(&standalone.dxil)
        .expect("the emitted container parses")
        .expect("a mesh output declaration");
    assert_eq!(declared.aligned_before, 38_400);

    let (linked, pixel) = translate_linked(&fixture.mesh, Some(&fixture.pixel), Options::default())
        .expect("the linked packer translates a pair that fits");
    assert!(pixel.is_some(), "a paired pixel stage");

    let layout = mesh_output_layout(&linked.dxil)
        .expect("the linked container parses")
        .expect("a mesh output declaration");
    // The position plus the fifteen rows the pixel reads, and nothing else:
    // 16 + 15*16 = 256 B per vertex.
    assert_eq!(layout.vertices, VERTICES);
    assert_eq!(layout.aligned_after, 32_768);
    assert_eq!(layout.packed_after, 32_768);
    assert!(layout.aligned_after <= METAL_MESH_OUTPUT_BYTES, "{layout:?}");
    assert!(
        fits_mesh_output_budget(&linked.dxil).expect("the linked budget is measurable"),
        "the linked declaration must fit the budget"
    );
    // The rows the pixel reads survive with their semantics and channels; the
    // two full rows and the three-channel row it never reads are pruned, with
    // the proof's own vocabulary. The proof reads emitted containers: its
    // counts come from `PSV0`, which a console container does not carry.
    let emitted_pixel = translate(&fixture.pixel).expect("the pixel translates");
    let proof = mesh_pack_proof(&standalone.dxil, Some(&emitted_pixel.dxil))
        .expect("the proof parses the container")
        .expect("a mesh output declaration");
    assert!(proof.linkage_proven, "{proof:?}");
    assert!(proof.fits, "{proof:?}");
    assert_eq!(proof.aligned_after, 32_768);
    assert_eq!(proof.pruned.len(), 3, "17 - 15 full rows and the tail row");
    assert!(
        proof
            .pruned
            .iter()
            .all(|row| row.reason == Some(MeshPruneReason::UnreadByPixel)),
        "only provably unread rows are pruned"
    );
    for k in 0..15 {
        assert!(
            proof
                .retained
                .iter()
                .any(|row| row.kind == 0 && row.index == k && row.declared_cols == 4),
            "read row {k} is retained whole"
        );
    }
    eprintln!(
        "verdict: linked pair = {} B aligned / {} B packed ({} retained, {} pruned, limit {}); \
         fits = {}",
        layout.aligned_after,
        layout.packed_after,
        proof.retained.len(),
        proof.pruned.len(),
        METAL_MESH_OUTPUT_BYTES,
        proof.fits
    );
}

/// The live pair's shape: a consumer that reads sixteen of the full rows needs
/// 34,816 B after pruning, so the pair is refused with the link step's own
/// named reason. Nothing is dropped to fit: every row the pixel reads stays.
#[test]
fn sixteen_read_rows_keep_the_pair_over_budget_and_refuse_by_name() {
    let fixture = Fixture::new(16);
    let error = translate_linked(&fixture.mesh, Some(&fixture.pixel), Options::default())
        .expect_err("16 of 17 full rows cannot fit the budget");
    let ShaderError::Unsupported { what, .. } = &error else {
        panic!("expected the named unsupported-translation refusal, saw {error}");
    };
    assert!(
        what.contains("exceed 32 KiB"),
        "the link step's existing named reason: {what}"
    );
    eprintln!("verdict: 16 read rows -> refused by name: {error}");

    // The proof agrees, and it never drops a row the pixel reads.
    let standalone = translate(&fixture.mesh).expect("the standalone mesh translates");
    let emitted_pixel = translate(&fixture.pixel).expect("the pixel translates");
    let proof = mesh_pack_proof(&standalone.dxil, Some(&emitted_pixel.dxil))
        .expect("the proof parses the container")
        .expect("a mesh output declaration");
    assert!(proof.linkage_proven, "{proof:?}");
    assert!(!proof.fits);
    assert_eq!(proof.aligned_after, 34_816);
    assert!(
        proof.pruned.iter().all(|row| {
            row.reason == Some(MeshPruneReason::UnreadByPixel) && row.kind == 0
        }),
        "nothing read is pruned"
    );
    assert!(
        proof
            .retained
            .iter()
            .any(|row| row.kind == 3),
        "the position always survives"
    );
    for k in 0..16 {
        assert!(
            proof
                .retained
                .iter()
                .any(|row| row.kind == 0 && row.index == k),
            "read row {k} is retained"
        );
    }
    eprintln!(
        "verdict: refused pair keeps {} rows, prunes {} unread rows, {} B aligned",
        proof.retained.len(),
        proof.pruned.len(),
        proof.aligned_after
    );
}

/// A depth-only draw (no pixel consumer) can always prune the arbitrary rows:
/// the class fits with only the position and the system values left.
#[test]
fn the_live_shape_fits_a_depth_only_draw() {
    let fixture = Fixture::new(1);
    let (linked, pixel) =
        translate_linked(&fixture.mesh, None, Options::default()).expect("depth-only linking");
    assert!(pixel.is_none());
    let layout = mesh_output_layout(&linked.dxil)
        .expect("the linked container parses")
        .expect("a mesh output declaration");
    assert!(
        fits_mesh_output_budget(&linked.dxil).expect("measurable"),
        "{layout:?}"
    );
    assert_eq!(layout.aligned_after, VERTICES * 16);
    eprintln!(
        "verdict: depth-only linked = {} B for {} vertices",
        layout.aligned_after, layout.vertices
    );
}
