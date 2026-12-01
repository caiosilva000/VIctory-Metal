//! Border proof for the 38,400-byte mesh output class.
//!
//! The class is 64 declared vertices of a 600-byte Metal-aligned vertex: the
//! 16-byte position, 36 full four-channel rows and one two-component system
//! value (5,632 bytes over the 32,768-byte budget). The runtime proof
//! ([`victory_shader::emit::mesh_pack_proof`]) must:
//!
//! * fit it when the paired pixel stage proves some arbitrary rows are never
//!   read, by pruning exactly those rows and never a row it does read;
//! * keep every row and refuse when the pixel stage reads them all, instead of
//!   truncating the payload;
//! * fit a depth-only draw by pruning every arbitrary row and keeping the
//!   system values.
//!
//! The system value is one no other mapping table names, so the class also
//! pins that an unfamiliar system value is counted rather than failing the
//! proof (which is how an over-budget pair used to reach the host unmeasured).
//!
//! Run with:
//! ```text
//! cargo test -p victory-shader --target aarch64-apple-darwin \
//!     --test c55_mesh_pack_bound -- --test-threads=1
//! ```

use victory_shader::emit::{METAL_MESH_OUTPUT_BYTES, MeshPruneReason, mesh_pack_proof};
use victory_shader::FourCC;

/// A `DXBC` container from parts (the shader crate's own builder is test-only).
fn build(parts: &[(FourCC, Vec<u8>)]) -> Vec<u8> {
    let table = 0x20 + 4 * parts.len();
    let total = table + parts.iter().map(|(_, data)| 8 + data.len()).sum::<usize>();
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

/// One signature row: name, semantic index, raw D3D system value, register,
/// declared channel mask.
#[derive(Clone, Copy)]
struct RowSpec<'a> {
    name: &'a str,
    index: u32,
    kind: u32,
    register: u32,
    mask: u8,
    /// The channels an `ISG1` consumer reads; `0` for a producer row.
    read: u8,
}

/// `OSG1`/`PSG1`/`ISG1` bytes: count, 32-byte rows from offset 8, then names.
fn signature_part(rows: &[RowSpec<'_>]) -> Vec<u8> {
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
        out.extend(row.kind.to_le_bytes());
        out.extend(3u32.to_le_bytes()); // float32
        out.extend(row.register.to_le_bytes());
        out.extend([row.mask, row.read, 0, 0]);
        out.extend(0u32.to_le_bytes());
    }
    out.extend(names);
    out
}

/// A mesh `PSV0` part: stage 13, 64 declared vertices, no primitives.
fn mesh_psv0() -> Vec<u8> {
    let mut psv = Vec::new();
    psv.extend(48u32.to_le_bytes());
    psv.resize(4 + 48, 0);
    psv[4 + 12..4 + 14].copy_from_slice(&64u16.to_le_bytes());
    psv[4 + 14..4 + 16].copy_from_slice(&0u16.to_le_bytes());
    psv[4 + 24] = 13;
    psv
}

/// A pixel `PSV0` part: stage 0.
fn pixel_psv0() -> Vec<u8> {
    let mut psv = Vec::new();
    psv.extend(48u32.to_le_bytes());
    psv.resize(4 + 48, 0);
    psv[4 + 24] = 0;
    psv
}

/// The class: 64 vertices of position, `full_rows` arbitrary full rows and one
/// two-component system value no mapping table names.
fn mesh_container(full_rows: usize) -> Vec<u8> {
    let mut rows = vec![RowSpec {
        name: "SV_Position",
        index: 0,
        kind: 1,
        register: 0,
        mask: 0xF,
        read: 0,
    }];
    for index in 0..full_rows {
        rows.push(RowSpec {
            name: "TEXCOORD",
            index: index as u32,
            kind: 0,
            register: index as u32 + 1,
            mask: 0xF,
            read: 0,
        });
    }
    rows.push(RowSpec {
        name: "",
        index: 0,
        kind: 24,
        register: full_rows as u32 + 1,
        mask: 0x3,
        read: 0,
    });
    build(&[
        (FourCC::OSG1, signature_part(&rows)),
        (FourCC::PSG1, signature_part(&[])),
        (FourCC::PSV0, mesh_psv0()),
    ])
}

/// A pixel container whose `ISG1` reads `read` of the full rows, in full.
fn pixel_container(read: usize) -> Vec<u8> {
    let rows: Vec<RowSpec> = (0..read)
        .map(|index| RowSpec {
            name: "TEXCOORD",
            index: index as u32,
            kind: 0,
            register: 0,
            mask: 0xF,
            read: 0xF,
        })
        .collect();
    build(&[
        (FourCC::ISG1, signature_part(&rows)),
        (FourCC::PSV0, pixel_psv0()),
    ])
}

const FULL_ROWS: usize = 36;

#[test]
fn the_38400_class_fits_by_pruning_only_rows_the_pixel_never_reads() {
    let mesh = mesh_container(FULL_ROWS);
    let pixel = pixel_container(30);
    let proof = mesh_pack_proof(&mesh, Some(&pixel))
        .expect("the mesh container parses")
        .expect("a mesh output declaration");

    assert_eq!(proof.limit, METAL_MESH_OUTPUT_BYTES);
    assert_eq!(proof.declared_aligned, 38_400, "the class's declared layout");
    assert_eq!(proof.declared_packed, 38_400);
    assert!(proof.declared_aligned > METAL_MESH_OUTPUT_BYTES);
    assert!(proof.linkage_proven);

    // 36 full rows + the two-component system value: six full rows go, the
    // system value stays, and 16 + 30*16 + 8 = 504 bytes per vertex.
    assert!(proof.fits, "{proof:?}");
    assert_eq!(proof.pruned.len(), 6);
    assert_eq!(proof.aligned_after, 32_256);
    assert_eq!(proof.packed_after, 32_256);
    assert!(proof.aligned_after <= METAL_MESH_OUTPUT_BYTES);
    assert!(
        proof
            .pruned
            .iter()
            .all(|row| row.reason == Some(MeshPruneReason::UnreadByPixel)),
        "only provably unread rows are pruned"
    );
    assert!(
        proof.retained.iter().any(|row| row.kind == 3),
        "the position is always retained"
    );
    assert!(
        proof.retained.iter().any(|row| row.kind != 0 && row.kind != 3),
        "the unnamed system value is never pruned"
    );
    for index in 0..30 {
        assert!(
            proof
                .retained
                .iter()
                .any(|row| row.kind == 0 && row.index == index),
            "read row {index} is retained"
        );
    }
    // Every declared row is accounted for exactly once.
    assert_eq!(
        proof.retained.len() + proof.pruned.len(),
        FULL_ROWS + 2,
        "position, {FULL_ROWS} full rows and the system value"
    );
}

#[test]
fn the_38400_class_is_refused_whole_when_the_pixel_reads_every_row() {
    let mesh = mesh_container(FULL_ROWS);
    let pixel = pixel_container(FULL_ROWS);
    let proof = mesh_pack_proof(&mesh, Some(&pixel))
        .expect("the mesh container parses")
        .expect("a mesh output declaration");

    assert!(proof.linkage_proven);
    assert!(!proof.fits, "the payload cannot be expressed under the budget");
    assert!(proof.pruned.is_empty(), "nothing is dropped on a guess");
    assert_eq!(
        proof.retained.len(),
        FULL_ROWS + 2,
        "every declared row is kept: the payload is refused, not truncated"
    );
    assert_eq!(proof.aligned_after, 38_400);
    assert_eq!(proof.packed_after, 38_400);
}

#[test]
fn the_38400_class_fits_a_depth_only_draw_by_pruning_the_arbitrary_rows() {
    let mesh = mesh_container(FULL_ROWS);
    let proof = mesh_pack_proof(&mesh, None)
        .expect("the mesh container parses")
        .expect("a mesh output declaration");

    assert!(proof.linkage_proven, "a depth-only draw proves its linkage");
    assert!(proof.fits, "{proof:?}");
    assert_eq!(proof.pruned.len(), FULL_ROWS);
    assert_eq!(proof.retained.len(), 2, "the position and the system value");
    assert_eq!(proof.aligned_after, 64 * 24);
    assert_eq!(proof.packed_after, 64 * 24);
}
