//! The clip position the export enables and the columns the emitted
//! `SV_Position` element declares are the same channels (C29B).
//!
//! The provenance row and the store pass are two readings of one export: a
//! channel the row calls `program` must be a channel the DXIL stores. A
//! channel with a value but no column is therefore refused by name
//! ([`POSITION_CHANNEL_UNSTORED`]), never left out and never stored as `0.0`.
//! An input assembler fill is D3D's own `0.0`/`1.0`, not a console value, so
//! it may widen the emitted element (a two-component position still reaches
//! clip space as `(x, y, 0, 1)`). A clip or cull distance no instruction
//! writes is omitted from the emitted signature: a host handed one reads 0
//! there, which clips every vertex.

use super::container::SigElement;
use super::lower::{self, POSITION_CHANNEL_UNSTORED, PositionSource};
use crate::native::{HwStage, NativeProgram, StageIo, Usage, VsInput, VsOutput};
use crate::{ShaderError, io, ir, resource, structure};

/// `exp pos0, v4, v5, v6, v7 done` then `s_endpgm`: all four channels are
/// values.
const POSITION_ONLY: [u32; 3] = [0xF800_08CF, 0x0706_0504, 0xBF81_0000];

/// `v_mov_b32 v4..v7, v0` (the vertex id), then `exp pos0, v4..v7 done`: the
/// vertexless full-screen shape.
const VERTEX_ID_POSITION: [u32; 7] = [
    0x7E08_0300, // v_mov_b32 v4, v0
    0x7E0A_0300, // v_mov_b32 v5, v0
    0x7E0C_0300, // v_mov_b32 v6, v0
    0x7E0E_0300, // v_mov_b32 v7, v0
    0xF800_08CF, // exp pos0, v4, v5, v6, v7 done
    0x0706_0504,
    0xBF81_0000, // s_endpgm
];

/// `exp pos0, v12, v13, v14, v15 done` then `s_endpgm`: the position's two
/// channels come from the fetched attribute, and the assembler fills the
/// other two.
const POSITION_FROM_V12: [u32; 3] = [0xF800_08CF, 0x0F0E_0D0C, 0xBF81_0000];

/// `exp pos1, v4, v5, off, off` (two clip distances), then `exp pos0, v4..v7
/// done`, then `s_endpgm`.
const CLIP_THEN_POSITION: [u32; 5] = [
    0xF800_00D3, // exp pos1, v4, v5, off, off (not done)
    0x0000_0504,
    0xF800_08CF, // exp pos0, v4, v5, v6, v7 done
    0x0706_0504,
    0xBF81_0000, // s_endpgm
];

/// `exp pos0, v4, v5, v6, off done` then `s_endpgm`: the export enables three
/// channels and names no value for the fourth.
const POSITION_WITHOUT_W: [u32; 3] = [0xF800_08C7, 0x0006_0504, 0xBF81_0000];

/// One `float` signature element of `cols` channels from `col`.
fn element(name: &str, kind: u8, row: u32, col: u8, cols: u8) -> SigElement {
    SigElement {
        name: name.into(),
        index: 0,
        kind,
        comp: 9,
        interp: 0,
        row: Some(row),
        col,
        cols,
        usage: 0,
        half: false,
    }
}

/// The `SV_Position` output element, `cols` columns wide.
fn position(cols: u8) -> SigElement {
    element("SV_Position", 3, 0, 0, cols)
}

/// One fetch record: `usage`'s attribute at signature row `row`, its format
/// supplying `mask`'s channels into `vgpr + channel`.
fn record(usage: Usage, row: u8, mask: u8, vgpr: u8) -> VsInput {
    VsInput {
        usage,
        row,
        mask,
        vgpr,
    }
}

/// Lowers a vertex program built from `code`, with `records` the fetch
/// shader's attributes in stage-data order.
fn lower_vertex(
    records: Vec<VsInput>,
    inputs: Vec<SigElement>,
    outputs: Vec<SigElement>,
    code: &[u32],
    vgprs: u16,
) -> Result<lower::Lowered, ShaderError> {
    lower_vertex_with_console(records, inputs, outputs, Vec::new(), code, vgprs)
}

/// [`lower_vertex`] with the console's own output declarations
/// (`VS_OUTPUTS`), which name the `exp pos1`/`pos2` distance parameters a
/// container `OSG1` may omit.
fn lower_vertex_with_console(
    records: Vec<VsInput>,
    inputs: Vec<SigElement>,
    outputs: Vec<SigElement>,
    console_outputs: Vec<VsOutput>,
    code: &[u32],
    vgprs: u16,
) -> Result<lower::Lowered, ShaderError> {
    let native = NativeProgram {
        stage: HwStage::Vs,
        wave64: true,
        vgprs,
        layout: Vec::new(),
        used: Vec::new(),
        io: StageIo::Vs {
            inputs: records,
            outputs: console_outputs,
        },
        code: code.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = ir::build(&native.patched_code(), native.wave64, native.vgprs)?;
    let p = &p;
    let st = structure::structure(p)?;
    let res = resource::track(p, &native.layout, native.stage, Some(&st))?;
    let io = io::raise(p, &native)?;
    lower::lower(&lower::Parts {
        native: &native,
        p,
        st: &st,
        io: &io,
        res: &res,
        inputs,
        outputs,
        prims: Vec::new(),
        mesh_stride: 0,
        view_marks: false,
        atomic_locks: false,
        atomic_lock_rounds: false,
        atomic_umax: false,
        bias_as_gradients: false,
        host_wave32: false,
        two_slot: false,
        narrow_waves: false,
        bvh_no_hit: false,
    })
}

/// The emitted `OSG1`'s elements.
fn osg1(lowered: &lower::Lowered) -> Vec<SigElement> {
    let container = crate::dxbc::Container::parse(&lowered.dxil).expect("a container");
    let part = container
        .part(crate::FourCC::OSG1)
        .expect("the emitted container declares an output signature");
    super::signature(part.data).expect("a readable signature")
}

/// The fifth channel of the clip position, `1.0f`'s bits.
const ONE_F32: i64 = 0x3f80_0000;

/// The columns of `lowered`'s stores into `element`, ascending.
fn stored_columns(lowered: &lower::Lowered, element: u32) -> Vec<u8> {
    let mut columns: Vec<u8> = lowered
        .stores
        .iter()
        .filter(|(id, ..)| *id == element)
        .map(|(_, col, _)| *col)
        .collect();
    columns.sort_unstable();
    columns
}

#[test]
fn a_console_element_narrower_than_the_export_is_widened_to_the_export() {
    // The console's signature declares three columns for the clip position
    // while the export enables four values. DXIL declares `SV_Position` as a
    // `float4` with mask `0xF`, so the emitted element carries four columns and
    // all four stores land: a `w` the element omitted would keep its zero
    // initialiser, and a zero `w` clips every vertex of every draw. Measured on
    // this host, the narrow element covers none of 4,096 samples.
    let lowered = lower_vertex(
        vec![record(Usage::Other(0), 0, 0b1111, 4)],
        vec![element("POSITION", 0, 0, 0, 4)],
        vec![position(3)],
        &POSITION_ONLY,
        8,
    )
    .expect("a narrower console element is widened, not refused");
    let emitted = osg1(&lowered);
    let position = emitted
        .iter()
        .find(|e| e.kind == 3)
        .expect("the emitted signature declares a clip position");
    assert_eq!(position.cols, 4, "the clip position declares four columns");
    assert_eq!(
        stored_columns(&lowered, 0),
        vec![0, 1, 2, 3],
        "all four channels are stored, `w` included"
    );

    // Without any `SV_Position` element at all, the same channel is the same
    // refusal: no silent skip.
    let err = match lower_vertex(
        vec![record(Usage::Other(0), 0, 0b1111, 4)],
        vec![element("POSITION", 0, 0, 0, 4)],
        Vec::new(),
        &POSITION_ONLY,
        8,
    ) {
        Ok(_) => panic!("a position element the signature lacks is refused"),
        Err(err) => err,
    };
    assert_eq!(
        err,
        ShaderError::Unsupported {
            offset: 0,
            what: POSITION_CHANNEL_UNSTORED,
        }
    );
}

#[test]
fn the_vertexless_fullscreen_shape_stores_all_four_columns() {
    let lowered = lower_vertex(Vec::new(), Vec::new(), vec![position(4)], &VERTEX_ID_POSITION, 8)
        .expect("a vertexless position lowers");
    assert_eq!(stored_columns(&lowered, 0), vec![0, 1, 2, 3]);
    assert_eq!(lowered.stores.len(), 4, "one store per enabled channel");
    let osg = osg1(&lowered);
    let position = osg
        .iter()
        .find(|e| e.kind == 3)
        .expect("the emitted signature declares the clip position");
    assert_eq!(position.cols, 4, "four columns declared, four stored");
}

#[test]
fn the_stage_in_shape_stores_all_four_columns() {
    // The `p5`/`p6` shape: two four-channel normalized attributes and a
    // two-channel float attribute, the clip position taken from the last.
    // Its x and y come from memory; z and w are the assembler's fills.
    let lowered = lower_vertex(
        vec![
            record(Usage::Generic, 0, 0b1111, 4),
            record(Usage::Generic, 1, 0b1111, 8),
            record(Usage::Other(0), 2, 0b0011, 12),
        ],
        vec![
            element("TEXCOORD", 0, 0, 0, 4),
            element("TEXCOORD", 0, 1, 0, 4),
            element("POSITION", 0, 2, 0, 4),
        ],
        vec![position(4)],
        &POSITION_FROM_V12,
        16,
    )
    .expect("a stage-in position lowers");
    assert_eq!(
        lowered.position_sources,
        Some([
            PositionSource::Program,
            PositionSource::Program,
            PositionSource::Default,
            PositionSource::Default,
        ])
    );
    assert_eq!(stored_columns(&lowered, 0), vec![0, 1, 2, 3]);
    assert_eq!(lowered.stores.len(), 4, "one store per enabled channel");
    let w = lowered
        .stores
        .iter()
        .find(|(id, col, _)| *id == 0 && *col == 3)
        .map(|(_, _, value)| *value);
    assert_eq!(w, Some(Some(ONE_F32)), "w is the assembler's 1.0 fill");
    let osg = osg1(&lowered);
    let position = osg.iter().find(|e| e.kind == 3).expect("a position element");
    assert_eq!(position.cols, 4);
}

#[test]
fn a_fill_widens_a_three_column_position_to_four() {
    // The console declares three columns, and the fourth channel is the input
    // assembler's `1.0` fill: not a console value, so the emitted element is
    // widened to declare the column the fill needs. Refusing here would clip
    // away a position D3D itself completes.
    let lowered = lower_vertex(
        vec![record(Usage::Other(0), 0, 0b0011, 12)],
        vec![element("POSITION", 0, 0, 0, 4)],
        vec![position(3)],
        &POSITION_FROM_V12,
        16,
    )
    .expect("a filled fourth channel widens the element");
    assert_eq!(stored_columns(&lowered, 0), vec![0, 1, 2, 3]);
    assert_eq!(
        lowered
            .stores
            .iter()
            .find(|(id, col, _)| *id == 0 && *col == 3)
            .map(|(_, _, value)| *value),
        Some(Some(ONE_F32))
    );
    let osg = osg1(&lowered);
    let position = osg.iter().find(|e| e.kind == 3).expect("a position element");
    assert_eq!(position.cols, 4, "the fill's column is declared");
}

#[test]
fn a_three_channel_export_is_completed_with_one_and_four_columns() {
    // `exp pos0, v4, v5, v6, off done` with a `SV_Position` element that
    // declares three columns: neither the export nor the console signature
    // names a fourth channel, so the emitted element would keep `w` at its
    // zero initialiser and clip every vertex of every draw (measured: 0 of
    // 4,096 samples). The exporter stores D3D's `1.0` explicitly and declares
    // the column.
    let lowered = lower_vertex(
        vec![record(Usage::Other(0), 0, 0b1111, 4)],
        vec![element("POSITION", 0, 0, 0, 3)],
        vec![position(3)],
        &POSITION_WITHOUT_W,
        8,
    )
    .expect("an export of three channels lowers");
    assert_eq!(stored_columns(&lowered, 0), vec![0, 1, 2, 3]);
    assert_eq!(
        lowered
            .stores
            .iter()
            .find(|(id, col, _)| *id == 0 && *col == 3)
            .map(|(_, _, value)| *value),
        Some(Some(ONE_F32)),
        "the fourth channel is stored as 1.0, not left at the initialiser"
    );
    assert_eq!(
        lowered.position_sources,
        Some([
            PositionSource::Program,
            PositionSource::Program,
            PositionSource::Program,
            PositionSource::Default,
        ]),
        "the completed channel is D3D's fill, not the program's value"
    );
    assert_eq!(lowered.position_fill_one, 0b1000);
    let osg = osg1(&lowered);
    let position = osg.iter().find(|e| e.kind == 3).expect("a position element");
    assert_eq!(position.cols, 4, "the completed column is declared");
}

#[test]
fn a_written_clip_distance_element_is_kept_and_narrowed() {
    // `exp pos1` enables two of the four declared clip distances. The element
    // is written, so it is kept, and declares only the two columns the
    // instruction writes.
    let lowered = lower_vertex(
        vec![record(Usage::Other(0), 0, 0b1111, 4)],
        vec![element("POSITION", 0, 0, 0, 4)],
        vec![position(4), element("SV_ClipDistance", 6, 1, 0, 4)],
        &CLIP_THEN_POSITION,
        8,
    )
    .expect("a clip distance export lowers");
    let osg = osg1(&lowered);
    let clip = osg
        .iter()
        .find(|e| e.kind == 6)
        .expect("the written clip distance element is declared");
    assert_eq!(clip.cols, 2, "only the exported distances are declared");
    let id = osg.iter().position(|e| e.kind == 6).expect("a clip element") as u32;
    assert_eq!(stored_columns(&lowered, id), vec![0, 1]);
}

#[test]
fn a_console_clip_distance_the_container_omits_is_still_declared_and_stored() {
    // A title may export `exp pos1` distances while its container's `OSG1`
    // declares no distance element: the console's stage data (`VS_OUTPUTS`)
    // names the parameter, the shader's own signature does not. Before this
    // fix `Target::Position(1)` resolved to `None` and both stores vanished,
    // so the clipper had no distance and D3D12 clipped only at `x = ±w` (the
    // measured right-edge extrusion of a 2D run). The stage data now supplies
    // the element; the export narrows it to the columns it writes.
    let console = vec![VsOutput {
        usage: Usage::ClipDistance,
        row: 1,
        param: 1,
        fp16: false,
        pack2: false,
    }];
    let lowered = lower_vertex_with_console(
        vec![record(Usage::Other(0), 0, 0b1111, 4)],
        vec![element("POSITION", 0, 0, 0, 4)],
        vec![position(4)],
        console,
        &CLIP_THEN_POSITION,
        8,
    )
    .expect("a console clip distance the container omits lowers");
    let osg = osg1(&lowered);
    let clip = osg
        .iter()
        .find(|e| e.kind == 6)
        .expect("the console-declared clip distance is emitted");
    assert_eq!(clip.row, Some(1), "the element lands on the exported row");
    assert_eq!(clip.index, 0, "the first declared distance element");
    assert_eq!(clip.cols, 2, "only the two exported distances are declared");
    let id = osg.iter().position(|e| e.kind == 6).expect("a clip element") as u32;
    assert_eq!(
        stored_columns(&lowered, id),
        vec![0, 1],
        "both `exp pos1` values reach the element"
    );

    // The same program with no console declaration keeps the old, silent
    // drop: this is the negative control the fix removes, pinned so a
    // regression cannot pretend the element was always there.
    let lowered = lower_vertex(
        vec![record(Usage::Other(0), 0, 0b1111, 4)],
        vec![element("POSITION", 0, 0, 0, 4)],
        vec![position(4)],
        &CLIP_THEN_POSITION,
        8,
    )
    .expect("a container with no distance element lowers");
    let osg = osg1(&lowered);
    assert!(
        !osg.iter().any(|e| matches!(e.kind, 6 | 7)),
        "with no console declaration the container's omission still drops the export"
    );
    assert_eq!(lowered.stores.len(), 4, "only the position's channels are stored");
}

#[test]
fn a_console_clip_distance_exporting_nothing_is_not_declared() {
    // The console stage data lists the clipper's distance array even when the
    // program exports no `pos1`/`pos2`. The appended element must be omitted
    // again by `distance_columns`: a declared distance nothing writes reads 0
    // on the host and clips every vertex.
    let lowered = lower_vertex_with_console(
        vec![record(Usage::Other(0), 0, 0b1111, 4)],
        vec![element("POSITION", 0, 0, 0, 4)],
        vec![position(4)],
        vec![VsOutput {
            usage: Usage::ClipDistance,
            row: 1,
            param: 1,
            fp16: false,
            pack2: false,
        }],
        &POSITION_ONLY,
        8,
    )
    .expect("a position with no distance export lowers");
    let osg = osg1(&lowered);
    assert!(
        !osg.iter().any(|e| matches!(e.kind, 6 | 7)),
        "a console distance no export writes is never declared"
    );
    assert!(osg.iter().any(|e| e.kind == 3), "the position stays declared");
    assert_eq!(lowered.stores.len(), 4, "only the position's channels are stored");
}
