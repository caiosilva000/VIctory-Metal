//! The components a fetched vertex format does not supply (Cycle 28C).
//!
//! D3D's input assembler expands a vertex element to four components: the
//! channels the format holds come from memory, and the rest are filled with
//! `0.0` — except the clip position's fourth, which is `1.0`, so a
//! two-component position reaches clip space as `(x, y, 0, 1)` instead of
//! being clipped away by `w = 0`. A channel the row itself does not declare is
//! still refused, and a position channel nothing supplies is refused by name
//! rather than stored as the zero a leftover register read produced.

use super::container::SigElement;
use super::lower::{self, POSITION_CHANNEL_UNSOURCED, PositionSource};
use crate::native::{HwStage, NativeProgram, StageIo, Usage, VsInput};
use crate::{ShaderError, io, ir, resource, structure};

use PositionSource::{Default, Program};

/// `exp pos0, v4, v5, v6, v7 done` then `s_endpgm`: the clip position is the
/// four registers a fetch shader fills, which is what a converted
/// pass-through vertex program exports.
const POSITION_ONLY: [u32; 3] = [0xF800_08CF, 0x0706_0504, 0xBF81_0000];

/// `exp pos0, v8, v9, v10, v11 done` then `s_endpgm`: a position taken from
/// registers the fetch shader never filled.
const POSITION_FROM_V8: [u32; 3] = [0xF800_08CF, 0x0B0A_0908, 0xBF81_0000];

/// `v_mov_b32 v6, v1` (a VGPR no instruction writes and no fetch fills),
/// `v_and_b32 v6, -1, v6`, then `exp pos0, v4, v5, v6, v7 done`: `z` is a
/// leftover one move and one mask away from where it was read, and nothing
/// that produced it is a source.
const LAUNDERED_LEFTOVER_POSITION: [u32; 5] = [
    0x7E0C_0301, // v_mov_b32 v6, v1 (v1 is never written)
    0x360C_0CC1, // v_and_b32 v6, -1, v6
    0xF800_08CF, // exp pos0, v4, v5, v6, v7 done
    0x0706_0504,
    0xBF81_0000, // s_endpgm
];

/// `v_mov_b32 v4..v7, v0` (the vertex id) then `exp pos0, v4, v5, v6, v7
/// done` and `s_endpgm`: the vertexless fullscreen shape, whose only input is
/// the vertex id.
const VERTEX_ID_POSITION: [u32; 7] = [
    0x7E08_0300, // v_mov_b32 v4, v0
    0x7E0A_0300, // v_mov_b32 v5, v0
    0x7E0C_0300, // v_mov_b32 v6, v0
    0x7E0E_0300, // v_mov_b32 v7, v0
    0xF800_08CF, // exp pos0, v4, v5, v6, v7 done
    0x0706_0504,
    0xBF81_0000, // s_endpgm
];

/// `exp pos0, v4, v5, v6 done` then `s_endpgm`: the export enables no fourth
/// channel, so the store writes none.
const POSITION_WITHOUT_W: [u32; 3] = [0xF800_08C7, 0x0006_0504, 0xBF81_0000];

/// One signature element of `float` channels, `cols` of them from channel 0.
fn element(name: &str, kind: u8, row: u32, cols: u8) -> SigElement {
    SigElement {
        name: name.into(),
        index: 0,
        kind,
        comp: 9,
        interp: 0,
        row: Some(row),
        col: 0,
        cols,
        usage: 0,
        half: false,
    }
}

/// Lowers a vertex program built from `code`, with `records` the fetch
/// shader's attributes in stage-data order and `inputs` the signature.
fn lower_vertex(
    records: Vec<VsInput>,
    inputs: Vec<SigElement>,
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
            outputs: Vec::new(),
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
        outputs: vec![element("SV_Position", 3, 0, 4)],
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

/// Lowers a pass-through vertex program that exports `v4..v8` as its clip
/// position, `position` its signature row and `others` the other rows.
fn lower_position(
    records: Vec<VsInput>,
    position: SigElement,
    others: Vec<SigElement>,
) -> Result<lower::Lowered, ShaderError> {
    let mut inputs = others;
    inputs.push(position);
    lower_vertex(records, inputs, &POSITION_ONLY, 8)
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

/// The position record: usage 0, row 0, `mask` channels into `v4`.
fn position_record(mask: u8) -> VsInput {
    record(Usage::Other(0), 0, mask, 4)
}

/// The constant the program stores in channel `col` of its first output
/// element: `Some(None)` when the channel is one the program computes (no
/// constant), `None` when nothing was stored there.
fn stored(shader: &lower::Lowered, col: u8) -> Option<Option<i64>> {
    shader
        .stores
        .iter()
        .find(|(element, channel, _)| *element == 0 && *channel == col)
        .map(|(_, _, value)| *value)
}

/// `1.0f`'s bit pattern, as a float channel is stored.
const ONE_F32: i64 = 0x3f80_0000;

#[test]
fn a_two_component_position_fills_z_with_zero_and_w_with_one() {
    // R32G32_FLOAT: two channels fetched into v4 and v5, the signature
    // declaring four.
    let shader = lower_position(
        vec![position_record(0b0011)],
        element("POSITION", 0, 0, 4),
        Vec::new(),
    )
    .expect("a two-component position lowers");
    assert_eq!(
        shader.position_sources,
        Some([Program, Program, Default, Default])
    );
    // x and y are the fetched channels: the program's own values, no
    // constant. z is D3D's 0.0 and w its 1.0.
    assert_eq!(stored(&shader, 0), Some(None), "x is fetched");
    assert_eq!(stored(&shader, 1), Some(None), "y is fetched");
    assert_eq!(stored(&shader, 2), Some(Some(0)), "z is filled with 0.0");
    assert_eq!(
        stored(&shader, 3),
        Some(Some(ONE_F32)),
        "w is filled with 1.0"
    );
}

#[test]
fn a_three_component_position_fills_only_w() {
    let shader = lower_position(
        vec![position_record(0b0111)],
        element("POSITION", 0, 0, 4),
        Vec::new(),
    )
    .expect("a three-component position lowers");
    assert_eq!(
        shader.position_sources,
        Some([Program, Program, Program, Default])
    );
    assert_eq!(stored(&shader, 2), Some(None), "z is fetched");
    assert_eq!(
        stored(&shader, 3),
        Some(Some(ONE_F32)),
        "w is filled with 1.0"
    );
}

#[test]
fn a_four_component_position_keeps_its_own_w() {
    let shader = lower_position(
        vec![position_record(0b1111)],
        element("POSITION", 0, 0, 4),
        Vec::new(),
    )
    .expect("a four-component position lowers");
    assert_eq!(
        shader.position_sources,
        Some([Program, Program, Program, Program])
    );
    for col in 0..4 {
        assert_eq!(stored(&shader, col), Some(None), "channel {col} is fetched");
    }
}

#[test]
fn a_two_component_texcoord_keeps_z_and_w_at_zero() {
    // The same shape, but the attribute is not the position: nothing asks the
    // fill for `1.0` there, so the fill is `0.0` in every missing channel.
    let shader = lower_position(
        vec![record(Usage::Generic, 0, 0b0011, 4)],
        element("TEXCOORD", 0, 0, 4),
        Vec::new(),
    )
    .expect("a two-component texcoord lowers");
    assert_eq!(
        shader.position_sources,
        Some([Program, Program, Default, Default])
    );
    assert_eq!(stored(&shader, 2), Some(Some(0)), "z is filled with 0.0");
    assert_eq!(stored(&shader, 3), Some(Some(0)), "w is filled with 0.0");
}

#[test]
fn a_channel_the_row_does_not_declare_is_still_refused() {
    // The signature declares two channels, so channels 2 and 3 are past the
    // row's own width: the existing refusal stands, and the fill does not
    // reach them.
    let err = match lower_position(
        vec![position_record(0b0011)],
        element("POSITION", 0, 0, 2),
        Vec::new(),
    ) {
        Ok(_) => panic!("a read past the row's declared width is refused"),
        Err(err) => err,
    };
    match err {
        ShaderError::Unsupported { what, .. } => {
            assert_eq!(what, "a vertex input the signature lacks");
        }
        other => panic!("unexpected error: {other:?}"),
    }
}

#[test]
fn a_position_channel_nothing_supplies_is_refused_by_name() {
    // The fetch fills v4 and v5, and the program exports v8..v12 as its
    // position: `z` and `w` come from registers nothing supplies, so the
    // export refuses them instead of storing the zero a leftover register read
    // produced.
    let err = match lower_vertex(
        vec![position_record(0b0011)],
        vec![element("POSITION", 0, 0, 4)],
        &POSITION_FROM_V8,
        12,
    ) {
        Ok(_) => panic!("a position channel with no source is refused"),
        Err(err) => err,
    };
    match err {
        ShaderError::Unsupported { what, .. } => {
            assert_eq!(what, POSITION_CHANNEL_UNSOURCED);
        }
        other => panic!("unexpected error: {other:?}"),
    }
}

#[test]
fn a_vertexless_program_computing_its_position_from_the_vertex_id_declares_no_stage_in() {
    // No fetch records and no signature: the vertexless fullscreen shape. The
    // program's only input is the vertex id, and its position is four
    // registers it computes from it, so every channel is the program's own
    // and a receiver can tell this apart from a fetched position (ADR-111).
    let row = lower_vertex(Vec::new(), Vec::new(), &VERTEX_ID_POSITION, 8)
        .expect("a vertexless program exporting a position lowers")
        .position_row()
        .expect("the program exports a clip position");
    assert_eq!(
        row.sources,
        [Program; 4],
        "every channel is the program's own"
    );
    assert_eq!(row.fill_one, 0, "no channel is an input assembler fill");
    assert!(row.reads_vertex_id, "the program reads the vertex id");
    assert!(!row.reads_stage_in, "it declares no stage-in");
}

#[test]
fn a_reduced_stage_in_position_row_reports_the_input_assemblers_fills() {
    // R32G32_FLOAT: the format supplies x and y, so D3D fills z with `0.0`
    // and the clip position's fourth channel with `1.0`.
    let row = lower_position(
        vec![position_record(0b0011)],
        element("POSITION", 0, 0, 4),
        Vec::new(),
    )
    .expect("a two-component position lowers")
    .position_row()
    .expect("the program exports a clip position");
    assert_eq!(row.sources, [Program, Program, Default, Default]);
    assert_eq!(row.fill_one, 0b1000, "only w is the assembler's 1.0 fill");
    assert!(row.reads_stage_in);
    assert!(!row.reads_vertex_id);

    // R32_FLOAT: y joins the fills, z and w keep theirs.
    let row = lower_position(
        vec![position_record(0b0001)],
        element("POSITION", 0, 0, 4),
        Vec::new(),
    )
    .expect("a one-component position lowers")
    .position_row()
    .expect("the program exports a clip position");
    assert_eq!(row.sources, [Program, Default, Default, Default]);
    assert_eq!(row.fill_one, 0b1000, "only w is the assembler's 1.0 fill");
}

#[test]
fn a_generic_reduced_row_fills_the_fourth_channel_with_zero() {
    // The same shape, but the format feeds an attribute that is not the
    // position: D3D fills `1.0` only for the clip position's fourth channel,
    // so here the fill is `0.0` and the row says so.
    let row = lower_position(
        vec![record(Usage::Generic, 0, 0b0011, 4)],
        element("POSITION", 0, 0, 4),
        Vec::new(),
    )
    .expect("a two-component attribute exported as the position lowers")
    .position_row()
    .expect("the program exports a clip position");
    assert_eq!(row.sources, [Program, Program, Default, Default]);
    assert_eq!(row.fill_one, 0, "a generic attribute's fill is 0.0");
}

#[test]
fn a_position_export_that_enables_no_fourth_channel_stores_the_completed_one() {
    // `exp pos0, v4, v5, v6 done`: the console export enables no fourth
    // channel. Leaving it to the element's zero initialiser clipped every
    // vertex of every draw, so the exporter stores the `1.0` D3D completes a
    // clip position with, and the row names it the fill it is (`default`,
    // `1.0`) rather than the program's value or an unsourced one.
    let lowered = lower_vertex(
        vec![position_record(0b1111)],
        vec![element("POSITION", 0, 0, 4)],
        &POSITION_WITHOUT_W,
        8,
    )
    .expect("an export with no fourth channel lowers");
    assert_eq!(
        lowered.position_sources,
        Some([Program, Program, Program, Default])
    );
    assert_eq!(
        lowered.position_fill_one,
        0b1000,
        "only the fourth channel is the completed 1.0"
    );
    for col in 0..3 {
        assert_eq!(stored(&lowered, col), Some(None), "channel {col} is stored");
    }
    assert_eq!(
        stored(&lowered, 3),
        Some(Some(ONE_F32)),
        "w is stored as 1.0, never left at the zero initialiser"
    );
}

#[test]
fn a_leftover_carried_through_a_move_and_a_mask_is_still_unsourced() {
    // `v_mov_b32 v6, v1` over a VGPR no instruction writes, then
    // `v_and_b32 v6, -1, v6`: `z` is computed from nothing but the leftover,
    // so the row names the channel `unsourced` instead of `program`. The
    // translation still succeeds (the classification changes no register
    // value), which is what keeps the row publishable — a silent zero is
    // named, never laundered.
    let lowered = lower_vertex(
        vec![position_record(0b1111)],
        vec![element("POSITION", 0, 0, 4)],
        &LAUNDERED_LEFTOVER_POSITION,
        8,
    )
    .expect("an export through a move of a leftover lowers");
    assert_eq!(
        lowered.position_sources,
        Some([Program, Program, PositionSource::Unsourced, Program]),
        "the channel the leak reaches is unsourced; the others are the program's"
    );
    assert_eq!(lowered.position_fill_one, 0, "no channel is a fill");
    // The value is still stored (the register keeps its own bits): the row is
    // the only thing that changed, so a receiver that refuses unsourced
    // positions still sees where the value came from.
    assert!(stored(&lowered, 2).is_some(), "z is still stored");
}

#[test]
fn a_container_without_a_position_returns_no_row_beside_the_same_payload() {
    // The public entry point beside `translate`: a compute program exports no
    // clip position, so it carries no row, and the payload is the same bytes
    // the existing entry point produces.
    let code = [0x00, 0x00, 0x81, 0xBF]; // s_endpgm
    let part = crate::native::tests::fspx(&code, 0, [64, 1, 1], false, &[]);
    let container = crate::dxbc::build(&[(crate::FourCC::ACCC, &part)]);
    let (shader, row) = super::translate_with_row(&container, super::Options::default())
        .expect("a compute program translates");
    assert_eq!(row, None, "no program here exports a clip position");
    let plain = super::translate(&container).expect("a compute program translates");
    assert_eq!(shader.dxil, plain.dxil, "the payload is unchanged");
    assert_eq!(
        super::position_sources(&container).expect("the container translates"),
        None
    );
}

#[test]
fn the_stage_in_mapping_fills_the_channels_past_the_format() {
    // The mapping itself: the fetched channels are attributes, the channels
    // above the mask are fills, and only the position's fourth channel fills
    // with `1.0`.
    let mapping = |usage: Usage, mask: u8| {
        let native = NativeProgram {
            stage: HwStage::Vs,
            wave64: true,
            vgprs: 8,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::Vs {
                inputs: vec![record(usage, 0, mask, 4)],
                outputs: Vec::new(),
            },
            code: POSITION_ONLY.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).expect("ir");
        let io = io::raise(&p, &native).expect("io");
        io.inputs
            .iter()
            .filter_map(|&(_, input)| match input {
                io::Input::Attribute { channel, .. } => Some((channel, "attribute")),
                io::Input::StageDefault { channel, one, .. } => {
                    Some((channel, if one { "one" } else { "zero" }))
                }
                _ => None,
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(
        mapping(Usage::Other(0), 0b0011),
        vec![(0, "attribute"), (1, "attribute"), (2, "zero"), (3, "one")]
    );
    assert_eq!(
        mapping(Usage::Generic, 0b0011),
        vec![(0, "attribute"), (1, "attribute"), (2, "zero"), (3, "zero")]
    );
    // A four-component format fills nothing: every channel is fetched.
    assert_eq!(
        mapping(Usage::Other(0), 0b1111),
        vec![
            (0, "attribute"),
            (1, "attribute"),
            (2, "attribute"),
            (3, "attribute")
        ]
    );
}
