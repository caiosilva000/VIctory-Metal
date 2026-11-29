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
