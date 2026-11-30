//! Native Metal pipeline and encoder state for the D3D12 core render states.
//!
//! Owner module reserved by the orchestrator for Cycle 06 (ADR-026): blend
//! state, depth-stencil state (including `OMSetStencilRef`/`OMSetBlendFactor`),
//! rasterizer state (cull mode, winding, fill mode, depth bias), render-target
//! and depth clears, and pitched upload-to-private texture copies.
//!
//! Nothing here falls back to D3D12 or D3DMetal. An unrepresentable state is an
//! explicit error, never a silent default.
//!
//! # Split between pipeline state and encoder state
//!
//! Metal's `MTLRenderPipelineState` bakes per-attachment blending into the
//! pipeline, while cull/winding/fill/depth-bias, the stencil reference and the
//! blend-colour constant are render-encoder state. [`apply_blend_attachment`]
//! is therefore called while the pipeline descriptor is built, and
//! [`apply_rasterizer`], [`apply_stencil_ref`] and [`apply_blend_color`] are
//! called on a live `MTLRenderCommandEncoder`. Depth/stencil comparison state
//! is a separate cached `MTLDepthStencilState` bound per draw.
//!
//! Every wire enum already refused undefined D3D12 codes at decode time; the
//! mapping functions here are total and panic-free.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use crate::macos::device::DirectMetalTransport;
use crate::macos::objc::{self, ObjcObject};
use crate::transport::MetalError;
use crate::wire_v3::{
    BlendAttachment, BlendFactor, BlendOperation, CompareFunction, CullMode, DepthStencilState,
    FillMode, FrontFaceWinding, RasterizerState, StencilOperation,
};

/// `MTLBlendFactorZero`.
const MTL_BLEND_FACTOR_ZERO: usize = 0;
/// `MTLBlendFactorOne`.
const MTL_BLEND_FACTOR_ONE: usize = 1;
/// `MTLBlendFactorSourceColor`.
const MTL_BLEND_FACTOR_SOURCE_COLOR: usize = 2;
/// `MTLBlendFactorOneMinusSourceColor`.
const MTL_BLEND_FACTOR_ONE_MINUS_SOURCE_COLOR: usize = 3;
/// `MTLBlendFactorSourceAlpha`.
const MTL_BLEND_FACTOR_SOURCE_ALPHA: usize = 4;
/// `MTLBlendFactorOneMinusSourceAlpha`.
const MTL_BLEND_FACTOR_ONE_MINUS_SOURCE_ALPHA: usize = 5;
/// `MTLBlendFactorDestinationColor`.
const MTL_BLEND_FACTOR_DESTINATION_COLOR: usize = 6;
/// `MTLBlendFactorOneMinusDestinationColor`.
const MTL_BLEND_FACTOR_ONE_MINUS_DESTINATION_COLOR: usize = 7;
/// `MTLBlendFactorDestinationAlpha`.
const MTL_BLEND_FACTOR_DESTINATION_ALPHA: usize = 8;
/// `MTLBlendFactorOneMinusDestinationAlpha`.
const MTL_BLEND_FACTOR_ONE_MINUS_DESTINATION_ALPHA: usize = 9;
/// `MTLBlendFactorSourceAlphaSaturated`.
const MTL_BLEND_FACTOR_SOURCE_ALPHA_SATURATED: usize = 10;
/// `MTLBlendFactorBlendColor`.
const MTL_BLEND_FACTOR_BLEND_COLOR: usize = 11;
/// `MTLBlendFactorOneMinusBlendColor`.
const MTL_BLEND_FACTOR_ONE_MINUS_BLEND_COLOR: usize = 12;
/// `MTLBlendFactorSource1Color`.
const MTL_BLEND_FACTOR_SOURCE1_COLOR: usize = 15;
/// `MTLBlendFactorOneMinusSource1Color`.
const MTL_BLEND_FACTOR_ONE_MINUS_SOURCE1_COLOR: usize = 16;
/// `MTLBlendFactorSource1Alpha`.
const MTL_BLEND_FACTOR_SOURCE1_ALPHA: usize = 17;
/// `MTLBlendFactorOneMinusSource1Alpha`.
const MTL_BLEND_FACTOR_ONE_MINUS_SOURCE1_ALPHA: usize = 18;

/// `MTLBlendOperationAdd`.
const MTL_BLEND_OPERATION_ADD: usize = 0;
/// `MTLBlendOperationSubtract`.
const MTL_BLEND_OPERATION_SUBTRACT: usize = 1;
/// `MTLBlendOperationReverseSubtract`.
const MTL_BLEND_OPERATION_REVERSE_SUBTRACT: usize = 2;
/// `MTLBlendOperationMin`.
const MTL_BLEND_OPERATION_MIN: usize = 3;
/// `MTLBlendOperationMax`.
const MTL_BLEND_OPERATION_MAX: usize = 4;

/// `MTLCompareFunctionNever`.
const MTL_COMPARE_FUNCTION_NEVER: usize = 0;
/// `MTLCompareFunctionLess`.
const MTL_COMPARE_FUNCTION_LESS: usize = 1;
/// `MTLCompareFunctionEqual`.
const MTL_COMPARE_FUNCTION_EQUAL: usize = 2;
/// `MTLCompareFunctionLessEqual`.
const MTL_COMPARE_FUNCTION_LESS_EQUAL: usize = 3;
/// `MTLCompareFunctionGreater`.
const MTL_COMPARE_FUNCTION_GREATER: usize = 4;
/// `MTLCompareFunctionNotEqual`.
const MTL_COMPARE_FUNCTION_NOT_EQUAL: usize = 5;
/// `MTLCompareFunctionGreaterEqual`.
const MTL_COMPARE_FUNCTION_GREATER_EQUAL: usize = 6;
/// `MTLCompareFunctionAlways`.
const MTL_COMPARE_FUNCTION_ALWAYS: usize = 7;

/// `MTLStencilOperationKeep`.
const MTL_STENCIL_OPERATION_KEEP: usize = 0;
/// `MTLStencilOperationZero`.
const MTL_STENCIL_OPERATION_ZERO: usize = 1;
/// `MTLStencilOperationReplace`.
const MTL_STENCIL_OPERATION_REPLACE: usize = 2;
/// `MTLStencilOperationIncrementClamp`.
const MTL_STENCIL_OPERATION_INCREMENT_CLAMP: usize = 3;
/// `MTLStencilOperationDecrementClamp`.
const MTL_STENCIL_OPERATION_DECREMENT_CLAMP: usize = 4;
/// `MTLStencilOperationInvert`.
const MTL_STENCIL_OPERATION_INVERT: usize = 5;
/// `MTLStencilOperationIncrementWrap`.
const MTL_STENCIL_OPERATION_INCREMENT_WRAP: usize = 6;
/// `MTLStencilOperationDecrementWrap`.
const MTL_STENCIL_OPERATION_DECREMENT_WRAP: usize = 7;

/// `MTLTriangleFillModeFill`.
const MTL_TRIANGLE_FILL_MODE_FILL: usize = 0;
/// `MTLTriangleFillModeLines`.
const MTL_TRIANGLE_FILL_MODE_LINES: usize = 1;

/// `MTLCullModeNone`.
const MTL_CULL_MODE_NONE: usize = 0;
/// `MTLCullModeFront`.
const MTL_CULL_MODE_FRONT: usize = 1;
/// `MTLCullModeBack`.
const MTL_CULL_MODE_BACK: usize = 2;

/// `MTLWindingClockwise`.
const MTL_WINDING_CLOCKWISE: usize = 0;
/// `MTLWindingCounterClockwise`.
const MTL_WINDING_COUNTER_CLOCKWISE: usize = 1;

/// Where an encoder's rasterizer state came from.
///
/// The state trace used to publish `cull=unset` whenever no wire
/// `SetRasterizerState` had run, which conflated two very different cases: a
/// title that culls nothing and a host that applies nothing. Recording the
/// source separates them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum RasterizerSource {
    /// Neither a wire `SetRasterizerState` nor a pipeline's carried state set
    /// it, so Metal's encoder default is in force.
    #[default]
    Default,
    /// A wire `SetRasterizerState` (`RSSetState`).
    Wire,
    /// The rasterizer carried in a content-hashed pipeline's `PipelineState`.
    Pipeline,
}

impl RasterizerSource {
    /// Stable name used by the pass line.
    #[allow(dead_code)] // the labels are fixed strings; this names the enum for callers/tests.
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::Wire => "wire",
            Self::Pipeline => "pipeline",
        }
    }
}

/// Metal's `MTLRenderCommandEncoder` rasterizer defaults.
///
/// Every encoder starts with cull `None`, front-facing `Clockwise`, solid fill
/// and zero depth bias. This is deliberately *not* the D3D12 default: a
/// `D3D12_RASTERIZER_DESC` created with the header defaults (and the guest
/// converter's `RasterizerDesc::default`) is `CullMode BACK`,
/// `FrontCounterClockwise FALSE` (clockwise). A host that applies no rasterizer
/// state therefore disables culling instead of reproducing the D3D12 default;
/// the state trace records this as the `default` source rather than `unset`.
pub(crate) const METAL_DEFAULT_RASTERIZER: RasterizerState = RasterizerState {
    fill: FillMode::Solid,
    cull: CullMode::None,
    front_face: FrontFaceWinding::Clockwise,
    depth_bias: 0,
    slope_scaled_depth_bias: 0.0,
    depth_bias_clamp: 0.0,
    depth_clip: true,
};

/// Maps a D3D12 blend factor onto `MTLBlendFactor`.
///
/// This is the **exact** (dual-source) mapping: `Src1*` names
/// `MTLBlendFactorSource1*`, which Metal only accepts from a fragment stage
/// that exports `[[color(0), index(1)]]`. Use [`blend_factor_for`] when the
/// pipeline's fragment stage may not export that second output; it returns
/// this mapping only when the stage can satisfy dual-source blending.
pub(crate) const fn mtl_blend_factor(factor: BlendFactor) -> usize {
    match factor {
        BlendFactor::Zero => MTL_BLEND_FACTOR_ZERO,
        BlendFactor::One => MTL_BLEND_FACTOR_ONE,
        BlendFactor::SrcColor => MTL_BLEND_FACTOR_SOURCE_COLOR,
        BlendFactor::InvSrcColor => MTL_BLEND_FACTOR_ONE_MINUS_SOURCE_COLOR,
        BlendFactor::SrcAlpha => MTL_BLEND_FACTOR_SOURCE_ALPHA,
        BlendFactor::InvSrcAlpha => MTL_BLEND_FACTOR_ONE_MINUS_SOURCE_ALPHA,
        BlendFactor::DestColor => MTL_BLEND_FACTOR_DESTINATION_COLOR,
        BlendFactor::InvDestColor => MTL_BLEND_FACTOR_ONE_MINUS_DESTINATION_COLOR,
        BlendFactor::DestAlpha => MTL_BLEND_FACTOR_DESTINATION_ALPHA,
        BlendFactor::InvDestAlpha => MTL_BLEND_FACTOR_ONE_MINUS_DESTINATION_ALPHA,
        BlendFactor::SrcAlphaSat => MTL_BLEND_FACTOR_SOURCE_ALPHA_SATURATED,
        BlendFactor::BlendFactor => MTL_BLEND_FACTOR_BLEND_COLOR,
        BlendFactor::InvBlendFactor => MTL_BLEND_FACTOR_ONE_MINUS_BLEND_COLOR,
        BlendFactor::Src1Color => MTL_BLEND_FACTOR_SOURCE1_COLOR,
        BlendFactor::InvSrc1Color => MTL_BLEND_FACTOR_ONE_MINUS_SOURCE1_COLOR,
        BlendFactor::Src1Alpha => MTL_BLEND_FACTOR_SOURCE1_ALPHA,
        BlendFactor::InvSrc1Alpha => MTL_BLEND_FACTOR_ONE_MINUS_SOURCE1_ALPHA,
    }
}

/// One blend factor's `MTLBlendFactor` code plus whether the code is the
/// documented single-source approximation rather than the exact factor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BlendFactorMapping {
    /// The `MTLBlendFactor` value written to the descriptor.
    pub(crate) code: usize,
    /// The factor is D3D12's `SRC1_*` and the pipeline cannot export a second
    /// colour output, so it was mapped to the index-0 equivalent.
    pub(crate) approximated: bool,
}

/// Decides the `MTLBlendFactor` for one D3D12 factor.
///
/// D3D12's `SRC1_COLOR`/`INV_SRC1_COLOR`/`SRC1_ALPHA`/`INV_SRC1_ALPHA` read
/// the blend source's *second* output. Metal expresses that only with
/// `MTLBlendFactorSource1*`, and Metal refuses the pipeline unless the
/// fragment function exports `[[color(0), index(1)]]`:
///
/// ```text
/// Fragment shader does not write to render target color(0), index(1) that is
/// required for blending
/// ```
///
/// The translated fragment stages this host builds emit only index 0, so
/// enabling `Source1*` on them makes the pipeline uncompilable (a boot
/// measured 59 mesh pipelines refused that way). When
/// `dual_source_capable` is false this maps those four factors to the same
/// channel's index-0 source (`SourceColor`, `OneMinusSourceColor`,
/// `SourceAlpha`, `OneMinusSourceAlpha`) and marks the mapping approximated.
/// The pipeline then compiles and renders; the approximation is counted and
/// logged once per process by [`note_dual_source_approximation`].
pub(crate) const fn blend_factor_for(
    factor: BlendFactor,
    dual_source_capable: bool,
) -> BlendFactorMapping {
    let approximated = !dual_source_capable
        && matches!(
            factor,
            BlendFactor::Src1Color
                | BlendFactor::InvSrc1Color
                | BlendFactor::Src1Alpha
                | BlendFactor::InvSrc1Alpha
        );
    if !approximated {
        return BlendFactorMapping {
            code: mtl_blend_factor(factor),
            approximated: false,
        };
    }
    let code = match factor {
        BlendFactor::Src1Color => MTL_BLEND_FACTOR_SOURCE_COLOR,
        BlendFactor::InvSrc1Color => MTL_BLEND_FACTOR_ONE_MINUS_SOURCE_COLOR,
        BlendFactor::Src1Alpha => MTL_BLEND_FACTOR_SOURCE_ALPHA,
        BlendFactor::InvSrc1Alpha => MTL_BLEND_FACTOR_ONE_MINUS_SOURCE_ALPHA,
        _ => mtl_blend_factor(factor),
    };
    BlendFactorMapping {
        code,
        approximated: true,
    }
}

/// Pipelines whose `SRC1_*` blend factors were mapped to their single-source
/// equivalents because the fragment stage exports only `color(0)`.
static DUAL_SOURCE_APPROXIMATIONS: AtomicU64 = AtomicU64::new(0);

/// Records one pipeline built with the single-source approximation.
///
/// The counter is monotonic and allocation-free; the first occurrence logs one
/// fixed line (never per draw). A caller may read it with
/// [`dual_source_approximations`].
fn note_dual_source_approximation() -> u64 {
    let count = DUAL_SOURCE_APPROXIMATIONS.fetch_add(1, Ordering::Relaxed) + 1;
    if count == 1 {
        tracing::warn!(
            counter = "metal_dual_source_blend_approximations",
            "a pipeline's SRC1 blend factors are mapped to their single-source equivalents: \
             the translated fragment stage exports only color(0)"
        );
    }
    count
}

/// How many pipelines were built with the single-source blend approximation.
///
/// Monotonic for the process. A live boot must show this growing only when a
/// title's fragment stage exports only `color(0)` and its blend state names a
/// `SRC1_*` factor; it is never a per-draw count.
pub fn dual_source_approximations() -> u64 {
    DUAL_SOURCE_APPROXIMATIONS.load(Ordering::Relaxed)
}

/// Maps a D3D12 blend operation onto `MTLBlendOperation`.
pub(crate) const fn mtl_blend_operation(operation: BlendOperation) -> usize {
    match operation {
        BlendOperation::Add => MTL_BLEND_OPERATION_ADD,
        BlendOperation::Subtract => MTL_BLEND_OPERATION_SUBTRACT,
        BlendOperation::RevSubtract => MTL_BLEND_OPERATION_REVERSE_SUBTRACT,
        BlendOperation::Min => MTL_BLEND_OPERATION_MIN,
        BlendOperation::Max => MTL_BLEND_OPERATION_MAX,
    }
}

/// Maps a D3D12 comparison function onto `MTLCompareFunction`.
pub(crate) const fn mtl_compare_function(function: CompareFunction) -> usize {
    match function {
        CompareFunction::Never => MTL_COMPARE_FUNCTION_NEVER,
        CompareFunction::Less => MTL_COMPARE_FUNCTION_LESS,
        CompareFunction::Equal => MTL_COMPARE_FUNCTION_EQUAL,
        CompareFunction::LessEqual => MTL_COMPARE_FUNCTION_LESS_EQUAL,
        CompareFunction::Greater => MTL_COMPARE_FUNCTION_GREATER,
        CompareFunction::NotEqual => MTL_COMPARE_FUNCTION_NOT_EQUAL,
        CompareFunction::GreaterEqual => MTL_COMPARE_FUNCTION_GREATER_EQUAL,
        CompareFunction::Always => MTL_COMPARE_FUNCTION_ALWAYS,
    }
}

/// Fixed name of a decoded D3D12 compare function, for bounded evidence only.
pub(crate) const fn compare_function_name(function: CompareFunction) -> &'static str {
    match function {
        CompareFunction::Never => "never",
        CompareFunction::Less => "less",
        CompareFunction::Equal => "equal",
        CompareFunction::LessEqual => "less_equal",
        CompareFunction::Greater => "greater",
        CompareFunction::NotEqual => "not_equal",
        CompareFunction::GreaterEqual => "greater_equal",
        CompareFunction::Always => "always",
    }
}

/// Depth decision a bound `MTLDepthStencilState` was built from.
///
/// The values are copied from the state `new_depth_stencil_state` (or the
/// harness's invented `Less` default) actually built, so a traced draw can
/// publish `depth_enable`/`depth_write`/`depth_func` without asking the guest
/// again at draw time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DepthTestParams {
    /// `DepthStencilState::depth_enable` the state was built from.
    pub enabled: bool,
    /// `DepthStencilState::depth_write` the state was built from.
    pub write: bool,
    /// Fixed name of the compare function the state was built with.
    pub func: &'static str,
    /// `DepthStencilState::stencil_enable`. A disabled stencil test compares
    /// `Always` with both masks zero (see `apply_stencil_face`), so publishing
    /// this is what tells "the stencil plane kills every fragment" apart from
    /// "the vertex stage produced none": a boot where every draw passes zero
    /// samples cannot decide between them from the depth fields alone.
    pub stencil_enabled: bool,
    /// Fixed name of the front face's compare function.
    pub stencil_func: &'static str,
    /// The front face's stencil read mask.
    pub stencil_read_mask: u8,
    /// The front face's stencil write mask.
    pub stencil_write_mask: u8,
}

/// `MTLDepthStencilState` handles whose build parameters are still known.
///
/// Bounded so a long boot cannot grow it without limit; an evicted handle is
/// simply unknown, never assumed to test depth.
const MAX_DEPTH_TEST_STATES: usize = 4096;

/// Process-wide `(raw handle, parameters)` ring, oldest first.
static DEPTH_TEST_STATES: OnceLock<Mutex<Vec<(usize, DepthTestParams)>>> = OnceLock::new();

fn depth_test_states() -> &'static Mutex<Vec<(usize, DepthTestParams)>> {
    DEPTH_TEST_STATES.get_or_init(|| Mutex::new(Vec::new()))
}

/// Records the parameters one `MTLDepthStencilState` was built from.
pub(crate) fn note_depth_test_state(raw: objc::Id, params: DepthTestParams) {
    if raw.is_null() {
        return;
    }
    let mut states = depth_test_states()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    if states.len() >= MAX_DEPTH_TEST_STATES {
        states.remove(0);
    }
    states.push((raw as usize, params));
}

/// Parameters recorded for `raw`, newest entry first, when still retained.
pub(crate) fn depth_test_state(raw: objc::Id) -> Option<DepthTestParams> {
    if raw.is_null() {
        return None;
    }
    let states = depth_test_states()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    states
        .iter()
        .rev()
        .find(|(handle, _)| *handle == raw as usize)
        .map(|(_, params)| *params)
}

/// Maps a D3D12 stencil operation onto `MTLStencilOperation`.
///
/// D3D12's saturating `INCR_SAT`/`DECR_SAT` clamp at the mask boundary and map
/// to Metal's `IncrementClamp`/`DecrementClamp`; the wrapping variants map to
/// `IncrementWrap`/`DecrementWrap`.
pub(crate) const fn mtl_stencil_operation(operation: StencilOperation) -> usize {
    match operation {
        StencilOperation::Keep => MTL_STENCIL_OPERATION_KEEP,
        StencilOperation::Zero => MTL_STENCIL_OPERATION_ZERO,
        StencilOperation::Replace => MTL_STENCIL_OPERATION_REPLACE,
        StencilOperation::IncrSat => MTL_STENCIL_OPERATION_INCREMENT_CLAMP,
        StencilOperation::DecrSat => MTL_STENCIL_OPERATION_DECREMENT_CLAMP,
        StencilOperation::Invert => MTL_STENCIL_OPERATION_INVERT,
        StencilOperation::Incr => MTL_STENCIL_OPERATION_INCREMENT_WRAP,
        StencilOperation::Decr => MTL_STENCIL_OPERATION_DECREMENT_WRAP,
    }
}

/// Maps a D3D12 fill mode onto `MTLTriangleFillMode`.
pub(crate) const fn mtl_fill_mode(mode: FillMode) -> usize {
    match mode {
        FillMode::Wireframe => MTL_TRIANGLE_FILL_MODE_LINES,
        FillMode::Solid => MTL_TRIANGLE_FILL_MODE_FILL,
    }
}

/// Maps a D3D12 cull mode onto `MTLCullMode`.
pub(crate) const fn mtl_cull_mode(mode: CullMode) -> usize {
    match mode {
        CullMode::None => MTL_CULL_MODE_NONE,
        CullMode::Front => MTL_CULL_MODE_FRONT,
        CullMode::Back => MTL_CULL_MODE_BACK,
    }
}

/// Maps the `FrontCounterClockwise` boolean onto `MTLWinding`.
pub(crate) const fn mtl_winding(winding: FrontFaceWinding) -> usize {
    match winding {
        FrontFaceWinding::Clockwise => MTL_WINDING_CLOCKWISE,
        FrontFaceWinding::CounterClockwise => MTL_WINDING_COUNTER_CLOCKWISE,
    }
}

/// Maps a D3D12 colour write mask onto `MTLColorWriteMask`.
///
/// The two encodings use the same four channels in the opposite bit order:
/// D3D12 is `R=1, G=2, B=4, A=8` while Metal is `R=8, G=4, B=2, A=1`.
pub(crate) const fn mtl_write_mask(write_mask: u8) -> usize {
    let mask = (write_mask & 0b1111) as usize;
    ((mask & 0b0001) << 3)
        | ((mask & 0b0010) << 1)
        | ((mask & 0b0100) >> 1)
        | ((mask & 0b1000) >> 3)
}

// MTLPixelFormat integer color formats. Normalized and floating-point
// formats (including RGB10A2Unorm) keep their configured blend state.
fn integer_color_format(format: usize) -> bool {
    matches!(
        format,
        13 | 14 | 23 | 24 | 33 | 34 | 47 | 48 | 53 | 54 | 63 | 64 | 73 | 74
            | 91 | 97 | 98 | 103 | 104 | 113 | 114 | 120 | 121 | 123 | 124
    )
}

/// Applies one render target's blend state to an
/// `MTLRenderPipelineColorAttachmentDescriptor`.
///
/// # Safety
///
/// `attachment` must be a live colour attachment descriptor of a pipeline
/// descriptor under construction.
pub(crate) unsafe fn apply_blend_attachment(
    attachment: objc::Id,
    pixel_format: usize,
    state: &BlendAttachment,
) -> Result<(), MetalError> {
    // Translated fragment stages export only `[[color(0)]]`, so the exact
    // dual-source `MTLBlendFactorSource1*` factors would make Metal refuse the
    // pipeline. This is the one blend mapping every pipeline build uses.
    // SAFETY: the caller guarantees a live attachment descriptor.
    unsafe { apply_blend_attachment_for(attachment, pixel_format, state, false) }
}

/// [`apply_blend_attachment`] for a pipeline whose fragment stage may or may
/// not export the second colour output.
///
/// `dual_source_capable` is the producer's statement that the fragment stage
/// writes `[[color(0), index(1)]]`. When it is false, `Src1*` factors use the
/// documented single-source approximation ([`blend_factor_for`]) and one
/// bounded counter records the pipeline. A capable stage keeps the exact
/// factors.
pub(crate) unsafe fn apply_blend_attachment_for(
    attachment: objc::Id,
    pixel_format: usize,
    state: &BlendAttachment,
    dual_source_capable: bool,
) -> Result<(), MetalError> {
    if attachment.is_null() {
        return Err(MetalError::InternalError(
            "colour attachment descriptor is nil".to_string(),
        ));
    }
    let mask = mtl_write_mask(state.write_mask);
    if integer_color_format(pixel_format) {
        // Metal rejects blending on integer attachments. The write mask still
        // controls which channels are stored.
        unsafe {
            objc::msg_send_void_u8(attachment, objc::sel(c"setBlendingEnabled:"), 0);
            objc::msg_send_void_usize(attachment, objc::sel(c"setWriteMask:"), mask);
        }
        let mut effective = *state;
        effective.enable = false;
        crate::macos::render::state_trace::note_blend(&effective);
        return Ok(());
    }
    let source_rgb = blend_factor_for(state.src_color, dual_source_capable);
    let destination_rgb = blend_factor_for(state.dst_color, dual_source_capable);
    let source_alpha = blend_factor_for(state.src_alpha, dual_source_capable);
    let destination_alpha = blend_factor_for(state.dst_alpha, dual_source_capable);
    // SAFETY: the caller guarantees a live attachment descriptor; every value
    // is a documented `MTLBlendFactor`/`MTLBlendOperation`/mask encoding.
    unsafe {
        objc::msg_send_void_u8(
            attachment,
            objc::sel(c"setBlendingEnabled:"),
            u8::from(state.enable),
        );
        objc::msg_send_void_usize(
            attachment,
            objc::sel(c"setSourceRGBBlendFactor:"),
            source_rgb.code,
        );
        objc::msg_send_void_usize(
            attachment,
            objc::sel(c"setDestinationRGBBlendFactor:"),
            destination_rgb.code,
        );
        objc::msg_send_void_usize(
            attachment,
            objc::sel(c"setRgbBlendOperation:"),
            mtl_blend_operation(state.color_op),
        );
        objc::msg_send_void_usize(
            attachment,
            objc::sel(c"setSourceAlphaBlendFactor:"),
            source_alpha.code,
        );
        objc::msg_send_void_usize(
            attachment,
            objc::sel(c"setDestinationAlphaBlendFactor:"),
            destination_alpha.code,
        );
        objc::msg_send_void_usize(
            attachment,
            objc::sel(c"setAlphaBlendOperation:"),
            mtl_blend_operation(state.alpha_op),
        );
        objc::msg_send_void_usize(attachment, objc::sel(c"setWriteMask:"), mask);
    }
    if source_rgb.approximated
        || destination_rgb.approximated
        || source_alpha.approximated
        || destination_alpha.approximated
    {
        let _ = note_dual_source_approximation();
    }
    // Bounded census: this is the only place the host learns what a title's
    // blend state and colour write mask will do, because Metal bakes both into
    // the pipeline state. A `blend_write_mask_zero` count is the one class that
    // cannot write any colour.
    crate::macos::render::state_trace::note_blend(state);
    Ok(())
}

/// Builds one `MTLDepthStencilState` from the wire depth/stencil state.
pub(crate) fn new_depth_stencil_state(
    transport: &DirectMetalTransport,
    state: &DepthStencilState,
) -> Result<ObjcObject, MetalError> {
    let class = objc::class(c"MTLDepthStencilDescriptor");
    if class.is_null() {
        return Err(MetalError::InternalError(
            "MTLDepthStencilDescriptor class unavailable".to_string(),
        ));
    }
    // SAFETY: `class` is the documented class and `new` returns a retained,
    // zero-initialized descriptor.
    let raw = unsafe { objc::msg_send_id_0(class, objc::sel(c"new")) };
    let descriptor = ObjcObject::from_retained(raw).ok_or_else(|| {
        MetalError::InternalError("MTLDepthStencilDescriptor creation returned null".to_string())
    })?;
    // SAFETY: the descriptor is live and every value is a documented
    // `MTLCompareFunction`/BOOL/stencil encoding.
    unsafe {
        objc::msg_send_void_usize(
            descriptor.as_raw(),
            objc::sel(c"setDepthCompareFunction:"),
            mtl_compare_function(state.depth_func),
        );
        objc::msg_send_void_u8(
            descriptor.as_raw(),
            objc::sel(c"setDepthWriteEnabled:"),
            u8::from(state.depth_write),
        );
        apply_stencil_face(
            descriptor.as_raw(),
            objc::sel(c"frontFaceStencil"),
            state.stencil_enable,
            &state.front,
        )?;
        apply_stencil_face(
            descriptor.as_raw(),
            objc::sel(c"backFaceStencil"),
            state.stencil_enable,
            &state.back,
        )?;
    }
    // The decision this state is built from, captured before the local
    // `state` binding below shadows the wire value.
    let test = DepthTestParams {
        enabled: state.depth_enable,
        write: state.depth_write,
        func: compare_function_name(state.depth_func),
        stencil_enabled: state.stencil_enable,
        stencil_func: compare_function_name(state.front.func),
        stencil_read_mask: state.front.read_mask,
        stencil_write_mask: state.front.write_mask,
    };
    // SAFETY: `descriptor` is a live depth-stencil descriptor. The device
    // selector returns a retained state or nil.
    let state_raw = unsafe {
        objc::msg_send_id_1(
            transport.device_raw(),
            objc::sel(c"newDepthStencilStateWithDescriptor:"),
            descriptor.as_raw(),
        )
    };
    let state = ObjcObject::from_retained(state_raw).ok_or_else(|| {
        MetalError::InternalError(
            "MTLDevice.newDepthStencilStateWithDescriptor returned nil".to_string(),
        )
    })?;
    // Built from an explicit `DepthStencilState`, so the bind path applies it
    // as-is (only the host-invented `Less` default is refused).
    crate::macos::render::state_trace::note_depth_class(
        state.as_raw(),
        crate::macos::render::state_trace::DepthClass::Explicit,
    );
    note_depth_test_state(state.as_raw(), test);
    Ok(state)
}

/// Fills one face descriptor obtained from `depth_descriptor`.
///
/// # Safety
///
/// `depth_descriptor` must be a live `MTLDepthStencilDescriptor` and `face`
/// the selector returning one of its `MTLStencilDescriptor`s.
unsafe fn apply_stencil_face(
    depth_descriptor: objc::Id,
    face: objc::Sel,
    enabled: bool,
    state: &crate::wire_v3::StencilFaceState,
) -> Result<(), MetalError> {
    // SAFETY: the caller guarantees a live depth-stencil descriptor.
    let stencil = unsafe { objc::msg_send_id_0(depth_descriptor, face) };
    if stencil.is_null() {
        return Err(MetalError::InternalError(
            "MTLDepthStencilDescriptor face stencil is nil".to_string(),
        ));
    }
    // A disabled stencil test never writes: keep the comparison always true
    // and both masks zero so an unconfigured stencil plane stays untouched.
    let (func, read_mask, write_mask) = if enabled {
        (
            mtl_compare_function(state.func),
            u32::from(state.read_mask),
            u32::from(state.write_mask),
        )
    } else {
        (MTL_COMPARE_FUNCTION_ALWAYS, 0, 0)
    };
    // SAFETY: `stencil` is a live `MTLStencilDescriptor`; all values are
    // documented encodings.
    unsafe {
        objc::msg_send_void_usize(stencil, objc::sel(c"setStencilCompareFunction:"), func);
        objc::msg_send_void_usize(
            stencil,
            objc::sel(c"setStencilFailureOperation:"),
            mtl_stencil_operation(state.fail),
        );
        objc::msg_send_void_usize(
            stencil,
            objc::sel(c"setDepthFailureOperation:"),
            mtl_stencil_operation(state.depth_fail),
        );
        objc::msg_send_void_usize(
            stencil,
            objc::sel(c"setDepthStencilPassOperation:"),
            mtl_stencil_operation(state.pass),
        );
        msg_send_void_u32(stencil, objc::sel(c"setReadMask:"), read_mask);
        msg_send_void_u32(stencil, objc::sel(c"setWriteMask:"), write_mask);
    }
    Ok(())
}

/// Applies cull, winding, fill and depth bias to a live render encoder.
///
/// # Safety
///
/// `enc` must be a live `MTLRenderCommandEncoder`.
pub(crate) unsafe fn apply_rasterizer(
    enc: objc::Id,
    state: &RasterizerState,
) -> Result<(), MetalError> {
    // SAFETY: the caller guarantees a live render encoder.
    unsafe { apply_rasterizer_from(enc, state, RasterizerSource::Wire) }
}

/// Applies a content-hashed pipeline's carried rasterizer state.
///
/// The selector bodies are identical to [`apply_rasterizer`]; only the recorded
/// source differs, so the state trace can name `pipeline` instead of `wire`.
///
/// # Safety
///
/// `enc` must be a live `MTLRenderCommandEncoder`.
pub(crate) unsafe fn apply_pipeline_rasterizer(
    enc: objc::Id,
    state: &RasterizerState,
) -> Result<(), MetalError> {
    // SAFETY: the caller guarantees a live render encoder.
    unsafe { apply_rasterizer_from(enc, state, RasterizerSource::Pipeline) }
}

/// Shared body of the wire and pipeline rasterizer application paths.
///
/// # Safety
///
/// `enc` must be a live `MTLRenderCommandEncoder`.
unsafe fn apply_rasterizer_from(
    enc: objc::Id,
    state: &RasterizerState,
    source: RasterizerSource,
) -> Result<(), MetalError> {
    if enc.is_null() {
        return Err(MetalError::InternalError(
            "render encoder is nil".to_string(),
        ));
    }
    // SAFETY: the caller guarantees a live render encoder.
    unsafe {
        objc::msg_send_void_usize(enc, objc::sel(c"setCullMode:"), mtl_cull_mode(state.cull));
        objc::msg_send_void_usize(
            enc,
            objc::sel(c"setFrontFacingWinding:"),
            mtl_winding(state.front_face),
        );
        objc::msg_send_void_usize(
            enc,
            objc::sel(c"setTriangleFillMode:"),
            mtl_fill_mode(state.fill),
        );
        msg_send_void_depth_bias(
            enc,
            objc::sel(c"setDepthBias:slopeScale:clamp:"),
            state.depth_bias as f32,
            state.slope_scaled_depth_bias,
            state.depth_bias_clamp,
        );
    }
    // Recorded here rather than at the caller so both render executors (the
    // `RenderEncoder` path and the device's indirect path) are counted.
    crate::macos::render::state_trace::note_rasterizer_source(state, source);
    Ok(())
}

/// Applies the stencil reference value to a live render encoder.
///
/// # Safety
///
/// `enc` must be a live `MTLRenderCommandEncoder`.
pub(crate) unsafe fn apply_stencil_ref(enc: objc::Id, value: u8) -> Result<(), MetalError> {
    if enc.is_null() {
        return Err(MetalError::InternalError(
            "render encoder is nil".to_string(),
        ));
    }
    // SAFETY: the caller guarantees a live render encoder.
    unsafe {
        msg_send_void_u32(
            enc,
            objc::sel(c"setStencilReferenceValue:"),
            u32::from(value),
        );
    }
    Ok(())
}

/// Applies the blend colour constant to a live render encoder.
///
/// # Safety
///
/// `enc` must be a live `MTLRenderCommandEncoder`.
pub(crate) unsafe fn apply_blend_color(enc: objc::Id, color: [f32; 4]) -> Result<(), MetalError> {
    if enc.is_null() {
        return Err(MetalError::InternalError(
            "render encoder is nil".to_string(),
        ));
    }
    // SAFETY: the caller guarantees a live render encoder.
    unsafe {
        msg_send_void_color4_f32(enc, objc::sel(c"setBlendColorRed:green:blue:alpha:"), color);
    }
    Ok(())
}

/// Cache of `MTLDepthStencilState` objects keyed by the full wire state.
///
/// The key is the whole [`DepthStencilState`] value, so two states that differ
/// in any compare function, operation, mask or enable flag never alias. The
/// cache lives in `DeviceState` and keeps every state alive for the life of
/// the device.
#[derive(Default)]
pub(crate) struct DepthStencilCache {
    states: HashMap<DepthStencilState, ObjcObject>,
}

impl DepthStencilCache {
    /// Creates an empty cache.
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Returns the cached state for `state`, creating it on first use.
    ///
    /// The returned handle is owned by the cache, which outlives every prepared
    /// segment of a submission while the device state guard is held.
    pub(crate) fn get_or_create(
        &mut self,
        transport: &DirectMetalTransport,
        state: &DepthStencilState,
    ) -> Result<objc::Id, MetalError> {
        if let Some(existing) = self.states.get(state) {
            return Ok(existing.as_raw());
        }
        let object = new_depth_stencil_state(transport, state)?;
        let raw = object.as_raw();
        self.states.insert(*state, object);
        Ok(raw)
    }

    /// Number of distinct states built so far.
    pub(crate) fn len(&self) -> usize {
        self.states.len()
    }
}

unsafe fn msg_send_void_u32(target: objc::Id, s: objc::Sel, value: u32) {
    type Fn = unsafe extern "C" fn(objc::Id, objc::Sel, u32);
    let f: Fn = unsafe { std::mem::transmute(objc::msg_send_entry()) };
    // SAFETY: the caller supplies a receiver/selector taking one `uint32_t`.
    unsafe { f(target, s, value) }
}

unsafe fn msg_send_void_depth_bias(
    target: objc::Id,
    s: objc::Sel,
    bias: f32,
    slope_scale: f32,
    clamp: f32,
) {
    type Fn = unsafe extern "C" fn(objc::Id, objc::Sel, f32, f32, f32);
    let f: Fn = unsafe { std::mem::transmute(objc::msg_send_entry()) };
    // SAFETY: the caller supplies a receiver/selector taking three floats.
    unsafe { f(target, s, bias, slope_scale, clamp) }
}

unsafe fn msg_send_void_color4_f32(target: objc::Id, s: objc::Sel, color: [f32; 4]) {
    type Fn = unsafe extern "C" fn(objc::Id, objc::Sel, f32, f32, f32, f32);
    let f: Fn = unsafe { std::mem::transmute(objc::msg_send_entry()) };
    // SAFETY: the caller supplies a receiver/selector taking four floats.
    unsafe { f(target, s, color[0], color[1], color[2], color[3]) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wire_v3::{StencilFaceState, StencilRef};

    fn face() -> StencilFaceState {
        StencilFaceState {
            fail: StencilOperation::Keep,
            depth_fail: StencilOperation::IncrSat,
            pass: StencilOperation::Replace,
            func: CompareFunction::Equal,
            read_mask: 0xff,
            write_mask: 0x0f,
        }
    }

    fn depth_state() -> DepthStencilState {
        DepthStencilState {
            depth_enable: true,
            depth_write: true,
            depth_func: CompareFunction::Less,
            stencil_enable: true,
            front: face(),
            back: face(),
        }
    }

    #[test]
    fn the_src1_blend_decision_follows_the_fragment_stage_capability() {
        // A fragment stage that exports `[[color(0), index(1)]]` keeps the
        // exact dual-source factors; nothing is approximated.
        for (factor, exact) in [
            (BlendFactor::Src1Color, 15),
            (BlendFactor::InvSrc1Color, 16),
            (BlendFactor::Src1Alpha, 17),
            (BlendFactor::InvSrc1Alpha, 18),
        ] {
            let mapping = blend_factor_for(factor, true);
            assert_eq!(mapping.code, exact, "a capable stage keeps {factor:?}");
            assert!(!mapping.approximated);
        }

        // The translated stages export only `[[color(0)]]`; Metal's
        // `Source1*` factors then make the pipeline uncompilable ("Fragment
        // shader does not write to render target color(0), index(1) that is
        // required for blending"). Each maps to its index-0 equivalent instead.
        for (factor, single) in [
            (BlendFactor::Src1Color, MTL_BLEND_FACTOR_SOURCE_COLOR),
            (
                BlendFactor::InvSrc1Color,
                MTL_BLEND_FACTOR_ONE_MINUS_SOURCE_COLOR,
            ),
            (BlendFactor::Src1Alpha, MTL_BLEND_FACTOR_SOURCE_ALPHA),
            (
                BlendFactor::InvSrc1Alpha,
                MTL_BLEND_FACTOR_ONE_MINUS_SOURCE_ALPHA,
            ),
        ] {
            let mapping = blend_factor_for(factor, false);
            assert_eq!(mapping.code, single, "{factor:?} maps to index 0");
            assert!(mapping.approximated, "{factor:?} is an approximation");
            assert_ne!(
                mapping.code,
                mtl_blend_factor(factor),
                "{factor:?} must not enable an MTLBlendFactorSource1* code"
            );
        }

        // Every other factor is unchanged and never approximated, on either
        // path.
        for factor in [
            BlendFactor::Zero,
            BlendFactor::One,
            BlendFactor::SrcColor,
            BlendFactor::InvSrcColor,
            BlendFactor::SrcAlpha,
            BlendFactor::InvSrcAlpha,
            BlendFactor::DestColor,
            BlendFactor::InvDestColor,
            BlendFactor::DestAlpha,
            BlendFactor::InvDestAlpha,
            BlendFactor::SrcAlphaSat,
            BlendFactor::BlendFactor,
            BlendFactor::InvBlendFactor,
        ] {
            assert_eq!(
                blend_factor_for(factor, false),
                BlendFactorMapping {
                    code: mtl_blend_factor(factor),
                    approximated: false
                },
                "{factor:?} is not a dual-source factor"
            );
            assert_eq!(blend_factor_for(factor, true).code, mtl_blend_factor(factor));
        }
        // The census accessor is monotonic and readable.
        let _ = dual_source_approximations();
    }

    #[test]
    fn blend_factors_map_to_metal_values() {
        assert_eq!(mtl_blend_factor(BlendFactor::Zero), 0);
        assert_eq!(mtl_blend_factor(BlendFactor::One), 1);
        assert_eq!(mtl_blend_factor(BlendFactor::SrcColor), 2);
        assert_eq!(mtl_blend_factor(BlendFactor::InvSrcAlpha), 5);
        assert_eq!(mtl_blend_factor(BlendFactor::DestColor), 6);
        assert_eq!(mtl_blend_factor(BlendFactor::SrcAlphaSat), 10);
        assert_eq!(mtl_blend_factor(BlendFactor::BlendFactor), 11);
        assert_eq!(mtl_blend_factor(BlendFactor::Src1Color), 15);
        assert_eq!(mtl_blend_factor(BlendFactor::InvSrc1Alpha), 18);
    }

    #[test]
    fn blend_operations_map_to_metal_values() {
        assert_eq!(mtl_blend_operation(BlendOperation::Add), 0);
        assert_eq!(mtl_blend_operation(BlendOperation::Subtract), 1);
        assert_eq!(mtl_blend_operation(BlendOperation::RevSubtract), 2);
        assert_eq!(mtl_blend_operation(BlendOperation::Min), 3);
        assert_eq!(mtl_blend_operation(BlendOperation::Max), 4);
    }

    #[test]
    fn compare_functions_map_to_metal_values() {
        assert_eq!(mtl_compare_function(CompareFunction::Never), 0);
        assert_eq!(mtl_compare_function(CompareFunction::Less), 1);
        assert_eq!(mtl_compare_function(CompareFunction::Equal), 2);
        assert_eq!(mtl_compare_function(CompareFunction::LessEqual), 3);
        assert_eq!(mtl_compare_function(CompareFunction::Greater), 4);
        assert_eq!(mtl_compare_function(CompareFunction::NotEqual), 5);
        assert_eq!(mtl_compare_function(CompareFunction::GreaterEqual), 6);
        assert_eq!(mtl_compare_function(CompareFunction::Always), 7);
    }

    #[test]
    fn stencil_operations_map_to_metal_values() {
        assert_eq!(mtl_stencil_operation(StencilOperation::Keep), 0);
        assert_eq!(mtl_stencil_operation(StencilOperation::Zero), 1);
        assert_eq!(mtl_stencil_operation(StencilOperation::Replace), 2);
        assert_eq!(mtl_stencil_operation(StencilOperation::IncrSat), 3);
        assert_eq!(mtl_stencil_operation(StencilOperation::DecrSat), 4);
        assert_eq!(mtl_stencil_operation(StencilOperation::Invert), 5);
        assert_eq!(mtl_stencil_operation(StencilOperation::Incr), 6);
        assert_eq!(mtl_stencil_operation(StencilOperation::Decr), 7);
    }

    #[test]
    fn write_mask_translates_d3d12_bits_to_metal_bits() {
        // D3D12 R=1,G=2,B=4,A=8 -> Metal R=8,G=4,B=2,A=1.
        assert_eq!(mtl_write_mask(0b0001), 0b1000);
        assert_eq!(mtl_write_mask(0b0010), 0b0100);
        assert_eq!(mtl_write_mask(0b0100), 0b0010);
        assert_eq!(mtl_write_mask(0b1000), 0b0001);
        // The GPU proof uses R+B (D3D12 0b0101) which must become Metal 0b1010.
        assert_eq!(mtl_write_mask(0b0101), 0b1010);
        assert_eq!(mtl_write_mask(0b1111), 0b1111);
        assert_eq!(mtl_write_mask(0b0000), 0);
        // Only the low four bits are meaningful.
        assert_eq!(mtl_write_mask(0xf5), 0b1010);
    }

    #[test]
    fn rasterizer_and_winding_map_to_metal_values() {
        assert_eq!(mtl_fill_mode(FillMode::Solid), 0);
        assert_eq!(mtl_fill_mode(FillMode::Wireframe), 1);
        assert_eq!(mtl_cull_mode(CullMode::None), 0);
        assert_eq!(mtl_cull_mode(CullMode::Front), 1);
        assert_eq!(mtl_cull_mode(CullMode::Back), 2);
        assert_eq!(mtl_winding(FrontFaceWinding::Clockwise), 0);
        assert_eq!(mtl_winding(FrontFaceWinding::CounterClockwise), 1);
    }

    /// Cycle 06 root cause 1: `MTLTriangleFillMode` was inverted, so a solid
    /// fill called `setTriangleFillMode:` with line fill and almost no fragment
    /// landed. The D3D12 -> Metal value for `FillMode::Solid` must stay 0.
    #[test]
    fn cycle_06_solid_fill_stays_metal_fill_not_lines() {
        assert_eq!(mtl_fill_mode(FillMode::Solid), MTL_TRIANGLE_FILL_MODE_FILL);
        assert_eq!(
            mtl_fill_mode(FillMode::Wireframe),
            MTL_TRIANGLE_FILL_MODE_LINES
        );
        assert_ne!(MTL_TRIANGLE_FILL_MODE_FILL, MTL_TRIANGLE_FILL_MODE_LINES);
    }

    /// The default an encoder actually carries is Metal's, not D3D12's:
    /// cull `None`, clockwise front faces, solid fill. D3D12's default raster
    /// state is cull `BACK` and clockwise, which is why "applied nothing" is
    /// recorded as a *default* decision instead of `unset`.
    #[test]
    fn metal_encoder_default_is_no_cull_clockwise_solid() {
        assert_eq!(METAL_DEFAULT_RASTERIZER.cull, CullMode::None);
        assert_eq!(
            METAL_DEFAULT_RASTERIZER.front_face,
            FrontFaceWinding::Clockwise
        );
        assert_eq!(METAL_DEFAULT_RASTERIZER.fill, FillMode::Solid);
        assert_eq!(
            mtl_cull_mode(METAL_DEFAULT_RASTERIZER.cull),
            MTL_CULL_MODE_NONE
        );
        assert_eq!(
            mtl_winding(METAL_DEFAULT_RASTERIZER.front_face),
            MTL_WINDING_CLOCKWISE
        );
        assert_eq!(
            mtl_fill_mode(METAL_DEFAULT_RASTERIZER.fill),
            MTL_TRIANGLE_FILL_MODE_FILL
        );
        // The source names are the ones the pass line publishes.
        assert_eq!(RasterizerSource::Wire.name(), "wire");
        assert_eq!(RasterizerSource::Pipeline.name(), "pipeline");
        assert_eq!(RasterizerSource::Default.name(), "default");
        assert_eq!(RasterizerSource::default(), RasterizerSource::Default);
    }

    #[test]
    fn depth_stencil_cache_key_covers_every_field() {
        // The key is the whole descriptor: each single-field change must produce
        // a distinct key, so a cached state can never alias a different one.
        let base = depth_state();
        let mut variants = Vec::new();
        let mut depth_func = base;
        depth_func.depth_func = CompareFunction::Greater;
        variants.push(depth_func);
        let mut depth_write = base;
        depth_write.depth_write = false;
        variants.push(depth_write);
        let mut stencil = base;
        stencil.stencil_enable = false;
        variants.push(stencil);
        let mut front = base;
        front.front.read_mask = 0x0f;
        variants.push(front);
        let mut back = base;
        back.back.write_mask = 0xf0;
        variants.push(back);

        let mut keys = std::collections::HashSet::new();
        assert!(keys.insert(base));
        for variant in variants {
            assert!(keys.insert(variant), "each variant must be a distinct key");
        }
        assert_eq!(keys.len(), 6);
    }

    #[test]
    fn wire_stencil_ref_is_a_byte() {
        assert_eq!(StencilRef { value: 255 }.value, 255);
    }
}

#[cfg(test)]
mod integer_color_tests {
    use super::integer_color_format;

    #[test]
    fn integer_color_formats_have_no_blending() {
        for format in [
            13, 14, 23, 24, 33, 34, 47, 48, 53, 54, 63, 64, 73, 74, 91, 97, 98,
            103, 104, 113, 114, 120, 121, 123, 124,
        ] {
            assert!(integer_color_format(format), "MTLPixelFormat {format}");
        }
        for format in [10, 12, 25, 30, 55, 70, 71, 72, 90, 105, 115, 125, 252] {
            assert!(!integer_color_format(format), "MTLPixelFormat {format}");
        }
    }
}
