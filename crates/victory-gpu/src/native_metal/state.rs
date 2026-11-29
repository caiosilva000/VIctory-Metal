//! Guest-side D3D12 render-state tracking for the native Metal backend.
//!
//! Owner module reserved by the orchestrator for Cycle 06 (ADR-026): blend,
//! depth-stencil, rasterizer, stencil reference and blend factor state recorded
//! by the `victory-gpu` D3D12 API path and forwarded to the host over Wire v3.
//!
//! The producer must never fall back to D3D12 or D3DMetal after native
//! submission starts: an unsupported state returns an explicit error.
//!
//! # Scope
//!
//! This module only converts and tracks. It does not touch `list.rs` and it
//! emits no submission; a later task wires the entry points to
//! [`GuestRenderState::state_commands`]. Everything here is cross-platform so
//! the conversions compile and test on the macOS host as well as on Windows.
//!
//! D3D12 enumeration values are repeated as `u32` constants with their header
//! values, which keeps the module free of the Windows-only `windows` crate. The
//! checks are exhaustive: a code outside the D3D12 enum is a
//! [`GuestStateError::UnknownEnum`], never a silent default.

use std::fmt;

use victory_metal::wire_v3::{
    BlendAttachment, BlendFactor, BlendOperation, BlendState, CommandV3, CompareFunction,
    CullMode, DepthStencilState, FillMode, FrontFaceWinding, RasterizerState, StencilFaceState,
    StencilOperation, StencilRef,
};

// D3D12_BLEND values (`D3D12_BLEND_ZERO` .. `D3D12_BLEND_INV_SRC1_ALPHA`).
/// `D3D12_BLEND_ZERO`.
pub const D3D12_BLEND_ZERO: u32 = 1;
/// `D3D12_BLEND_ONE`.
pub const D3D12_BLEND_ONE: u32 = 2;
/// `D3D12_BLEND_SRC_COLOR`.
pub const D3D12_BLEND_SRC_COLOR: u32 = 3;
/// `D3D12_BLEND_INV_SRC_COLOR`.
pub const D3D12_BLEND_INV_SRC_COLOR: u32 = 4;
/// `D3D12_BLEND_SRC_ALPHA`.
pub const D3D12_BLEND_SRC_ALPHA: u32 = 5;
/// `D3D12_BLEND_INV_SRC_ALPHA`.
pub const D3D12_BLEND_INV_SRC_ALPHA: u32 = 6;
/// `D3D12_BLEND_DEST_ALPHA`.
pub const D3D12_BLEND_DEST_ALPHA: u32 = 7;
/// `D3D12_BLEND_INV_DEST_ALPHA`.
pub const D3D12_BLEND_INV_DEST_ALPHA: u32 = 8;
/// `D3D12_BLEND_DEST_COLOR`.
pub const D3D12_BLEND_DEST_COLOR: u32 = 9;
/// `D3D12_BLEND_INV_DEST_COLOR`.
pub const D3D12_BLEND_INV_DEST_COLOR: u32 = 10;
/// `D3D12_BLEND_SRC_ALPHA_SAT`.
pub const D3D12_BLEND_SRC_ALPHA_SAT: u32 = 11;
/// `D3D12_BLEND_BLEND_FACTOR`.
pub const D3D12_BLEND_BLEND_FACTOR: u32 = 14;
/// `D3D12_BLEND_INV_BLEND_FACTOR`.
pub const D3D12_BLEND_INV_BLEND_FACTOR: u32 = 15;
/// `D3D12_BLEND_SRC1_COLOR`.
pub const D3D12_BLEND_SRC1_COLOR: u32 = 16;
/// `D3D12_BLEND_INV_SRC1_COLOR`.
pub const D3D12_BLEND_INV_SRC1_COLOR: u32 = 17;
/// `D3D12_BLEND_SRC1_ALPHA`.
pub const D3D12_BLEND_SRC1_ALPHA: u32 = 18;
/// `D3D12_BLEND_INV_SRC1_ALPHA`.
pub const D3D12_BLEND_INV_SRC1_ALPHA: u32 = 19;

// D3D12_BLEND_OP values.
/// `D3D12_BLEND_OP_ADD`.
pub const D3D12_BLEND_OP_ADD: u32 = 1;
/// `D3D12_BLEND_OP_SUBTRACT`.
pub const D3D12_BLEND_OP_SUBTRACT: u32 = 2;
/// `D3D12_BLEND_OP_REV_SUBTRACT`.
pub const D3D12_BLEND_OP_REV_SUBTRACT: u32 = 3;
/// `D3D12_BLEND_OP_MIN`.
pub const D3D12_BLEND_OP_MIN: u32 = 4;
/// `D3D12_BLEND_OP_MAX`.
pub const D3D12_BLEND_OP_MAX: u32 = 5;

// D3D12_COMPARISON_FUNC values.
/// `D3D12_COMPARISON_FUNC_NEVER`.
pub const D3D12_COMPARISON_FUNC_NEVER: u32 = 1;
/// `D3D12_COMPARISON_FUNC_LESS`.
pub const D3D12_COMPARISON_FUNC_LESS: u32 = 2;
/// `D3D12_COMPARISON_FUNC_EQUAL`.
pub const D3D12_COMPARISON_FUNC_EQUAL: u32 = 3;
/// `D3D12_COMPARISON_FUNC_LESS_EQUAL`.
pub const D3D12_COMPARISON_FUNC_LESS_EQUAL: u32 = 4;
/// `D3D12_COMPARISON_FUNC_GREATER`.
pub const D3D12_COMPARISON_FUNC_GREATER: u32 = 5;
/// `D3D12_COMPARISON_FUNC_NOT_EQUAL`.
pub const D3D12_COMPARISON_FUNC_NOT_EQUAL: u32 = 6;
/// `D3D12_COMPARISON_FUNC_GREATER_EQUAL`.
pub const D3D12_COMPARISON_FUNC_GREATER_EQUAL: u32 = 7;
/// `D3D12_COMPARISON_FUNC_ALWAYS`.
pub const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;

// D3D12_STENCIL_OP values.
/// `D3D12_STENCIL_OP_KEEP`.
pub const D3D12_STENCIL_OP_KEEP: u32 = 1;
/// `D3D12_STENCIL_OP_ZERO`.
pub const D3D12_STENCIL_OP_ZERO: u32 = 2;
/// `D3D12_STENCIL_OP_REPLACE`.
pub const D3D12_STENCIL_OP_REPLACE: u32 = 3;
/// `D3D12_STENCIL_OP_INCR_SAT`.
pub const D3D12_STENCIL_OP_INCR_SAT: u32 = 4;
/// `D3D12_STENCIL_OP_DECR_SAT`.
pub const D3D12_STENCIL_OP_DECR_SAT: u32 = 5;
/// `D3D12_STENCIL_OP_INVERT`.
pub const D3D12_STENCIL_OP_INVERT: u32 = 6;
/// `D3D12_STENCIL_OP_INCR`.
pub const D3D12_STENCIL_OP_INCR: u32 = 7;
/// `D3D12_STENCIL_OP_DECR`.
pub const D3D12_STENCIL_OP_DECR: u32 = 8;

// D3D12_FILL_MODE values.
/// `D3D12_FILL_MODE_WIREFRAME`.
pub const D3D12_FILL_MODE_WIREFRAME: u32 = 2;
/// `D3D12_FILL_MODE_SOLID`.
pub const D3D12_FILL_MODE_SOLID: u32 = 3;

// D3D12_CULL_MODE values.
/// `D3D12_CULL_MODE_NONE`.
pub const D3D12_CULL_MODE_NONE: u32 = 1;
/// `D3D12_CULL_MODE_FRONT`.
pub const D3D12_CULL_MODE_FRONT: u32 = 2;
/// `D3D12_CULL_MODE_BACK`.
pub const D3D12_CULL_MODE_BACK: u32 = 3;

/// `D3D12_COLOR_WRITE_ENABLE_ALL`.
pub const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0x0f;

/// Reasons a recorded D3D12 state cannot be represented on the wire.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuestStateError {
    /// A D3D12 enumeration code is not defined by the header.
    UnknownEnum {
        /// Name of the enumeration field.
        field: &'static str,
        /// The undefined code.
        code: u32,
    },
    /// A stencil reference or mask value does not fit the wire field.
    OutOfRange {
        /// Name of the field.
        field: &'static str,
        /// The value that did not fit.
        value: u32,
    },
    /// A blend desc carried more than the wire's eight render targets.
    TooManyRenderTargets(usize),
}

impl fmt::Display for GuestStateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownEnum { field, code } => write!(f, "undefined {field} code {code}"),
            Self::OutOfRange { field, value } => write!(f, "{field} value {value} out of range"),
            Self::TooManyRenderTargets(count) => {
                write!(f, "{count} render-target blend entries exceeds 8")
            }
        }
    }
}

impl std::error::Error for GuestStateError {}

/// One `D3D12_RENDER_TARGET_BLEND_DESC` with header-valued fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RenderTargetBlend {
    /// `BlendEnable`.
    pub blend_enable: bool,
    /// `SrcBlend`.
    pub src_blend: u32,
    /// `DestBlend`.
    pub dest_blend: u32,
    /// `BlendOp`.
    pub blend_op: u32,
    /// `SrcBlendAlpha`.
    pub src_blend_alpha: u32,
    /// `DestBlendAlpha`.
    pub dest_blend_alpha: u32,
    /// `BlendOpAlpha`.
    pub blend_op_alpha: u32,
    /// `RenderTargetWriteMask`.
    pub write_mask: u8,
}

impl Default for RenderTargetBlend {
    fn default() -> Self {
        Self {
            blend_enable: false,
            src_blend: D3D12_BLEND_ONE,
            dest_blend: D3D12_BLEND_ZERO,
            blend_op: D3D12_BLEND_OP_ADD,
            src_blend_alpha: D3D12_BLEND_ONE,
            dest_blend_alpha: D3D12_BLEND_ZERO,
            blend_op_alpha: D3D12_BLEND_OP_ADD,
            write_mask: D3D12_COLOR_WRITE_ENABLE_ALL,
        }
    }
}

/// `D3D12_BLEND_DESC`: alpha-to-coverage, independent blending and eight
/// per-target entries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlendDesc {
    /// `AlphaToCoverageEnable`.
    pub alpha_to_coverage: bool,
    /// `IndependentBlendEnable`.
    pub independent_blend: bool,
    /// `RenderTarget[8]`.
    pub render_target: [RenderTargetBlend; 8],
}

impl Default for BlendDesc {
    fn default() -> Self {
        Self {
            alpha_to_coverage: false,
            independent_blend: false,
            render_target: [RenderTargetBlend::default(); 8],
        }
    }
}

/// One `D3D12_DEPTH_STENCILOP_DESC`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StencilOpDesc {
    /// `StencilFailOp`.
    pub fail_op: u32,
    /// `StencilDepthFailOp`.
    pub depth_fail_op: u32,
    /// `StencilPassOp`.
    pub pass_op: u32,
    /// `StencilFunc`.
    pub func: u32,
}

impl Default for StencilOpDesc {
    fn default() -> Self {
        Self {
            fail_op: D3D12_STENCIL_OP_KEEP,
            depth_fail_op: D3D12_STENCIL_OP_KEEP,
            pass_op: D3D12_STENCIL_OP_KEEP,
            func: D3D12_COMPARISON_FUNC_ALWAYS,
        }
    }
}

/// `D3D12_DEPTH_STENCIL_DESC`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DepthStencilDesc {
    /// `DepthEnable`.
    pub depth_enable: bool,
    /// `DepthWriteMask == D3D12_DEPTH_WRITE_MASK_ALL`.
    pub depth_write: bool,
    /// `DepthFunc`.
    pub depth_func: u32,
    /// `StencilEnable`.
    pub stencil_enable: bool,
    /// `StencilReadMask`.
    pub stencil_read_mask: u8,
    /// `StencilWriteMask`.
    pub stencil_write_mask: u8,
    /// `FrontFace`.
    pub front_face: StencilOpDesc,
    /// `BackFace`.
    pub back_face: StencilOpDesc,
}

impl Default for DepthStencilDesc {
    fn default() -> Self {
        Self {
            depth_enable: false,
            depth_write: true,
            depth_func: D3D12_COMPARISON_FUNC_ALWAYS,
            stencil_enable: false,
            stencil_read_mask: 0xff,
            stencil_write_mask: 0xff,
            front_face: StencilOpDesc::default(),
            back_face: StencilOpDesc::default(),
        }
    }
}

/// `D3D12_RASTERIZER_DESC`. `FrontCounterClockwise` is D3D12's winding boolean.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RasterizerDesc {
    /// `FillMode`.
    pub fill_mode: u32,
    /// `CullMode`.
    pub cull_mode: u32,
    /// `FrontCounterClockwise`.
    pub front_counter_clockwise: bool,
    /// `DepthBias`.
    pub depth_bias: i32,
    /// `DepthBiasClamp`.
    pub depth_bias_clamp: f32,
    /// `SlopeScaledDepthBias`.
    pub slope_scaled_depth_bias: f32,
    /// `DepthClipEnable`.
    pub depth_clip_enable: bool,
}

impl Default for RasterizerDesc {
    /// `D3D12_RASTERIZER_DESC`'s defaults: solid fill, cull `BACK`, clockwise
    /// front faces and depth clip on. This is the value the converter bakes
    /// into a `VPS2` pipeline when the title supplies no rasterizer desc.
    fn default() -> Self {
        Self {
            fill_mode: D3D12_FILL_MODE_SOLID,
            cull_mode: D3D12_CULL_MODE_BACK,
            front_counter_clockwise: false,
            depth_bias: 0,
            depth_bias_clamp: 0.0,
            slope_scaled_depth_bias: 0.0,
            depth_clip_enable: true,
        }
    }
}

/// Converts one D3D12 blend factor code.
pub fn blend_factor(code: u32) -> Result<BlendFactor, GuestStateError> {
    BlendFactor::from_code(code as u16).map_err(|_| GuestStateError::UnknownEnum {
        field: "blend factor",
        code,
    })
}

/// Converts one D3D12 blend operation code.
pub fn blend_operation(code: u32) -> Result<BlendOperation, GuestStateError> {
    BlendOperation::from_code(code as u16).map_err(|_| GuestStateError::UnknownEnum {
        field: "blend operation",
        code,
    })
}

/// Converts one D3D12 comparison function code.
pub fn compare_function(code: u32) -> Result<CompareFunction, GuestStateError> {
    CompareFunction::from_code(code as u16).map_err(|_| GuestStateError::UnknownEnum {
        field: "comparison function",
        code,
    })
}

/// Converts one D3D12 stencil operation code.
pub fn stencil_operation(code: u32) -> Result<StencilOperation, GuestStateError> {
    StencilOperation::from_code(code as u16).map_err(|_| GuestStateError::UnknownEnum {
        field: "stencil operation",
        code,
    })
}

/// Converts one D3D12 fill mode code.
pub fn fill_mode(code: u32) -> Result<FillMode, GuestStateError> {
    FillMode::from_code(code as u16).map_err(|_| GuestStateError::UnknownEnum {
        field: "fill mode",
        code,
    })
}

/// Converts one D3D12 cull mode code.
pub fn cull_mode(code: u32) -> Result<CullMode, GuestStateError> {
    CullMode::from_code(code as u16).map_err(|_| GuestStateError::UnknownEnum {
        field: "cull mode",
        code,
    })
}

/// Converts `FrontCounterClockwise` into the wire winding.
pub const fn winding(front_counter_clockwise: bool) -> FrontFaceWinding {
    if front_counter_clockwise {
        FrontFaceWinding::CounterClockwise
    } else {
        FrontFaceWinding::Clockwise
    }
}

/// Converts one `D3D12_RENDER_TARGET_BLEND_DESC`.
pub fn render_target_blend(desc: &RenderTargetBlend) -> Result<BlendAttachment, GuestStateError> {
    Ok(BlendAttachment {
        enable: desc.blend_enable,
        src_color: blend_factor(desc.src_blend)?,
        dst_color: blend_factor(desc.dest_blend)?,
        color_op: blend_operation(desc.blend_op)?,
        src_alpha: blend_factor(desc.src_blend_alpha)?,
        dst_alpha: blend_factor(desc.dest_blend_alpha)?,
        alpha_op: blend_operation(desc.blend_op_alpha)?,
        write_mask: desc.write_mask,
    })
}

/// Converts a full `D3D12_BLEND_DESC`.
///
/// D3D12 always carries eight entries; the wire keeps only the entries the
/// caller needs. With `IndependentBlendEnable` the wire must carry every entry
/// the pass uses, so all eight are emitted; otherwise D3D12 semantics say entry
/// 0 applies everywhere and only entry 0 is emitted.
pub fn blend_state(desc: &BlendDesc) -> Result<BlendState, GuestStateError> {
    if desc.independent_blend {
        let mut attachments = Vec::with_capacity(desc.render_target.len());
        for entry in &desc.render_target {
            attachments.push(render_target_blend(entry)?);
        }
        Ok(BlendState {
            independent_blend: true,
            alpha_to_coverage: desc.alpha_to_coverage,
            attachments,
        })
    } else {
        Ok(BlendState {
            independent_blend: false,
            alpha_to_coverage: desc.alpha_to_coverage,
            attachments: vec![render_target_blend(&desc.render_target[0])?],
        })
    }
}

/// Converts one `D3D12_DEPTH_STENCILOP_DESC`.
pub fn stencil_face(desc: &StencilOpDesc) -> Result<StencilFaceState, GuestStateError> {
    Ok(StencilFaceState {
        fail: stencil_operation(desc.fail_op)?,
        depth_fail: stencil_operation(desc.depth_fail_op)?,
        pass: stencil_operation(desc.pass_op)?,
        func: compare_function(desc.func)?,
        read_mask: 0xff,
        write_mask: 0xff,
    })
}

/// Converts a full `D3D12_DEPTH_STENCIL_DESC`.
pub fn depth_stencil_state(desc: &DepthStencilDesc) -> Result<DepthStencilState, GuestStateError> {
    let front = stencil_face(&desc.front_face)?;
    let back = stencil_face(&desc.back_face)?;
    Ok(DepthStencilState {
        depth_enable: desc.depth_enable,
        depth_write: desc.depth_write,
        depth_func: compare_function(desc.depth_func)?,
        stencil_enable: desc.stencil_enable,
        front: StencilFaceState {
            read_mask: desc.stencil_read_mask,
            write_mask: desc.stencil_write_mask,
            ..front
        },
        back: StencilFaceState {
            read_mask: desc.stencil_read_mask,
            write_mask: desc.stencil_write_mask,
            ..back
        },
    })
}

/// Converts a full `D3D12_RASTERIZER_DESC`.
pub fn rasterizer_state(desc: &RasterizerDesc) -> Result<RasterizerState, GuestStateError> {
    Ok(RasterizerState {
        fill: fill_mode(desc.fill_mode)?,
        cull: cull_mode(desc.cull_mode)?,
        front_face: winding(desc.front_counter_clockwise),
        depth_bias: desc.depth_bias,
        slope_scaled_depth_bias: desc.slope_scaled_depth_bias,
        depth_bias_clamp: desc.depth_bias_clamp,
        depth_clip: desc.depth_clip_enable,
    })
}

/// Bounded per-value census of the numbers the title sends to
/// `IASetPrimitiveTopology` (ADR-065).
///
/// The old census lumped every value Wire v3 could not express into one
/// `topology_hints` counter, so a real Xbox rect list (`17`) was invisible.
/// This census keeps one counter per D3D12 value (`0..=64`) plus one for a
/// value outside the enum, so a boot log names exactly which numbers the title
/// uses. It is bounded (66 fixed counters) and never allocates.
pub mod topology_census {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    /// Values `0..=64` are the whole D3D12 topology enum.
    pub const TOPOLOGY_VALUES: usize = 65;
    /// Counter for a value outside `0..=64`.
    pub const OUT_OF_RANGE: usize = TOPOLOGY_VALUES;

    static COUNTS: [AtomicU64; TOPOLOGY_VALUES + 1] =
        [const { AtomicU64::new(0) }; TOPOLOGY_VALUES + 1];

    /// Counts one value and logs it at powers of two, so a boot log stays
    /// bounded however many times the title sets topology.
    pub fn note(value: u32) -> u64 {
        let index = if (value as usize) < TOPOLOGY_VALUES {
            value as usize
        } else {
            OUT_OF_RANGE
        };
        let count = COUNTS[index].fetch_add(1, Relaxed) + 1;
        if count.is_power_of_two() {
            tracing::info!(topology_value = value, count, "topology value census");
        }
        count
    }

    /// The counters in value order, then [`OUT_OF_RANGE`].
    pub fn counts() -> [u64; TOPOLOGY_VALUES + 1] {
        std::array::from_fn(|index| COUNTS[index].load(Relaxed))
    }

    /// A stable one-line snapshot naming every nonzero value:
    /// `topology_values=[0:1,4:120,5:8,17:3] out_of_range=0`.
    pub fn line() -> String {
        let counts = counts();
        let mut text = String::from("topology_values=[");
        let mut first = true;
        for (value, count) in counts.iter().enumerate().take(TOPOLOGY_VALUES) {
            if *count == 0 {
                continue;
            }
            if !first {
                text.push(',');
            }
            first = false;
            text.push_str(&format!("{value}:{count}"));
        }
        text.push_str(&format!("] out_of_range={}", counts[OUT_OF_RANGE]));
        text
    }

    /// Clears the census (tests start from a known state).
    #[cfg(test)]
    pub fn reset() {
        for count in &COUNTS {
            count.store(0, Relaxed);
        }
    }
}

/// The state Wire v3 has a command for, recorded before it is emitted.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GuestRenderState {
    blend: Option<BlendState>,
    depth_stencil: Option<DepthStencilState>,
    rasterizer: Option<RasterizerState>,
    stencil_ref: Option<u8>,
    blend_factor: Option<[f32; 4]>,
}

impl GuestRenderState {
    /// Creates empty state (no command recorded yet).
    pub fn new() -> Self {
        Self::default()
    }

    /// Records `OMSetBlendState`.
    pub fn set_blend(&mut self, desc: &BlendDesc) -> Result<&BlendState, GuestStateError> {
        let wire = blend_state(desc)?;
        self.blend = Some(wire);
        Ok(self.blend.as_ref().expect("blend was just stored"))
    }

    /// Records `OMSetDepthStencilState`.
    pub fn set_depth_stencil(
        &mut self,
        desc: &DepthStencilDesc,
    ) -> Result<&DepthStencilState, GuestStateError> {
        let wire = depth_stencil_state(desc)?;
        self.depth_stencil = Some(wire);
        Ok(self
            .depth_stencil
            .as_ref()
            .expect("depth-stencil was just stored"))
    }

    /// Records `RSSetState`.
    pub fn set_rasterizer(
        &mut self,
        desc: &RasterizerDesc,
    ) -> Result<&RasterizerState, GuestStateError> {
        let wire = rasterizer_state(desc)?;
        self.rasterizer = Some(wire);
        Ok(self.rasterizer.as_ref().expect("rasterizer was just stored"))
    }

    /// Records `OMSetStencilRef`. D3D12 takes a `UINT`; the wire carries a byte
    /// because the stencil masks are eight bits wide.
    pub fn set_stencil_ref(&mut self, value: u32) -> Result<u8, GuestStateError> {
        let value = u8::try_from(value).map_err(|_| GuestStateError::OutOfRange {
            field: "stencil reference",
            value,
        })?;
        self.stencil_ref = Some(value);
        Ok(value)
    }

    /// Records `OMSetBlendFactor`.
    pub fn set_blend_factor(&mut self, value: [f32; 4]) {
        self.blend_factor = Some(value);
    }

    /// The currently recorded blend state, if any.
    pub fn blend(&self) -> Option<&BlendState> {
        self.blend.as_ref()
    }

    /// The currently recorded depth/stencil state, if any.
    pub fn depth_stencil(&self) -> Option<&DepthStencilState> {
        self.depth_stencil.as_ref()
    }

    /// The currently recorded rasterizer state, if any.
    pub fn rasterizer(&self) -> Option<&RasterizerState> {
        self.rasterizer.as_ref()
    }

    /// The currently recorded stencil reference, if any.
    pub fn stencil_ref(&self) -> Option<u8> {
        self.stencil_ref
    }

    /// The currently recorded blend factor, if any.
    pub fn blend_factor(&self) -> Option<[f32; 4]> {
        self.blend_factor
    }

    /// The wire commands for the recorded state, in a stable order.
    ///
    /// A later producer task appends these to the command list it is lowering;
    /// every recorded value appears exactly once so a redraw after a state
    /// change cannot miss one.
    pub fn state_commands(&self) -> Vec<CommandV3> {
        let mut commands = Vec::new();
        if let Some(blend) = &self.blend {
            commands.push(CommandV3::SetBlendState(blend.clone()));
        }
        if let Some(depth) = self.depth_stencil {
            commands.push(CommandV3::SetDepthStencilState(depth));
        }
        if let Some(rasterizer) = self.rasterizer {
            commands.push(CommandV3::SetRasterizerState(rasterizer));
        }
        if let Some(value) = self.stencil_ref {
            commands.push(CommandV3::SetStencilRef(StencilRef { value }));
        }
        if let Some(value) = self.blend_factor {
            commands.push(CommandV3::SetBlendFactor(
                victory_metal::wire_v3::BlendFactorValue { value },
            ));
        }
        commands
    }
}

// ---------------------------------------------------------------------------
// Guest input layout (ADR-061)
// ---------------------------------------------------------------------------

/// Vertex-buffer slots a D3D12 list tracks.
pub const VERTEX_SLOTS: usize = 32;
/// First Metal attribute index the converter assigns to a layout element.
pub const FIRST_VERTEX_ATTRIBUTE: u8 = 11;
/// Largest Metal attribute index the descriptor holds.
pub const MAX_VERTEX_ATTRIBUTE_INDEX: u8 = 30;
/// `D3D12_APPEND_ALIGNED_ELEMENT` (`UINT` `0xFFFF_FFFF`).
///
/// D3D12 resolves it per slot: the element starts at the previous element's end
/// in that slot, rounded up to `min(4, the element's byte size)`.
pub const APPEND_ALIGNED_ELEMENT: u32 = 0xFFFF_FFFF;
/// Largest number of elements one layout diagnostic record names.
pub const LAYOUT_SUMMARY_ELEMENTS: usize = 16;

/// Magic that starts the vertex-layout chunk appended to a pipeline state.
pub const VMVD_MAGIC: [u8; 4] = *b"VMVD";
/// Chunk version this guest writes: every guest-derived slot carries stride 0.
///
/// `0` means *dynamic*: the authoritative stride is the draw's
/// `IASetVertexBuffers` `StrideInBytes`, never a value observed when the
/// pipeline was created. A pipeline is legal for several streams, so a stride
/// belongs to the draw's binding; a Metal vertex descriptor built from version
/// 3 installs `MTLBufferLayoutStrideDynamic` and the host binds the wire stride
/// per draw.
pub const VMVD_VERSION: u8 = 3;
/// Chunk version 2: the same bytes as version 3, with resolved strides.
///
/// It is decoded byte-compatibly ([`GuestInputLayout::decode`]) and the host
/// still accepts it, but this guest no longer writes it.
pub const VMVD_VERSION_2: u8 = 2;
const VMVD_HEADER_LEN: usize = 6;
const VMVD_ATTRIBUTE_LEN: usize = 11;
const VMVD_SLOT_TRAILER_LEN: usize = 1;
const VMVD_SLOT_LEN: usize = 10;

/// Fixed refusal word: an element names a DXGI format no Metal vertex format
/// represents (ten-bit packed, BGR-packed, typeless, depth, block-compressed).
pub const VERTEX_FORMAT_UNSUPPORTED: &str = "vertex-format-unsupported";

/// Why a guest input layout could not be built or encoded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GuestLayoutError {
    /// The input layout has no elements or more than the attribute limit.
    TooManyElements(usize),
    /// An element's Metal index is outside `0..=30`.
    AttributeIndexOutOfRange { element: usize, index: u8 },
    /// An element names a DXGI format the host's vertex formats do not cover.
    UnsupportedFormat { element: usize, format: u32 },
    /// An element's format code is outside the VMVD set.
    UnknownFormatCode(u8),
    /// Two elements claim the same Metal attribute index.
    DuplicateIndex(u8),
    /// An element names a vertex slot outside `0..32`.
    InvalidSlot(u8),
    /// A known stride is zero.
    ZeroStride(u8),
    /// A per-instance slot has a zero step rate.
    ZeroStepRate(u8),
    /// Elements of one slot disagree on per-vertex/per-instance or step rate.
    MixedSlotClass(u8),
    /// A `VMVD` chunk is not shaped like this module's encoder wrote it. The
    /// payload is a fixed word, never formatted values.
    Malformed(&'static str),
    /// A `VMVD` chunk names a version this producer cannot decode.
    UnsupportedVersion(u8),
    /// An attribute in a version 2 chunk disagrees with its slot's stride.
    StrideMismatch {
        /// D3D12 `InputSlot`.
        slot: u8,
        /// The slot table's stride (0 when dynamic).
        slot_stride: u32,
        /// The attribute's own stride.
        attribute: u32,
    },
}

impl fmt::Display for GuestLayoutError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooManyElements(count) => {
                write!(f, "the guest input layout declares {count} elements")
            }
            Self::AttributeIndexOutOfRange { element, index } => write!(
                f,
                "guest input element {element} needs Metal attribute index {index}, above {MAX_VERTEX_ATTRIBUTE_INDEX}"
            ),
            Self::UnsupportedFormat { element, format } => {
                write!(
                    f,
                    "guest input element {element} has unmappable DXGI format {format} ({VERTEX_FORMAT_UNSUPPORTED})"
                )
            }
            Self::UnknownFormatCode(code) => {
                write!(f, "guest input format code {code} is outside the VMVD set")
            }
            Self::DuplicateIndex(index) => {
                write!(
                    f,
                    "two guest input elements claim Metal attribute index {index}"
                )
            }
            Self::InvalidSlot(slot) => {
                write!(f, "guest input slot {slot} exceeds the vertex slot limit")
            }
            Self::ZeroStride(slot) => write!(f, "guest input slot {slot} has a zero stride"),
            Self::ZeroStepRate(slot) => {
                write!(
                    f,
                    "guest input slot {slot} is per-instance with a zero step rate"
                )
            }
            Self::MixedSlotClass(slot) => {
                write!(
                    f,
                    "guest input slot {slot} mixes per-vertex and per-instance elements"
                )
            }
            Self::Malformed(word) => write!(f, "the VMVD chunk is malformed: {word}"),
            Self::UnsupportedVersion(version) => {
                write!(f, "VMVD chunk version {version} is not decodable")
            }
            Self::StrideMismatch {
                slot,
                slot_stride,
                attribute,
            } => write!(
                f,
                "guest input slot {slot} declares stride {slot_stride} but its attribute declares {attribute}"
            ),
        }
    }
}

impl std::error::Error for GuestLayoutError {}

/// One guest input element in D3D12 declaration order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GuestInputElement {
    /// Metal attribute index (`11 + element order`).
    pub index: u8,
    /// VMVD format code.
    pub format: u8,
    /// Resolved `AlignedByteOffset`.
    pub offset: u32,
    /// D3D12 `InputSlot`.
    pub slot: u8,
    /// D3D12 `InputSlotClass == PER_INSTANCE_DATA`.
    pub per_instance: bool,
    /// D3D12 `InstanceDataStepRate`.
    pub step_rate: u32,
}

/// One guest vertex-buffer slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GuestInputSlot {
    /// D3D12 `InputSlot`.
    pub slot: u8,
    /// The slot's stream stride when one was resolved at encoding time.
    ///
    /// `None` is *dynamic* and encodes as zero: the authoritative stride is the
    /// draw's `IASetVertexBuffers`. Every slot of a host pipeline layout is
    /// dynamic; only a version 2 chunk (or the verification-only
    /// [`GuestInputLayout::from_elements`]) carries a concrete value.
    pub stride: Option<u32>,
    /// D3D12 `InputSlotClass == PER_INSTANCE_DATA`.
    pub per_instance: bool,
    /// D3D12 `InstanceDataStepRate` (1 for per-vertex).
    pub step_rate: u32,
}

/// The guest's `D3D12_INPUT_LAYOUT_DESC` in VMVD wire form.
///
/// Version 3 is what this guest writes and expresses strides as *dynamic*: it
/// carries the elements (index, format, offset, slot, class, step rate) and the
/// slot table (class, step rate) but never a stride that belonged to some other
/// draw's binding.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GuestInputLayout {
    elements: Vec<GuestInputElement>,
    slots: Vec<GuestInputSlot>,
}

impl GuestInputLayout {
    /// Builds a layout from elements in declaration order and the per-slot
    /// strides a verification caller resolved itself.
    ///
    /// Element order is preserved: the converter numbers attributes from
    /// [`FIRST_VERTEX_ATTRIBUTE`] in that order.
    ///
    /// **A host pipeline must not use this constructor.** A stride belongs to
    /// the draw's binding, so a pipeline layout is built with
    /// [`Self::from_elements_dynamic`] and encodes every slot as zero; the
    /// `strides` argument here exists only so a test can produce a version 2
    /// chunk and prove it still decodes.
    pub fn from_elements(
        elements: Vec<GuestInputElement>,
        strides: &[Option<u32>; VERTEX_SLOTS],
    ) -> Result<Self, GuestLayoutError> {
        if elements.is_empty() || elements.len() > usize::from(MAX_VERTEX_ATTRIBUTE_INDEX) + 1 {
            return Err(GuestLayoutError::TooManyElements(elements.len()));
        }
        // D3D12 ignores `InstanceDataStepRate` for a per-vertex element; a
        // canonical layout stores zero so a decoded chunk equals an encoded one.
        let mut elements = elements;
        for element in &mut elements {
            if !element.per_instance {
                element.step_rate = 0;
            }
        }
        let mut seen = [false; MAX_VERTEX_ATTRIBUTE_INDEX as usize + 1];
        let mut slots: Vec<GuestInputSlot> = Vec::new();
        for (order, element) in elements.iter().enumerate() {
            if element.index > MAX_VERTEX_ATTRIBUTE_INDEX {
                return Err(GuestLayoutError::AttributeIndexOutOfRange {
                    element: order,
                    index: element.index,
                });
            }
            if seen[usize::from(element.index)] {
                return Err(GuestLayoutError::DuplicateIndex(element.index));
            }
            seen[usize::from(element.index)] = true;
            if element.format == 0 || element.format > 48 {
                return Err(GuestLayoutError::UnknownFormatCode(element.format));
            }
            let slot = usize::from(element.slot);
            if slot >= VERTEX_SLOTS {
                return Err(GuestLayoutError::InvalidSlot(element.slot));
            }
            match slots.iter_mut().find(|slot| slot.slot == element.slot) {
                Some(existing) => {
                    if existing.per_instance != element.per_instance
                        || (element.per_instance && existing.step_rate != element.step_rate)
                    {
                        return Err(GuestLayoutError::MixedSlotClass(element.slot));
                    }
                }
                None => {
                    let stride = strides[slot];
                    if stride == Some(0) {
                        return Err(GuestLayoutError::ZeroStride(element.slot));
                    }
                    if element.per_instance && element.step_rate == 0 {
                        return Err(GuestLayoutError::ZeroStepRate(element.slot));
                    }
                    slots.push(GuestInputSlot {
                        slot: element.slot,
                        stride,
                        per_instance: element.per_instance,
                        step_rate: if element.per_instance {
                            element.step_rate
                        } else {
                            1
                        },
                    });
                }
            }
        }
        Ok(Self { elements, slots })
    }

    /// Builds the layout a host pipeline carries: every slot is dynamic.
    ///
    /// No process-global "most recent stride" is consulted, so a bind of a
    /// 24-byte stream cannot change what a later 16-byte pipeline declares.
    pub fn from_elements_dynamic(
        elements: Vec<GuestInputElement>,
    ) -> Result<Self, GuestLayoutError> {
        Self::from_elements(elements, &[None; VERTEX_SLOTS])
    }

    /// Whether the guest declared no input elements.
    pub fn is_empty(&self) -> bool {
        self.elements.is_empty()
    }

    /// The declared elements, in D3D12 order.
    pub fn elements(&self) -> &[GuestInputElement] {
        &self.elements
    }

    /// The slots, in D3D12 `InputSlot` order.
    pub fn slots(&self) -> &[GuestInputSlot] {
        &self.slots
    }

    /// Encodes the `VMVD` chunk.
    ///
    /// A layout with only dynamic slots (every host pipeline layout) is written
    /// as version 3, where stride 0 means *dynamic*: the draw's
    /// `IASetVertexBuffers` is authoritative. A layout carrying a concrete
    /// stride (a verification layout built by [`Self::from_elements`]) can only
    /// say so in version 2, so it is written as version 2; the two versions
    /// share every record and differ only in that meaning.
    ///
    /// The count in [`ia_stride_unknown`] is the number of slots that delegated
    /// their stride to the draw, so it is nonzero whenever a guest layout is
    /// encoded.
    pub fn encode(&self) -> Vec<u8> {
        let version = if self.slots.iter().any(|slot| slot.stride.is_some()) {
            VMVD_VERSION_2
        } else {
            VMVD_VERSION
        };
        self.encode_version(version)
    }

    /// Encodes the chunk as `version` (3 or 2).
    fn encode_version(&self, version: u8) -> Vec<u8> {
        if self.elements.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(
            VMVD_HEADER_LEN
                + VMVD_ATTRIBUTE_LEN * self.elements.len()
                + VMVD_SLOT_TRAILER_LEN
                + VMVD_SLOT_LEN * self.slots.len(),
        );
        out.extend_from_slice(&VMVD_MAGIC);
        out.push(version);
        out.push(u8::try_from(self.elements.len()).expect("element count is bounded"));
        for element in &self.elements {
            let stride = self
                .slots
                .iter()
                .find(|slot| slot.slot == element.slot)
                .and_then(|slot| slot.stride)
                .unwrap_or(0);
            out.push(element.index);
            out.push(element.format);
            out.extend_from_slice(&element.offset.to_le_bytes());
            out.push(element.slot);
            out.extend_from_slice(&stride.to_le_bytes());
        }
        let mut slots = self.slots.clone();
        slots.sort_by_key(|slot| slot.slot);
        out.push(u8::try_from(slots.len()).expect("slot count is bounded"));
        let mut unknown = 0u64;
        for slot in &slots {
            out.push(slot.slot);
            let stride = slot.stride.unwrap_or(0);
            if slot.stride.is_none() {
                unknown = unknown.saturating_add(1);
            }
            out.extend_from_slice(&stride.to_le_bytes());
            out.push(u8::from(slot.per_instance));
            let step_rate = if slot.per_instance {
                slot.step_rate.max(1)
            } else {
                1
            };
            out.extend_from_slice(&step_rate.to_le_bytes());
        }
        if unknown > 0 {
            IA_STRIDE_UNKNOWN.fetch_add(unknown, std::sync::atomic::Ordering::Relaxed);
        }
        out
    }

    /// Appends the chunk to a pipeline state blob.
    pub fn append_to(&self, state: &mut Vec<u8>) {
        state.extend_from_slice(&self.encode());
    }

    /// Decodes one complete `VMVD` chunk, version 3 or version 2.
    ///
    /// This is the producer's own check of the bytes it emits (the host's
    /// decoder in `victory-metal` stays authoritative for what a draw does).
    /// Version 3 carries stride 0 on every slot and decodes to [`None`]
    /// (dynamic); version 2 carries concrete strides and decodes to
    /// [`Some`]. The same 11-byte attribute and 10-byte slot records describe
    /// both, so a version 2 blob a previous guest wrote still round-trips.
    pub fn decode(bytes: &[u8]) -> Result<Self, GuestLayoutError> {
        use GuestLayoutError as E;
        if bytes.len() < VMVD_HEADER_LEN {
            return Err(E::Malformed("vertex-layout-truncated"));
        }
        if bytes[..4] != VMVD_MAGIC {
            return Err(E::Malformed("vertex-layout-bad-magic"));
        }
        let version = bytes[4];
        if version != VMVD_VERSION && version != VMVD_VERSION_2 {
            return Err(E::UnsupportedVersion(version));
        }
        let count = usize::from(bytes[5]);
        let attributes_end = VMVD_HEADER_LEN + VMVD_ATTRIBUTE_LEN * count;
        if bytes.len() < attributes_end {
            return Err(E::Malformed("vertex-layout-truncated"));
        }
        let mut elements = Vec::with_capacity(count);
        let mut attribute_strides = Vec::with_capacity(count);
        for index in 0..count {
            let at = VMVD_HEADER_LEN + VMVD_ATTRIBUTE_LEN * index;
            let offset = u32::from_le_bytes(
                bytes[at + 2..at + 6]
                    .try_into()
                    .expect("four offset bytes are present"),
            );
            let stride = u32::from_le_bytes(
                bytes[at + 7..at + 11]
                    .try_into()
                    .expect("four stride bytes are present"),
            );
            elements.push(GuestInputElement {
                index: bytes[at],
                format: bytes[at + 1],
                offset,
                slot: bytes[at + 6],
                per_instance: false,
                step_rate: 0,
            });
            attribute_strides.push(stride);
        }
        let slots_at = attributes_end;
        let slot_count = usize::from(
            *bytes
                .get(slots_at)
                .ok_or(E::Malformed("vertex-layout-truncated"))?,
        );
        if slot_count == 0 || slot_count > VERTEX_SLOTS {
            return Err(E::Malformed("vertex-layout-slot-count"));
        }
        let expected = slots_at + VMVD_SLOT_TRAILER_LEN + VMVD_SLOT_LEN * slot_count;
        if bytes.len() < expected {
            return Err(E::Malformed("vertex-layout-truncated"));
        }
        if bytes.len() > expected {
            return Err(E::Malformed("vertex-layout-trailing-bytes"));
        }
        let mut strides = [None; VERTEX_SLOTS];
        let mut classes = [None; VERTEX_SLOTS];
        for index in 0..slot_count {
            let at = slots_at + VMVD_SLOT_TRAILER_LEN + VMVD_SLOT_LEN * index;
            let slot = usize::from(bytes[at]);
            if slot >= VERTEX_SLOTS {
                return Err(E::InvalidSlot(bytes[at]));
            }
            let stride = u32::from_le_bytes(
                bytes[at + 1..at + 5]
                    .try_into()
                    .expect("four stride bytes are present"),
            );
            if version == VMVD_VERSION && stride != 0 {
                // Version 3 defines a nonzero slot stride nowhere: the number
                // would contradict "the draw is authoritative".
                return Err(E::Malformed("vertex-layout-version-three-stride"));
            }
            let step_rate = u32::from_le_bytes(
                bytes[at + 6..at + 10]
                    .try_into()
                    .expect("four step-rate bytes are present"),
            );
            strides[slot] = (stride != 0).then_some(stride);
            classes[slot] = Some((bytes[at + 5] != 0, step_rate));
        }
        for (element, &stride) in elements.iter_mut().zip(&attribute_strides) {
            let slot = usize::from(element.slot);
            if slot >= VERTEX_SLOTS {
                return Err(E::InvalidSlot(element.slot));
            }
            let slot_stride = strides[slot].unwrap_or(0);
            if stride != 0 && stride != slot_stride {
                return Err(E::StrideMismatch {
                    slot: element.slot,
                    slot_stride,
                    attribute: stride,
                });
            }
            let Some((per_instance, step_rate)) = classes[slot] else {
                return Err(E::Malformed("vertex-layout-missing-slot"));
            };
            // The slot table is authoritative for how the stream advances.
            element.per_instance = per_instance;
            element.step_rate = if per_instance { step_rate } else { 0 };
        }
        // `from_elements` re-runs every range, duplicate, class and format
        // check, so a decoded layout is exactly what an encoder may emit.
        Self::from_elements(elements, &strides)
    }
}

/// Maps a DXGI format number to a VMVD format code (a mirror of the host's
/// `VertexFormat`, twelve groups of x1..x4: float32, half, uint8, sint8,
/// unorm8, snorm8, uint16, sint16, unorm16, snorm16, uint32, sint32).
///
/// The DXGI numbers are the stock enum values (`dxgiformat.h`), which is what
/// `crate::resource::pc_format` leaves in place and what
/// `crate::resource::element` sizes. An earlier table skipped the
/// `R24G8`/`R8G8`/`R16`/`R8` rows that precede each family, so its keys were
/// shifted: `R8G8_UNORM` (49) and `R8_UNORM` (61) were unmapped, `R8G8_UINT`
/// (50) decoded as `R16_FLOAT`, `R16_FLOAT` (54) as `R16_SNORM`, `R16_UNORM`
/// (56) as `R8_SINT` and `R16_UINT` (57) as `R8_UNORM`; `45`..`48`
/// (`D24_UNORM_S8_UINT`, `R24_UNORM_X8_TYPELESS`, `X24_TYPELESS_G8_UINT`,
/// `R8G8_TYPELESS`) decoded as 8-bit colours. Every one of those is fixed.
///
/// `None` is an explicit refusal, never a guessed format. A console title may
/// legally declare these on a vertex stream and Metal's vertex descriptor has
/// no format for them: `R10G10B10A2_UNORM` (24), `R10G10B10A2_UINT` (25),
/// `R11G11B10_FLOAT` (26), `R9G9B9E5_SHAREDEXP` (67), `B8G8R8A8_UNORM` (87)
/// and the packed `B5G6R5` (85), `B5G5R5A1` (86), `B4G4R4A4` (115) family.
/// Typeless (`1, 5, 9, 15, 19, 23, 27, 33, 39, 44, 48, 53, 60`), depth/stencil
/// and `A8_UNORM` (65) are not legal vertex formats at all. The caller turns
/// `None` into [`GuestLayoutError::UnsupportedFormat`], whose message ends in
/// [`VERTEX_FORMAT_UNSUPPORTED`].
pub fn vertex_format_code(dxgi_format: u32) -> Option<u8> {
    const FLOAT32: u8 = 1;
    const HALF: u8 = 5;
    const UINT8: u8 = 9;
    const SINT8: u8 = 13;
    const UNORM8: u8 = 17;
    const SNORM8: u8 = 21;
    const UINT16: u8 = 25;
    const SINT16: u8 = 29;
    const UNORM16: u8 = 33;
    const SNORM16: u8 = 37;
    const UINT32: u8 = 41;
    const SINT32: u8 = 45;
    let (base, components) = match dxgi_format {
        // 32-bit float: R32G32B32A32_FLOAT, R32G32B32_FLOAT, R32G32_FLOAT, R32_FLOAT.
        2 => (FLOAT32, 4),
        6 => (FLOAT32, 3),
        16 => (FLOAT32, 2),
        41 => (FLOAT32, 1),
        // 16-bit float: R16G16B16A16_FLOAT, R16G16_FLOAT, R16_FLOAT.
        10 => (HALF, 4),
        34 => (HALF, 2),
        54 => (HALF, 1),
        // unorm16: R16G16B16A16_UNORM, R16G16_UNORM, R16_UNORM.
        11 => (UNORM16, 4),
        35 => (UNORM16, 2),
        56 => (UNORM16, 1),
        // uint16: R16G16B16A16_UINT, R16G16_UINT, R16_UINT.
        12 => (UINT16, 4),
        36 => (UINT16, 2),
        57 => (UINT16, 1),
        // snorm16: R16G16B16A16_SNORM, R16G16_SNORM, R16_SNORM.
        13 => (SNORM16, 4),
        37 => (SNORM16, 2),
        58 => (SNORM16, 1),
        // sint16: R16G16B16A16_SINT, R16G16_SINT, R16_SINT.
        14 => (SINT16, 4),
        38 => (SINT16, 2),
        59 => (SINT16, 1),
        // unorm8: R8G8B8A8_UNORM, R8G8_UNORM, R8_UNORM.
        28 => (UNORM8, 4),
        49 => (UNORM8, 2),
        61 => (UNORM8, 1),
        // uint8: R8G8B8A8_UINT, R8G8_UINT, R8_UINT.
        30 => (UINT8, 4),
        50 => (UINT8, 2),
        62 => (UINT8, 1),
        // snorm8: R8G8B8A8_SNORM, R8G8_SNORM, R8_SNORM.
        31 => (SNORM8, 4),
        51 => (SNORM8, 2),
        63 => (SNORM8, 1),
        // sint8: R8G8B8A8_SINT, R8G8_SINT, R8_SINT.
        32 => (SINT8, 4),
        52 => (SINT8, 2),
        64 => (SINT8, 1),
        // uint32: R32G32B32A32_UINT, R32G32B32_UINT, R32G32_UINT, R32_UINT.
        3 => (UINT32, 4),
        7 => (UINT32, 3),
        17 => (UINT32, 2),
        42 => (UINT32, 1),
        // sint32: R32G32B32A32_SINT, R32G32B32_SINT, R32G32_SINT, R32_SINT.
        4 => (SINT32, 4),
        8 => (SINT32, 3),
        18 => (SINT32, 2),
        43 => (SINT32, 1),
        _ => return None,
    };
    Some(base + components - 1)
}

/// The most recent `IASetVertexBuffers` stride per slot.
///
/// **This table is telemetry and verification only.** It is recorded from the
/// title's bindings and read by reports; no layout, Metal vertex descriptor or
/// draw binding is derived from it. A stride is a property of the draw's
/// binding, so a pipeline layout encodes zero (dynamic) instead.
static LAST_VERTEX_STRIDES: std::sync::Mutex<[Option<u32>; VERTEX_SLOTS]> =
    std::sync::Mutex::new([None; VERTEX_SLOTS]);

/// Slots an encoded layout sent with stride 0 (dynamic).
static IA_STRIDE_UNKNOWN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Records the strides of one `IASetVertexBuffers` call; `None` clears a slot
/// (a null view unbinds it). Out-of-range slots and zero strides are ignored,
/// exactly as the wire refuses them.
pub fn note_vertex_buffer_strides(start_slot: u32, strides: &[Option<u32>]) {
    let Ok(start) = usize::try_from(start_slot) else {
        return;
    };
    let mut table = LAST_VERTEX_STRIDES
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    for (offset, stride) in strides.iter().enumerate() {
        let Some(slot) = start.checked_add(offset) else {
            break;
        };
        let Some(entry) = table.get_mut(slot) else {
            break;
        };
        *entry = stride.filter(|stride| *stride != 0);
    }
}

/// The most recent stride per slot, as observed from the title's bindings.
///
/// Telemetry only: layouts never consult it. A slot the title has not bound is
/// [`None`].
pub fn vertex_strides() -> [Option<u32>; VERTEX_SLOTS] {
    *LAST_VERTEX_STRIDES
        .lock()
        .unwrap_or_else(|error| error.into_inner())
}

/// How many slots an encoded layout sent as stride 0.
///
/// In version 3 that is every slot: the number is the total of slot encodings
/// that delegated their stride to the draw's `IASetVertexBuffers`. It is never
/// "unknown" in the sense of a missing decision, so the counter is nonzero
/// whenever a guest layout is encoded and zero only before the first one.
pub fn ia_stride_unknown() -> u64 {
    IA_STRIDE_UNKNOWN.load(std::sync::atomic::Ordering::Relaxed)
}

/// Clears the stride table and the dynamic-slot counter (tests).
pub fn reset_vertex_layout_telemetry() {
    *LAST_VERTEX_STRIDES
        .lock()
        .unwrap_or_else(|error| error.into_inner()) = [None; VERTEX_SLOTS];
    IA_STRIDE_UNKNOWN.store(0, std::sync::atomic::Ordering::Relaxed);
}

/// One input element as the title declared it: slot, DXGI format and the
/// declared `AlignedByteOffset` (which may be [`APPEND_ALIGNED_ELEMENT`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GuestInputSpec {
    /// D3D12 `InputSlot`.
    pub slot: u8,
    /// D3D12 `Format` as a stock DXGI number.
    pub format: u32,
    /// D3D12 `AlignedByteOffset`.
    pub offset: u32,
    /// D3D12 `InputSlotClass == PER_INSTANCE_DATA`.
    pub per_instance: bool,
    /// D3D12 `InstanceDataStepRate`.
    pub step_rate: u32,
}

/// Resolves every element's byte offset, in declaration order.
///
/// `D3D12_APPEND_ALIGNED_ELEMENT` (`0xFFFF_FFFF`) advances per slot: the element
/// starts at the previous element's end in *that* slot, rounded up to
/// `min(4, its byte size)` — the rule the runtime applies, so these offsets are
/// the guest's own packed layout. An explicit offset becomes the slot's new
/// end. A format [`crate::resource::element`] does not size contributes zero
/// bytes to the cursor and is refused later by
/// [`vertex_format_code`], never guessed here.
pub fn resolve_element_offsets(declarations: &[(u8, u32, u32)]) -> Vec<u32> {
    let mut next = [0u32; VERTEX_SLOTS];
    declarations
        .iter()
        .map(|&(slot, format, declared)| {
            let slot = usize::from(slot).min(VERTEX_SLOTS - 1);
            let bytes = crate::resource::element(format).map_or(0, |(bytes, _)| bytes as u32);
            let offset = if declared == APPEND_ALIGNED_ELEMENT {
                next[slot]
                    .checked_next_multiple_of(bytes.clamp(1, 4))
                    .unwrap_or(u32::MAX)
            } else {
                declared
            };
            next[slot] = offset.saturating_add(bytes);
            offset
        })
        .collect()
}

/// Builds the version 3 layout for a title's input elements, in declaration
/// order.
///
/// Metal's attribute index is `11 + order` (the converter's measured
/// numbering), so a reordering changes both elements' indices and a duplicate
/// is impossible: the numbering is strictly increasing and the layout refuses a
/// repeated index anyway. Every slot's stride is dynamic (0); no global
/// "most recent stride" is read. One bounded numbers-only record per call
/// (that is, per created graphics PSO) lets a boot log verify the guest layout:
/// element count, DXGI format codes, byte offsets, slots, step classes, step
/// rates, each element's end offset and the packed vertex size.
pub fn layout_for_inputs(
    specs: &[GuestInputSpec],
) -> Result<Option<GuestInputLayout>, GuestLayoutError> {
    if specs.is_empty() {
        return Ok(None);
    }
    let mut elements = Vec::with_capacity(specs.len());
    for (order, spec) in specs.iter().enumerate() {
        let format = vertex_format_code(spec.format).ok_or(GuestLayoutError::UnsupportedFormat {
            element: order,
            format: spec.format,
        })?;
        let order = u8::try_from(order).map_err(|_| GuestLayoutError::TooManyElements(specs.len()))?;
        elements.push(GuestInputElement {
            index: FIRST_VERTEX_ATTRIBUTE.saturating_add(order),
            format,
            offset: spec.offset,
            slot: spec.slot,
            per_instance: spec.per_instance,
            step_rate: spec.step_rate,
        });
    }
    let layout = GuestInputLayout::from_elements_dynamic(elements)?;
    note_layout_record(specs, &layout);
    Ok(Some(layout))
}

/// Emits the one bounded layout record for a created graphics PSO.
///
/// Numbers only: at most [`LAYOUT_SUMMARY_ELEMENTS`] elements are named, and a
/// field is a fixed array, so the record allocates nothing of its own and a
/// per-draw path never sees it. Each element's `end` is its resolved offset plus
/// its DXGI byte size; `packed_bytes` is the widest end, the packed vertex size
/// of an interleaved slot.
fn note_layout_record(specs: &[GuestInputSpec], layout: &GuestInputLayout) {
    let shown = layout.elements().len().min(LAYOUT_SUMMARY_ELEMENTS);
    let mut formats = [0u32; LAYOUT_SUMMARY_ELEMENTS];
    let mut offsets = [0u32; LAYOUT_SUMMARY_ELEMENTS];
    let mut slots = [0u8; LAYOUT_SUMMARY_ELEMENTS];
    let mut classes = [0u8; LAYOUT_SUMMARY_ELEMENTS];
    let mut step_rates = [0u32; LAYOUT_SUMMARY_ELEMENTS];
    let mut ends = [0u32; LAYOUT_SUMMARY_ELEMENTS];
    for (index, (spec, element)) in specs
        .iter()
        .zip(layout.elements())
        .take(LAYOUT_SUMMARY_ELEMENTS)
        .enumerate()
    {
        let bytes = crate::resource::element(spec.format).map_or(0, |(bytes, _)| bytes as u32);
        formats[index] = spec.format;
        offsets[index] = element.offset;
        slots[index] = element.slot;
        classes[index] = u8::from(element.per_instance);
        step_rates[index] = element.step_rate;
        ends[index] = element.offset.saturating_add(bytes);
    }
    let packed = ends[..shown].iter().copied().max().unwrap_or(0);
    tracing::info!(
        version = VMVD_VERSION,
        elements = layout.elements().len(),
        shown,
        formats = ?&formats[..shown],
        offsets = ?&offsets[..shown],
        slots = ?&slots[..shown],
        classes = ?&classes[..shown],
        step_rates = ?&step_rates[..shown],
        ends = ?&ends[..shown],
        packed_bytes = packed,
        slots_total = layout.slots().len(),
        dynamic_slots = layout.slots().iter().filter(|slot| slot.stride.is_none()).count(),
        "guest vertex layout"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn independent_targets() -> [RenderTargetBlend; 8] {
        let mut targets = [RenderTargetBlend::default(); 8];
        targets[0] = RenderTargetBlend {
            blend_enable: true,
            src_blend: D3D12_BLEND_SRC_ALPHA,
            dest_blend: D3D12_BLEND_INV_SRC_ALPHA,
            blend_op: D3D12_BLEND_OP_ADD,
            src_blend_alpha: D3D12_BLEND_ONE,
            dest_blend_alpha: D3D12_BLEND_ONE,
            blend_op_alpha: D3D12_BLEND_OP_MAX,
            write_mask: D3D12_COLOR_WRITE_ENABLE_ALL,
        };
        targets[1] = RenderTargetBlend {
            blend_enable: true,
            src_blend: D3D12_BLEND_ONE,
            dest_blend: D3D12_BLEND_ZERO,
            blend_op: D3D12_BLEND_OP_ADD,
            src_blend_alpha: D3D12_BLEND_ZERO,
            dest_blend_alpha: D3D12_BLEND_ONE,
            blend_op_alpha: D3D12_BLEND_OP_SUBTRACT,
            write_mask: 0b0101,
        };
        targets
    }

    #[test]
    fn blend_factors_convert_all_defined_codes() {
        for (code, expected) in [
            (D3D12_BLEND_ZERO, BlendFactor::Zero),
            (D3D12_BLEND_ONE, BlendFactor::One),
            (D3D12_BLEND_SRC_COLOR, BlendFactor::SrcColor),
            (D3D12_BLEND_INV_SRC_ALPHA, BlendFactor::InvSrcAlpha),
            (D3D12_BLEND_DEST_COLOR, BlendFactor::DestColor),
            (D3D12_BLEND_SRC_ALPHA_SAT, BlendFactor::SrcAlphaSat),
            (D3D12_BLEND_BLEND_FACTOR, BlendFactor::BlendFactor),
            (D3D12_BLEND_INV_BLEND_FACTOR, BlendFactor::InvBlendFactor),
            (D3D12_BLEND_SRC1_COLOR, BlendFactor::Src1Color),
            (D3D12_BLEND_INV_SRC1_ALPHA, BlendFactor::InvSrc1Alpha),
        ] {
            assert_eq!(blend_factor(code), Ok(expected), "code {code}");
        }
        // 12 and 13 are unused by D3D12.
        assert_eq!(
            blend_factor(12),
            Err(GuestStateError::UnknownEnum {
                field: "blend factor",
                code: 12,
            })
        );
    }

    #[test]
    fn blend_operations_and_compare_functions_convert() {
        assert_eq!(blend_operation(1), Ok(BlendOperation::Add));
        assert_eq!(blend_operation(5), Ok(BlendOperation::Max));
        assert_eq!(
            blend_operation(6),
            Err(GuestStateError::UnknownEnum {
                field: "blend operation",
                code: 6,
            })
        );
        assert_eq!(compare_function(2), Ok(CompareFunction::Less));
        assert_eq!(compare_function(8), Ok(CompareFunction::Always));
        assert_eq!(
            compare_function(0),
            Err(GuestStateError::UnknownEnum {
                field: "comparison function",
                code: 0,
            })
        );
    }

    #[test]
    fn stencil_operations_convert() {
        assert_eq!(stencil_operation(1), Ok(StencilOperation::Keep));
        assert_eq!(stencil_operation(4), Ok(StencilOperation::IncrSat));
        assert_eq!(stencil_operation(7), Ok(StencilOperation::Incr));
        assert_eq!(
            stencil_operation(9),
            Err(GuestStateError::UnknownEnum {
                field: "stencil operation",
                code: 9,
            })
        );
    }

    #[test]
    fn cull_winding_and_fill_convert() {
        assert_eq!(fill_mode(2), Ok(FillMode::Wireframe));
        assert_eq!(fill_mode(3), Ok(FillMode::Solid));
        assert_eq!(
            fill_mode(1),
            Err(GuestStateError::UnknownEnum {
                field: "fill mode",
                code: 1,
            })
        );
        assert_eq!(cull_mode(1), Ok(CullMode::None));
        assert_eq!(cull_mode(2), Ok(CullMode::Front));
        assert_eq!(cull_mode(3), Ok(CullMode::Back));
        assert_eq!(winding(false), FrontFaceWinding::Clockwise);
        assert_eq!(winding(true), FrontFaceWinding::CounterClockwise);
    }

    /// `D3D12_RASTERIZER_DESC`'s zero/default desc is cull `BACK` with
    /// `FrontCounterClockwise = FALSE` (clockwise front faces) and solid fill.
    /// A host that applies no rasterizer state does *not* reproduce this: Metal's
    /// encoder defaults to cull `None`, which leaves every triangle unculled.
    #[test]
    fn d3d12_default_rasterizer_is_cull_back_clockwise_solid() {
        let desc = RasterizerDesc::default();
        assert_eq!(desc.fill_mode, D3D12_FILL_MODE_SOLID);
        assert_eq!(desc.cull_mode, D3D12_CULL_MODE_BACK);
        assert!(!desc.front_counter_clockwise);
        assert!(desc.depth_clip_enable);

        let wire = rasterizer_state(&desc).expect("the default desc converts");
        assert_eq!(wire.fill, FillMode::Solid);
        assert_eq!(wire.cull, CullMode::Back);
        assert_eq!(
            wire.front_face,
            FrontFaceWinding::Clockwise,
            "FrontCounterClockwise=false must stay clockwise"
        );
        assert_eq!(wire.depth_bias, 0);
    }

    /// `FrontCounterClockwise` flips only the front-face winding; it never
    /// swaps which face is culled.
    #[test]
    fn front_counter_clockwise_changes_winding_only() {
        for (flag, expected) in [
            (false, FrontFaceWinding::Clockwise),
            (true, FrontFaceWinding::CounterClockwise),
        ] {
            let wire = rasterizer_state(&RasterizerDesc {
                front_counter_clockwise: flag,
                ..RasterizerDesc::default()
            })
            .expect("rasterizer converts");
            assert_eq!(wire.front_face, expected, "flag {flag}");
            assert_eq!(wire.cull, CullMode::Back, "cull face is independent");
        }
    }

    /// Cycle 06 precedent: the Metal fill-mode constants were inverted once and
    /// a solid fill behaved like wireframe. The D3D12 fill codes must map
    /// straight through (`SOLID=3 -> FillMode::Solid`, `WIREFRAME=2 ->
    /// FillMode::Wireframe`) with no inversion.
    #[test]
    fn cycle_06_fill_modes_are_not_inverted() {
        assert_eq!(fill_mode(3), Ok(FillMode::Solid));
        assert_eq!(fill_mode(2), Ok(FillMode::Wireframe));
        assert_eq!(FillMode::Solid.code(), D3D12_FILL_MODE_SOLID as u16);
        assert_eq!(FillMode::Wireframe.code(), D3D12_FILL_MODE_WIREFRAME as u16);
    }

    #[test]
    fn independent_blend_keeps_every_target_and_shared_blend_keeps_entry_zero() {
        let targets = independent_targets();
        let independent = BlendDesc {
            alpha_to_coverage: true,
            independent_blend: true,
            render_target: targets,
        };
        let wire = blend_state(&independent).expect("independent blend converts");
        assert!(wire.independent_blend);
        assert!(wire.alpha_to_coverage);
        assert_eq!(wire.attachments.len(), 8);
        assert_eq!(wire.attachments[0].src_color, BlendFactor::SrcAlpha);
        assert_eq!(wire.attachments[1].write_mask, 0b0101);
        assert_eq!(wire.attachments[1].alpha_op, BlendOperation::Subtract);

        let shared = BlendDesc {
            alpha_to_coverage: false,
            independent_blend: false,
            render_target: targets,
        };
        let wire = blend_state(&shared).expect("shared blend converts");
        assert!(!wire.independent_blend);
        assert_eq!(wire.attachments.len(), 1);
        assert_eq!(wire.attachments[0].src_color, BlendFactor::SrcAlpha);
    }

    #[test]
    fn depth_stencil_masks_and_faces_convert() {
        let desc = DepthStencilDesc {
            depth_enable: true,
            depth_write: true,
            depth_func: D3D12_COMPARISON_FUNC_LESS_EQUAL,
            stencil_enable: true,
            stencil_read_mask: 0x7f,
            stencil_write_mask: 0x0f,
            front_face: StencilOpDesc {
                fail_op: D3D12_STENCIL_OP_KEEP,
                depth_fail_op: D3D12_STENCIL_OP_INCR_SAT,
                pass_op: D3D12_STENCIL_OP_REPLACE,
                func: D3D12_COMPARISON_FUNC_EQUAL,
            },
            back_face: StencilOpDesc::default(),
        };
        let wire = depth_stencil_state(&desc).expect("depth state converts");
        assert!(wire.depth_enable && wire.depth_write);
        assert_eq!(wire.depth_func, CompareFunction::LessEqual);
        assert_eq!(wire.front.read_mask, 0x7f);
        assert_eq!(wire.front.write_mask, 0x0f);
        assert_eq!(wire.front.depth_fail, StencilOperation::IncrSat);
        assert_eq!(wire.front.pass, StencilOperation::Replace);
        assert_eq!(wire.front.func, CompareFunction::Equal);
        assert_eq!(wire.back.read_mask, 0x7f);
        assert_eq!(wire.back.fail, StencilOperation::Keep);
    }

    #[test]
    fn rasterizer_bias_and_depth_clip_convert() {
        let desc = RasterizerDesc {
            fill_mode: D3D12_FILL_MODE_WIREFRAME,
            cull_mode: D3D12_CULL_MODE_BACK,
            front_counter_clockwise: true,
            depth_bias: -8,
            depth_bias_clamp: 0.5,
            slope_scaled_depth_bias: 2.0,
            depth_clip_enable: false,
        };
        let wire = rasterizer_state(&desc).expect("rasterizer converts");
        assert_eq!(wire.fill, FillMode::Wireframe);
        assert_eq!(wire.cull, CullMode::Back);
        assert_eq!(wire.front_face, FrontFaceWinding::CounterClockwise);
        assert_eq!(wire.depth_bias, -8);
        assert_eq!(wire.depth_bias_clamp, 0.5);
        assert_eq!(wire.slope_scaled_depth_bias, 2.0);
        assert!(!wire.depth_clip);
    }

    #[test]
    fn tracking_replaces_state_and_lowers_stable_commands() {
        let mut state = GuestRenderState::new();
        assert!(state.state_commands().is_empty());

        state
            .set_blend(&BlendDesc::default())
            .expect("default blend converts");
        state
            .set_rasterizer(&RasterizerDesc::default())
            .expect("default rasterizer converts");
        let first = state.state_commands();
        assert_eq!(first.len(), 2);
        assert!(matches!(first[0], CommandV3::SetBlendState(_)));
        assert!(matches!(first[1], CommandV3::SetRasterizerState(_)));

        // A second set replaces the value instead of appending a command.
        state
            .set_rasterizer(&RasterizerDesc {
                cull_mode: D3D12_CULL_MODE_NONE,
                ..RasterizerDesc::default()
            })
            .expect("rasterizer converts");
        let second = state.state_commands();
        assert_eq!(second.len(), 2);
        let CommandV3::SetRasterizerState(raster) = &second[1] else {
            panic!("expected a rasterizer command");
        };
        assert_eq!(raster.cull, CullMode::None);
    }

    #[test]
    fn stencil_ref_refuses_values_wider_than_a_byte() {
        let mut state = GuestRenderState::new();
        assert_eq!(state.set_stencil_ref(255), Ok(255));
        assert_eq!(
            state.set_stencil_ref(256),
            Err(GuestStateError::OutOfRange {
                field: "stencil reference",
                value: 256,
            })
        );
        assert_eq!(state.stencil_ref(), Some(255));
    }

    #[test]
    fn blend_factor_is_tracked_and_lowered() {
        let mut state = GuestRenderState::new();
        state.set_blend_factor([0.25, 0.5, 0.75, 1.0]);
        let commands = state.state_commands();
        let CommandV3::SetBlendFactor(factor) = &commands[0] else {
            panic!("expected a blend-factor command");
        };
        assert_eq!(factor.value, [0.25, 0.5, 0.75, 1.0]);
    }

    fn element(index: u8, format: u8, offset: u32, slot: u8) -> GuestInputElement {
        GuestInputElement {
            index,
            format,
            offset,
            slot,
            per_instance: false,
            step_rate: 0,
        }
    }

    /// (DXGI format, VMVD code, components, group) for every format a console
    /// title may legally declare on a vertex stream and Metal can represent.
    ///
    /// The group order is the VMVD base order: float32, half, uint8, sint8,
    /// unorm8, snorm8, uint16, sint16, unorm16, snorm16, uint32, sint32.
    fn mapped_vertex_formats() -> &'static [(u32, u8, u8, u8)] {
        &[
            (2, 4, 4, 0),  // R32G32B32A32_FLOAT
            (6, 3, 3, 0),  // R32G32B32_FLOAT
            (16, 2, 2, 0), // R32G32_FLOAT
            (41, 1, 1, 0), // R32_FLOAT
            (10, 8, 4, 1), // R16G16B16A16_FLOAT
            (34, 6, 2, 1), // R16G16_FLOAT
            (54, 5, 1, 1), // R16_FLOAT
            (30, 12, 4, 2), // R8G8B8A8_UINT
            (50, 10, 2, 2), // R8G8_UINT
            (62, 9, 1, 2),  // R8_UINT
            (32, 16, 4, 3), // R8G8B8A8_SINT
            (52, 14, 2, 3), // R8G8_SINT
            (64, 13, 1, 3), // R8_SINT
            (28, 20, 4, 4), // R8G8B8A8_UNORM
            (49, 18, 2, 4), // R8G8_UNORM
            (61, 17, 1, 4), // R8_UNORM
            (31, 24, 4, 5), // R8G8B8A8_SNORM
            (51, 22, 2, 5), // R8G8_SNORM
            (63, 21, 1, 5), // R8_SNORM
            (12, 28, 4, 6), // R16G16B16A16_UINT
            (36, 26, 2, 6), // R16G16_UINT
            (57, 25, 1, 6), // R16_UINT
            (14, 32, 4, 7), // R16G16B16A16_SINT
            (38, 30, 2, 7), // R16G16_SINT
            (59, 29, 1, 7), // R16_SINT
            (11, 36, 4, 8), // R16G16B16A16_UNORM
            (35, 34, 2, 8), // R16G16_UNORM
            (56, 33, 1, 8), // R16_UNORM
            (13, 40, 4, 9), // R16G16B16A16_SNORM
            (37, 38, 2, 9), // R16G16_SNORM
            (58, 37, 1, 9), // R16_SNORM
            (3, 44, 4, 10), // R32G32B32A32_UINT
            (7, 43, 3, 10), // R32G32B32_UINT
            (17, 42, 2, 10), // R32G32_UINT
            (42, 41, 1, 10), // R32_UINT
            (4, 48, 4, 11), // R32G32B32A32_SINT
            (8, 47, 3, 11), // R32G32B32_SINT
            (18, 46, 2, 11), // R32G32_SINT
            (43, 45, 1, 11), // R32_SINT
        ]
    }

    #[test]
    fn every_legal_vertex_format_maps_to_the_right_components_and_type() {
        const COMPONENT_BYTES: [u64; 12] = [4, 2, 1, 1, 1, 1, 2, 2, 2, 2, 4, 4];
        let mapped = mapped_vertex_formats();
        for &(dxgi, code, components, group) in mapped {
            assert_eq!(vertex_format_code(dxgi), Some(code), "DXGI {dxgi}");
            assert_eq!((code - 1) % 4 + 1, components, "DXGI {dxgi} components");
            assert_eq!((code - 1) / 4, group, "DXGI {dxgi} group");
            // The APPEND cursor sizes an element from the same table, so a
            // wrong size would misplace every following element of the slot.
            assert_eq!(
                crate::resource::element(dxgi).map(|(bytes, _)| bytes),
                Some(COMPONENT_BYTES[usize::from(group)] * u64::from(components)),
                "DXGI {dxgi} byte size"
            );
        }
        let mut codes: Vec<u8> = mapped.iter().map(|entry| entry.1).collect();
        codes.sort_unstable();
        codes.dedup();
        assert_eq!(codes.len(), mapped.len(), "no two formats share a code");
        assert_eq!(codes.iter().copied().max(), Some(48));
    }

    /// A legal vertex format Metal cannot represent is refused with the fixed
    /// word, never mapped to a neighbouring format. The ten-bit packed and
    /// BGR family have no `MTLVertexFormat`; typeless, depth and `A8` are not
    /// legal vertex formats.
    #[test]
    fn unrepresentable_vertex_formats_are_explicit_refusals() {
        for unsupported in [
            1, 5, 9, 15, 19, 23, 24, 25, 26, 27, 33, 39, 40, 44, 45, 46, 47, 48, 53, 60, 65, 67,
            85, 86, 87, 115,
        ] {
            assert_eq!(
                vertex_format_code(unsupported),
                None,
                "DXGI {unsupported}"
            );
            let specs = [GuestInputSpec {
                slot: 0,
                format: unsupported,
                offset: 0,
                per_instance: false,
                step_rate: 0,
            }];
            let error = layout_for_inputs(&specs).unwrap_err();
            assert_eq!(
                error,
                GuestLayoutError::UnsupportedFormat {
                    element: 0,
                    format: unsupported
                }
            );
            assert!(
                error.to_string().contains(VERTEX_FORMAT_UNSUPPORTED),
                "{error}"
            );
        }
    }

    /// Boot #52's `p5`/`p6`: a pipeline created while a 24-byte stream was the
    /// most recent bind declared stride 24 while every draw bound 16 bytes. A
    /// stride is the draw's, so the layout must encode 0 (dynamic) whatever the
    /// table says.
    #[test]
    fn a_24_byte_bind_cannot_poison_a_16_byte_pipeline_layout() {
        reset_vertex_layout_telemetry();
        note_vertex_buffer_strides(0, &[Some(24)]);
        // One R32G32B32A32_FLOAT element: 16 bytes per vertex.
        let specs = [GuestInputSpec {
            slot: 0,
            format: 2,
            offset: 0,
            per_instance: false,
            step_rate: 0,
        }];
        let layout = layout_for_inputs(&specs)
            .expect("the format maps")
            .expect("one element");
        assert_eq!(
            layout.slots()[0].stride, None,
            "the slot delegates its stride to the draw"
        );
        let chunk = layout.encode();
        assert_eq!(chunk[4], VMVD_VERSION);
        assert_eq!(
            u32::from_le_bytes(chunk[6 + 7..6 + 11].try_into().unwrap()),
            0,
            "the attribute's stride is dynamic, never the observed 24"
        );
        let slots_at = VMVD_HEADER_LEN + VMVD_ATTRIBUTE_LEN;
        assert_eq!(
            u32::from_le_bytes(chunk[slots_at + 2..slots_at + 6].try_into().unwrap()),
            0,
            "the slot's stride is dynamic, never the observed 24"
        );
        // The observation survives for telemetry, not for encoding.
        assert_eq!(vertex_strides()[0], Some(24));
        reset_vertex_layout_telemetry();
    }

    /// A slot that was never bound and a slot bound only by an earlier,
    /// unrelated pipeline both encode dynamic.
    #[test]
    fn never_bound_and_stale_slots_encode_dynamic() {
        reset_vertex_layout_telemetry();
        note_vertex_buffer_strides(0, &[Some(48)]);
        let specs = [
            GuestInputSpec {
                slot: 0,
                format: 16,
                offset: 0,
                per_instance: false,
                step_rate: 0,
            },
            GuestInputSpec {
                slot: 1,
                format: 2,
                offset: 0,
                per_instance: false,
                step_rate: 0,
            },
        ];
        let layout = layout_for_inputs(&specs)
            .expect("both formats map")
            .expect("two elements");
        assert!(
            layout.slots().iter().all(|slot| slot.stride.is_none()),
            "stale slot 0 and never-bound slot 1 are both dynamic"
        );
        let _ = layout.encode();
        assert_eq!(ia_stride_unknown(), 2, "both slots delegated their stride");
        reset_vertex_layout_telemetry();
    }

    #[test]
    fn a_version_three_blob_round_trips_and_a_version_two_blob_still_decodes() {
        reset_vertex_layout_telemetry();
        let specs = [
            GuestInputSpec {
                slot: 0,
                format: 2,
                offset: 0,
                per_instance: false,
                step_rate: 0,
            },
            GuestInputSpec {
                slot: 1,
                format: 28,
                offset: 8,
                per_instance: true,
                step_rate: 2,
            },
        ];
        let layout = layout_for_inputs(&specs)
            .expect("both formats map")
            .expect("two elements");
        let chunk = layout.encode();
        assert_eq!(chunk[4], VMVD_VERSION);
        assert_eq!(chunk[4], 3);
        assert_eq!(
            GuestInputLayout::decode(&chunk).expect("version 3 decodes"),
            layout
        );

        // A version 2 chunk a previous guest wrote: the same records with
        // concrete strides.
        let mut strides = [None; VERTEX_SLOTS];
        strides[0] = Some(16);
        strides[1] = Some(16);
        let v2_layout = GuestInputLayout::from_elements(layout.elements().to_vec(), &strides)
            .expect("version 2 layout");
        let v2 = v2_layout.encode();
        assert_eq!(v2[4], VMVD_VERSION_2, "a resolved stride is a version 2 chunk");
        let decoded = GuestInputLayout::decode(&v2).expect("version 2 decodes");
        assert_eq!(decoded, v2_layout);
        assert_eq!(decoded.slots()[0].stride, Some(16));
        assert!(decoded.elements()[1].per_instance);
        assert_eq!(decoded.elements()[1].step_rate, 2);

        assert!(matches!(
            GuestInputLayout::decode(&chunk[..chunk.len() - 1]),
            Err(GuestLayoutError::Malformed(_))
        ));
        let mut unknown = chunk.clone();
        unknown[4] = 4;
        assert_eq!(
            GuestInputLayout::decode(&unknown),
            Err(GuestLayoutError::UnsupportedVersion(4))
        );
        reset_vertex_layout_telemetry();
    }

    /// D3D12's `APPEND_ALIGNED_ELEMENT` rule: the element starts at the
    /// previous element's end *in its slot*, rounded up to `min(4, its size)`.
    /// The mixed explicit/implicit layout is the guest's own packed layout, so
    /// these offsets are what the host pipeline's element descriptions mean.
    #[test]
    fn appended_elements_align_per_slot_with_mixed_explicit_offsets() {
        let declarations = [
            (0u8, 16u32, 0u32),          // R32G32_FLOAT explicit 0 -> end 8
            (0, 61, APPEND_ALIGNED_ELEMENT), // R8_UNORM -> 8, end 9
            (0, 35, APPEND_ALIGNED_ELEMENT), // R16G16_UNORM -> 12, end 16
            (0, 41, APPEND_ALIGNED_ELEMENT), // R32_FLOAT -> 16, end 20
            (0, 61, 24),                 // R8_UNORM explicit 24 -> end 25
            (0, 16, APPEND_ALIGNED_ELEMENT), // R32G32_FLOAT -> 28, end 36
            (1, 41, APPEND_ALIGNED_ELEMENT), // other slot starts at 0
            (1, 2, APPEND_ALIGNED_ELEMENT),  // R32G32B32A32_FLOAT -> 4, end 20
        ];
        assert_eq!(
            resolve_element_offsets(&declarations),
            [0, 8, 12, 16, 24, 28, 0, 4]
        );
        // An element after a 3-byte end is aligned to the next multiple of its
        // own alignment, not to the previous element's.
        assert_eq!(
            resolve_element_offsets(&[(0, 61, 0), (0, 61, 5), (0, 41, APPEND_ALIGNED_ELEMENT)]),
            [0, 5, 8]
        );
        // A format the size table cannot size contributes no bytes and is
        // refused later by `vertex_format_code`, never guessed here.
        assert_eq!(
            resolve_element_offsets(&[(0, 0, 0), (0, 61, APPEND_ALIGNED_ELEMENT)]),
            [0, 0]
        );
    }

    #[test]
    fn reordering_two_elements_changes_both_attribute_indices() {
        let position = GuestInputSpec {
            slot: 0,
            format: 41,
            offset: 0,
            per_instance: false,
            step_rate: 0,
        };
        let uv = GuestInputSpec {
            slot: 0,
            format: 16,
            offset: 4,
            per_instance: false,
            step_rate: 0,
        };
        let forward = layout_for_inputs(&[position, uv])
            .expect("formats map")
            .expect("two elements");
        let reverse = layout_for_inputs(&[uv, position])
            .expect("formats map")
            .expect("two elements");
        assert_eq!(
            forward
                .elements()
                .iter()
                .map(|e| (e.index, e.format))
                .collect::<Vec<_>>(),
            vec![(11, 1), (12, 2)]
        );
        assert_eq!(
            reverse
                .elements()
                .iter()
                .map(|e| (e.index, e.format))
                .collect::<Vec<_>>(),
            vec![(11, 2), (12, 1)]
        );
        for layout in [&forward, &reverse] {
            let indices: Vec<u8> = layout.elements().iter().map(|e| e.index).collect();
            assert_eq!(indices, (11..11 + indices.len() as u8).collect::<Vec<_>>());
            let mut unique = indices.clone();
            unique.dedup();
            assert_eq!(unique, indices, "attribute indices never repeat");
        }
        // A duplicate cannot be constructed at all.
        assert_eq!(
            GuestInputLayout::from_elements_dynamic(vec![
                element(11, 2, 0, 0),
                element(11, 2, 8, 0)
            ])
            .unwrap_err(),
            GuestLayoutError::DuplicateIndex(11)
        );
    }

    #[test]
    fn the_attribute_index_ceiling_is_enforced() {
        let specs = |count: usize| -> Vec<GuestInputSpec> {
            (0..count)
                .map(|index| GuestInputSpec {
                    slot: (index % 4) as u8,
                    format: 41,
                    offset: (index * 4) as u32,
                    per_instance: false,
                    step_rate: 0,
                })
                .collect()
        };
        let twenty = specs(20);
        let layout = layout_for_inputs(&twenty)
            .expect("twenty elements are legal")
            .expect("non-empty");
        assert_eq!(layout.elements().last().map(|e| e.index), Some(30));
        assert_eq!(
            layout_for_inputs(&specs(21)).unwrap_err(),
            GuestLayoutError::AttributeIndexOutOfRange {
                element: 20,
                index: 31
            }
        );
    }

    #[test]
    fn recorded_strides_are_telemetry_only() {
        reset_vertex_layout_telemetry();
        note_vertex_buffer_strides(0, &[Some(32), Some(48)]);
        let strides = vertex_strides();
        assert_eq!(strides[0], Some(32));
        assert_eq!(strides[1], Some(48));
        note_vertex_buffer_strides(1, &[Some(0), None]);
        let strides = vertex_strides();
        assert_eq!(strides[1], None, "a zero stride is not adopted");
        assert_eq!(strides[0], Some(32));
        let layout = layout_for_inputs(&[GuestInputSpec {
            slot: 0,
            format: 2,
            offset: 0,
            per_instance: false,
            step_rate: 0,
        }])
        .expect("the format maps")
        .expect("one element");
        assert_eq!(layout.slots()[0].stride, None);
        reset_vertex_layout_telemetry();
        assert_eq!(vertex_strides()[0], None);
    }

    /// A layout with concrete strides is a version 2 layout: the two versions
    /// share every record and differ only in the stride's meaning.
    #[test]
    fn a_two_slot_layout_encodes_element_order_slots_and_strides() {
        let mut strides = [None; VERTEX_SLOTS];
        strides[0] = Some(32);
        strides[1] = Some(32);
        let mut colour = element(12, 4, 8, 1);
        colour.per_instance = true;
        colour.step_rate = 2;
        let layout = GuestInputLayout::from_elements(vec![element(11, 2, 0, 0), colour], &strides)
            .expect("two-slot layout");
        let chunk = layout.encode();
        assert_eq!(&chunk[..4], &VMVD_MAGIC);
        assert_eq!(chunk[4], VMVD_VERSION_2);
        assert_eq!(chunk[5], 2, "two elements");
        // Element order preserved: 11 then 12.
        assert_eq!(chunk[6], 11);
        assert_eq!(chunk[6 + VMVD_ATTRIBUTE_LEN], 12);
        let slots_at = VMVD_HEADER_LEN + VMVD_ATTRIBUTE_LEN * 2;
        assert_eq!(chunk[slots_at], 2, "two slots");
        let first_slot = slots_at + VMVD_SLOT_TRAILER_LEN;
        assert_eq!(chunk[first_slot], 0);
        assert_eq!(
            u32::from_le_bytes(chunk[first_slot + 1..first_slot + 5].try_into().unwrap()),
            32
        );
        assert_eq!(chunk[first_slot + 5], 0, "slot 0 per-vertex");
        let second_slot = first_slot + VMVD_SLOT_LEN;
        assert_eq!(chunk[second_slot], 1);
        assert_eq!(
            u32::from_le_bytes(chunk[second_slot + 1..second_slot + 5].try_into().unwrap()),
            32
        );
        assert_eq!(chunk[second_slot + 5], 1, "slot 1 per-instance");
        assert_eq!(
            u32::from_le_bytes(chunk[second_slot + 6..second_slot + 10].try_into().unwrap()),
            2
        );
        assert_eq!(
            chunk.len(),
            VMVD_HEADER_LEN + VMVD_ATTRIBUTE_LEN * 2 + VMVD_SLOT_TRAILER_LEN + VMVD_SLOT_LEN * 2
        );
    }

    #[test]
    fn an_unknown_stride_is_encoded_as_zero_and_counted() {
        reset_vertex_layout_telemetry();
        let strides = [None; VERTEX_SLOTS];
        let layout = GuestInputLayout::from_elements(vec![element(11, 2, 0, 0)], &strides)
            .expect("one element");
        let chunk = layout.encode();
        // Attribute stride and slot stride are both zero (unknown).
        assert_eq!(
            u32::from_le_bytes(chunk[6 + 7..6 + 11].try_into().unwrap()),
            0
        );
        let slots_at = VMVD_HEADER_LEN + VMVD_ATTRIBUTE_LEN;
        assert_eq!(
            u32::from_le_bytes(chunk[slots_at + 2..slots_at + 6].try_into().unwrap()),
            0
        );
        assert_eq!(ia_stride_unknown(), 1);
        reset_vertex_layout_telemetry();
        assert_eq!(ia_stride_unknown(), 0);
    }

    #[test]
    fn guest_layout_refuses_bad_slots_classes_and_formats() {
        let known = [Some(32); VERTEX_SLOTS];
        let mut per_instance = element(11, 2, 0, 0);
        per_instance.per_instance = true;
        assert_eq!(
            GuestInputLayout::from_elements(vec![per_instance], &known).unwrap_err(),
            GuestLayoutError::ZeroStepRate(0)
        );
        let mut mixed = element(12, 2, 8, 0);
        mixed.per_instance = true;
        mixed.step_rate = 1;
        assert_eq!(
            GuestInputLayout::from_elements(vec![element(11, 2, 0, 0), mixed], &known).unwrap_err(),
            GuestLayoutError::MixedSlotClass(0)
        );
        assert_eq!(
            GuestInputLayout::from_elements(vec![element(31, 2, 0, 0)], &known).unwrap_err(),
            GuestLayoutError::AttributeIndexOutOfRange {
                element: 0,
                index: 31
            }
        );
        assert_eq!(
            GuestInputLayout::from_elements(vec![element(11, 2, 0, 32)], &known).unwrap_err(),
            GuestLayoutError::InvalidSlot(32)
        );
        assert_eq!(
            GuestInputLayout::from_elements(vec![element(11, 0, 0, 0)], &known).unwrap_err(),
            GuestLayoutError::UnknownFormatCode(0)
        );
        let mut zero = [None; VERTEX_SLOTS];
        zero[0] = Some(0);
        assert_eq!(
            GuestInputLayout::from_elements(vec![element(11, 2, 0, 0)], &zero).unwrap_err(),
            GuestLayoutError::ZeroStride(0)
        );
    }

    /// ADR-065: the per-value census names the exact numbers, so the title's
    /// rect list (`17`) is visible instead of folded into a hint total.
    #[test]
    fn topology_census_counts_each_value_and_names_the_rect_list() {
        topology_census::reset();
        for expected in 1..=3 {
            assert_eq!(topology_census::note(17), expected);
        }
        topology_census::note(4);
        topology_census::note(999);
        let counts = topology_census::counts();
        assert_eq!(counts[17], 3, "rect list count");
        assert_eq!(counts[4], 1, "triangle list count");
        assert_eq!(counts[topology_census::OUT_OF_RANGE], 1);
        let line = topology_census::line();
        assert!(line.contains("4:1"), "{line}");
        assert!(line.contains("17:3"), "{line}");
        assert!(line.contains("out_of_range=1"), "{line}");
        topology_census::reset();
        assert!(topology_census::line().contains("topology_values=[]"));
    }
}
