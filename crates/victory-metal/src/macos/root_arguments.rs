//! Kind-compatible resolution of wire root arguments to reflected parameters.
//!
//! ADR-062a: a descriptor-table parameter carries the converter's range kind,
//! and a wire table must never resolve to a reflected parameter of an
//! incompatible kind (an `Srv`/`Uav`/`Cbv` table onto a `Sampler` parameter,
//! or a sampler table onto a view parameter). Cycle 17 left 40 live refusals of
//! exactly that shape, named
//! `descriptor table wire kind Srv cannot fill a reflected Sampler range`.
//!
//! This module owns the single decision used by `device::flush_abi` (and its
//! descriptor-table build path), so the compatibility rule and the fallback
//! search can be tested without a device.
//!
//! It also owns the Cycle 27 root-view content contract
//! (`RootViewState`, [`declared_root_views`], [`classify_root_view`],
//! [`root_view_probe_window`] and the bounded census), which both the host's
//! binding path and the Win64 producer call. `macos::mod` keeps the module
//! crate-private, so the contract's own consumers live in other modules and
//! crates; `allow(dead_code)` keeps this module warning-free between the wave
//! that defines the contract and the waves that call it, exactly as
//! `macos::draw_probe` does.
#![allow(dead_code)]

use victory_shader::emit::ROOT_CBV_SPACE;
use victory_shader::native::{NativeProgram, ResourceType, RootType};

use crate::macos::bindings::{DescriptorTableKind, RootParameterKind, RootSignatureLayout};
use crate::wire_v3::DescriptorKind;

/// Whether a wire descriptor-table kind can fill a declared range kind.
///
/// This is the single shape matrix: the converter uses one 24-byte
/// `{device_address, 0, 0}` descriptor for every buffer range, so a
/// CBV/SRV/UAV range accepts a `Cbv`/`Srv`/`Uav` wire table; a `Texture` range
/// accepts the texture-id (`Srv`/`Uav`) shapes only; a `Sampler` range accepts
/// sampler ids only; and `Unspecified` (reflection's plain `"Table"`) accepts
/// every wire kind because [`crate::macos::device`]'s shape check selects from
/// the entry variants. A genuine mismatch is never coerced.
pub(crate) fn wire_kind_fills_table(declared: DescriptorTableKind, wire: DescriptorKind) -> bool {
    match declared {
        DescriptorTableKind::ConstantBufferView
        | DescriptorTableKind::ShaderResourceView
        | DescriptorTableKind::UnorderedAccessView => {
            matches!(
                wire,
                DescriptorKind::Cbv | DescriptorKind::Srv | DescriptorKind::Uav
            )
        }
        DescriptorTableKind::Texture => matches!(wire, DescriptorKind::Srv | DescriptorKind::Uav),
        DescriptorTableKind::Sampler => wire == DescriptorKind::Sampler,
        DescriptorTableKind::Unspecified => true,
    }
}

/// Whether a wire argument kind can address a reflected parameter kind.
///
/// A converter-reflected table is reported only as `"Table"` and is stored as
/// [`DescriptorTableKind::Unspecified`], so an unspecified table range matches
/// any concrete table kind. Two *concrete* table kinds must agree: a `Sampler`
/// range never matches a buffer or texture view range (and the reverse), and a
/// `Texture` range never matches an address-buffer range. Every non-table kind
/// stays exact.
pub(crate) fn kinds_compatible(declared: RootParameterKind, named: RootParameterKind) -> bool {
    match (declared, named) {
        (
            RootParameterKind::DescriptorTable(declared),
            RootParameterKind::DescriptorTable(named),
        ) => {
            declared == named
                || declared == DescriptorTableKind::Unspecified
                || named == DescriptorTableKind::Unspecified
        }
        (left, right) => left == right,
    }
}

/// The layout index a wire argument names in one stage layout.
///
/// The resolver is `(space, register, kind)`. The wire also carries the flat
/// index the title named, which is exactly the converter's parameter index on
/// the legacy registration path (a gate pipeline registered from supplied
/// reflection has no versioned signature map). When the triple is not declared
/// — or a table's reflected triple is `u32::MAX` — the wire index is the
/// deterministic identity, never a silent drop.
///
/// ADR-062a: the ordinal fast path is taken only when the parameter there is
/// kind-compatible with `kind`. Otherwise a descriptor table is resolved by
/// [`unique_compatible_table`] instead of `parameter_by`: the latter binds the
/// first wildcard table it meets and would let a `u32::MAX` sampler win over the
/// view table the wire named.
pub(crate) fn parameter_index(
    layout: &RootSignatureLayout,
    wire_slot: usize,
    space: u32,
    register: u32,
    kind: RootParameterKind,
) -> Option<usize> {
    // Converter reflection reports a descriptor table's Slot/Space as
    // `u32::MAX`, so every table's reflected triple is identical: a triple
    // lookup would bind the first table twice. The wire index is that path's
    // only identity, and it is checked first whenever the layout agrees with it
    // (an unknown `u32::MAX` field, or the exact declared pair) *and* the
    // parameter's kind is compatible.
    if let Some(parameter) = layout.parameters().get(wire_slot)
        && kinds_compatible(parameter.kind(), kind)
        && (parameter.space() == space || parameter.space() == u32::MAX)
        && (parameter.register() == register || parameter.register() == u32::MAX)
    {
        return Some(wire_slot);
    }
    if matches!(kind, RootParameterKind::DescriptorTable(_)) {
        return unique_compatible_table(layout, space, register, kind);
    }
    if let Ok(Some(found)) = layout.parameter_by(space, register, kind) {
        return Some(found);
    }
    None
}

/// The unique descriptor-table parameter that can carry a table of `kind`.
///
/// ADR-062a: once the ordinal fast path has missed on kind, the only safe
/// fallback is a *unique* candidate. A parameter qualifies when its kind is
/// compatible with `kind` and its reflected `(space, register)` is the
/// requested pair or a `u32::MAX` wildcard (converter reflection reports every
/// table that way). Two or more candidates are ambiguous: returning either would
/// be a guess, so this returns `None` and the caller records a counted refusal.
pub(crate) fn unique_compatible_table(
    layout: &RootSignatureLayout,
    space: u32,
    register: u32,
    kind: RootParameterKind,
) -> Option<usize> {
    let mut found = None;
    for (index, parameter) in layout.parameters().iter().enumerate() {
        if !matches!(parameter.kind(), RootParameterKind::DescriptorTable(_)) {
            continue;
        }
        if !kinds_compatible(parameter.kind(), kind) {
            continue;
        }
        if parameter.space() != space && parameter.space() != u32::MAX {
            continue;
        }
        if parameter.register() != register && parameter.register() != u32::MAX {
            continue;
        }
        if found.is_some() {
            return None;
        }
        found = Some(index);
    }
    found
}

// ------------------------------------------------------- root view content
//
// Cycle 27 wave 27B: one root buffer view is bound on every probed indexed
// draw and not one byte of the *resource's first page* is non-zero. Two
// readings are possible and they lead to opposite fixes:
//
// * the view is a live input the vertex program reads and the guest's data
//   never reached it — a binding, pack or upload fault worth fixing;
// * the view is declared but never read, and its zero content is irrelevant.
//
// The contract below names the root parameter behind such a view and decides
// that question from the reflected input contract the build already carries
// (`victory_shader`'s console program reflection), not from a guess. It also
// owns the content probe's *window*, because a root view is a byte range
// inside an allocation: reading the allocation's first bytes measures bytes
// the view does not name.
//
// Nothing here carries a guest byte, name, path or binary identifier: every
// value is a small number or one of the fixed words below.

/// The most pipelines one root-view census publishes.
pub const MAX_ROOT_VIEW_PIPELINES: usize = 8;
/// The most root views one pipeline row may name.
pub const MAX_ROOT_VIEWS_PER_PIPELINE: usize = 4;
/// The most declared root views one stage's reflection may contribute.
pub const MAX_DECLARED_ROOT_VIEWS: usize = 16;
/// The most bytes a root-view content probe reads from the binding's own range.
///
/// A root view has no size of its own on the wire beyond the range the guest
/// resolved, so the probe is a bounded prefix: enough to see a transform or
/// instance table's first rows, never a scan of the whole allocation.
pub const MAX_ROOT_VIEW_PROBE_BYTES: u64 = 4096;

/// What a bound root buffer view means to the translated program.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RootViewState {
    /// The reflection declares the root parameter *and* the program reads it:
    /// its content is a live input, so zero bytes are a lost write.
    DeclaredAndRead,
    /// The reflection declares the root parameter and the program never reads
    /// it: its content is irrelevant and nothing should chase its zeros.
    DeclaredNotRead,
    /// A view is bound at a root parameter the reflected contract does not
    /// declare: the binding reaches no input and is counted, never guessed at.
    BoundNotDeclared,
    /// The reflected contract or the bound range could not be read, so neither
    /// "read and zero" nor "bound and unused" can be proven.
    Unreadable,
}

impl RootViewState {
    /// The fixed telemetry word.
    pub fn word(self) -> &'static str {
        match self {
            RootViewState::DeclaredAndRead => "declared-and-read",
            RootViewState::DeclaredNotRead => "declared-not-read",
            RootViewState::BoundNotDeclared => "bound-not-declared",
            RootViewState::Unreadable => "unreadable",
        }
    }

    /// How decisive this state is when one pipeline bound several views.
    ///
    /// A view the program actually reads outranks an undeclared binding, which
    /// outranks a declared-but-unread view, which outranks an unreadable one:
    /// the published per-pipeline word is the one worth acting on.
    const fn rank(self) -> u8 {
        match self {
            RootViewState::DeclaredAndRead => 3,
            RootViewState::BoundNotDeclared => 2,
            RootViewState::DeclaredNotRead => 1,
            RootViewState::Unreadable => 0,
        }
    }
}

/// The view kind a root parameter carries in the console program's reflection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RootViewKind {
    /// `SetGraphicsRootConstantBufferView`.
    ConstantBufferView,
    /// `SetGraphicsRootShaderResourceView`.
    ShaderResourceView,
    /// `SetGraphicsRootUnorderedAccessView`.
    UnorderedAccessView,
}

impl RootViewKind {
    /// The fixed telemetry word.
    pub fn word(self) -> &'static str {
        match self {
            RootViewKind::ConstantBufferView => "cbv",
            RootViewKind::ShaderResourceView => "srv",
            RootViewKind::UnorderedAccessView => "uav",
        }
    }

    /// The kind a console program's used-resource entry names.
    ///
    /// A sampler or an unrecognised kind is not a buffer view, so it names no
    /// root view kind at all.
    pub fn from_resource_type(kind: ResourceType) -> Option<Self> {
        match kind {
            ResourceType::Cbv => Some(RootViewKind::ConstantBufferView),
            ResourceType::Srv => Some(RootViewKind::ShaderResourceView),
            ResourceType::Uav => Some(RootViewKind::UnorderedAccessView),
            ResourceType::Sampler | ResourceType::Other(_) => None,
        }
    }
}

/// Which command list domain declared or bound a root view.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RootViewDomain {
    /// The graphics root signature.
    Graphics,
    /// The compute root signature.
    Compute,
}

impl RootViewDomain {
    /// The fixed telemetry word.
    pub fn word(self) -> &'static str {
        match self {
            RootViewDomain::Graphics => "graphics",
            RootViewDomain::Compute => "compute",
        }
    }
}

/// Stage bit names for [`RootViewDeclaration::stages`] and
/// [`RootViewObservation::stages`].
///
/// A bitmask stays numeric and bounded while still naming every stage that
/// declares the parameter, which is what "which stage declares it" needs when a
/// merged graphics pipeline declares one view in two stages.
pub mod root_view_stage {
    use victory_shader::native::HwStage;

    /// Vertex-stage family (`Ls`/`Hs`/`Es`/`Gs`/`Vs`).
    pub const VERTEX: u8 = 1 << 0;
    /// Pixel stage.
    pub const PIXEL: u8 = 1 << 1;
    /// Compute and amplification programs.
    pub const COMPUTE: u8 = 1 << 2;
    /// Mesh program.
    pub const MESH: u8 = 1 << 3;

    /// The bit a console program's hardware stage sets.
    pub fn bit(stage: HwStage) -> u8 {
        match stage {
            HwStage::Ls | HwStage::Hs | HwStage::Es | HwStage::Gs | HwStage::Vs => VERTEX,
            HwStage::Ps => PIXEL,
            HwStage::Cs | HwStage::As => COMPUTE,
            HwStage::Ms => MESH,
        }
    }

    /// The fixed stage words of a mask, `+`-joined in bit order.
    ///
    /// An empty mask is `"none"`; no stage name is ever invented.
    pub fn words(mask: u8) -> String {
        let mut words: Vec<&'static str> = Vec::new();
        if mask & VERTEX != 0 {
            words.push("vertex");
        }
        if mask & PIXEL != 0 {
            words.push("pixel");
        }
        if mask & COMPUTE != 0 {
            words.push("compute");
        }
        if mask & MESH != 0 {
            words.push("mesh");
        }
        if words.is_empty() {
            "none".to_string()
        } else {
            words.join("+")
        }
    }
}

/// One root buffer view the console program's reflection declares.
///
/// `read` is the reflection's own answer: a `RootType::Descriptor` parameter
/// the program's `UsedResource` list also names is read; the same parameter
/// with no used entry is declared and never read. `space` is the translated
/// root-view space ([`ROOT_CBV_SPACE`]), which is where the converter binds a
/// root view's device address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RootViewDeclaration {
    /// Root parameter index the title set (the wire slot).
    pub slot: u16,
    /// Translated register space the view's address is bound in.
    pub space: u16,
    /// The console shader register (`b`/`t`/`u` number).
    pub register: u32,
    /// The view kind, when the reflection states one (a read view does; a
    /// declared-but-unread one usually does not).
    pub kind: Option<RootViewKind>,
    /// Which stages declare the parameter ([`root_view_stage`] bits).
    pub stages: u8,
    /// Whether the program reads the parameter.
    pub read: bool,
}

/// Every root buffer view a set of console programs declares.
///
/// The console root layout's `RootType::Descriptor` parameter *is* a 64-bit
/// buffer address, so it can only be a root CBV, SRV or UAV. The used-resource
/// list says which of them the program reads and what kind it is; a declared
/// descriptor no used entry names is `declared-not-read`. Entries are merged by
/// root parameter: the first kind wins and a read in any stage marks the
/// parameter read, because the boundary the probe cares about is per draw, not
/// per stage.
///
/// A used descriptor the layout does not declare is still named (read), so a
/// bound view there is not mistaken for an undeclared binding. At most
/// [`MAX_DECLARED_ROOT_VIEWS`] entries are returned.
pub fn declared_root_views(programs: &[NativeProgram]) -> Vec<RootViewDeclaration> {
    let mut out: Vec<RootViewDeclaration> = Vec::new();
    let push = |out: &mut Vec<RootViewDeclaration>, entry: RootViewDeclaration| {
        if let Some(known) = out.iter_mut().find(|known| known.slot == entry.slot) {
            known.read |= entry.read;
            known.stages |= entry.stages;
            if known.kind.is_none() {
                known.kind = entry.kind;
            }
            return;
        }
        if out.len() < MAX_DECLARED_ROOT_VIEWS {
            out.push(entry);
        }
    };
    for program in programs {
        for parameter in &program.layout {
            if parameter.root != RootType::Descriptor {
                continue;
            }
            let used = program
                .used
                .iter()
                .find(|used| used.slot == parameter.slot && used.root == RootType::Descriptor);
            push(
                &mut out,
                RootViewDeclaration {
                    slot: u16::from(parameter.slot),
                    space: ROOT_CBV_SPACE as u16,
                    register: parameter.base_register,
                    kind: used.and_then(|used| RootViewKind::from_resource_type(used.kind)),
                    stages: root_view_stage::bit(program.stage),
                    read: used.is_some(),
                },
            );
        }
        for used in &program.used {
            if used.root != RootType::Descriptor {
                continue;
            }
            push(
                &mut out,
                RootViewDeclaration {
                    slot: u16::from(used.slot),
                    space: ROOT_CBV_SPACE as u16,
                    register: used.lower_bound,
                    kind: RootViewKind::from_resource_type(used.kind),
                    stages: root_view_stage::bit(program.stage),
                    read: true,
                },
            );
        }
    }
    out.sort_by_key(|entry| entry.slot);
    out
}

/// The declaration a bound wire slot names, if the reflection declares one.
pub fn declaration_for<'a>(
    declarations: &'a [RootViewDeclaration],
    slot: u16,
) -> Option<&'a RootViewDeclaration> {
    declarations.iter().find(|entry| entry.slot == slot)
}

/// The state of one bound root view for one pipeline.
///
/// `declarations` is `None` when the pipeline's reflected contract is not
/// available at all (an unregistered pipeline, a stage whose reflection could
/// not be parsed); `content_readable` says whether the bound range's prefix
/// could be read from the live buffer.
pub fn classify_root_view(
    declarations: Option<&[RootViewDeclaration]>,
    slot: u16,
    content_readable: bool,
) -> RootViewState {
    let Some(declarations) = declarations else {
        return RootViewState::Unreadable;
    };
    match declaration_for(declarations, slot) {
        None => RootViewState::BoundNotDeclared,
        Some(declaration) if declaration.read => {
            if content_readable {
                RootViewState::DeclaredAndRead
            } else {
                RootViewState::Unreadable
            }
        }
        Some(_) => RootViewState::DeclaredNotRead,
    }
}

/// The byte window a root-view content probe must read.
///
/// A root view names a range *inside* an allocation: the guest resolves the
/// title's GPU address to `(allocation, offset)` and the host binds
/// `buffer_address + offset`. Reading the allocation's first bytes therefore
/// measures bytes the view does not name (and, for a suballocated range tens of
/// megabytes in, reports zeros that say nothing about the view).
///
/// Returns `(offset, length)` clamped to the buffer, or `None` when the view
/// starts past the buffer's end. `length` is the resolved range's own length;
/// `0` (a descriptor with no stated extent) probes the rest of the buffer. The
/// result never exceeds [`MAX_ROOT_VIEW_PROBE_BYTES`].
pub fn root_view_probe_window(
    buffer_length: u64,
    offset: u64,
    length: u64,
) -> Option<(usize, usize)> {
    if buffer_length == 0 || offset >= buffer_length {
        return None;
    }
    let available = buffer_length - offset;
    let wanted = if length == 0 {
        available
    } else {
        length.min(available)
    };
    let window = wanted.min(MAX_ROOT_VIEW_PROBE_BYTES);
    if window == 0 {
        return None;
    }
    Some((usize::try_from(offset).ok()?, usize::try_from(window).ok()?))
}

/// The number of non-zero bytes in a probe window's prefix.
///
/// Bounded by construction: the caller passes at most
/// [`MAX_ROOT_VIEW_PROBE_BYTES`] bytes, and this counts rather than scanning
/// further.
pub fn nonzero_prefix(bytes: &[u8]) -> u32 {
    u32::try_from(bytes.iter().filter(|byte| **byte != 0).count()).unwrap_or(u32::MAX)
}

/// One bound root view as the census publishes it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RootViewObservation {
    /// Wire root parameter the title's command named.
    pub wire_slot: u16,
    /// Root parameter index the translated layout resolved it to.
    pub root_parameter: u16,
    /// Register space of the declaration.
    pub space: u16,
    /// Console shader register of the declaration. `None` when the reflected
    /// contract does not declare the bound parameter at all.
    pub register: Option<u32>,
    /// The view kind, when the reflection states one.
    pub kind: Option<RootViewKind>,
    /// Which stages declare the parameter ([`root_view_stage`] bits); zero when
    /// the reflected contract does not declare the bound parameter.
    pub stages: u8,
    /// Which root signature bound it.
    pub domain: RootViewDomain,
    /// Byte offset of the view inside its allocation.
    pub offset: u64,
    /// Length of the resolved range in bytes.
    pub length: u64,
    /// Non-zero bytes in the bounded probe window at [`Self::offset`].
    ///
    /// `None` means the content was not measured in this process (the Win64
    /// producer names the parameter and its state but cannot read host memory),
    /// never that the range is zero.
    pub nonzero_bytes: Option<u32>,
    /// The decided state.
    pub state: RootViewState,
}

impl RootViewObservation {
    fn json(&self) -> String {
        format!(
            "{{\"wire_slot\":{},\"root_parameter\":{},\"kind\":\"{}\",\
             \"space\":{},\"register\":{},\"stages\":\"{}\",\"stage_mask\":{},\
             \"domain\":\"{}\",\"offset\":{},\"length\":{},\
             \"nonzero_bytes\":{},\"state\":\"{}\"}}",
            self.wire_slot,
            self.root_parameter,
            self.kind.map_or("unknown", RootViewKind::word),
            self.space,
            self.register
                .map_or("null".to_string(), |register| register.to_string()),
            root_view_stage::words(self.stages),
            self.stages,
            self.domain.word(),
            self.offset,
            self.length,
            self.nonzero_bytes
                .map_or("null".to_string(), |count| count.to_string()),
            self.state.word()
        )
    }
}

/// One pipeline's bound root views, aggregated for publication.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PipelineRootViews {
    /// The decisive state across the pipeline's views.
    pub state: Option<RootViewState>,
    /// The largest non-zero prefix count any of its views showed, when one
    /// was measured.
    pub nonzero_bytes: Option<u32>,
    /// The bounded view rows, in binding order.
    pub views: Vec<RootViewObservation>,
}

impl PipelineRootViews {
    /// The pipeline's row from its observations, in binding order.
    pub fn summarize(views: &[RootViewObservation]) -> Self {
        let mut row = Self::default();
        for view in views.iter().copied() {
            row.merge(view);
        }
        row
    }

    fn merge(&mut self, view: RootViewObservation) {
        self.nonzero_bytes = match (self.nonzero_bytes, view.nonzero_bytes) {
            (None, other) | (other, None) => other,
            (Some(seen), Some(count)) => Some(seen.max(count)),
        };
        self.state = Some(match self.state {
            None => view.state,
            Some(seen) if view.state.rank() > seen.rank() => view.state,
            Some(seen) => seen,
        });
        if self.views.len() < MAX_ROOT_VIEWS_PER_PIPELINE {
            self.views.push(view);
        }
    }

    /// The pipeline row's JSON members, for a publisher that owns its object.
    pub fn json_members(&self) -> String {
        let state = self.state.map_or("unreadable", RootViewState::word);
        let views: Vec<String> = self.views.iter().map(RootViewObservation::json).collect();
        format!(
            "\"root_view_state\":\"{state}\",\"root_view_nonzero_bytes\":{},\
             \"root_views\":[{}]",
            self.nonzero_bytes
                .map_or("null".to_string(), |count| count.to_string()),
            views.join(",")
        )
    }
}

fn root_view_log() -> &'static std::sync::Mutex<Vec<(u64, PipelineRootViews)>> {
    static LOG: std::sync::Mutex<Vec<(u64, PipelineRootViews)>> = std::sync::Mutex::new(Vec::new());
    &LOG
}

/// Records one bound root view for one pipeline.
///
/// Keyed by the pipeline id the telemetry already uses. A new pipeline is
/// dropped once [`MAX_ROOT_VIEW_PIPELINES`] rows exist, so a frame that invents
/// ids cannot grow the object.
pub fn note_root_view(pipeline_id: u64, view: RootViewObservation) {
    let mut rows = root_view_log()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    if let Some((_, row)) = rows.iter_mut().find(|(id, _)| *id == pipeline_id) {
        row.merge(view);
        return;
    }
    if rows.len() >= MAX_ROOT_VIEW_PIPELINES {
        return;
    }
    let mut row = PipelineRootViews::default();
    row.merge(view);
    rows.push((pipeline_id, row));
    rows.sort_by_key(|(id, _)| *id);
}

/// The published row for one pipeline, if it bound a root view.
pub fn pipeline(pipeline_id: u64) -> Option<PipelineRootViews> {
    root_view_log()
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .iter()
        .find(|(id, _)| *id == pipeline_id)
        .map(|(_, row)| row.clone())
}

/// Every published row, ordered by pipeline id.
pub fn snapshot() -> Vec<(u64, PipelineRootViews)> {
    root_view_log()
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .clone()
}

/// The whole census as a telemetry member: `"root_view_census": { ... }`.
pub fn json_fields() -> String {
    let rows = root_view_log()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    let pipelines: Vec<String> = rows
        .iter()
        .take(MAX_ROOT_VIEW_PIPELINES)
        .map(|(id, row)| format!("{{\"pipeline\":{id},{}}}", row.json_members()))
        .collect();
    format!(
        "\"root_view_census\":{{\"pipelines\":[{}]}}",
        pipelines.join(",")
    )
}

/// The census as a standalone JSON object, for tests and the host binary.
pub fn json_value() -> String {
    json_fields().replacen("\"root_view_census\":", "", 1)
}

/// Clears every published row.
pub fn reset() {
    root_view_log()
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .clear();
}

#[cfg(test)]
mod tests {
    use super::{
        MAX_ROOT_VIEWS_PER_PIPELINE, RootViewDomain, RootViewKind, RootViewObservation,
        RootViewState, classify_root_view, declared_root_views, kinds_compatible, nonzero_prefix,
        note_root_view, parameter_index, pipeline, reset, root_view_probe_window, snapshot,
        wire_kind_fills_table,
    };
    use crate::macos::bindings::{
        DescriptorTableKind, ReflectedStage, RootParameterKind, RootParameterSpec,
        RootSignatureLayout,
    };
    use crate::wire_v3::DescriptorKind;
    use victory_shader::native::{
        HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
    };

    /// A console program whose root layout declares `layout` and whose used
    /// list is `used`.
    fn program(layout: Vec<RootParam>, used: Vec<UsedResource>) -> NativeProgram {
        NativeProgram {
            stage: HwStage::Vs,
            wave64: false,
            vgprs: 0,
            layout,
            used,
            io: StageIo::None,
            code: Vec::new(),
        }
    }

    fn descriptor(slot: u8, register: u32) -> RootParam {
        RootParam {
            root: RootType::Descriptor,
            table_offset_dwords: 0,
            sgprs: 2,
            base_register: register,
            user_data: slot.saturating_mul(2),
            slot,
        }
    }

    fn used(kind: ResourceType, slot: u8) -> UsedResource {
        UsedResource {
            kind,
            root: RootType::Descriptor,
            table_offset_dwords: 0,
            lower_bound: u32::from(slot),
            stride: 1,
            dwords: 2,
            user_data: slot.saturating_mul(2),
            slot,
        }
    }

    #[test]
    fn a_read_descriptor_is_declared_and_read() {
        let declared = declared_root_views(&[program(
            vec![descriptor(0, 2)],
            vec![used(ResourceType::Cbv, 0)],
        )]);
        assert_eq!(declared.len(), 1);
        assert_eq!(declared[0].slot, 0);
        assert_eq!(declared[0].register, 2);
        assert_eq!(declared[0].kind, Some(RootViewKind::ConstantBufferView));
        assert!(declared[0].read);
        assert_eq!(
            classify_root_view(Some(&declared), 0, true),
            RootViewState::DeclaredAndRead
        );
        assert_eq!(
            classify_root_view(Some(&declared), 0, true).word(),
            "declared-and-read"
        );
    }

    #[test]
    fn a_declared_descriptor_with_no_used_entry_is_declared_not_read() {
        let declared = declared_root_views(&[program(vec![descriptor(1, 4)], Vec::new())]);
        assert_eq!(declared.len(), 1);
        assert!(!declared[0].read);
        assert_eq!(declared[0].kind, None);
        let state = classify_root_view(Some(&declared), 1, true);
        assert_eq!(state, RootViewState::DeclaredNotRead);
        assert_eq!(state.word(), "declared-not-read");
        // Its zero content is not a fault: the content flag cannot demote a
        // view the program never reads.
        assert_eq!(classify_root_view(Some(&declared), 1, false), state);
        // No non-zero requirement is published for it.
        assert_eq!(declared[0].kind, None);
    }

    #[test]
    fn a_slot_the_reflection_does_not_declare_is_bound_not_declared() {
        let declared = declared_root_views(&[program(vec![descriptor(0, 0)], Vec::new())]);
        let state = classify_root_view(Some(&declared), 3, true);
        assert_eq!(state, RootViewState::BoundNotDeclared);
        assert_eq!(state.word(), "bound-not-declared");
    }

    #[test]
    fn a_missing_contract_is_unreadable() {
        assert_eq!(classify_root_view(None, 0, true), RootViewState::Unreadable);
        assert_eq!(RootViewState::Unreadable.word(), "unreadable");
    }

    #[test]
    fn a_read_view_whose_bytes_cannot_be_read_is_unreadable() {
        let declared = declared_root_views(&[program(
            vec![descriptor(0, 0)],
            vec![used(ResourceType::Srv, 0)],
        )]);
        assert_eq!(
            classify_root_view(Some(&declared), 0, false),
            RootViewState::Unreadable
        );
    }

    #[test]
    fn a_used_descriptor_the_layout_omits_is_still_named_read() {
        let declared =
            declared_root_views(&[program(Vec::new(), vec![used(ResourceType::Uav, 2)])]);
        assert_eq!(declared.len(), 1, "{declared:?}");
        assert_eq!(declared[0].slot, 2);
        assert_eq!(declared[0].kind, Some(RootViewKind::UnorderedAccessView));
        assert!(declared[0].read);
    }

    #[test]
    fn a_stage_reading_the_view_marks_the_merged_parameter_read() {
        // The vertex program declares and reads slot 0; the fragment program
        // declares the same slot and does not read it.
        let mut fragment = program(vec![descriptor(0, 0)], Vec::new());
        fragment.stage = HwStage::Ps;
        let declared = declared_root_views(&[
            program(vec![descriptor(0, 0)], vec![used(ResourceType::Cbv, 0)]),
            fragment,
        ]);
        assert_eq!(declared.len(), 1);
        assert!(declared[0].read);
        assert_eq!(declared[0].kind, Some(RootViewKind::ConstantBufferView));
        // Both stages declare it; the read in either is the pipeline's answer.
        assert_eq!(
            declared[0].stages,
            super::root_view_stage::VERTEX | super::root_view_stage::PIXEL
        );
        assert_eq!(
            super::root_view_stage::words(declared[0].stages),
            "vertex+pixel"
        );
    }

    #[test]
    fn the_probe_window_is_the_views_own_range_and_bounded() {
        // Boot #50's shape: the range starts tens of megabytes into the
        // allocation, so a probe at 0 measures bytes the view does not name.
        assert_eq!(
            root_view_probe_window(78_000_000, 77_602_432, 4096),
            Some((77_602_432, 4096))
        );
        // A long range is cut at the probe bound.
        assert_eq!(root_view_probe_window(1 << 20, 0, 1 << 20), Some((0, 4096)));
        // A range at the buffer's end is cut at the buffer.
        assert_eq!(root_view_probe_window(8192, 8000, 4096), Some((8000, 192)));
        // An unstated length probes the rest of the buffer, still bounded.
        assert_eq!(root_view_probe_window(8192, 4096, 0), Some((4096, 4096)));
        // A range past the buffer names nothing.
        assert_eq!(root_view_probe_window(8192, 8192, 16), None);
        assert_eq!(root_view_probe_window(0, 0, 16), None);
    }

    #[test]
    fn a_zero_first_page_does_not_imply_a_zero_view() {
        // The allocation's first page is untouched and the view's own range is
        // not: this is exactly the measurement Boot #50 conflated.
        let mut allocation = vec![0u8; 8192];
        allocation[4096..4100].copy_from_slice(&[0x11, 0x22, 0x33, 0x44]);
        let (offset, length) = root_view_probe_window(8192, 4096, 16).expect("window");
        assert_eq!(nonzero_prefix(&allocation[..length.min(4096)]), 0);
        assert_eq!(
            nonzero_prefix(&allocation[offset..offset + length]),
            4,
            "the view's own four bytes"
        );
    }

    #[test]
    fn the_census_publishes_a_word_and_a_bounded_count_per_pipeline() {
        reset();
        note_root_view(
            6,
            RootViewObservation {
                wire_slot: 0,
                root_parameter: 1,
                space: 1,
                register: Some(0),
                kind: Some(RootViewKind::ConstantBufferView),
                stages: super::root_view_stage::VERTEX,
                domain: RootViewDomain::Graphics,
                offset: 77_602_432,
                length: 4096,
                nonzero_bytes: Some(64),
                state: RootViewState::DeclaredAndRead,
            },
        );
        let row = pipeline(6).expect("row");
        assert_eq!(row.state, Some(RootViewState::DeclaredAndRead));
        assert_eq!(row.nonzero_bytes, Some(64));
        let json = super::json_fields();
        assert!(
            json.contains("\"root_view_state\":\"declared-and-read\""),
            "{json}"
        );
        assert!(json.contains("\"root_view_nonzero_bytes\":64"), "{json}");
        assert!(json.contains("\"kind\":\"cbv\""), "{json}");
        assert!(json.contains("\"stages\":\"vertex\""), "{json}");
        assert!(json.contains("\"stage_mask\":1"), "{json}");
        assert!(json.contains("\"domain\":\"graphics\""), "{json}");
        reset();
    }

    #[test]
    fn a_read_view_outranks_an_unread_one_per_pipeline() {
        reset();
        let observation = |slot: u16, state: RootViewState| RootViewObservation {
            wire_slot: slot,
            root_parameter: slot,
            space: 1,
            register: Some(0),
            kind: None,
            stages: super::root_view_stage::VERTEX,
            domain: RootViewDomain::Graphics,
            offset: 0,
            length: 16,
            nonzero_bytes: None,
            state,
        };
        note_root_view(2, observation(0, RootViewState::DeclaredNotRead));
        note_root_view(2, observation(1, RootViewState::DeclaredAndRead));
        assert_eq!(
            pipeline(2).expect("row").state,
            Some(RootViewState::DeclaredAndRead)
        );
        reset();
    }

    #[test]
    fn the_census_keeps_every_row_bounded() {
        reset();
        for id in 0..(super::MAX_ROOT_VIEW_PIPELINES as u64 + 5) {
            for slot in 0..(MAX_ROOT_VIEWS_PER_PIPELINE as u16 + 3) {
                note_root_view(
                    id + 1,
                    RootViewObservation {
                        wire_slot: slot,
                        root_parameter: slot,
                        space: 1,
                        register: Some(0),
                        kind: None,
                        stages: super::root_view_stage::VERTEX,
                        domain: RootViewDomain::Graphics,
                        offset: 0,
                        length: 0,
                        nonzero_bytes: None,
                        state: RootViewState::DeclaredNotRead,
                    },
                );
            }
        }
        let rows = snapshot();
        assert_eq!(rows.len(), super::MAX_ROOT_VIEW_PIPELINES);
        assert!(
            rows.iter()
                .all(|(_, row)| row.views.len() == MAX_ROOT_VIEWS_PER_PIPELINE)
        );
        let ids: Vec<u64> = rows.iter().map(|(id, _)| *id).collect();
        let mut sorted = ids.clone();
        sorted.sort_unstable();
        assert_eq!(ids, sorted);
        reset();
    }

    const SRV: RootParameterKind =
        RootParameterKind::DescriptorTable(DescriptorTableKind::ShaderResourceView);
    const SAMPLER: RootParameterKind =
        RootParameterKind::DescriptorTable(DescriptorTableKind::Sampler);
    const TEXTURE: RootParameterKind =
        RootParameterKind::DescriptorTable(DescriptorTableKind::Texture);

    /// A fragment layout with one descriptor table per `(kind, space, register)`
    /// declaration, flattened in declaration order.
    fn table_layout(parameters: &[(RootParameterKind, u32, u32)]) -> RootSignatureLayout {
        let specs: Vec<RootParameterSpec> = parameters
            .iter()
            .map(|(kind, space, register)| RootParameterSpec {
                kind: *kind,
                size: 8,
                register: *register,
                space: *space,
            })
            .collect();
        RootSignatureLayout::from_parameters(ReflectedStage::Fragment, &specs)
            .expect("a test root signature must build")
    }

    #[test]
    fn an_srv_table_skips_a_sampler_at_the_wire_ordinal() {
        // Reflection flattens the sampler first; the wire names the SRV view
        // table at the same ordinal and the same `(space, register)`.
        let layout = table_layout(&[(SAMPLER, 0, 0), (SRV, 0, 0)]);
        assert_eq!(parameter_index(&layout, 0, 0, 0, SRV), Some(1));
    }

    #[test]
    fn a_sampler_table_resolves_to_the_sampler() {
        let layout = table_layout(&[(SAMPLER, 0, 0), (SRV, 0, 0)]);
        assert_eq!(parameter_index(&layout, 0, 0, 0, SAMPLER), Some(0));
        // Even when the ordinal names the view parameter, the only compatible
        // table is the sampler.
        assert_eq!(parameter_index(&layout, 1, 0, 0, SAMPLER), Some(0));
    }

    #[test]
    fn a_non_table_ordinal_still_resolves_the_table_the_wire_names() {
        // The ordinal is a root view, not a table; the table the wire names is
        // the second parameter.
        let layout = table_layout(&[(RootParameterKind::ConstantBufferView, 0, 0), (SRV, 0, 0)]);
        assert_eq!(parameter_index(&layout, 0, 0, 0, SRV), Some(1));
    }

    #[test]
    fn two_kind_compatible_candidates_are_ambiguous() {
        let layout = table_layout(&[(SAMPLER, 0, 0), (SRV, 0, 0), (SRV, 0, 0)]);
        assert_eq!(
            parameter_index(&layout, 0, 0, 0, SRV),
            None,
            "two SRV candidates must refuse rather than guess"
        );
    }

    #[test]
    fn a_texture_range_and_a_buffer_range_do_not_cross_match() {
        let texture = table_layout(&[(TEXTURE, 0, 0)]);
        assert_eq!(
            parameter_index(&texture, 0, 0, 0, SRV),
            None,
            "an SRV table cannot take a Texture parameter"
        );
        let view = table_layout(&[(SRV, 0, 0)]);
        assert_eq!(
            parameter_index(&view, 0, 0, 0, TEXTURE),
            None,
            "a Texture table cannot take an SRV parameter"
        );
        assert!(!kinds_compatible(TEXTURE, SRV));
        assert!(!kinds_compatible(SRV, TEXTURE));
        // Sampler never crosses a buffer or texture view range in either
        // direction.
        assert!(!kinds_compatible(SAMPLER, SRV));
        assert!(!kinds_compatible(SRV, SAMPLER));
        assert!(!kinds_compatible(SAMPLER, TEXTURE));
        assert!(!kinds_compatible(TEXTURE, SAMPLER));
    }

    #[test]
    fn unspecified_parameters_keep_matching_any_concrete_kind() {
        let unspecified = RootParameterKind::DescriptorTable(DescriptorTableKind::Unspecified);
        let unspecified_layout = table_layout(&[(unspecified, 0, 0)]);
        for kind in [SRV, SAMPLER, TEXTURE] {
            assert_eq!(
                parameter_index(&unspecified_layout, 0, 0, 0, kind),
                Some(0),
                "an Unspecified reflected table keeps matching {kind:?}"
            );
        }
        // The reverse: a wire `Unspecified` table still matches a concrete
        // reflected parameter.
        let concrete = table_layout(&[(SRV, 0, 0)]);
        assert_eq!(parameter_index(&concrete, 0, 0, 0, unspecified), Some(0));
    }

    /// ADR-062: the shape matrix that both the resolver search and
    /// `device::check_table_kind` consult. Every address range accepts every
    /// address wire kind, a texture range accepts texture ids only, a sampler
    /// range is exact, and `Unspecified` accepts every wire kind.
    #[test]
    fn the_wire_shape_matrix_is_exact() {
        for declared in [
            DescriptorTableKind::ConstantBufferView,
            DescriptorTableKind::ShaderResourceView,
            DescriptorTableKind::UnorderedAccessView,
        ] {
            for wire in [
                DescriptorKind::Cbv,
                DescriptorKind::Srv,
                DescriptorKind::Uav,
            ] {
                assert!(
                    wire_kind_fills_table(declared, wire),
                    "{declared:?} must accept a {wire:?} buffer table"
                );
            }
            assert!(
                !wire_kind_fills_table(declared, DescriptorKind::Sampler),
                "{declared:?} must refuse a sampler table"
            );
        }
        for wire in [DescriptorKind::Srv, DescriptorKind::Uav] {
            assert!(wire_kind_fills_table(DescriptorTableKind::Texture, wire));
        }
        for wire in [DescriptorKind::Cbv, DescriptorKind::Sampler] {
            assert!(!wire_kind_fills_table(DescriptorTableKind::Texture, wire));
        }
        assert!(wire_kind_fills_table(
            DescriptorTableKind::Sampler,
            DescriptorKind::Sampler
        ));
        for wire in [
            DescriptorKind::Cbv,
            DescriptorKind::Srv,
            DescriptorKind::Uav,
        ] {
            assert!(!wire_kind_fills_table(DescriptorTableKind::Sampler, wire));
        }
        for wire in [
            DescriptorKind::Cbv,
            DescriptorKind::Srv,
            DescriptorKind::Uav,
            DescriptorKind::Sampler,
        ] {
            assert!(wire_kind_fills_table(
                DescriptorTableKind::Unspecified,
                wire
            ));
        }
    }

    #[test]
    fn non_table_kinds_stay_exact() {
        use crate::macos::bindings::RootParameterKind as Kind;
        assert!(kinds_compatible(Kind::Constants, Kind::Constants));
        assert!(!kinds_compatible(Kind::Constants, Kind::ConstantBufferView));
        assert!(!kinds_compatible(
            Kind::ShaderResourceView,
            Kind::UnorderedAccessView
        ));
    }
}
