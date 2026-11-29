//! Numeric draw-probe contract shared by the producer (`macos/render.rs`,
//! `macos/device.rs`) and the publisher (`macos/trace.rs`, `ipc_host.rs`, the
//! host binary).
//!
//! Cycle 27 needs one hardware number to separate "no fragment was rasterized"
//! from "fragments were rasterized and wrote zero". Wave 27A edits the producer
//! and the publisher in different worktrees, so the meeting point lives here:
//! small, numeric-only, asset-free, and deliberately boring. Nothing in this
//! module may carry a guest name, path, byte sample or binary identifier.
//!
//! The producer calls the `note_*` functions once per traced draw. The
//! publisher embeds [`json_fields`] into the telemetry object. Every collection
//! is hard-capped so a long frame cannot grow the object without a bound.

#![allow(dead_code)]

use std::sync::Mutex;

/// Hard cap on distinct pipelines published.
pub const MAX_PIPELINES: usize = 8;
/// Hard cap on vertex-buffer slots summarised per pipeline.
pub const MAX_VMVD_SLOTS: usize = 8;
/// Hard cap on attribute formats summarised per pipeline.
pub const MAX_VMVD_FORMATS: usize = 16;
/// Hard cap on per-attribute extents published per pipeline.
pub const MAX_ATTRIBUTE_EXTENTS: usize = 8;

/// How a vertex-buffer slot advances.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StepFunction {
    /// One element per vertex.
    #[default]
    PerVertex,
    /// One element per instance.
    PerInstance,
}

impl StepFunction {
    /// The fixed telemetry word.
    pub fn word(self) -> &'static str {
        match self {
            StepFunction::PerVertex => "per_vertex",
            StepFunction::PerInstance => "per_instance",
        }
    }
}

/// One `MTLVertexDescriptor` layout entry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VmvdSlot {
    /// `MTLVertexBufferLayoutDescriptor` index, i.e. the
    /// `setVertexBuffer:offset:atIndex:` slot.
    pub buffer_index: u32,
    /// `stride` in bytes.
    pub stride: u32,
    /// Step function.
    pub step: StepFunction,
    /// Number of attributes routed through this slot.
    pub attributes: u32,
}

/// `MTLVertexDescriptor` summary as published.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VmvdSummary {
    /// Total attribute count.
    pub attributes: u32,
    /// Bounded layout rows.
    pub slots: Vec<VmvdSlot>,
    /// Bounded `MTLVertexFormat` words, in attribute order.
    pub formats: Vec<&'static str>,
}

impl VmvdSummary {
    /// Keep every collection inside its published bound.
    pub fn bounded(mut self) -> Self {
        self.slots.truncate(MAX_VMVD_SLOTS);
        self.formats.truncate(MAX_VMVD_FORMATS);
        self
    }
}

/// Decoded numeric extent of the vertices a traced indexed draw reaches.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VertexBounds {
    /// Minimum x/y/z across the decoded vertices.
    pub min: [f32; 3],
    /// Maximum x/y/z across the decoded vertices.
    pub max: [f32; 3],
    /// How many vertices were decoded for the extent.
    pub vertices: u32,
}

/// Which triangle faces are discarded.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CullMode {
    /// No culling.
    #[default]
    None,
    /// Discard front faces.
    Front,
    /// Discard back faces.
    Back,
}

impl CullMode {
    /// The fixed telemetry word.
    pub fn word(self) -> &'static str {
        match self {
            CullMode::None => "none",
            CullMode::Front => "front",
            CullMode::Back => "back",
        }
    }
}

/// Triangle front-face orientation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Winding {
    /// Clockwise is front-facing.
    #[default]
    Clockwise,
    /// Counter-clockwise is front-facing.
    CounterClockwise,
}

impl Winding {
    /// The fixed telemetry word.
    pub fn word(self) -> &'static str {
        match self {
            Winding::Clockwise => "clockwise",
            Winding::CounterClockwise => "counter_clockwise",
        }
    }
}

/// The blend/write/cull/viewport state a traced draw was encoded with.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DrawState {
    /// Blending enabled on the first colour attachment.
    pub blend_enabled: bool,
    /// `MTLColorWriteMask` bits of the first colour attachment.
    pub color_write_mask: u32,
    /// Face culling.
    pub cull_mode: CullMode,
    /// Front-face winding.
    pub winding: Winding,
    /// `MTLViewport.znear`.
    pub viewport_depth_min: f32,
    /// `MTLViewport.zfar`.
    pub viewport_depth_max: f32,
}

/// Decoded numeric extent of one vertex attribute of a traced draw.
///
/// Every published number is a decode of the bytes the draw's own vertex
/// binding names, through the attribute's declared `MTLVertexFormat`. A decode
/// that could not be read or was not finite publishes `vertices = 0` and
/// `finite = false`; it never panics and never carries a fabricated extent.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AttributeExtents {
    /// `[[attribute(index)]]` the descriptor installs.
    pub attribute: u32,
    /// Component count (1..=4).
    pub components: u8,
    /// Per-component minimum; unused components are `0`.
    pub min: [f32; 4],
    /// Per-component maximum; unused components are `0`.
    pub max: [f32; 4],
    /// Whether every decoded component was finite and at least one vertex
    /// decoded.
    pub finite: bool,
    /// Vertices decoded.
    pub vertices: u32,
}

/// Everything published for one pipeline id.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PipelineProbe {
    /// Total hardware visibility samples that passed depth/stencil/cull/clip.
    pub visibility_samples_passed: u64,
    /// How many draw attempts contributed a visibility count.
    pub visibility_draws: u64,
    /// Largest single-draw visibility count observed.
    pub visibility_samples_max: u64,
    /// Sum over traced draws of the submitted vertex count (non-indexed) or
    /// index count (indexed), saturating.
    pub draw_vertices_total: u64,
    /// Sum over traced draws of the submitted instance count, saturating.
    pub draw_instances_total: u64,
    /// Traced draws encoded with no vertex buffer bound at the slot their
    /// layout reads, saturating.
    pub vertexless_draws: u64,
    /// Vertex descriptor summary, when a pipeline was seen.
    pub vmvd: Option<VmvdSummary>,
    /// Decoded vertex extent, when one was decoded.
    pub vertex_bounds: Option<VertexBounds>,
    /// Lowest index value read through the index buffer.
    pub index_min: Option<u32>,
    /// Highest index value read through the index buffer.
    pub index_max: Option<u32>,
    /// How many root buffer views the draw bound.
    pub bound_roots: Option<u32>,
    /// How many of those bound root views held a non-zero byte.
    pub nonzero_roots: Option<u32>,
    /// Blend/write/cull/viewport state.
    pub state: Option<DrawState>,
    /// Traced draws whose descriptor stride contradicted the bound stream's.
    pub stride_mismatch_draws: u64,
    /// Stride the descriptor declared for the mismatching slot.
    pub stride_declared: Option<u32>,
    /// Stride the wire bound the same slot with.
    pub stride_bound: Option<u32>,
    /// Non-zero bytes in the probed window of the bound root view.
    pub root_view_nonzero_bytes: Option<u32>,
    /// Vertex stride the traced draw actually bound for the slot its position
    /// attribute reads.
    pub effective_wire_stride: Option<u32>,
    /// Whether that slot was bound with
    /// `setVertexBuffer:offset:attributeStride:atIndex:`.
    pub dynamic_stride_active: bool,
    /// Bounded per-attribute extents of the traced draw, in descriptor order.
    pub attribute_extents: Vec<AttributeExtents>,
}

impl PipelineProbe {
    fn merge(&mut self, other: &PipelineProbe) {
        self.visibility_samples_passed = self
            .visibility_samples_passed
            .saturating_add(other.visibility_samples_passed);
        self.visibility_draws = self.visibility_draws.saturating_add(other.visibility_draws);
        self.visibility_samples_max = self.visibility_samples_max.max(other.visibility_samples_max);
        self.draw_vertices_total = self
            .draw_vertices_total
            .saturating_add(other.draw_vertices_total);
        self.draw_instances_total = self
            .draw_instances_total
            .saturating_add(other.draw_instances_total);
        self.vertexless_draws = self.vertexless_draws.saturating_add(other.vertexless_draws);
        if other.vmvd.is_some() {
            self.vmvd = other.vmvd.clone();
        }
        if let Some(bounds) = other.vertex_bounds {
            self.vertex_bounds = Some(match self.vertex_bounds {
                None => bounds,
                Some(seen) => VertexBounds {
                    min: [
                        seen.min[0].min(bounds.min[0]),
                        seen.min[1].min(bounds.min[1]),
                        seen.min[2].min(bounds.min[2]),
                    ],
                    max: [
                        seen.max[0].max(bounds.max[0]),
                        seen.max[1].max(bounds.max[1]),
                        seen.max[2].max(bounds.max[2]),
                    ],
                    vertices: seen.vertices.saturating_add(bounds.vertices),
                },
            });
        }
        if let (Some(min), Some(max)) = (other.index_min, other.index_max) {
            self.index_min = Some(self.index_min.map_or(min, |seen| seen.min(min)));
            self.index_max = Some(self.index_max.map_or(max, |seen| seen.max(max)));
        }
        if other.bound_roots.is_some() {
            self.bound_roots = other.bound_roots;
        }
        if other.nonzero_roots.is_some() {
            self.nonzero_roots = other.nonzero_roots;
        }
        if other.state.is_some() {
            self.state = other.state;
        }
        self.stride_mismatch_draws = self
            .stride_mismatch_draws
            .saturating_add(other.stride_mismatch_draws);
        if other.stride_declared.is_some() {
            self.stride_declared = other.stride_declared;
            self.stride_bound = other.stride_bound;
        }
        if let Some(count) = other.root_view_nonzero_bytes {
            self.root_view_nonzero_bytes = Some(
                self.root_view_nonzero_bytes
                    .map_or(count, |seen| seen.max(count)),
            );
        }
        if other.effective_wire_stride.is_some() {
            self.effective_wire_stride = other.effective_wire_stride;
            self.dynamic_stride_active = other.dynamic_stride_active;
        }
        if !other.attribute_extents.is_empty() {
            self.attribute_extents.clone_from(&other.attribute_extents);
        }
    }

    fn json_members(&self) -> String {
        let mut out = format!(
            "\"visibility_samples_passed\":{},\"visibility_draws\":{},\"visibility_samples_max\":{}",
            self.visibility_samples_passed, self.visibility_draws, self.visibility_samples_max
        );
        if let Some(vmvd) = &self.vmvd {
            out.push_str(",\"vmvd\":");
            out.push_str(&vmvd_json(vmvd));
        }
        if let Some(bounds) = self.vertex_bounds {
            out.push_str(&format!(
                ",\"vertex_bounds\":{{\"min\":[{},{},{}],\"max\":[{},{},{}],\"vertices\":{}}}",
                num(bounds.min[0]),
                num(bounds.min[1]),
                num(bounds.min[2]),
                num(bounds.max[0]),
                num(bounds.max[1]),
                num(bounds.max[2]),
                bounds.vertices
            ));
        }
        if let (Some(min), Some(max)) = (self.index_min, self.index_max) {
            out.push_str(&format!(",\"index_range\":[{min},{max}]"));
        }
        if let (Some(bound), Some(nonzero)) = (self.bound_roots, self.nonzero_roots) {
            out.push_str(&format!(
                ",\"root_views\":{{\"bound\":{bound},\"nonzero\":{nonzero}}}"
            ));
        }
        if self.stride_mismatch_draws > 0 {
            out.push_str(&format!(
                ",\"stride_mismatch_draws\":{},\"stride_declared\":{},\"stride_bound\":{}",
                self.stride_mismatch_draws,
                self.stride_declared.map_or("null".to_string(), |value| value.to_string()),
                self.stride_bound.map_or("null".to_string(), |value| value.to_string())
            ));
        }
        if let Some(count) = self.root_view_nonzero_bytes {
            out.push_str(&format!(",\"root_view_nonzero_bytes\":{count}"));
        }
        if let Some(state) = self.state {
            out.push_str(&format!(
                ",\"state\":{{\"blend_enabled\":{},\"color_write_mask\":{},\
                 \"cull_mode\":\"{}\",\"winding\":\"{}\",\
                 \"viewport_depth\":[{},{}]}}",
                state.blend_enabled,
                state.color_write_mask,
                state.cull_mode.word(),
                state.winding.word(),
                num(state.viewport_depth_min),
                num(state.viewport_depth_max)
            ));
        }
        out.push_str(&format!(
            ",\"effective_wire_stride\":{},\"dynamic_stride_active\":{}",
            self.effective_wire_stride
                .map_or("null".to_string(), |stride| stride.to_string()),
            self.dynamic_stride_active
        ));
        out.push_str(",\"attribute_extents\":[");
        let extents: Vec<String> = self
            .attribute_extents
            .iter()
            .take(MAX_ATTRIBUTE_EXTENTS)
            .map(attribute_extents_json)
            .collect();
        out.push_str(&extents.join(","));
        out.push(']');
        // The draw-size members are appended last: `trace::probe_row_members`
        // (owned by a sibling this wave) mirrors this row as a contiguous
        // prefix, so a new member may only extend the row from the end.
        out.push_str(&format!(
            ",\"draw_vertices_total\":{},\"draw_instances_total\":{},\"vertexless_draws\":{}",
            self.draw_vertices_total, self.draw_instances_total, self.vertexless_draws
        ));
        out
    }
}

/// One `AttributeExtents` row as JSON. Never emits `NaN` or an infinity.
fn attribute_extents_json(extent: &AttributeExtents) -> String {
    format!(
        "{{\"attribute\":{},\"components\":{},\"min\":[{},{},{},{}],\
         \"max\":[{},{},{},{}],\"finite\":{},\"vertices\":{}}}",
        extent.attribute,
        extent.components,
        num(extent.min[0]),
        num(extent.min[1]),
        num(extent.min[2]),
        num(extent.min[3]),
        num(extent.max[0]),
        num(extent.max[1]),
        num(extent.max[2]),
        num(extent.max[3]),
        extent.finite,
        extent.vertices
    )
}

fn vmvd_json(vmvd: &VmvdSummary) -> String {
    let slots: Vec<String> = vmvd
        .slots
        .iter()
        .take(MAX_VMVD_SLOTS)
        .map(|slot| {
            format!(
                "{{\"buffer\":{},\"stride\":{},\"step\":\"{}\",\"attributes\":{}}}",
                slot.buffer_index,
                slot.stride,
                slot.step.word(),
                slot.attributes
            )
        })
        .collect();
    let formats: Vec<String> = vmvd
        .formats
        .iter()
        .take(MAX_VMVD_FORMATS)
        .map(|format| format!("\"{format}\""))
        .collect();
    format!(
        "{{\"attributes\":{},\"slots\":[{}],\"formats\":[{}]}}",
        vmvd.attributes,
        slots.join(","),
        formats.join(",")
    )
}

/// JSON has no NaN or infinity; publish an absent value instead of breaking the
/// object.
fn num(value: f32) -> String {
    if value.is_finite() {
        format!("{value:.6}")
    } else {
        "null".to_string()
    }
}

fn log() -> &'static Mutex<Vec<(u64, PipelineProbe)>> {
    static LOG: Mutex<Vec<(u64, PipelineProbe)>> = Mutex::new(Vec::new());
    &LOG
}

fn with_row(pipeline_id: u64, apply: impl FnOnce(&mut PipelineProbe)) {
    let mut rows = log().lock().unwrap_or_else(|error| error.into_inner());
    if let Some(index) = rows.iter().position(|(id, _)| *id == pipeline_id) {
        apply(&mut rows[index].1);
        return;
    }
    // A new pipeline id is dropped once the published list is full, so a frame
    // that invents ids cannot grow the object.
    if rows.len() >= MAX_PIPELINES {
        return;
    }
    let mut row = PipelineProbe::default();
    apply(&mut row);
    rows.push((pipeline_id, row));
    rows.sort_by_key(|(id, _)| *id);
}

/// Records one visibility-count observation for a pipeline.
pub fn note_visibility(pipeline_id: u64, samples_passed: u64) {
    with_row(pipeline_id, |row| {
        row.visibility_samples_passed = row.visibility_samples_passed.saturating_add(samples_passed);
        row.visibility_draws = row.visibility_draws.saturating_add(1);
        row.visibility_samples_max = row.visibility_samples_max.max(samples_passed);
    });
}

/// Records the size of one traced draw for a pipeline.
///
/// `vertices` is the draw's own submitted vertex count (non-indexed) or index
/// count (indexed); `instances` is its instance count. `vertexless` marks a
/// draw encoded with no vertex buffer bound at the slot its layout reads, so a
/// full-screen `[[vertex_id]]` pass and a draw with a broken stream no longer
/// look identical. Every sum saturates.
pub fn note_draw_size(pipeline_id: u64, vertices: u64, instances: u64, vertexless: bool) {
    with_row(pipeline_id, |row| {
        row.draw_vertices_total = row.draw_vertices_total.saturating_add(vertices);
        row.draw_instances_total = row.draw_instances_total.saturating_add(instances);
        if vertexless {
            row.vertexless_draws = row.vertexless_draws.saturating_add(1);
        }
    });
}

/// Records the pipeline's vertex-descriptor summary.
pub fn note_vmvd(pipeline_id: u64, summary: VmvdSummary) {
    let summary = summary.bounded();
    with_row(pipeline_id, |row| row.vmvd = Some(summary));
}

/// Records the decoded numeric vertex extent of one traced draw.
pub fn note_vertex_bounds(pipeline_id: u64, bounds: VertexBounds) {
    with_row(pipeline_id, |row| {
        let mut scratch = PipelineProbe {
            vertex_bounds: Some(bounds),
            ..PipelineProbe::default()
        };
        // Reuse the merge rules so repeated draws widen the extent.
        row.merge(&scratch);
        scratch.vertex_bounds = None;
    });
}

/// Records the index range one traced draw reached.
pub fn note_index_range(pipeline_id: u64, min: u32, max: u32) {
    with_row(pipeline_id, |row| {
        row.index_min = Some(row.index_min.map_or(min, |seen| seen.min(min)));
        row.index_max = Some(row.index_max.map_or(max, |seen| seen.max(max)));
    });
}

/// Records how many root buffer views a traced draw bound and how many of them
/// held a non-zero byte.
pub fn note_root_views(pipeline_id: u64, bound: u32, nonzero: u32) {
    with_row(pipeline_id, |row| {
        row.bound_roots = Some(bound);
        row.nonzero_roots = Some(nonzero);
    });
}

/// Records the blend/write/cull/viewport state of one traced draw.
pub fn note_draw_state(pipeline_id: u64, state: DrawState) {
    with_row(pipeline_id, |row| row.state = Some(state));
}

/// Records one traced draw whose descriptor stride contradicted the stream's.
pub fn note_stride_mismatch(pipeline_id: u64, declared: u32, bound: u32) {
    with_row(pipeline_id, |row| {
        row.stride_mismatch_draws = row.stride_mismatch_draws.saturating_add(1);
        row.stride_declared = Some(declared);
        row.stride_bound = Some(bound);
    });
}

/// Records the non-zero byte count of the window a bound root view names.
pub fn note_root_view_prefix(pipeline_id: u64, nonzero_bytes: u32) {
    with_row(pipeline_id, |row| {
        row.root_view_nonzero_bytes = Some(
            row.root_view_nonzero_bytes
                .map_or(nonzero_bytes, |seen| seen.max(nonzero_bytes)),
        );
    });
}

/// Records the vertex stride a traced draw bound for its position slot and
/// whether that slot used the dynamic-stride selector.
pub fn note_effective_wire_stride(pipeline_id: u64, stride: Option<u32>, dynamic: bool) {
    with_row(pipeline_id, |row| {
        row.effective_wire_stride = stride;
        row.dynamic_stride_active = dynamic && stride.is_some();
    });
}

/// Records the bounded per-attribute extents of one traced draw.
///
/// The collection is truncated to [`MAX_ATTRIBUTE_EXTENTS`] here, so a caller
/// cannot publish an unbounded row.
pub fn note_attribute_extents(pipeline_id: u64, mut extents: Vec<AttributeExtents>) {
    extents.truncate(MAX_ATTRIBUTE_EXTENTS);
    with_row(pipeline_id, |row| row.attribute_extents = extents);
}

/// The published row for one pipeline, if it was seen.
pub fn pipeline(pipeline_id: u64) -> Option<PipelineProbe> {
    let rows = log().lock().unwrap_or_else(|error| error.into_inner());
    rows.iter()
        .find(|(id, _)| *id == pipeline_id)
        .map(|(_, row)| row.clone())
}

/// Every published row, ordered by pipeline id.
pub fn snapshot() -> Vec<(u64, PipelineProbe)> {
    log().lock()
        .unwrap_or_else(|error| error.into_inner())
        .clone()
}

/// The whole probe as a telemetry member: `"draw_probe": { ... }`.
pub fn json_fields() -> String {
    let rows = log().lock().unwrap_or_else(|error| error.into_inner());
    let pipelines: Vec<String> = rows
        .iter()
        .take(MAX_PIPELINES)
        .map(|(id, row)| format!("{{\"pipeline\":{id},{}}}", row.json_members()))
        .collect();
    format!("\"draw_probe\":{{\"pipelines\":[{}]}}", pipelines.join(","))
}

/// The probe as a standalone JSON object, for tests and the host binary.
pub fn json_value() -> String {
    json_fields()
        .replacen("\"draw_probe\":", "", 1)
}

/// Clears every published row.
pub fn reset() {
    log().lock()
        .unwrap_or_else(|error| error.into_inner())
        .clear();
}

#[cfg(test)]
mod tests {
    use super::*;

    fn serialised() -> String {
        reset();
        json_fields()
    }

    #[test]
    fn an_empty_probe_is_one_empty_member() {
        assert_eq!(serialised(), "\"draw_probe\":{\"pipelines\":[]}");
    }

    #[test]
    fn visibility_counts_sum_and_keep_their_maximum() {
        reset();
        note_visibility(6, 0);
        note_visibility(6, 12);
        note_visibility(6, 3);
        let row = pipeline(6).expect("row");
        assert_eq!(row.visibility_samples_passed, 15);
        assert_eq!(row.visibility_draws, 3);
        assert_eq!(row.visibility_samples_max, 12);
        let json = json_fields();
        assert!(
            json.contains(
                "\"visibility_samples_passed\":15,\"visibility_draws\":3,\"visibility_samples_max\":12"
            ),
            "{json}"
        );
    }

    #[test]
    fn a_zero_sample_pipeline_is_still_published() {
        reset();
        note_visibility(6, 0);
        let json = json_fields();
        assert!(
            json.contains("{\"pipeline\":6,\"visibility_samples_passed\":0"),
            "{json}"
        );
    }

    #[test]
    fn draw_sizes_accumulate_and_saturate() {
        reset();
        note_draw_size(4, 3, 1, false);
        note_draw_size(4, 6, 2, false);
        let row = pipeline(4).expect("row");
        assert_eq!(row.draw_vertices_total, 9);
        assert_eq!(row.draw_instances_total, 3);
        assert_eq!(row.vertexless_draws, 0);

        // Saturation: a long frame cannot wrap the published totals.
        reset();
        note_draw_size(4, u64::MAX, u64::MAX, true);
        note_draw_size(4, u64::MAX, u64::MAX, true);
        let row = pipeline(4).expect("row");
        assert_eq!(row.draw_vertices_total, u64::MAX);
        assert_eq!(row.draw_instances_total, u64::MAX);
        assert_eq!(row.vertexless_draws, 2);
        let json = json_fields();
        assert!(
            json.contains(&format!(
                "\"draw_vertices_total\":{},\"draw_instances_total\":{},\"vertexless_draws\":2",
                u64::MAX,
                u64::MAX
            )),
            "{json}"
        );
        assert!(!json.contains("\"draw_vertices_total\":0"), "{json}");
    }

    #[test]
    fn a_vertexless_draw_is_counted_and_published() {
        reset();
        // A converted full-screen pipeline encodes three vertices, one
        // instance, and binds no vertex buffer.
        note_draw_size(1, 3, 1, true);
        let row = pipeline(1).expect("row");
        assert_eq!(row.draw_vertices_total, 3);
        assert_eq!(row.draw_instances_total, 1);
        assert_eq!(row.vertexless_draws, 1);
        let json = json_fields();
        assert!(
            json.contains(
                "\"pipeline\":1,\"visibility_samples_passed\":0,\"visibility_draws\":0,\
                 \"visibility_samples_max\":0"
            ),
            "{json}"
        );
        assert!(
            json.contains(
                "\"draw_vertices_total\":3,\"draw_instances_total\":1,\"vertexless_draws\":1"
            ),
            "{json}"
        );
    }

    #[test]
    fn an_indexed_draw_counts_its_indices_and_instances() {
        reset();
        note_draw_size(2, 8490, 2, false);
        let row = pipeline(2).expect("row");
        assert_eq!(row.draw_vertices_total, 8490, "the index count is summed");
        assert_eq!(row.draw_instances_total, 2);
        assert_eq!(row.vertexless_draws, 0, "an indexed draw bound its slot");
        assert!(
            json_fields().contains("\"draw_vertices_total\":8490,\"draw_instances_total\":2"),
            "{}",
            json_fields()
        );
    }

    #[test]
    fn a_probe_row_with_no_draws_publishes_zero_sizes() {
        reset();
        note_visibility(5, 0);
        let row = pipeline(5).expect("row");
        assert_eq!(row.draw_vertices_total, 0);
        assert_eq!(row.draw_instances_total, 0);
        assert_eq!(row.vertexless_draws, 0);
        assert!(
            json_fields().contains(
                "\"draw_vertices_total\":0,\"draw_instances_total\":0,\"vertexless_draws\":0"
            ),
            "{}",
            json_fields()
        );
    }

    #[test]
    fn vertex_bounds_widen_across_draws() {
        reset();
        note_vertex_bounds(
            6,
            VertexBounds {
                min: [0.0, -1.5, 0.25],
                max: [2.0, 1.0, 0.75],
                vertices: 3,
            },
        );
        note_vertex_bounds(
            6,
            VertexBounds {
                min: [-4.0, 0.0, 0.5],
                max: [1.0, 9.0, 0.5],
                vertices: 3,
            },
        );
        let row = pipeline(6).expect("row");
        let bounds = row.vertex_bounds.expect("bounds");
        assert_eq!(bounds.min, [-4.0, -1.5, 0.25]);
        assert_eq!(bounds.max, [2.0, 9.0, 0.75]);
        assert_eq!(bounds.vertices, 6);
        assert!(json_fields().contains("\"vertices\":6"));
    }

    #[test]
    fn the_vertex_descriptor_summary_is_published_and_bounded() {
        reset();
        let slots: Vec<VmvdSlot> = (0..(MAX_VMVD_SLOTS as u32 + 4))
            .map(|buffer_index| VmvdSlot {
                buffer_index,
                stride: 32,
                step: if buffer_index == 3 {
                    StepFunction::PerInstance
                } else {
                    StepFunction::PerVertex
                },
                attributes: 2,
            })
            .collect();
        note_vmvd(
            6,
            VmvdSummary {
                attributes: 6,
                slots,
                formats: vec!["float3"; MAX_VMVD_FORMATS + 4],
            },
        );
        let row = pipeline(6).expect("row");
        let vmvd = row.vmvd.expect("vmvd");
        assert_eq!(vmvd.slots.len(), MAX_VMVD_SLOTS);
        assert_eq!(vmvd.formats.len(), MAX_VMVD_FORMATS);
        let json = json_fields();
        assert!(json.contains("\"vmvd\":{\"attributes\":6,\"slots\":["), "{json}");
        assert!(json.contains("\"step\":\"per_instance\""), "{json}");
        assert!(json.contains("\"formats\":[\"float3\""), "{json}");
    }

    #[test]
    fn index_range_and_root_views_are_published_as_numbers() {
        reset();
        note_index_range(6, 11, 40);
        note_index_range(6, 3, 900);
        note_root_views(6, 4, 0);
        let row = pipeline(6).expect("row");
        assert_eq!(row.index_min, Some(3));
        assert_eq!(row.index_max, Some(900));
        let json = json_fields();
        assert!(json.contains("\"index_range\":[3,900]"), "{json}");
        assert!(
            json.contains("\"root_views\":{\"bound\":4,\"nonzero\":0}"),
            "{json}"
        );
    }

    #[test]
    fn draw_state_is_published_with_fixed_words() {
        reset();
        note_draw_state(
            3,
            DrawState {
                blend_enabled: true,
                color_write_mask: 15,
                cull_mode: CullMode::Back,
                winding: Winding::CounterClockwise,
                viewport_depth_min: 0.0,
                viewport_depth_max: 1.0,
            },
        );
        let json = json_fields();
        assert!(
            json.contains("\"state\":{\"blend_enabled\":true,\"color_write_mask\":15,\
                           \"cull_mode\":\"back\",\"winding\":\"counter_clockwise\",\
                           \"viewport_depth\":[0.000000,1.000000]}"),
            "{json}"
        );
    }

    #[test]
    fn a_non_finite_extent_does_not_break_the_object() {
        reset();
        note_vertex_bounds(
            1,
            VertexBounds {
                min: [f32::NAN, f32::NEG_INFINITY, 0.0],
                max: [1.0, f32::INFINITY, 0.0],
                vertices: 3,
            },
        );
        let json = json_fields();
        assert!(json.contains("\"min\":[null,null,0.000000]"), "{json}");
        assert!(json.contains("\"max\":[1.000000,null,0.000000]"), "{json}");
        assert!(!json.contains("NaN") && !json.contains("inf"), "{json}");
    }

    #[test]
    fn a_stride_mismatch_and_a_root_view_prefix_are_published() {
        reset();
        note_stride_mismatch(6, 24, 16);
        note_stride_mismatch(6, 24, 16);
        note_root_view_prefix(6, 18);
        note_root_view_prefix(6, 4);
        let row = pipeline(6).expect("row");
        assert_eq!(row.stride_mismatch_draws, 2);
        assert_eq!(row.stride_declared, Some(24));
        assert_eq!(row.stride_bound, Some(16));
        assert_eq!(row.root_view_nonzero_bytes, Some(18));
        let json = json_fields();
        assert!(
            json.contains("\"stride_mismatch_draws\":2,\"stride_declared\":24,\"stride_bound\":16"),
            "{json}"
        );
        assert!(json.contains("\"root_view_nonzero_bytes\":18"), "{json}");
    }

    #[test]
    fn pipeline_rows_stay_bounded_and_ordered() {
        reset();
        for id in 0..(MAX_PIPELINES as u64 + 6) {
            note_visibility(id + 1, 1);
        }
        let rows = snapshot();
        assert_eq!(rows.len(), MAX_PIPELINES);
        let ids: Vec<u64> = rows.iter().map(|(id, _)| *id).collect();
        let mut sorted = ids.clone();
        sorted.sort_unstable();
        assert_eq!(ids, sorted);
        assert_eq!(json_value().matches("\"pipeline\":").count(), MAX_PIPELINES);
    }

    #[test]
    fn the_effective_wire_stride_and_dynamic_flag_are_published() {
        reset();
        note_visibility(6, 4);
        // A pipeline with no traced draw publishes the members explicitly.
        assert!(
            json_fields().contains("\"effective_wire_stride\":null,\"dynamic_stride_active\":false"),
            "{}",
            json_fields()
        );
        note_effective_wire_stride(6, Some(16), true);
        let row = pipeline(6).expect("row");
        assert_eq!(row.effective_wire_stride, Some(16));
        assert!(row.dynamic_stride_active);
        let json = json_fields();
        assert!(
            json.contains("\"effective_wire_stride\":16,\"dynamic_stride_active\":true"),
            "{json}"
        );
        // A fixed stride is published as a number with the flag clear.
        note_effective_wire_stride(6, Some(24), false);
        assert!(
            json_fields().contains("\"effective_wire_stride\":24,\"dynamic_stride_active\":false"),
            "{}",
            json_fields()
        );
    }

    #[test]
    fn attribute_extents_are_published_bounded_and_never_break_the_object() {
        reset();
        note_visibility(6, 4);
        let extents: Vec<AttributeExtents> = (0..(MAX_ATTRIBUTE_EXTENTS as u32 + 4))
            .map(|attribute| AttributeExtents {
                attribute,
                components: 2,
                min: [f32::NAN, -1.5, 0.0, 0.0],
                max: [f32::INFINITY, 1.5, 0.0, 0.0],
                finite: false,
                vertices: 0,
            })
            .collect();
        note_attribute_extents(6, extents);
        let row = pipeline(6).expect("row");
        assert_eq!(row.attribute_extents.len(), MAX_ATTRIBUTE_EXTENTS);
        let json = json_fields();
        assert!(json.contains("\"attribute_extents\":[{\"attribute\":0,"), "{json}");
        assert!(json.contains("\"finite\":false,\"vertices\":0"), "{json}");
        assert!(
            json.contains("\"min\":[null,-1.500000,0.000000,0.000000]"),
            "{json}"
        );
        assert!(!json.contains("NaN") && !json.contains("inf"), "{json}");
        assert_eq!(
            json.matches("{\"attribute\":").count(),
            MAX_ATTRIBUTE_EXTENTS,
            "the collection is capped"
        );

        // A finite decode publishes its extent and the flag.
        note_attribute_extents(
            6,
            vec![AttributeExtents {
                attribute: 12,
                components: 2,
                min: [0.25, -1.0, 0.0, 0.0],
                max: [1.0, 1.0, 0.0, 0.0],
                finite: true,
                vertices: 3,
            }],
        );
        let json = json_fields();
        assert!(
            json.contains("\"min\":[0.250000,-1.000000,0.000000,0.000000]"),
            "{json}"
        );
        assert!(json.contains("\"finite\":true,\"vertices\":3"), "{json}");
    }
}
