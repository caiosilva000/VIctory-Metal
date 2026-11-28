//! Texture region copies and subresource resolves (ADR-015).
//!
//! This module owns `copyFromTexture` with an explicit source/destination
//! subresource plus origin/size box, and multisample resolve into a
//! single-sample target.
//!
//! # Resolve selector
//!
//! Metal has no `resolveTexture:sourceTexture:` message on
//! `MTLBlitCommandEncoder` (searched `MTLBlitCommandEncoder.h`); multisample
//! resolve is a render-pass store action. [`encode_resolve`] therefore builds a
//! one-attachment `MTLRenderPassDescriptor` whose colour attachment is the
//! multisample source, sets `resolveTexture` to the destination and
//! `MTLStoreActionStoreAndMultisampleResolve`, and opens/closes an empty render
//! encoder on the caller's command buffer. The result is the same GPU resolve a
//! blit encoder would perform, without a CPU readback.
//!
//! All sizes are texels. Every box is checked against the live texture geometry
//! (`width`, `height`, `depth`, `mipmapLevelCount`) before a selector is sent.

use std::sync::{Mutex, OnceLock};

use crate::macos::device::DirectMetalTransport;
use crate::macos::objc::{self, AutoreleasePool, MTLSize, ObjcObject};
use crate::macos::registry::TextureFormat;
use crate::macos::render::{PixelFormat, RenderTarget};
use crate::transport::MetalError;

/// Largest number of distinct destination textures the bounded copy trace
/// remembers. A title can create thousands of textures; the trace keeps the
/// first 16 it sees and counts the rest as dropped, so memory is fixed.
pub(crate) const COPY_TRACE_MAX_KEYS: usize = 16;

/// Largest number of recent copy events (source, destination, kind) kept for
/// the composition census. Only the copies between two presents are needed, so
/// a fixed ring is bounded and a long boot cannot grow it.
pub(crate) const COPY_EVENT_MAX: usize = 256;

/// One host copy between two texture objects, as the composition census sees it.
///
/// Counts only: both fields are process-local object addresses and never reach
/// telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CopyEvent {
    /// Copy kind.
    pub(crate) kind: BlitCopyKind,
    /// Monotonic event ordinal (1-based); orders events across presents.
    pub(crate) ordinal: u64,
    /// Source texture object.
    pub(crate) source: usize,
    /// Destination texture object.
    pub(crate) destination: usize,
}

/// The copy operation a host blit encoder ran into a texture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BlitCopyKind {
    /// `MTLBlitCommandEncoder` texture-to-texture region copy. Guest
    /// `CopyResource` lowers to this once its subresources are expanded.
    CopyTextureRegion,
    /// Multisample resolve through a render pass store action.
    ResolveSubresource,
}

impl BlitCopyKind {
    #[cfg(test)]
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::CopyTextureRegion => "copy_texture_region",
            Self::ResolveSubresource => "resolve_subresource",
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct CopyTraceCount {
    copy_texture_region: u64,
    resolve_subresource: u64,
    last: Option<BlitCopyKind>,
}

#[derive(Debug, Default)]
struct CopyTrace {
    keys: Vec<(usize, CopyTraceCount)>,
    dropped_keys: u64,
    /// The most recent copies, bounded to [`COPY_EVENT_MAX`].
    events: Vec<CopyEvent>,
    /// Copies observed since the process started.
    events_total: u64,
    /// Copies dropped from the bounded event ring.
    dropped_events: u64,
}

static COPY_TRACE: OnceLock<Mutex<CopyTrace>> = OnceLock::new();

fn copy_trace() -> &'static Mutex<CopyTrace> {
    COPY_TRACE.get_or_init(|| Mutex::new(CopyTrace::default()))
}

/// Records one host copy into `texture`.
///
/// Counts only: the key is the texture's object address, which is process-local
/// and names no title asset. The trace is bounded to
/// [`COPY_TRACE_MAX_KEYS`] distinct destinations.
pub(crate) fn note_copy_destination(kind: BlitCopyKind, texture: objc::Id) {
    if texture.is_null() {
        return;
    }
    let key = texture as usize;
    let Ok(mut trace) = copy_trace().lock() else {
        return;
    };
    let entry = match trace.keys.iter_mut().find(|(seen, _)| *seen == key) {
        Some((_, counts)) => counts,
        None => {
            if trace.keys.len() >= COPY_TRACE_MAX_KEYS {
                trace.dropped_keys = trace.dropped_keys.saturating_add(1);
                return;
            }
            trace.keys.push((key, CopyTraceCount::default()));
            &mut trace.keys.last_mut().expect("just pushed").1
        }
    };
    match kind {
        BlitCopyKind::CopyTextureRegion => {
            entry.copy_texture_region = entry.copy_texture_region.saturating_add(1);
        }
        BlitCopyKind::ResolveSubresource => {
            entry.resolve_subresource = entry.resolve_subresource.saturating_add(1);
        }
    }
    entry.last = Some(kind);
}

/// Records one host copy as a `(source, destination)` event for the composition
/// census, in addition to the destination count.
///
/// The events answer "did the title copy the pass target into the presented
/// surface between two presents?" without a CPU readback. Counts only.
pub(crate) fn note_copy_event(kind: BlitCopyKind, source: objc::Id, destination: objc::Id) {
    note_copy_destination(kind, destination);
    if source.is_null() || destination.is_null() {
        return;
    }
    let Ok(mut trace) = copy_trace().lock() else {
        return;
    };
    trace.events_total = trace.events_total.saturating_add(1);
    let event = CopyEvent {
        kind,
        ordinal: trace.events_total,
        source: source as usize,
        destination: destination as usize,
    };
    if trace.events.len() >= COPY_EVENT_MAX {
        trace.events.remove(0);
        trace.dropped_events = trace.dropped_events.saturating_add(1);
    }
    trace.events.push(event);
}

/// Copies observed since the process started (the composition marker).
pub(crate) fn copy_event_total() -> u64 {
    let Ok(trace) = copy_trace().lock() else {
        return 0;
    };
    trace.events_total
}

/// The copy events after `mark`, oldest first (bounded to [`COPY_EVENT_MAX`]).
///
/// A boot that copied more than the ring bound reports the copies it still
/// holds; `copy_event_total() - mark` is the exact count.
pub(crate) fn copy_events_since(mark: u64) -> Vec<CopyEvent> {
    let Ok(trace) = copy_trace().lock() else {
        return Vec::new();
    };
    trace
        .events
        .iter()
        .filter(|event| event.ordinal > mark)
        .copied()
        .collect()
}

/// The most recent host copy kind into `texture`, if any.
pub(crate) fn copy_kind_for(texture: objc::Id) -> Option<BlitCopyKind> {
    if texture.is_null() {
        return None;
    }
    let key = texture as usize;
    let trace = copy_trace().lock().ok()?;
    trace
        .keys
        .iter()
        .find(|(seen, _)| *seen == key)
        .and_then(|(_, counts)| counts.last)
}

/// Total host copies (region and resolve) into `texture`.
pub(crate) fn copy_count_for(texture: objc::Id) -> u64 {
    if texture.is_null() {
        return 0;
    }
    let key = texture as usize;
    let Ok(trace) = copy_trace().lock() else {
        return 0;
    };
    trace
        .keys
        .iter()
        .find(|(seen, _)| *seen == key)
        .map_or(0, |(_, counts)| {
            counts
                .copy_texture_region
                .saturating_add(counts.resolve_subresource)
        })
}

/// `(copy_texture_region, resolve_subresource, dropped_keys)` totals.
#[cfg(test)]
pub(crate) fn copy_trace_totals() -> (u64, u64, u64) {
    let Ok(trace) = copy_trace().lock() else {
        return (0, 0, 0);
    };
    let mut region = 0u64;
    let mut resolve = 0u64;
    for (_, counts) in &trace.keys {
        region = region.saturating_add(counts.copy_texture_region);
        resolve = resolve.saturating_add(counts.resolve_subresource);
    }
    (region, resolve, trace.dropped_keys)
}

/// Clears the bounded copy trace (tests and a fresh session).
#[cfg(test)]
/// Clears the copy trace for an integration test's identity gate.
///
/// Public and hidden so a hardware case starts with no earlier copy; the host
/// never calls it.
#[doc(hidden)]
pub fn reset_copy_trace_for_test() {
    reset_copy_trace();
}

pub(crate) fn reset_copy_trace() {
    if let Ok(mut trace) = copy_trace().lock() {
        *trace = CopyTrace::default();
    }
}

/// `MTLLoadActionLoad`.
const MTL_LOAD_ACTION_LOAD: usize = 1;
/// `MTLStoreActionStoreAndMultisampleResolve`.
const MTL_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE: usize = 3;
/// `MTLTextureType2DMultisample`.
const MTL_TEXTURE_TYPE_2D_MULTISAMPLE: usize = 4;
/// `MTLStorageModePrivate`.
const MTL_STORAGE_MODE_PRIVATE: usize = 2;
/// `MTLTextureUsageShaderRead`.
const MTL_TEXTURE_USAGE_SHADER_READ: usize = 1;
/// `MTLTextureUsageRenderTarget`.
const MTL_TEXTURE_USAGE_RENDER_TARGET: usize = 4;
/// Largest supported level-0 texture edge.
const MAX_TEXTURE_DIMENSION: u32 = 16_384;

/// Apple `MTLOrigin` (`NSUInteger x, y, z`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MTLOrigin {
    x: usize,
    y: usize,
    z: usize,
}

/// One texture and the subresource a copy or resolve addresses.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TextureSubresourceRef {
    /// Registry-held `MTLTexture`.
    pub(crate) texture: objc::Id,
    /// Array slice.
    pub(crate) slice: usize,
    /// Mip level.
    pub(crate) level: usize,
}

/// One explicit texel-box copy between two subresources.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TextureRegion {
    /// Source subresource.
    pub(crate) source: TextureSubresourceRef,
    /// Source box origin in texels.
    pub(crate) source_origin: [usize; 3],
    /// Destination subresource.
    pub(crate) destination: TextureSubresourceRef,
    /// Destination box origin in texels.
    pub(crate) destination_origin: [usize; 3],
    /// Box size in texels; every component nonzero.
    pub(crate) size: [usize; 3],
}

impl TextureRegion {
    /// Validates the box against both live textures.
    pub(crate) fn validate(&self) -> Result<(), MetalError> {
        validate_box("source", self.source, self.source_origin, self.size)?;
        validate_box(
            "destination",
            self.destination,
            self.destination_origin,
            self.size,
        )
    }
}

/// Geometry and subresource counts of one live `MTLTexture`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TextureGeometry {
    width: usize,
    height: usize,
    depth: usize,
    mip_levels: usize,
    slices: usize,
    pixel_format: usize,
    sample_count: usize,
}

fn texture_geometry(texture: objc::Id) -> Result<TextureGeometry, MetalError> {
    if texture.is_null() {
        return Err(MetalError::InvalidArg("texture is nil"));
    }
    // SAFETY: `texture` is a live `MTLTexture` and these accessors only read
    // immutable texture properties.
    let (width, height, depth, mip_levels, slices, pixel_format, sample_count) = unsafe {
        (
            objc::msg_send_usize_0(texture, objc::sel(c"width")),
            objc::msg_send_usize_0(texture, objc::sel(c"height")),
            objc::msg_send_usize_0(texture, objc::sel(c"depth")),
            objc::msg_send_usize_0(texture, objc::sel(c"mipmapLevelCount")),
            objc::msg_send_usize_0(texture, objc::sel(c"arrayLength")),
            objc::msg_send_usize_0(texture, objc::sel(c"pixelFormat")),
            objc::msg_send_usize_0(texture, objc::sel(c"sampleCount")),
        )
    };
    if width == 0 || height == 0 {
        return Err(MetalError::InvalidArg(
            "texture width and height must be nonzero",
        ));
    }
    if mip_levels == 0 || slices == 0 || sample_count == 0 {
        return Err(MetalError::InvalidArg(
            "texture mip, slice and sample counts must be nonzero",
        ));
    }
    Ok(TextureGeometry {
        width,
        height,
        depth: depth.max(1),
        mip_levels,
        slices,
        pixel_format,
        sample_count,
    })
}

/// Level dimensions, halved per mip level and floored at one texel.
fn level_extent(geometry: &TextureGeometry, level: usize) -> [usize; 3] {
    let shift = u32::try_from(level).unwrap_or(u32::MAX);
    let half = |value: usize| value.checked_shr(shift).unwrap_or(0).max(1);
    [
        half(geometry.width),
        half(geometry.height),
        half(geometry.depth),
    ]
}

fn validate_subresource(
    field: &'static str,
    subresource: TextureSubresourceRef,
) -> Result<TextureGeometry, MetalError> {
    let geometry = texture_geometry(subresource.texture)?;
    if subresource.level >= geometry.mip_levels {
        return Err(MetalError::InvalidArg(match field {
            "source" => "source mip level is out of range",
            _ => "destination mip level is out of range",
        }));
    }
    if subresource.slice >= geometry.slices {
        return Err(MetalError::InvalidArg(match field {
            "source" => "source slice is out of range",
            _ => "destination slice is out of range",
        }));
    }
    Ok(geometry)
}

fn validate_box(
    field: &'static str,
    subresource: TextureSubresourceRef,
    origin: [usize; 3],
    size: [usize; 3],
) -> Result<(), MetalError> {
    if size.contains(&0) {
        return Err(MetalError::InvalidArg(
            "copy region width, height and depth must be nonzero",
        ));
    }
    let geometry = validate_subresource(field, subresource)?;
    let extent = level_extent(&geometry, subresource.level);
    for axis in 0..3 {
        let end = origin[axis]
            .checked_add(size[axis])
            .ok_or(MetalError::InvalidArg("copy region box overflows usize"))?;
        if end > extent[axis] {
            return Err(MetalError::InvalidArg(match (field, axis) {
                ("source", 0) => "copy region exceeds the source width",
                ("source", 1) => "copy region exceeds the source height",
                ("source", _) => "copy region exceeds the source depth",
                (_, 0) => "copy region exceeds the destination width",
                (_, 1) => "copy region exceeds the destination height",
                _ => "copy region exceeds the destination depth",
            }));
        }
    }
    Ok(())
}

/// Copies one explicit texel box between two textures on a live blit encoder.
pub(crate) fn copy_texture_region(enc: objc::Id, region: &TextureRegion) -> Result<(), MetalError> {
    if enc.is_null() {
        return Err(MetalError::InternalError("blit encoder is nil".to_string()));
    }
    region.validate()?;
    note_copy_event(
        BlitCopyKind::CopyTextureRegion,
        region.source.texture,
        region.destination.texture,
    );
    // The copy destination joins the present path's object identity census, so
    // a surface, pass target and copy target of one guest texture are proven to
    // be the same `MTLTexture`.
    crate::macos::present::note_copy_destination_object(region.destination.texture);
    let origin = |values: [usize; 3]| MTLOrigin {
        x: values[0],
        y: values[1],
        z: values[2],
    };
    let size = MTLSize {
        width: region.size[0],
        height: region.size[1],
        depth: region.size[2],
    };
    // SAFETY: `enc` is a live blit encoder, both textures are registry-held,
    // and every level/slice/origin/size was checked against live geometry.
    unsafe {
        type Fn = unsafe extern "C" fn(
            objc::Id,
            objc::Sel,
            objc::Id,
            usize,
            usize,
            MTLOrigin,
            MTLSize,
            objc::Id,
            usize,
            usize,
            MTLOrigin,
        );
        let send: Fn = std::mem::transmute(objc::msg_send_entry());
        send(
            enc,
            objc::sel(c"copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:toTexture:destinationSlice:destinationLevel:destinationOrigin:"),
            region.source.texture,
            region.source.slice,
            region.source.level,
            origin(region.source_origin),
            size,
            region.destination.texture,
            region.destination.slice,
            region.destination.level,
            origin(region.destination_origin),
        );
    }
    Ok(())
}

/// One pitched upload-heap to private-texture copy.
#[derive(Debug, Clone, Copy)]
pub(crate) struct BufferTextureCopy {
    /// Registry-held source `MTLBuffer`.
    pub(crate) buffer: objc::Id,
    /// Byte offset of the first source texel.
    pub(crate) source_offset: usize,
    /// Source row pitch in bytes.
    pub(crate) bytes_per_row: usize,
    /// Source slice pitch in bytes; zero for a single-slice copy.
    pub(crate) bytes_per_image: usize,
    /// Destination subresource.
    pub(crate) destination: TextureSubresourceRef,
    /// Destination box origin in texels.
    pub(crate) destination_origin: [usize; 3],
    /// Box size in texels; every component nonzero.
    pub(crate) size: [usize; 3],
}

impl BufferTextureCopy {
    /// Validates the copy against the live destination texture geometry.
    pub(crate) fn validate(&self) -> Result<(), MetalError> {
        if self.buffer.is_null() {
            return Err(MetalError::InvalidArg("copy source buffer is nil"));
        }
        if self.bytes_per_row == 0 {
            return Err(MetalError::InvalidArg(
                "copy source row pitch must be nonzero",
            ));
        }
        if self.size.contains(&0) {
            return Err(MetalError::InvalidArg(
                "copy width, height and depth must be nonzero",
            ));
        }
        let rows = self.size[1];
        let row_bytes = self
            .bytes_per_row
            .checked_mul(rows)
            .ok_or(MetalError::InvalidArg("copy source row pitch overflows"))?;
        if self.size[2] > 1 {
            if self.bytes_per_image == 0 {
                return Err(MetalError::InvalidArg(
                    "copy source image pitch must be nonzero for a volume copy",
                ));
            }
            if self.bytes_per_image < row_bytes {
                return Err(MetalError::InvalidArg(
                    "copy source image pitch is smaller than one image",
                ));
            }
        } else if self.bytes_per_image != 0 && self.bytes_per_image < row_bytes {
            return Err(MetalError::InvalidArg(
                "copy source image pitch is smaller than one image",
            ));
        }
        validate_box(
            "destination",
            self.destination,
            self.destination_origin,
            self.size,
        )
    }
}

/// Copies one pitched buffer image into a texture subresource.
///
/// The row pitch is supplied by the caller and validated against the live
/// destination extent by [`BufferTextureCopy::validate`], so a stride mismatch
/// is an explicit error before any encoder call.
pub(crate) fn copy_buffer_to_texture(
    enc: objc::Id,
    copy: &BufferTextureCopy,
) -> Result<(), MetalError> {
    if enc.is_null() {
        return Err(MetalError::InternalError("blit encoder is nil".to_string()));
    }
    copy.validate()?;
    crate::macos::present::note_copy_destination_object(copy.destination.texture);
    let origin = MTLOrigin {
        x: copy.destination_origin[0],
        y: copy.destination_origin[1],
        z: copy.destination_origin[2],
    };
    let size = MTLSize {
        width: copy.size[0],
        height: copy.size[1],
        depth: copy.size[2],
    };
    // SAFETY: `enc` is a live blit encoder, the buffer is registry-held for the
    // synchronous submission, the texture is registry-held, and every
    // level/slice/origin/size/pitch was checked before the selector is sent.
    unsafe {
        type Fn = unsafe extern "C" fn(
            objc::Id,
            objc::Sel,
            objc::Id,
            usize,
            usize,
            usize,
            MTLSize,
            objc::Id,
            usize,
            usize,
            MTLOrigin,
        );
        let send: Fn = std::mem::transmute(objc::msg_send_entry());
        send(
            enc,
            objc::sel(c"copyFromBuffer:sourceOffset:sourceBytesPerRow:sourceBytesPerImage:sourceSize:toTexture:destinationSlice:destinationLevel:destinationOrigin:"),
            copy.buffer,
            copy.source_offset,
            copy.bytes_per_row,
            copy.bytes_per_image,
            size,
            copy.destination.texture,
            copy.destination.slice,
            copy.destination.level,
            origin,
        );
    }
    Ok(())
}

/// Exact row layout of one texel box in a texture's storage format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RegionLayout {
    /// Exact bytes one copied row occupies, without any pitch padding.
    pub(crate) row_bytes: usize,
    /// Byte alignment one row pitch and source offset must respect: one texel
    /// for an uncompressed format, one 4x4 block for a BC format.
    pub(crate) alignment: usize,
}

/// Exact row layout of `size` texels starting at `origin` in `format`.
///
/// A depth/stencil format has no CPU texel layout here and is
/// [`MetalError::NotSupported`]. A block-compressed box must cover whole 4x4
/// blocks in X and Y: Metal refuses a partially covered block, so the origin
/// and extent are checked before any encoder call.
pub(crate) fn region_layout(
    format: TextureFormat,
    origin: [usize; 3],
    size: [usize; 3],
) -> Result<RegionLayout, MetalError> {
    if size.contains(&0) {
        return Err(MetalError::InvalidArg(
            "texture region width, height and depth must be nonzero",
        ));
    }
    if format.is_depth_stencil() {
        return Err(MetalError::NotSupported(
            "a depth or stencil texture has no CPU texel byte layout",
        ));
    }
    if let Some(bytes_per_pixel) = format.bytes_per_pixel() {
        let alignment = bytes_per_pixel as usize;
        let row_bytes = size[0]
            .checked_mul(alignment)
            .ok_or(MetalError::InvalidArg("texture row size overflows usize"))?;
        return Ok(RegionLayout {
            row_bytes,
            alignment,
        });
    }
    let block_bytes = format.block_bytes().ok_or(MetalError::NotSupported(
        "texture format has no texel byte layout",
    ))? as usize;
    for axis in 0..2 {
        if !origin[axis].is_multiple_of(4) || !size[axis].is_multiple_of(4) {
            return Err(MetalError::InvalidArg(
                "a block-compressed region must cover whole 4x4 blocks",
            ));
        }
    }
    let row_bytes = (size[0] / 4)
        .checked_mul(block_bytes)
        .ok_or(MetalError::InvalidArg("texture row size overflows usize"))?;
    Ok(RegionLayout {
        row_bytes,
        alignment: block_bytes,
    })
}

/// Validates one CPU byte range against the destination box it uploads.
///
/// Returns the exact row size. The pitch must be at least one exact row,
/// aligned to one texel (or one BC block), and `len` must cover the pitched
/// rows plus the exact bytes of the final row. `size[2]` must be one: the seam
/// copies one destination depth slice per call, so a deeper box is a named
/// error rather than a silently truncated copy.
fn upload_layout(
    format: TextureFormat,
    origin: [usize; 3],
    size: [usize; 3],
    bytes_per_row: usize,
    len: usize,
) -> Result<usize, MetalError> {
    if size[2] != 1 {
        return Err(MetalError::InvalidArg(
            "a CPU upload covers exactly one destination depth slice",
        ));
    }
    let layout = region_layout(format, origin, size)?;
    if bytes_per_row == 0 {
        return Err(MetalError::InvalidArg(
            "texture upload row pitch must be nonzero",
        ));
    }
    if bytes_per_row < layout.row_bytes {
        return Err(MetalError::InvalidArg(
            "texture upload row pitch is smaller than one exact row",
        ));
    }
    if !bytes_per_row.is_multiple_of(layout.alignment) {
        return Err(MetalError::InvalidArg(
            "texture upload row pitch is not aligned to one texel or block",
        ));
    }
    // A block-compressed copy has one buffer row per 4x4 block row, so an
    // 8-texel-tall BC box is two buffer rows, not eight.
    let rows = if format.is_block_compressed() {
        size[1] / 4
    } else {
        size[1]
    };
    let needed = bytes_per_row
        .checked_mul(rows - 1)
        .and_then(|pitched_rows| pitched_rows.checked_add(layout.row_bytes))
        .ok_or(MetalError::InvalidArg(
            "texture upload byte range overflows",
        ))?;
    if len < needed {
        return Err(MetalError::InvalidArg(
            "the CPU byte range is smaller than the pitched upload box",
        ));
    }
    Ok(layout.row_bytes)
}

/// Uploads a host byte range into one texture subresource (ADR-069).
///
/// The bytes are staged into a shared `MTLBuffer` and encoded with the same
/// `copyFromBuffer:...toTexture:...` selector as [`copy_buffer_to_texture`];
/// the caller owns the command buffer and must commit and complete it before
/// the texture is read. `bytes` is host memory: this function never
/// dereferences a guest address, so an xmem-backed texture must first copy or
/// otherwise resolve its guest range to host bytes.
///
/// The live texture's pixel format decides the exact row size, so a format
/// without a CPU texel layout (depth/stencil) is [`MetalError::NotSupported`].
/// An out-of-range subresource or box, a short pitch or a short byte range is
/// a named [`MetalError`], never a silent no-op.
pub(crate) fn upload_texture_bytes(
    enc: objc::Id,
    texture: objc::Id,
    subresource: TextureSubresourceRef,
    bytes: &[u8],
    bytes_per_row: usize,
    origin: [usize; 3],
    size: [usize; 3],
) -> Result<(), MetalError> {
    if enc.is_null() {
        return Err(MetalError::InternalError("blit encoder is nil".to_string()));
    }
    if bytes.is_empty() {
        return Err(MetalError::InvalidArg("texture upload byte range is empty"));
    }
    let geometry = validate_subresource("destination", subresource)?;
    validate_box("destination", subresource, origin, size)?;
    let format = TextureFormat::from_mtl_pixel_format(geometry.pixel_format).ok_or(
        MetalError::NotSupported("texture pixel format has no CPU upload layout"),
    )?;
    upload_layout(format, origin, size, bytes_per_row, bytes.len())?;

    // Stage into a shared buffer so the GPU reads host bytes without a
    // second copy on the guest side. The blit encoder references the buffer
    // until the command buffer completes, so releasing our +1 here is safe.
    // SAFETY: `texture` is live; `device` is its MTLDevice property.
    let device = unsafe { objc::msg_send_id_0(texture, objc::sel(c"device")) };
    if device.is_null() {
        return Err(MetalError::InternalError(
            "MTLTexture.device is nil".to_string(),
        ));
    }
    // SAFETY: `device` is live, `bytes.len()` is nonzero, and storage mode `0`
    // is `MTLResourceStorageModeShared`; the result is retained (+1).
    let buffer =
        ObjcObject::from_retained(unsafe { objc::msg_send_new_buffer(device, bytes.len(), 0) })
            .ok_or_else(|| {
                MetalError::InternalError("texture upload staging buffer is null".to_string())
            })?;
    // SAFETY: a shared buffer exposes writable `contents` for its length.
    let contents = unsafe { objc::msg_send_ptr_0(buffer.as_raw(), objc::sel(c"contents")) };
    if contents.is_null() {
        return Err(MetalError::InternalError(
            "texture upload staging buffer has no CPU-visible contents".to_string(),
        ));
    }
    // SAFETY: `bytes` is valid for `bytes.len()` reads and `contents` is
    // writable for the same length; the ranges do not overlap.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), contents.cast::<u8>(), bytes.len());
    }

    copy_buffer_to_texture(
        enc,
        &BufferTextureCopy {
            buffer: buffer.as_raw(),
            source_offset: 0,
            bytes_per_row,
            bytes_per_image: 0,
            destination: subresource,
            destination_origin: origin,
            size,
        },
    )
}

/// Validates a multisample resolve against both live textures.
pub(crate) fn validate_resolve(
    source: TextureSubresourceRef,
    destination: TextureSubresourceRef,
) -> Result<(), MetalError> {
    let src = validate_subresource("source", source)?;
    let dst = validate_subresource("destination", destination)?;
    if src.sample_count <= 1 {
        return Err(MetalError::InvalidArg(
            "resolve source must be a multisample texture",
        ));
    }
    if dst.sample_count != 1 {
        return Err(MetalError::InvalidArg(
            "resolve destination must be a single-sample texture",
        ));
    }
    if src.pixel_format != dst.pixel_format {
        return Err(MetalError::InvalidArg(
            "resolve source and destination pixel formats must match",
        ));
    }
    if level_extent(&src, source.level) != level_extent(&dst, destination.level) {
        return Err(MetalError::InvalidArg(
            "resolve source and destination dimensions must match",
        ));
    }
    Ok(())
}

/// Resolves one multisample subresource into a single-sample subresource.
///
/// `command_buffer` is the caller's uncommitted `MTLCommandBuffer`; no encoder
/// may be open when this is called. The resolve is encoded as an empty render
/// pass with a `StoreAndMultisampleResolve` colour attachment.
pub(crate) fn encode_resolve(
    command_buffer: objc::Id,
    source: TextureSubresourceRef,
    destination: TextureSubresourceRef,
) -> Result<(), MetalError> {
    if command_buffer.is_null() {
        return Err(MetalError::InvalidArg("command buffer is nil"));
    }
    validate_resolve(source, destination)?;
    note_copy_event(
        BlitCopyKind::ResolveSubresource,
        source.texture,
        destination.texture,
    );
    crate::macos::present::note_copy_destination_object(destination.texture);

    let _pool = AutoreleasePool::new();
    let cls = objc::class(c"MTLRenderPassDescriptor");
    if cls.is_null() {
        return Err(MetalError::InternalError(
            "MTLRenderPassDescriptor class unavailable".to_string(),
        ));
    }
    // SAFETY: `cls` is the documented class factory and the descriptor is
    // autoreleased into the pool above.
    let descriptor = unsafe { objc::msg_send_id_0(cls, objc::sel(c"renderPassDescriptor")) };
    if descriptor.is_null() {
        return Err(MetalError::InternalError(
            "MTLRenderPassDescriptor creation returned null".to_string(),
        ));
    }
    // SAFETY: `descriptor` is a live render pass descriptor.
    let attachments = unsafe { objc::msg_send_id_0(descriptor, objc::sel(c"colorAttachments")) };
    if attachments.is_null() {
        return Err(MetalError::InternalError(
            "MTLRenderPassDescriptor.colorAttachments is nil".to_string(),
        ));
    }
    // SAFETY: index 0 is below the declared 1..=8 colour attachment limit.
    let attachment =
        unsafe { objc::msg_send_id_usize(attachments, objc::sel(c"objectAtIndexedSubscript:"), 0) };
    if attachment.is_null() {
        return Err(MetalError::InternalError(
            "colour attachment descriptor is nil".to_string(),
        ));
    }
    // SAFETY: both textures are registry-held and validated; the values are
    // documented `MTLLoadAction`/`MTLStoreAction` encodings and subresource
    // indices.
    unsafe {
        objc::msg_send_void_1(attachment, objc::sel(c"setTexture:"), source.texture);
        objc::msg_send_void_1(
            attachment,
            objc::sel(c"setResolveTexture:"),
            destination.texture,
        );
        objc::msg_send_void_usize(
            attachment,
            objc::sel(c"setLoadAction:"),
            MTL_LOAD_ACTION_LOAD,
        );
        objc::msg_send_void_usize(
            attachment,
            objc::sel(c"setStoreAction:"),
            MTL_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE,
        );
        objc::msg_send_void_usize(attachment, objc::sel(c"setLevel:"), source.level);
        objc::msg_send_void_usize(attachment, objc::sel(c"setSlice:"), source.slice);
        objc::msg_send_void_usize(
            attachment,
            objc::sel(c"setResolveLevel:"),
            destination.level,
        );
        objc::msg_send_void_usize(
            attachment,
            objc::sel(c"setResolveSlice:"),
            destination.slice,
        );
    }

    // SAFETY: `command_buffer` is live and uncommitted with no open encoder;
    // `descriptor` is live for this pool.
    let encoder = unsafe {
        objc::msg_send_id_1(
            command_buffer,
            objc::sel(c"renderCommandEncoderWithDescriptor:"),
            descriptor,
        )
    };
    if encoder.is_null() {
        return Err(MetalError::InternalError(
            "MTLCommandBuffer.renderCommandEncoderWithDescriptor returned null".to_string(),
        ));
    }
    // SAFETY: `encoder` is a live render encoder that recorded only the resolve
    // store action.
    unsafe { objc::msg_send_void_0(encoder, objc::sel(c"endEncoding")) };
    Ok(())
}

/// Creates a private multisample colour target for resolve proofs.
///
/// Metal resolves multisample content through a render-pass store action, so
/// producing a multisample source needs a texture type the single-sample
/// [`DirectMetalTransport::create_render_target_2d`] cannot create. This helper
/// keeps that creation in the blit module and out of production paths.
pub fn create_multisample_render_target(
    transport: &DirectMetalTransport,
    width: u32,
    height: u32,
    format: PixelFormat,
    sample_count: usize,
) -> Result<RenderTarget, MetalError> {
    if width == 0 || height == 0 || width > MAX_TEXTURE_DIMENSION || height > MAX_TEXTURE_DIMENSION
    {
        return Err(MetalError::InvalidArg(
            "multisample target dimensions are zero or oversized",
        ));
    }
    if !format.is_color() {
        return Err(MetalError::InvalidArg(
            "multisample target must use a colour pixel format",
        ));
    }
    if !matches!(sample_count, 2 | 4 | 8) {
        return Err(MetalError::InvalidArg(
            "multisample target sample count must be 2, 4 or 8",
        ));
    }

    let _pool = AutoreleasePool::new();
    let cls = objc::class(c"MTLTextureDescriptor");
    if cls.is_null() {
        return Err(MetalError::InternalError(
            "MTLTextureDescriptor class unavailable".to_string(),
        ));
    }
    // SAFETY: `cls` is the documented class; the selector takes documented
    // `MTLPixelFormat`, `NSUInteger` and `BOOL` arguments.
    let described = unsafe {
        type Fn = unsafe extern "C" fn(objc::Id, objc::Sel, usize, usize, usize, u8) -> objc::Id;
        let send: Fn = std::mem::transmute(objc::msg_send_entry());
        send(
            cls,
            objc::sel(c"texture2DDescriptorWithPixelFormat:width:height:mipmapped:"),
            format.mtl_pixel_format(),
            width as usize,
            height as usize,
            0,
        )
    };
    // The class factory returns an autoreleased descriptor; it is owned by the
    // pool above, so it must not be adopted as a retained object (doing so
    // over-releases it when the pool drains and crashes).
    if described.is_null() {
        return Err(MetalError::InternalError(
            "MTLTextureDescriptor creation returned null".to_string(),
        ));
    }
    let descriptor = described;
    // SAFETY: `descriptor` is a live texture descriptor and each value is a
    // documented `MTLTextureType`/sample count/storage/usage encoding.
    unsafe {
        objc::msg_send_void_usize(
            descriptor,
            objc::sel(c"setTextureType:"),
            MTL_TEXTURE_TYPE_2D_MULTISAMPLE,
        );
        objc::msg_send_void_usize(descriptor, objc::sel(c"setSampleCount:"), sample_count);
        objc::msg_send_void_usize(
            descriptor,
            objc::sel(c"setStorageMode:"),
            MTL_STORAGE_MODE_PRIVATE,
        );
        objc::msg_send_void_usize(
            descriptor,
            objc::sel(c"setUsage:"),
            MTL_TEXTURE_USAGE_SHADER_READ | MTL_TEXTURE_USAGE_RENDER_TARGET,
        );
    }

    // SAFETY: `transport` owns a valid `MTLDevice` and `descriptor` is a live
    // descriptor; the returned texture is retained (+1).
    let texture = unsafe {
        objc::msg_send_id_1(
            transport.device_raw(),
            objc::sel(c"newTextureWithDescriptor:"),
            descriptor,
        )
    };
    let texture = ObjcObject::from_retained(texture).ok_or_else(|| {
        MetalError::InternalError("MTLDevice.newTextureWithDescriptor returned null".to_string())
    })?;
    RenderTarget::from_objc(texture)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::macos::registry::TextureFormat;

    /// Exact rows, padded pitches, block layouts and every rejection the seam
    /// makes before an encoder selector exists.
    #[test]
    fn upload_layout_accepts_padded_pitches_and_rejects_short_ranges() {
        let rgba8 = TextureFormat::Rgba8Unorm;
        // Width 6 is 24 exact bytes; pitch 32 is legal padding.
        assert_eq!(
            upload_layout(rgba8, [0, 0, 0], [6, 5, 1], 32, 32 * 4 + 24)
                .expect("a padded pitch with a full final row"),
            24
        );
        assert!(upload_layout(rgba8, [0, 0, 0], [6, 5, 1], 32, 32 * 4 + 23).is_err());
        // A pitch below one exact row, misaligned, or zero is named.
        assert!(upload_layout(rgba8, [0, 0, 0], [6, 5, 1], 20, 4096).is_err());
        assert!(upload_layout(rgba8, [0, 0, 0], [6, 5, 1], 30, 4096).is_err());
        assert!(upload_layout(rgba8, [0, 0, 0], [6, 5, 1], 0, 4096).is_err());
        // One call copies one destination depth slice.
        assert!(upload_layout(rgba8, [0, 0, 0], [6, 5, 2], 32, 1 << 20).is_err());
    }

    #[test]
    fn upload_layout_handles_rgba16f_and_block_compressed_rows() {
        let rgba16f = TextureFormat::Rgba16Float;
        // 5 texels * 8 bytes = 40 exact bytes; 48 is a legal pitch.
        assert_eq!(
            upload_layout(rgba16f, [0, 0, 0], [5, 3, 1], 48, 48 * 2 + 40)
                .expect("an 8-byte texel pitch"),
            40
        );
        // 44 is not a multiple of the 8-byte texel.
        assert!(upload_layout(rgba16f, [0, 0, 0], [5, 3, 1], 44, 4096).is_err());

        let bc1 = TextureFormat::Bc1Rgba;
        // 8x8 is 2x2 blocks: 16 bytes per block row, two block rows of data.
        assert_eq!(
            upload_layout(bc1, [0, 0, 0], [8, 8, 1], 16, 16 * 1 + 16)
                .expect("a block-aligned BC1 box"),
            16
        );
        // A 6-wide or 6-tall box does not cover whole blocks.
        assert!(upload_layout(bc1, [0, 0, 0], [6, 8, 1], 16, 4096).is_err());
        assert!(upload_layout(bc1, [2, 0, 0], [4, 4, 1], 8, 8).is_err());
        assert!(upload_layout(bc1, [4, 0, 0], [4, 4, 1], 8, 8).is_ok());

        let bc3 = TextureFormat::Bc3Rgba;
        // 16 bytes per block: an 8-wide row is 32 bytes, one block row.
        assert_eq!(
            upload_layout(bc3, [0, 0, 0], [8, 4, 1], 32, 32).expect("a BC3 block row"),
            32
        );

        // A depth format has no CPU texel layout at all.
        assert!(matches!(
            upload_layout(TextureFormat::Depth32Float, [0, 0, 0], [4, 4, 1], 16, 64),
            Err(MetalError::NotSupported(_))
        ));
    }

    #[test]
    fn upload_texture_bytes_rejects_nil_resources_and_empty_bytes() {
        let subresource = TextureSubresourceRef {
            texture: std::ptr::null_mut(),
            slice: 0,
            level: 0,
        };
        assert!(matches!(
            upload_texture_bytes(
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                subresource,
                &[1, 2, 3, 4],
                4,
                [0; 3],
                [1, 1, 1],
            ),
            Err(MetalError::InternalError(_))
        ));
        assert!(matches!(
            upload_texture_bytes(
                0x10 as objc::Id,
                std::ptr::null_mut(),
                subresource,
                &[],
                4,
                [0; 3],
                [1, 1, 1],
            ),
            Err(MetalError::InvalidArg("texture upload byte range is empty"))
        ));
        assert!(matches!(
            upload_texture_bytes(
                0x10 as objc::Id,
                std::ptr::null_mut(),
                subresource,
                &[1, 2, 3, 4],
                4,
                [0; 3],
                [1, 1, 1],
            ),
            Err(MetalError::InvalidArg("texture is nil"))
        ));
    }

    #[test]
    fn macos_blit_level_extent_halves_and_floors_at_one() {
        let geometry = TextureGeometry {
            width: 64,
            height: 64,
            depth: 1,
            mip_levels: 7,
            slices: 1,
            pixel_format: 70,
            sample_count: 1,
        };
        assert_eq!(level_extent(&geometry, 0), [64, 64, 1]);
        assert_eq!(level_extent(&geometry, 1), [32, 32, 1]);
        assert_eq!(level_extent(&geometry, 6), [1, 1, 1]);
        assert_eq!(level_extent(&geometry, 9), [1, 1, 1]);
    }

    #[test]
    fn macos_blit_rejects_a_nil_texture_before_any_selector() {
        let subresource = TextureSubresourceRef {
            texture: std::ptr::null_mut(),
            slice: 0,
            level: 0,
        };
        assert!(matches!(
            copy_texture_region(
                std::ptr::null_mut(),
                &TextureRegion {
                    source: subresource,
                    source_origin: [0; 3],
                    destination: subresource,
                    destination_origin: [0; 3],
                    size: [1; 3],
                },
            ),
            Err(MetalError::InternalError(_))
        ));
        assert!(matches!(
            validate_resolve(subresource, subresource),
            Err(MetalError::InvalidArg("texture is nil"))
        ));
    }

    #[test]
    fn the_copy_trace_counts_by_kind_and_is_bounded() {
        reset_copy_trace();
        let first = 0x1000 as objc::Id;
        let second = 0x2000 as objc::Id;
        note_copy_destination(BlitCopyKind::CopyTextureRegion, first);
        note_copy_destination(BlitCopyKind::CopyTextureRegion, first);
        note_copy_destination(BlitCopyKind::ResolveSubresource, second);
        assert_eq!(copy_kind_for(first), Some(BlitCopyKind::CopyTextureRegion));
        assert_eq!(
            copy_kind_for(second),
            Some(BlitCopyKind::ResolveSubresource)
        );
        assert_eq!(
            BlitCopyKind::CopyTextureRegion.as_str(),
            "copy_texture_region"
        );
        assert_eq!(copy_trace_totals(), (2, 1, 0));

        reset_copy_trace();
        for index in 0..(COPY_TRACE_MAX_KEYS + 3) {
            note_copy_destination(
                BlitCopyKind::CopyTextureRegion,
                (0x3000 + index) as objc::Id,
            );
        }
        let (region, resolve, dropped) = copy_trace_totals();
        assert_eq!(region, COPY_TRACE_MAX_KEYS as u64);
        assert_eq!(resolve, 0);
        assert_eq!(dropped, 3);
    }

    #[test]
    fn copy_events_name_source_and_destination_and_are_bounded() {
        reset_copy_trace();
        assert_eq!(copy_event_total(), 0);
        let source = 0x4000 as objc::Id;
        let destination = 0x5000 as objc::Id;
        note_copy_event(BlitCopyKind::CopyTextureRegion, source, destination);
        note_copy_event(BlitCopyKind::ResolveSubresource, source, destination);
        assert_eq!(copy_event_total(), 2);
        let events = copy_events_since(0);
        assert_eq!(events.len(), 2);
        assert_eq!(events[0].source, 0x4000);
        assert_eq!(events[0].destination, 0x5000);
        assert_eq!(events[1].kind, BlitCopyKind::ResolveSubresource);
        // A marker at the second event sees only later copies.
        assert!(copy_events_since(2).is_empty());
        // The ring keeps the newest COPY_EVENT_MAX events and counts drops.
        reset_copy_trace();
        for index in 0..(COPY_EVENT_MAX + 4) {
            note_copy_event(
                BlitCopyKind::CopyTextureRegion,
                (0x6000 + index) as objc::Id,
                destination,
            );
        }
        let events = copy_events_since(0);
        assert_eq!(events.len(), COPY_EVENT_MAX);
        assert_eq!(events[0].ordinal, 5);
        assert_eq!(copy_event_total(), (COPY_EVENT_MAX + 4) as u64);
        reset_copy_trace();
    }
}
