//! GPU-driven indirect command encoding (ADR-015).
//!
//! This module owns Metal encoding of indirect draws (`drawIndirect`,
//! `drawIndexedIndirect`) and indirect mesh/compute dispatch
//! (`drawMeshThreadgroupsWithIndirectBuffer`,
//! `dispatchThreadgroupsWithIndirectBuffer`) including the optional count
//! buffer. Argument buffers stay GPU-resident: no CPU readback.
//!
//! # Argument layout
//!
//! Metal's indirect argument structs are the ABI the GPU reads, so the wire
//! strides are Metal's, not D3D12's:
//!
//! ```text
//! MTLDrawPrimitivesIndirectArguments          16 bytes
//!   vertexCount:u32, instanceCount:u32, vertexStart:u32, baseInstance:u32
//! MTLDrawIndexedPrimitivesIndirectArguments   20 bytes
//!   indexCount, instanceCount, indexStart, baseVertex:i32, baseInstance
//! MTLDispatchThreadgroupsIndirectArguments    12 bytes
//!   threadgroupsPerGrid:u32[3]
//! ```
//!
//! The indexed record carries a fifth `baseInstance` word that D3D12's
//! `D3D12_DRAW_INDEXED_ARGUMENTS` does not have; a producer that writes only
//! the D3D12 prefix must leave the following word zero.
//!
//! # Count buffer
//!
//! D3D12 clamps the executed commands to `min(MaxCommandCount, count value)`.
//! Metal's legacy indirect draw/dispatch selectors have no count-buffer
//! operand (`drawCount:stride:` and friends are not in
//! `MTLRenderCommandEncoder.h`), and reading the count on the CPU would break
//! the no-readback rule. [`IndirectArguments::count`] is therefore resolved and
//! validated by the caller, then refused with [`MetalError::NotSupported`]
//! before any encoder call. Without a count buffer the executor issues one
//! GPU-read indirect call per argument record, which is exactly D3D12's
//! `MaxCommandCount` semantics.

use crate::macos::objc::{self, MTLSize};
use crate::macos::render::{IndexType, PrimitiveType};
use crate::transport::MetalError;
use crate::wire_v3::MAX_INDIRECT_COMMANDS_V3;

/// Bytes of one `MTLDrawPrimitivesIndirectArguments` record.
pub(crate) const DRAW_ARGUMENT_STRIDE: u64 = 16;
/// Bytes of one `MTLDrawIndexedPrimitivesIndirectArguments` record.
pub(crate) const DRAW_INDEXED_ARGUMENT_STRIDE: u64 = 20;
/// Bytes of one `MTLDispatchThreadgroupsIndirectArguments` record.
pub(crate) const DISPATCH_ARGUMENT_STRIDE: u64 = 12;

/// One GPU-resident indirect argument range.
#[derive(Debug, Clone, Copy)]
pub(crate) struct IndirectArguments {
    /// Argument `MTLBuffer` resolved from the live registry.
    pub(crate) argument_buffer: objc::Id,
    /// Byte offset of the first record; 4-byte aligned.
    pub(crate) argument_offset: usize,
    /// Records to execute; nonzero and at most `MAX_INDIRECT_COMMANDS_V3`.
    pub(crate) max_count: u32,
    /// Optional GPU count buffer; unsupported by Metal's legacy selectors.
    pub(crate) count: Option<IndirectCount>,
}

/// One GPU-resident count-buffer reference.
#[derive(Debug, Clone, Copy)]
pub(crate) struct IndirectCount {
    /// Count `MTLBuffer` resolved from the live registry.
    pub(crate) buffer: objc::Id,
    /// Byte offset of the 32-bit count; 4-byte aligned.
    pub(crate) offset: usize,
}

/// Validates one indirect range before any encoder is touched.
///
/// The caller resolves the argument and count buffers from the live registry
/// first, so an unknown handle is reported as `UnknownHandle` before this
/// function runs. A present count buffer is refused here because no Metal
/// legacy indirect selector can consume it without a CPU readback.
pub(crate) fn validate(arguments: &IndirectArguments) -> Result<(), MetalError> {
    if arguments.argument_buffer.is_null() {
        return Err(MetalError::InvalidArg("indirect argument buffer is nil"));
    }
    if !arguments.argument_offset.is_multiple_of(4) {
        return Err(MetalError::InvalidArg(
            "indirect argument offset must be 4-byte aligned",
        ));
    }
    if arguments.max_count == 0 {
        return Err(MetalError::InvalidArg(
            "indirect max command count must be nonzero",
        ));
    }
    if arguments.max_count > MAX_INDIRECT_COMMANDS_V3 {
        return Err(MetalError::InvalidArg(
            "indirect max command count exceeds the v3 limit",
        ));
    }
    if let Some(count) = arguments.count {
        if count.buffer.is_null() {
            return Err(MetalError::InvalidArg("indirect count buffer is nil"));
        }
        if !count.offset.is_multiple_of(4) {
            return Err(MetalError::InvalidArg(
                "indirect count offset must be 4-byte aligned",
            ));
        }
        return Err(MetalError::NotSupported(
            "Metal's legacy indirect selectors have no count-buffer operand \
             (drawPrimitives:indirectBuffer:indirectBufferOffset:drawCount:stride: \
             does not exist in MTLRenderCommandEncoder.h); ExecuteIndirect count \
             clamping needs an MTLIndirectCommandBuffer execution-range path",
        ));
    }
    Ok(())
}

/// Encodes `max_count` non-indexed indirect draws into `enc`.
///
/// `enc` is a live `MTLRenderCommandEncoder`; the primitive topology and the
/// bound graphics pipeline/vertex buffers are already set by the caller.
pub(crate) fn encode_draw(
    enc: objc::Id,
    primitive: PrimitiveType,
    arguments: &IndirectArguments,
) -> Result<(), MetalError> {
    validate(arguments)?;
    if enc.is_null() {
        return Err(MetalError::InternalError(
            "render encoder is nil".to_string(),
        ));
    }
    for offset in record_offsets(arguments, DRAW_ARGUMENT_STRIDE)? {
        // SAFETY: `enc` is a live render encoder, `argument_buffer` is a
        // registry-held buffer, and `offset` was bounds-checked by the caller
        // and advanced within `max_count * stride`.
        unsafe {
            type Fn = unsafe extern "C" fn(objc::Id, objc::Sel, usize, objc::Id, usize);
            let send: Fn = std::mem::transmute(objc::msg_send_entry());
            send(
                enc,
                objc::sel(c"drawPrimitives:indirectBuffer:indirectBufferOffset:"),
                primitive_code(primitive),
                arguments.argument_buffer,
                offset,
            );
        }
    }
    Ok(())
}

/// Encodes `max_count` indexed indirect draws into `enc`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_draw_indexed(
    enc: objc::Id,
    primitive: PrimitiveType,
    index_type: IndexType,
    index_buffer: objc::Id,
    index_offset: usize,
    arguments: &IndirectArguments,
) -> Result<(), MetalError> {
    validate(arguments)?;
    if enc.is_null() {
        return Err(MetalError::InternalError(
            "render encoder is nil".to_string(),
        ));
    }
    if index_buffer.is_null() {
        return Err(MetalError::InvalidArg("indirect index buffer is nil"));
    }
    for offset in record_offsets(arguments, DRAW_INDEXED_ARGUMENT_STRIDE)? {
        // SAFETY: `enc` is a live render encoder, both buffers are
        // registry-held, and every offset was validated.
        unsafe {
            type Fn = unsafe extern "C" fn(
                objc::Id,
                objc::Sel,
                usize,
                usize,
                objc::Id,
                usize,
                objc::Id,
                usize,
            );
            let send: Fn = std::mem::transmute(objc::msg_send_entry());
            send(
                enc,
                objc::sel(
                    c"drawIndexedPrimitives:indexType:indexBuffer:indexBufferOffset:indirectBuffer:indirectBufferOffset:",
                ),
                primitive_code(primitive),
                index_type_code(index_type),
                index_buffer,
                index_offset,
                arguments.argument_buffer,
                offset,
            );
        }
    }
    Ok(())
}

/// Encodes `max_count` indirect compute dispatches into `enc`.
pub(crate) fn encode_dispatch_threadgroups(
    enc: objc::Id,
    threads_per_threadgroup: MTLSize,
    arguments: &IndirectArguments,
) -> Result<(), MetalError> {
    validate(arguments)?;
    if enc.is_null() {
        return Err(MetalError::InternalError(
            "compute encoder is nil".to_string(),
        ));
    }
    if threads_per_threadgroup.width == 0
        || threads_per_threadgroup.height == 0
        || threads_per_threadgroup.depth == 0
    {
        return Err(MetalError::InvalidArg(
            "indirect dispatch threadgroup size must be nonzero",
        ));
    }
    for offset in record_offsets(arguments, DISPATCH_ARGUMENT_STRIDE)? {
        // SAFETY: `enc` is a live compute encoder, the buffer is registry-held
        // and `offset` names a complete 12-byte threadgroup record.
        unsafe {
            type Fn = unsafe extern "C" fn(objc::Id, objc::Sel, objc::Id, usize, MTLSize);
            let send: Fn = std::mem::transmute(objc::msg_send_entry());
            send(
                enc,
                objc::sel(
                    c"dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:",
                ),
                arguments.argument_buffer,
                offset,
                threads_per_threadgroup,
            );
        }
    }
    Ok(())
}

/// Encodes `max_count` indirect mesh-shader dispatches into `enc`.
pub(crate) fn encode_dispatch_mesh(
    enc: objc::Id,
    threads_per_object_threadgroup: MTLSize,
    threads_per_mesh_threadgroup: MTLSize,
    arguments: &IndirectArguments,
) -> Result<(), MetalError> {
    validate(arguments)?;
    if enc.is_null() {
        return Err(MetalError::InternalError(
            "render encoder is nil".to_string(),
        ));
    }
    for offset in record_offsets(arguments, DISPATCH_ARGUMENT_STRIDE)? {
        // SAFETY: `enc` is a live render encoder with the mesh pipeline set;
        // the buffer is registry-held and every offset is a full record.
        unsafe {
            type Fn = unsafe extern "C" fn(objc::Id, objc::Sel, objc::Id, usize, MTLSize, MTLSize);
            let send: Fn = std::mem::transmute(objc::msg_send_entry());
            send(
                enc,
                objc::sel(
                    c"drawMeshThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerObjectThreadgroup:threadsPerMeshThreadgroup:",
                ),
                arguments.argument_buffer,
                offset,
                threads_per_object_threadgroup,
                threads_per_mesh_threadgroup,
            );
        }
    }
    Ok(())
}

/// Bytes of one rewritten `MTLDrawIndexedPrimitivesIndirectArguments` record.
///
/// The pre-pass turns one 16-byte `MTLDrawPrimitivesIndirectArguments` into one
/// 20-byte indexed record, so this is Metal's indexed stride unchanged.
pub(crate) const RECT_LIST_ARGUMENT_STRIDE: u64 = DRAW_INDEXED_ARGUMENT_STRIDE;

/// Widest rectangle list the pre-pass rewrites in one draw.
///
/// The synthesized id buffer is universal (its ids do not depend on the guest's
/// `vertexStart`, which the rewritten record carries as `baseVertex`), so one
/// device-cached buffer serves every indirect rect list. Its capacity bounds
/// the records the pre-pass accepts; a wider record is refused by name on the
/// GPU instead of reading past the buffer.
pub(crate) const MAX_INDIRECT_RECTS: u32 = 16_384;

/// Triangle indices that buffer holds (`6` per rectangle).
pub(crate) const RECT_LIST_INDEX_CAPACITY: usize = MAX_INDIRECT_RECTS as usize * 6;

/// Bytes of the synthesized rect-list index buffer.
pub(crate) const RECT_LIST_INDEX_BYTES: usize = RECT_LIST_INDEX_CAPACITY * 4;

/// Entry point of the ADR-210 argument rewrite kernel.
pub(crate) const RECT_LIST_REWRITE_ENTRY: &str = "c54_rectlist_rewrite";

/// MSL source of the indirect rect-list argument rewrite.
///
/// The kernel is the only reader of the guest's GPU-resident argument record:
/// it copies the instance count and base instance through unchanged, turns
/// `vertexCount` into `indexCount = 2 * vertexCount` (six indices per three
/// guest vertices), and carries `vertexStart` into `baseVertex` so the
/// synthesized ids (`4r+0..4r+3`) are never renumbered.
pub(crate) const RECT_LIST_REWRITE_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

// One thread rewrites one MTLDrawPrimitivesIndirectArguments record:
//   in  = { vertexCount, instanceCount, vertexStart, baseInstance }
// into one MTLDrawIndexedPrimitivesIndirectArguments record:
//   out = { indexCount, instanceCount, indexStart, baseVertex, baseInstance }
// and publishes one status word so the host can count a refusal it could not
// see on the CPU.
kernel void c54_rectlist_rewrite(
    device const uint *in_args [[buffer(0)]],
    device uint *out_args [[buffer(1)]],
    device uint *status [[buffer(2)]],
    constant uint &rect_capacity [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    const uint vertex_count = in_args[gid * 4u + 0u];
    const uint instance_count = in_args[gid * 4u + 1u];
    const uint vertex_start = in_args[gid * 4u + 2u];
    const uint base_instance = in_args[gid * 4u + 3u];

    uint index_count = 0u;
    uint code = 0u;
    if (vertex_count < 3u || (vertex_count % 3u) != 0u) {
        code = 1u;
    } else if ((vertex_start % 3u) != 0u) {
        code = 3u;
    } else {
        const uint rects = vertex_count / 3u;
        if (rects > rect_capacity) {
            code = 2u;
        } else {
            const ulong last_id =
                (ulong)vertex_start + (ulong)rects * 4ul - 1ul;
            if (last_id > 0x7FFFFFFFul) {
                code = 4u;
            } else {
                index_count = rects * 6u;
            }
        }
    }

    device uint *out = out_args + gid * 5u;
    out[0] = index_count;
    out[1] = instance_count;
    out[2] = 0u;
    out[3] = vertex_start;
    out[4] = base_instance;
    status[gid] = code;
}
"#;

/// Named reasons the pre-pass itself can refuse one record.
///
/// The guest's argument values live only on the GPU, so these are decided by
/// the kernel and published as one status word per record. The host counts them
/// after the command buffer completes; a refused record writes
/// `indexCount = 0`, so nothing is drawn for it and nothing is dropped in
/// silence.
pub const RECT_LIST_REWRITE_REFUSALS: [&str; 4] = [
    "indirect rect-list vertex count is not a multiple of three",
    "indirect rect-list rectangle count exceeds the pre-pass index capacity",
    "indirect rect-list start vertex is not on a rectangle boundary",
    "indirect rect-list id range exceeds the signed base-vertex range",
];

/// `MTLResourceUsageRead`.
const MTL_RESOURCE_USAGE_READ: usize = 1;
/// `MTLResourceUsageWrite`.
const MTL_RESOURCE_USAGE_WRITE: usize = 2;
/// Threads per threadgroup the rewrite kernel asks for.
const REWRITE_THREADS_PER_GROUP: usize = 32;

/// The synthesized index ids one rect list feeds its vertex shader.
///
/// For rectangle `r` the ids are `4r+0, 4r+1, 4r+2, 4r+1, 4r+3, 4r+2` — the
/// same sequence the direct vertexless path encodes (ADR-065): triangles
/// `(0,1,2)` and `(1,3,2)` with the synthesized fourth corner `p3 = p1 + p2 -
/// p0`. The ids start at zero, so one buffer serves every draw: the guest's
/// `vertexStart` reaches the shader as the record's `baseVertex`.
pub(crate) fn rect_list_index_ids() -> Vec<u8> {
    let mut bytes = Vec::with_capacity(RECT_LIST_INDEX_BYTES);
    for rect in 0..MAX_INDIRECT_RECTS as usize {
        let base = rect * 4;
        for offset in [0usize, 1, 2, 1, 3, 2] {
            bytes.extend_from_slice(&((base + offset) as u32).to_le_bytes());
        }
    }
    bytes
}

/// Process-wide counters of the GPU-driven rect-list path (ADR-210).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RectListIndirectStats {
    /// Draws whose records a pre-pass rewrote and that encoded an indexed draw.
    pub rewritten_draws: u64,
    /// Input records those pre-passes rewrote.
    pub rewritten_records: u64,
    /// Records the GPU refused, per [`RECT_LIST_REWRITE_REFUSALS`] index.
    pub refusals: [u64; 4],
}

static REWRITTEN_DRAWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static REWRITTEN_RECORDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static REWRITE_REFUSALS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Reads the indirect rect-list counters without clearing them.
pub fn rect_list_indirect_stats() -> RectListIndirectStats {
    let mut refusals = [0u64; 4];
    for (slot, counter) in refusals.iter_mut().zip(REWRITE_REFUSALS.iter()) {
        *slot = counter.load(std::sync::atomic::Ordering::Relaxed);
    }
    RectListIndirectStats {
        rewritten_draws: REWRITTEN_DRAWS.load(std::sync::atomic::Ordering::Relaxed),
        rewritten_records: REWRITTEN_RECORDS.load(std::sync::atomic::Ordering::Relaxed),
        refusals,
    }
}

/// Clears the indirect rect-list counters (test/diagnostic only).
pub fn reset_rect_list_indirect_stats() {
    REWRITTEN_DRAWS.store(0, std::sync::atomic::Ordering::Relaxed);
    REWRITTEN_RECORDS.store(0, std::sync::atomic::Ordering::Relaxed);
    for counter in &REWRITE_REFUSALS {
        counter.store(0, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Counts one draw whose records the pre-pass rewrote and that encoded.
pub(crate) fn note_rewrite_drawn(records: u32) {
    REWRITTEN_DRAWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    REWRITTEN_RECORDS.fetch_add(u64::from(records), std::sync::atomic::Ordering::Relaxed);
}

/// Counts the status words one completed pre-pass published.
///
/// Word `0` is "rewrote this record"; every other value names a refusal under
/// [`RECT_LIST_REWRITE_REFUSALS`]. Called only after the command buffer that
/// wrote the words completed.
pub(crate) fn note_rewrite_status(words: &[u32]) -> usize {
    let mut refused = 0usize;
    for word in words {
        if *word == 0 {
            // The pre-pass rewrote this record; nothing to count.
            continue;
        }
        let index = *word as usize;
        if let Some(counter) = REWRITE_REFUSALS.get(index.saturating_sub(1)) {
            counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            refused += 1;
        }
    }
    refused
}

/// Encodes the ADR-210 compute pre-pass for one rect-list indirect draw.
///
/// `enc` is a live `MTLComputeCommandEncoder` on the same command buffer that
/// will later open the render pass, so the rewritten records are complete
/// before the render encoder reads them. The guest's argument buffer is only
/// ever bound here, as a compute input; it is never mapped by the host.
///
/// `index_buffer` must be [`rect_list_index_ids`] uploaded once; it is bound as
/// a readable resource so the draw that consumes it cannot fault on an
/// untracked dependency.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_rect_list_rewrite(
    enc: objc::Id,
    pipeline: objc::Id,
    index_buffer: objc::Id,
    input: &IndirectArguments,
    output: objc::Id,
    status: objc::Id,
) -> Result<(), MetalError> {
    validate(input)?;
    if enc.is_null() {
        return Err(MetalError::InternalError(
            "compute encoder is nil".to_string(),
        ));
    }
    if pipeline.is_null() || index_buffer.is_null() {
        return Err(MetalError::InvalidArg(
            "indirect rect-list pre-pass is missing its pipeline or index buffer",
        ));
    }
    if output.is_null() || status.is_null() {
        return Err(MetalError::InternalError(
            "indirect rect-list pre-pass output buffer is nil".to_string(),
        ));
    }
    let records = input.max_count as usize;
    let threads_per_group = records.min(REWRITE_THREADS_PER_GROUP).max(1);
    let capacity = MAX_INDIRECT_RECTS;
    // SAFETY: `enc` is a live compute encoder, both host buffers are owned by
    // the caller for the encoder's lifetime, and the guest argument buffer was
    // range-validated against the registry when it was resolved.
    unsafe {
        objc::msg_send_void_1(enc, objc::sel(c"setComputePipelineState:"), pipeline);
        objc::msg_send_set_buffer(enc, input.argument_buffer, input.argument_offset, 0);
        objc::msg_send_set_buffer(enc, output, 0, 1);
        objc::msg_send_set_buffer(enc, status, 0, 2);
        set_bytes(
            enc,
            std::ptr::from_ref(&capacity).cast::<u8>(),
            std::mem::size_of::<u32>(),
            3,
        );
        objc::msg_send_use_resource(enc, input.argument_buffer, MTL_RESOURCE_USAGE_READ);
        objc::msg_send_use_resource(enc, output, MTL_RESOURCE_USAGE_WRITE);
        objc::msg_send_use_resource(enc, status, MTL_RESOURCE_USAGE_WRITE);
        objc::msg_send_use_resource(enc, index_buffer, MTL_RESOURCE_USAGE_READ);
        objc::msg_send_dispatch_threads(
            enc,
            MTLSize {
                width: records,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: threads_per_group,
                height: 1,
                depth: 1,
            },
        );
    }
    Ok(())
}

/// Byte offsets of every argument record, checked for `usize` overflow.
fn record_offsets(
    arguments: &IndirectArguments,
    stride: u64,
) -> Result<std::iter::StepBy<std::ops::Range<usize>>, MetalError> {
    let stride = usize::try_from(stride)
        .map_err(|_| MetalError::InvalidArg("indirect argument stride exceeds usize"))?;
    let max_count = arguments.max_count as usize;
    let base = arguments.argument_offset;
    let end = base
        .checked_add(max_count.checked_mul(stride).ok_or(MetalError::InvalidArg(
            "indirect argument range overflows usize",
        ))?)
        .ok_or(MetalError::InvalidArg(
            "indirect argument range overflows usize",
        ))?;
    Ok((base..end).step_by(stride))
}

/// `-[MTLComputeCommandEncoder setBytes:length:atIndex:]`.
///
/// # Safety
///
/// `enc` must be a live compute encoder and `bytes` must be valid for `len`
/// bytes for the duration of the call; Metal copies the payload immediately.
unsafe fn set_bytes(enc: objc::Id, bytes: *const u8, len: usize, index: usize) {
    // SAFETY: the caller supplies the live encoder and a readable payload.
    unsafe {
        type Fn = unsafe extern "C" fn(objc::Id, objc::Sel, *const std::ffi::c_void, usize, usize);
        let send: Fn = std::mem::transmute(objc::msg_send_entry());
        send(
            enc,
            objc::sel(c"setBytes:length:atIndex:"),
            bytes.cast(),
            len,
            index,
        );
    }
}

const fn primitive_code(primitive: PrimitiveType) -> usize {
    match primitive {
        PrimitiveType::Point => 0,
        PrimitiveType::Line => 1,
        PrimitiveType::LineStrip => 2,
        PrimitiveType::Triangle => 3,
        PrimitiveType::TriangleStrip => 4,
    }
}

const fn index_type_code(index_type: IndexType) -> usize {
    match index_type {
        IndexType::Uint16 => 0,
        IndexType::Uint32 => 1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn arguments(offset: usize, max_count: u32) -> IndirectArguments {
        IndirectArguments {
            // A non-null sentinel: every test below stops before a message send.
            argument_buffer: std::ptr::NonNull::<u8>::dangling().as_ptr().cast(),
            argument_offset: offset,
            max_count,
            count: None,
        }
    }

    #[test]
    fn macos_indirect_accepts_aligned_nonzero_ranges() {
        assert!(validate(&arguments(0, 1)).is_ok());
        assert!(validate(&arguments(64, MAX_INDIRECT_COMMANDS_V3)).is_ok());
    }

    #[test]
    fn macos_indirect_rejects_null_unaligned_zero_and_oversized_ranges() {
        let mut null = arguments(0, 1);
        null.argument_buffer = std::ptr::null_mut();
        assert!(matches!(
            validate(&null),
            Err(MetalError::InvalidArg("indirect argument buffer is nil"))
        ));

        assert!(matches!(
            validate(&arguments(2, 1)),
            Err(MetalError::InvalidArg(
                "indirect argument offset must be 4-byte aligned"
            ))
        ));
        assert!(matches!(
            validate(&arguments(0, 0)),
            Err(MetalError::InvalidArg(
                "indirect max command count must be nonzero"
            ))
        ));
        assert!(matches!(
            validate(&arguments(0, MAX_INDIRECT_COMMANDS_V3 + 1)),
            Err(MetalError::InvalidArg(
                "indirect max command count exceeds the v3 limit"
            ))
        ));
    }

    #[test]
    fn macos_indirect_refuses_a_count_buffer_without_reading_it() {
        let mut arguments = arguments(0, 1);
        arguments.count = Some(IndirectCount {
            buffer: std::ptr::NonNull::<u8>::dangling().as_ptr().cast(),
            offset: 0,
        });
        assert!(matches!(
            validate(&arguments),
            Err(MetalError::NotSupported(_))
        ));

        arguments.count = Some(IndirectCount {
            buffer: std::ptr::null_mut(),
            offset: 0,
        });
        assert!(matches!(
            validate(&arguments),
            Err(MetalError::InvalidArg("indirect count buffer is nil"))
        ));
    }

    #[test]
    fn macos_indirect_record_stride_matches_the_metal_abi() {
        assert_eq!(DRAW_ARGUMENT_STRIDE, 16);
        assert_eq!(DRAW_INDEXED_ARGUMENT_STRIDE, 20);
        assert_eq!(DISPATCH_ARGUMENT_STRIDE, 12);
        let offsets: Vec<usize> = record_offsets(&arguments(8, 3), DRAW_ARGUMENT_STRIDE)
            .expect("offsets")
            .collect();
        assert_eq!(offsets, vec![8, 24, 40]);
    }

    #[test]
    fn macos_indirect_rect_list_ids_follow_the_direct_convention() {
        let bytes = rect_list_index_ids();
        assert_eq!(bytes.len(), RECT_LIST_INDEX_BYTES);
        assert_eq!(RECT_LIST_INDEX_CAPACITY, MAX_INDIRECT_RECTS as usize * 6);
        let ids: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|word| u32::from_le_bytes(word.try_into().expect("four bytes")))
            .collect();
        assert_eq!(ids.len(), RECT_LIST_INDEX_CAPACITY);
        // Rectangle `r` is `4r+0, 4r+1, 4r+2, 4r+1, 4r+3, 4r+2`, exactly the
        // sequence the integrated direct vertexless path encodes (ADR-065).
        for rect in [0usize, 1, 2, 4095, MAX_INDIRECT_RECTS as usize - 1] {
            let at = rect * 6;
            let base = (rect * 4) as u32;
            assert_eq!(
                &ids[at..at + 6],
                &[base, base + 1, base + 2, base + 1, base + 3, base + 2],
                "rectangle {rect} id sequence"
            );
        }
        // The last triangle closes on the synthesized `p3` of the last
        // rectangle; no id is ever renumbered past `4r+3`.
        assert_eq!(
            ids[RECT_LIST_INDEX_CAPACITY - 1],
            MAX_INDIRECT_RECTS * 4 - 2
        );
        assert_eq!(*ids.iter().max().expect("ids"), MAX_INDIRECT_RECTS * 4 - 1);
    }

    #[test]
    fn macos_indirect_rect_list_refusal_words_are_distinct_and_counted() {
        let mut seen: Vec<&str> = Vec::new();
        for word in RECT_LIST_REWRITE_REFUSALS {
            assert!(!seen.contains(&word), "duplicate refusal word {word:?}");
            seen.push(word);
        }
        reset_rect_list_indirect_stats();
        // Word 0 is "rewrote", 1..=4 name [RECT_LIST_REWRITE_REFUSALS].
        assert_eq!(note_rewrite_status(&[0, 0, 1, 2, 3, 4]), 4);
        let stats = rect_list_indirect_stats();
        assert_eq!(stats.refusals, [1, 1, 1, 1]);
        assert_eq!(
            note_rewrite_status(&[0, 7]),
            0,
            "an unknown word is ignored"
        );
        reset_rect_list_indirect_stats();
        assert_eq!(rect_list_indirect_stats(), RectListIndirectStats::default());
    }

    #[test]
    fn macos_indirect_production_source_has_no_readback_call() {
        // The host side must never map the argument or count buffer. This is
        // the structural half of the no-readback proof; the GPU test asserts
        // the pixel half.
        let source = include_str!("indirect.rs");
        let code = source
            .split("#[cfg(test)]")
            .next()
            .expect("production half");
        assert!(!code.contains("getBytes"));
        assert!(!code.contains("didModifyRange"));
        assert!(!code.contains("contents"));
    }
}
