//! Hardware proof: a block-compressed copy is a blit, not an attachment.
//!
//! The copy path used to read a texture's format through the render-attachment
//! table, so a BC1 source (`MTLFormat 130`) was refused with "texture format is
//! unsupported for render attachments" even though a blit only moves bytes.
//! This file proves, on a real Apple GPU, through the v3 encoder:
//!
//! 1. a BC1 `CopyTextureRegion` and a BC7 `CopyTextureRegion` copy every block
//!    byte for byte between two textures, with no unknown-handle refusal;
//! 2. a genuinely mismatched pair (BC1 into BC7) still refuses by name;
//! 3. a texture whose only use is being a copy source stays in the host session
//!    and is resolvable by a later submission;
//! 4. a handle the session never registered still answers `UnknownHandle`.
//!
//! Every case prints exactly one `c40bcn verdict:` line. A missing Metal device
//! fails the test instead of skipping: this file is a hardware gate.
//!
//! Run serialised:
//! ```text
//! /Users/ismadev/developer/compatibility/.swarm/bin/gpu-lock \
//!   --lock /tmp/victory-gpu.lock --wait 2400 -- \
//!   cargo test --locked -p victory-metal --target aarch64-apple-darwin \
//!     --test c40_bcn_copy_gpu -- --test-threads=1 --nocapture
//! ```

#![cfg(target_os = "macos")]

use std::collections::HashMap;

use victory_metal::VmBufferId;
use victory_metal::macos::device::{DirectMetalTransport, last_unknown_id};
use victory_metal::macos::registry::{
    TextureDesc, TextureDimension, TextureFormat, TextureRegionBytes, TextureSubresource,
    TextureUsage,
};
use victory_metal::wire::ReplyStatus;
use victory_metal::wire_v3::{
    CommandV3, CopyTextureRegion, SubmissionV3, TextureSubresource as WireSubresource,
};

/// Texture edge in texels; a whole number of 4x4 blocks.
const EDGE: u32 = 64;

/// One registered source texture that is never a pass target or a table bind.
const SOURCE: u64 = 0x71;
/// The copy destination.
const DESTINATION: u64 = 0x72;
/// A second destination used by the session-presence proof.
const SECOND_DESTINATION: u64 = 0x73;
/// A handle no registration ever names.
const UNREGISTERED: u64 = 0x99;

fn open_transport() -> DirectMetalTransport {
    DirectMetalTransport::new().expect(
        "this hardware proof needs a Metal device; a missing device is a failure, not a skip",
    )
}

fn texture_desc(format: TextureFormat) -> TextureDesc {
    TextureDesc {
        width: EDGE,
        height: EDGE,
        depth: 1,
        mip_levels: 1,
        sample_count: 1,
        array_layers: 1,
        dimension: TextureDimension::D2,
        format,
        usage: TextureUsage::sampled(),
        label: None,
    }
}

fn registry_subresource() -> TextureSubresource {
    TextureSubresource {
        base_mip_level: 0,
        mip_level_count: 1,
        base_array_layer: 0,
        array_layer_count: 1,
    }
}

fn wire_subresource(allocation_id: u64) -> WireSubresource {
    WireSubresource {
        allocation_id,
        generation: 1,
        mip_level: 0,
        slice: 0,
    }
}

/// One deterministic block pattern, distinct from any clear value.
fn block_pattern(len: usize) -> Vec<u8> {
    (0..len)
        .map(|index| ((index * 37 + 11) % 251) as u8)
        .collect()
}

/// The exact (unpadded) `rows` texel rows of a readback region, concatenated.
///
/// A block-compressed texture is addressed in texels, so a 64x64 read covers
/// 64 rows in the request while only 16 of them carry block data; the caller
/// names how many it wants.
fn exact_rows(region: &TextureRegionBytes, row_bytes: usize, rows: usize) -> Vec<u8> {
    region
        .bytes
        .chunks(region.bytes_per_row)
        .take(rows)
        .flat_map(|row| row[..row_bytes.min(row.len())].iter().copied())
        .collect()
}

fn copy_submission(sequence: u32, source: u64, destination: u64) -> SubmissionV3 {
    SubmissionV3 {
        sequence,
        list: None,
        commands: vec![CommandV3::CopyTextureRegion(CopyTextureRegion {
            src: wire_subresource(source),
            dst: wire_subresource(destination),
            src_origin: [0, 0, 0],
            dst_origin: [0, 0, 0],
            size: [EDGE, EDGE, 1],
        })],
    }
}

/// Uploads a known block pattern into `id` and returns it with its row pitch.
fn upload_pattern(
    transport: &DirectMetalTransport,
    id: u64,
    format: TextureFormat,
) -> (Vec<u8>, usize) {
    let block_bytes = format
        .block_bytes()
        .expect("a block-compressed case names a BC format") as usize;
    let blocks_per_row = (EDGE / 4) as usize;
    let row_bytes = blocks_per_row * block_bytes;
    let bytes = block_pattern(row_bytes * blocks_per_row);
    transport
        .upload_registry_texture_region(
            id,
            registry_subresource(),
            &bytes,
            row_bytes,
            [0, 0, 0],
            [EDGE, EDGE, 1],
        )
        .expect("the source upload completes");
    (bytes, row_bytes)
}

/// One BCn copy: exact bytes, one blit encoder, no unknown-handle refusal.
fn bcn_copy_case(
    transport: &DirectMetalTransport,
    format: TextureFormat,
    sequence: u32,
    source: u64,
    destination: u64,
) {
    transport
        .register_registry_texture(source, texture_desc(format))
        .expect("the source texture is created");
    transport
        .register_registry_texture(destination, texture_desc(format))
        .expect("the destination texture is created");
    let (input, row_bytes) = upload_pattern(transport, source, format);

    let allocations = HashMap::from([
        ((source, 1), VmBufferId(source)),
        ((destination, 1), VmBufferId(destination)),
    ]);
    let (reply, stats) = transport
        .submit_v3_with_stats(
            &copy_submission(sequence, source, destination),
            &allocations,
        )
        .expect("the copy submission is answered");
    assert_eq!(reply.status, ReplyStatus::Ok, "{}", format.name());
    assert_eq!(stats.blit_encoders, 1, "{}", format.name());
    assert_eq!(
        last_unknown_id(),
        0,
        "{}: the copy must not refuse a texture handle",
        format.name()
    );

    let read = transport
        .read_registry_texture_region(
            destination,
            registry_subresource(),
            [0, 0, 0],
            [EDGE, EDGE, 1],
        )
        .expect("the destination reads back");
    assert_eq!(
        exact_rows(&read, row_bytes, (EDGE / 4) as usize),
        input,
        "{}: the copy must move every block byte for byte",
        format.name()
    );
    eprintln!(
        "c40bcn verdict: format={} mtl={} block_bytes={} copied_bytes={} reply={:?} \
         blit_encoders={} unknown_handles=0",
        format.name(),
        format.mtl_pixel_format(),
        row_bytes / (EDGE / 4) as usize,
        input.len(),
        reply.status,
        stats.blit_encoders
    );
}

#[test]
fn bc1_and_bc7_copies_move_exact_bytes_with_no_refusal() {
    let transport = open_transport();
    bcn_copy_case(&transport, TextureFormat::Bc1Rgba, 1, SOURCE, DESTINATION);
    bcn_copy_case(&transport, TextureFormat::Bc7Rgba, 2, 0x61, 0x62);
}

#[test]
fn a_mismatched_format_copy_still_refuses_by_name() {
    let transport = open_transport();
    transport
        .register_registry_texture(SOURCE, texture_desc(TextureFormat::Bc1Rgba))
        .expect("the BC1 source is created");
    transport
        .register_registry_texture(DESTINATION, texture_desc(TextureFormat::Bc7Rgba))
        .expect("the BC7 destination is created");
    let allocations = HashMap::from([
        ((SOURCE, 1), VmBufferId(SOURCE)),
        ((DESTINATION, 1), VmBufferId(DESTINATION)),
    ]);
    let error = transport
        .submit_v3(&copy_submission(1, SOURCE, DESTINATION), &allocations)
        .expect_err("BC1 into BC7 must refuse");
    assert!(
        error
            .to_string()
            .contains("texture copy source and destination formats must match"),
        "{error}"
    );
    eprintln!("c40bcn verdict: format=Bc1Rgba->Bc7Rgba refused=true reason={error}");
}

#[test]
fn a_copy_only_source_stays_in_the_host_session() {
    let transport = open_transport();
    transport
        .register_registry_texture(SOURCE, texture_desc(TextureFormat::Bc1Rgba))
        .expect("the copy-only source is created");
    transport
        .register_registry_texture(DESTINATION, texture_desc(TextureFormat::Bc1Rgba))
        .expect("the first destination is created");
    transport
        .register_registry_texture(SECOND_DESTINATION, texture_desc(TextureFormat::Bc1Rgba))
        .expect("the second destination is created");
    let (input, row_bytes) = upload_pattern(&transport, SOURCE, TextureFormat::Bc1Rgba);

    // The source is only ever a copy source: no render pass names it and no
    // descriptor table binds it.
    let allocations = HashMap::from([
        ((SOURCE, 1), VmBufferId(SOURCE)),
        ((DESTINATION, 1), VmBufferId(DESTINATION)),
        ((SECOND_DESTINATION, 1), VmBufferId(SECOND_DESTINATION)),
    ]);
    let (first, _) = transport
        .submit_v3_with_stats(&copy_submission(1, SOURCE, DESTINATION), &allocations)
        .expect("the first copy is answered");
    assert_eq!(first.status, ReplyStatus::Ok);

    // A later submission still resolves the same handle: it is in the session.
    let (second, _) = transport
        .submit_v3_with_stats(
            &copy_submission(2, SOURCE, SECOND_DESTINATION),
            &allocations,
        )
        .expect("the second copy is answered");
    assert_eq!(second.status, ReplyStatus::Ok);
    let read = transport
        .read_registry_texture_region(
            SECOND_DESTINATION,
            registry_subresource(),
            [0, 0, 0],
            [EDGE, EDGE, 1],
        )
        .expect("the second destination reads back");
    assert_eq!(exact_rows(&read, row_bytes, (EDGE / 4) as usize), input);
    assert_eq!(last_unknown_id(), 0);

    // A handle the session never registered is still an explicit refusal.
    let missing = transport
        .submit_v3_with_stats(&copy_submission(3, UNREGISTERED, DESTINATION), &allocations)
        .expect("an unknown source is a reply, not a transport error");
    assert_eq!(missing.0.status, ReplyStatus::UnknownHandle);
    eprintln!(
        "c40bcn verdict: snapshot source={SOURCE:#x} in_session=true later_submission=true \
         copied_bytes={} absent_handle={UNREGISTERED:#x} absent_status={:?}",
        input.len(),
        missing.0.status
    );
}
