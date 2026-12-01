//! Cycle 54 hardware proof for the console descriptor's byte address.
//!
//! Boot #168 answered 48 submissions with `descriptor address must be nonzero
//! and 8-byte aligned`. The refused value is not a host-side artefact: it is
//! the guest's own `MTLBuffer` GPU virtual address plus the D3D12 view byte
//! offset, and the console only aligns that offset to the view's *component*
//! size - which is 2 bytes for `R16_*` and 1 byte for `R8_*` formats. The
//! descriptor *entry* is still 24 bytes with its address in the first 8-byte
//! field, so the entry slot stays 8-byte aligned; only the stored value is a
//! byte address.
//!
//! This proof binds one descriptor table at four addresses and reads the bytes
//! at each one in a real graphics pipeline:
//!
//! * `case=unaligned-accepted` binds `base + 4` and reads a `uint`: the
//!   4-byte-component (32-bit typed view) address, residue 4.
//! * `case=aligned-control` binds `base + 0` and must read the *other*
//!   sentinel, so the two reads cannot be confused: rounding `base + 4` down
//!   would have produced the control's value.
//! * `case=halfword-aligned` binds `base + 2` and `case=byte-aligned` binds
//!   `base + 1`, reading four `uchar`s each: the sub-4 residues the
//!   pre-Cycle-53 global 4-byte rule used to refuse before the descriptor
//!   builder ever saw them.
//! * `case=zero-refused` keeps the null-address refusal with its own word.
//! * `case=range-refused` keeps the "range exceeds its registered backing"
//!   refusal (`past-the-end`) as an end-to-end `UnknownHandle` reply.
//!
//! Every case prints the exact device address the shader itself dereferenced
//! (read back from the GPU, not recomputed on the host) beside the value read.
//!
//! ```text
//! c54align verdict: case=unaligned-accepted address=0x... offset=4 residue=4 tail=0xdeadbeef observed=0xdeadbeef matches=1
//! c54align verdict: case=aligned-control address=0x... offset=0 residue=0 tail=0xaabbccdd observed=0xaabbccdd matches=1
//! c54align verdict: case=halfword-aligned address=0x... offset=2 residue=2 tail=0xbeefaabb observed=0xbeefaabb matches=1
//! c54align verdict: case=byte-aligned address=0x... offset=1 residue=1 tail=0xefaabbcc observed=0xefaabbcc matches=1
//! c54align verdict: case=zero-refused refused=1 word="descriptor address must be nonzero"
//! c54align verdict: case=range-refused status=UnknownHandle site=descriptor-table why=past-the-end refused=1
//! ```
//!
//! Clean-room: one synthetic page of two sentinels, one synthetic shader, one
//! 8x8 target. No guest binary, asset, path or dump.
//!
//! ```text
//! export PATH="/opt/homebrew/opt/rustup/bin:$PATH"
//! MTL_DEBUG_LAYER=1 .swarm/bin/gpu-lock --lock /tmp/victory-gpu.lock --wait 2400 -- \
//!   .swarm/bin/timeout-guard 120 cargo test --locked -p victory-metal \
//!   --target aarch64-apple-darwin --test c54_descriptor_align_gpu \
//!   -- --test-threads=1 --nocapture
//! ```
//!
//! Without a Metal device or Apple's `metal`/`metallib` toolchain the proof
//! prints `PARTIAL` and returns instead of failing.

#![cfg(target_os = "macos")]

use std::collections::HashMap;
use std::ffi::c_void;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::ptr::null_mut;
use std::time::{SystemTime, UNIX_EPOCH};

use victory_metal::MetalTransport;
use victory_metal::VmBufferId;
use victory_metal::macos::bindings::{
    DescriptorTableBuilder, DescriptorTableKind, ReflectedStage, RootParameterKind,
    RootParameterSpec, RootSignatureLayout,
};
use victory_metal::macos::device::{self, DirectMetalTransport, PipelineAbi};
use victory_metal::macos::registry::{PipelineStage, PipelineState, TextureFormat};
use victory_metal::wire::BufferBinding;
use victory_metal::wire::ReplyStatus;
use victory_metal::wire_v3::{
    BeginRenderPass, ColorAttachment, CommandV3, DescriptorKind, DescriptorTableEntryV3,
    DescriptorTableV3, DrawState, LoadOp, PipelineRef, PrimitiveTopology, ScissorRect, StoreOp,
    SubmissionV3, Viewport,
};

const EDGE: u32 = 8;
const PAGE_BYTES: usize = 16 * 1024;
const TARGET: u64 = 0xC540;
const SOURCE: u64 = 1;
const PIPELINE_U32: u64 = 0xC54_0001;
const PIPELINE_BYTES: u64 = 0xC54_0002;
const CLEAR_FLOAT: [f64; 4] = [0.0, 0.0, 0.0, 1.0];

/// The sentinel at `base + 0`: what a rounded-down address would read.
const SENTINEL_NEIGHBOUR: u32 = 0xAABB_CCDD;
/// The sentinel at `base + 4`: the guest view's first element.
const SENTINEL_VIEW: u32 = 0xDEAD_BEEF;
/// Bytes `base + 2 .. base + 6` of the two sentinels (`BB AA EF BE`).
const BYTES_AT_2: u32 = 0xBEEF_AABB;
/// Bytes `base + 1 .. base + 5` of the two sentinels (`CC BB AA EF`).
const BYTES_AT_1: u32 = 0xEFAA_BBCC;
/// The descriptor table declares a 16-byte range either way.
const BINDING_LENGTH: u64 = 16;

/// Reads the converter's 24-byte address descriptor out of the top-level
/// argument buffer (`buffer(2)`), reports the exact device address the shader
/// dereferenced and the value it read, and encodes both as RGBA8 pixels:
///
/// * column 0: the observed value,
/// * column 1: bits `0..32` of the descriptor address,
/// * column 2: bits `32..64` of the descriptor address.
///
/// Two fragment entries read the same descriptor with the two load widths the
/// console's typed views need: `c54_fragment` loads a `uint` (4-byte component)
/// and `c54_byte_fragment` assembles four `uchar` loads (1- and 2-byte
/// components, where the console address itself is only byte aligned). Every
/// byte round-trips exactly through an unorm8 target.
const MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

// The converter's 24-byte address descriptor: the address is the first field,
// the third field carries the valid byte length.
struct Desc {
    device const uint *data;
    long reserved0;
    long valid_bytes;
};

// The same descriptor read through a byte pointer: a legal console address is
// a byte address (R8/R16 typed views), so a 4-byte load is not always the
// shader's own.
struct DescBytes {
    device const uchar *data;
    long reserved0;
    long valid_bytes;
};

// The converter's per-table top-level argument-buffer shape: one field per
// declared table parameter.
struct TableAbi {
    device Desc *descriptors [[id(0)]];
};

struct TableAbiBytes {
    device DescBytes *descriptors [[id(0)]];
};

struct VOut {
    float4 position [[position]];
};

vertex VOut c54_vertex(uint vid [[vertex_id]]) {
    float2 corners[3] = { float2(-1.0, -1.0), float2(3.0, -1.0),
                          float2(-1.0, 3.0) };
    VOut out;
    out.position = float4(corners[vid], 0.0, 1.0);
    return out;
}

static float4 encode(ulong address, uint value, float4 position) {
    uint column = uint(position.x);
    uint word = 0u;
    if (column == 0u) {
        word = value;
    } else if (column == 1u) {
        word = uint(address & 0xFFFFFFFFul);
    } else if (column == 2u) {
        word = uint(address >> 32);
    }
    return float4(float(word & 0xFFu) / 255.0,
                  float((word >> 8) & 0xFFu) / 255.0,
                  float((word >> 16) & 0xFFu) / 255.0,
                  float((word >> 24) & 0xFFu) / 255.0);
}

fragment float4 c54_fragment(constant TableAbi &abi [[buffer(2)]],
                             float4 position [[position]]) {
    Desc d = abi.descriptors[0];
    ulong address = reinterpret_cast<ulong>(d.data);
    return encode(address, d.data[0], position);
}

fragment float4 c54_byte_fragment(constant TableAbiBytes &abi [[buffer(2)]],
                                  float4 position [[position]]) {
    DescBytes d = abi.descriptors[0];
    ulong address = reinterpret_cast<ulong>(d.data);
    // Four byte loads from the descriptor's exact address: legal at 1-, 2- and
    // 4-byte alignments alike, and impossible to satisfy with a rounded value.
    uint value = uint(d.data[0])
        | (uint(d.data[1]) << 8)
        | (uint(d.data[2]) << 16)
        | (uint(d.data[3]) << 24);
    return encode(address, value, position);
}
"#;

/// A page-aligned zero-copy host page: the guest-side allocation.
struct HostPage {
    ptr: *mut c_void,
    len: usize,
}

impl HostPage {
    fn new(len: usize) -> Self {
        unsafe extern "C" {
            fn posix_memalign(memptr: *mut *mut c_void, alignment: usize, size: usize) -> i32;
        }
        let mut raw: *mut c_void = null_mut();
        // SAFETY: `posix_memalign` writes a valid 16 KiB-aligned allocation.
        let rc = unsafe { posix_memalign(&mut raw, 16 * 1024, len) };
        assert_eq!(rc, 0, "posix_memalign failed");
        assert!(!raw.is_null());
        // SAFETY: `raw` is a fresh allocation of `len` writable bytes.
        unsafe { std::ptr::write_bytes(raw.cast::<u8>(), 0, len) };
        Self { ptr: raw, len }
    }

    fn write(&mut self, offset: usize, bytes: &[u8]) {
        assert!(
            offset + bytes.len() <= self.len,
            "host page write out of bounds"
        );
        // SAFETY: the range was checked in bounds and `self.ptr` is live.
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                self.ptr.cast::<u8>().add(offset),
                bytes.len(),
            );
        }
    }

    fn base(&self) -> u64 {
        self.ptr as usize as u64
    }
}

impl Drop for HostPage {
    fn drop(&mut self) {
        unsafe extern "C" {
            fn free(ptr: *mut c_void);
        }
        // SAFETY: `self.ptr` came from `posix_memalign`.
        unsafe { free(self.ptr) };
    }
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(label: &str) -> Self {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |duration| duration.as_nanos());
        let path =
            std::env::temp_dir().join(format!("victory-{label}-{}-{stamp}", std::process::id()));
        fs::create_dir_all(&path).expect("create temp dir");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn tool_path(name: &str) -> Option<PathBuf> {
    let output = Command::new("xcrun").args(["-f", name]).output().ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8(output.stdout).ok()?;
    let text = text.trim();
    (!text.is_empty()).then(|| PathBuf::from(text))
}

fn compile_metallib(dir: &Path) -> Option<Vec<u8>> {
    let metal = tool_path("metal")?;
    let metallib = tool_path("metallib")?;
    let source = dir.join("c54align.metal");
    let air = dir.join("c54align.air");
    let library = dir.join("c54align.metallib");
    fs::write(&source, MSL).expect("write MSL source");
    let compiled = Command::new(metal)
        .arg("-c")
        .arg(&source)
        .arg("-o")
        .arg(&air)
        .output()
        .expect("spawn metal");
    assert!(
        compiled.status.success(),
        "metal -c failed: {}",
        String::from_utf8_lossy(&compiled.stderr)
    );
    let linked = Command::new(metallib)
        .arg(&air)
        .arg("-o")
        .arg(&library)
        .output()
        .expect("spawn metallib");
    assert!(
        linked.status.success(),
        "metallib failed: {}",
        String::from_utf8_lossy(&linked.stderr)
    );
    Some(fs::read(&library).expect("read compiled metallib"))
}

/// One reflected Srv table at the fragment stage's first argument, exactly the
/// shape the converter emits for a title descriptor table.
fn table_abi() -> PipelineAbi {
    let layout = RootSignatureLayout::from_parameters(
        ReflectedStage::Fragment,
        &[RootParameterSpec {
            kind: RootParameterKind::DescriptorTable(DescriptorTableKind::ShaderResourceView),
            size: 8,
            register: 0,
            space: 1,
        }],
    )
    .expect("one-table fragment root signature must build");
    PipelineAbi::graphics(None, Some(layout))
}

fn register_pipeline(
    transport: &DirectMetalTransport,
    library: &[u8],
    handle: u64,
    fragment_entry: &str,
) {
    let state = PipelineState {
        color_formats: vec![TextureFormat::Rgba8Unorm],
        depth_format: None,
        fragment_entry: Some(fragment_entry.to_string()),
        vertex_layout: None,
        ..PipelineState::default()
    }
    .encode(PipelineStage::Graphics);
    transport
        .register_content_hashed_graphics_pipeline(
            handle,
            library,
            "c54_vertex",
            &state,
            table_abi(),
        )
        .expect("the descriptor-address pipeline registers");
}

/// One pass, one triangle, with the source view bound at `offset`.
fn pass(pipeline: u64, offset: u64, length: u64, sequence: u32) -> SubmissionV3 {
    SubmissionV3 {
        sequence,
        list: None,
        commands: vec![
            CommandV3::BeginRenderPass(BeginRenderPass {
                colors: vec![ColorAttachment {
                    view_format: 0,
                    allocation_id: TARGET,
                    generation: 1,
                    mip_level: 0,
                    slice: 0,
                    load: LoadOp::Clear,
                    store: StoreOp::Store,
                    clear_color: CLEAR_FLOAT,
                }],
                depth_stencil: None,
            }),
            CommandV3::SetGraphicsPipeline(PipelineRef {
                pipeline_id: pipeline,
            }),
            CommandV3::SetViewport(Viewport {
                x: 0.0,
                y: 0.0,
                width: f64::from(EDGE),
                height: f64::from(EDGE),
                near: 0.0,
                far: 1.0,
            }),
            CommandV3::SetScissor(ScissorRect {
                x: 0,
                y: 0,
                width: EDGE,
                height: EDGE,
            }),
            CommandV3::SetPrimitiveTopology(PrimitiveTopology::TriangleList),
            CommandV3::SetDescriptorTable(DescriptorTableV3 {
                set: 0,
                base_register: 0,
                kind: DescriptorKind::Srv,
                bindings: vec![DescriptorTableEntryV3::Buffer(BufferBinding {
                    allocation_id: SOURCE,
                    generation: 1,
                    offset,
                    length,
                })],
            }),
            CommandV3::Draw(DrawState {
                vertex_count: 3,
                instance_count: 1,
                start_vertex: 0,
                start_instance: 0,
            }),
            CommandV3::EndRenderPass,
        ],
    }
}

/// The dword a target column carries (row 0), from a tight RGBA8 readback.
fn column_dword(pixels: &[u8], column: usize) -> u32 {
    let at = column * 4;
    let bytes = &pixels[at..at + 4];
    u32::from(bytes[0])
        | (u32::from(bytes[1]) << 8)
        | (u32::from(bytes[2]) << 16)
        | (u32::from(bytes[3]) << 24)
}

/// The descriptor address the shader itself read out of the argument buffer.
fn dereferenced_address(pixels: &[u8]) -> u64 {
    u64::from(column_dword(pixels, 1)) | (u64::from(column_dword(pixels, 2)) << 32)
}

fn device_name(transport: &DirectMetalTransport) -> String {
    transport
        .device_info()
        .ok()
        .map(|info| {
            let end = info
                .name
                .iter()
                .position(|&byte| byte == 0)
                .unwrap_or(info.name.len());
            String::from_utf8_lossy(&info.name[..end]).into_owned()
        })
        .unwrap_or_else(|| "unknown".to_string())
}

#[test]
fn a_byte_aligned_descriptor_address_reads_its_own_bytes() {
    let layer = std::env::var("MTL_DEBUG_LAYER").unwrap_or_default();
    if layer != "1" {
        eprintln!(
            "c54align note: MTL_DEBUG_LAYER={layer:?}; the validated run requires \
             MTL_DEBUG_LAYER=1 and `Metal API Validation Enabled` in the captured output"
        );
    }
    let dir = TempDir::new("c54-align");
    let Some(library) = compile_metallib(dir.path()) else {
        eprintln!("PARTIAL: Apple Metal toolchain (metal/metallib) not found; proof skipped");
        return;
    };
    let transport = match DirectMetalTransport::new() {
        Ok(transport) => transport,
        Err(error) => {
            eprintln!("PARTIAL: no Metal device available ({error}); proof skipped");
            return;
        }
    };
    register_pipeline(&transport, &library, PIPELINE_U32, "c54_fragment");
    register_pipeline(&transport, &library, PIPELINE_BYTES, "c54_byte_fragment");
    eprintln!(
        "c54align detail: device={} layer={:?} pixels={EDGE}x{EDGE} stride=24 field=address@0",
        device_name(&transport),
        layer
    );

    // Two distinct sentinels four bytes apart: `base + 0` is what a rounded
    // (masked) 8-byte address would read; `base + 4` is the view's first dword.
    let mut page = HostPage::new(PAGE_BYTES);
    page.write(0, &SENTINEL_NEIGHBOUR.to_le_bytes());
    page.write(4, &SENTINEL_VIEW.to_le_bytes());
    let base = page.base();
    assert_eq!(base % 8, 0, "the zero-copy page base is page aligned");
    // SAFETY: the page is a live 16 KiB-aligned allocation that outlives the
    // transport's submissions.
    let source = unsafe { transport.register_zerocopy(page.ptr.cast::<u8>(), PAGE_BYTES) }
        .expect("source page registers");

    let target = transport
        .create_render_target_2d(EDGE, EDGE, victory_metal::macos::render::PixelFormat::Rgba8Unorm)
        .expect("colour target creates");
    let target_handle = transport
        .register_render_target(&target)
        .expect("target registers");
    let allocations = HashMap::from([
        ((SOURCE, 1u32), source),
        ((TARGET, 1u32), VmBufferId(target_handle.0)),
    ]);

    // Case 1: the 4-byte component address (`base + 4`, 4 mod 8).
    let offset = 4u64;
    device::reset_buffer_range_miss_census();
    let reply = transport
        .submit_v3(
            &pass(PIPELINE_U32, offset, BINDING_LENGTH, 1),
            &allocations,
        )
        .expect("a 4-byte-aligned descriptor address executes");
    assert_eq!(
        reply.status,
        ReplyStatus::Ok,
        "the host must accept the guest's 4-byte-aligned address"
    );
    transport.wait_for_gpu().expect("case 1 completes");
    let pixels = transport
        .read_render_target_bytes(&target)
        .expect("case 1 readback");
    let unaligned = column_dword(&pixels, 0);
    let unaligned_address = dereferenced_address(&pixels);
    assert_eq!(unaligned, SENTINEL_VIEW, "case=unaligned-accepted observed");
    assert_eq!(
        unaligned_address % 4,
        0,
        "the shader's own address is 4-byte aligned"
    );
    assert_eq!(
        unaligned_address % 8,
        4,
        "the shader's own address really is 4 mod 8 (base + 4)"
    );
    assert!(
        device::buffer_range_miss_census().is_empty(),
        "a legal 4-byte address must not enter the refusal census"
    );
    eprintln!(
        "c54align verdict: case=unaligned-accepted address=0x{unaligned_address:x} \
         cpu_page=0x{base:x} offset={offset} residue={} tail=0x{SENTINEL_VIEW:x} \
         observed=0x{unaligned:x} matches={}",
        unaligned_address % 8,
        u8::from(unaligned == SENTINEL_VIEW),
    );

    // Case 2: the control. The same table at the aligned base reads the
    // neighbour, which is exactly what a rounded address would have produced.
    let reply = transport
        .submit_v3(&pass(PIPELINE_U32, 0, BINDING_LENGTH, 2), &allocations)
        .expect("the aligned control executes");
    assert_eq!(reply.status, ReplyStatus::Ok);
    transport.wait_for_gpu().expect("case 2 completes");
    let pixels = transport
        .read_render_target_bytes(&target)
        .expect("case 2 readback");
    let aligned = column_dword(&pixels, 0);
    let aligned_address = dereferenced_address(&pixels);
    assert_eq!(aligned, SENTINEL_NEIGHBOUR, "case=aligned-control observed");
    assert_eq!(
        aligned_address % 8,
        0,
        "the control's own address is the 8-byte-aligned base"
    );
    assert_eq!(
        unaligned_address,
        aligned_address + offset,
        "the two descriptors name the same buffer 4 bytes apart"
    );
    assert_ne!(
        aligned, unaligned,
        "the two sentinels must not be confused: the view case really reads base + 4"
    );
    eprintln!(
        "c54align verdict: case=aligned-control address=0x{aligned_address:x} \
         cpu_page=0x{base:x} offset=0 residue={} tail=0x{SENTINEL_NEIGHBOUR:x} \
         observed=0x{aligned:x} matches={}",
        aligned_address % 8,
        u8::from(aligned == SENTINEL_NEIGHBOUR),
    );

    // Cases 3 and 4: sub-4 addresses, the residues the pre-Cycle-53 global
    // 4-byte rule used to refuse. A byte pointer reads the four bytes at the
    // exact address, so a 16-bit (`offset = 2`) or 8-bit (`offset = 1`) typed
    // view lands on its own data.
    for (sequence, case, offset, expected) in [
        (3u32, "halfword-aligned", 2u64, BYTES_AT_2),
        (4, "byte-aligned", 1, BYTES_AT_1),
    ] {
        let reply = transport
            .submit_v3(
                &pass(PIPELINE_BYTES, offset, BINDING_LENGTH, sequence),
                &allocations,
            )
            .unwrap_or_else(|error| panic!("{case} executes: {error}"));
        assert_eq!(reply.status, ReplyStatus::Ok, "{case} status");
        transport.wait_for_gpu().expect("the sub-4 case completes");
        let pixels = transport
            .read_render_target_bytes(&target)
            .expect("the sub-4 case readback");
        let observed = column_dword(&pixels, 0);
        let address = dereferenced_address(&pixels);
        assert_eq!(observed, expected, "{case} observed");
        assert_eq!(
            address,
            aligned_address + offset,
            "{case}: the descriptor names base + {offset}"
        );
        eprintln!(
            "c54align verdict: case={case} address=0x{address:x} cpu_page=0x{base:x} \
             offset={offset} residue={} tail=0x{expected:x} observed=0x{observed:x} \
             matches={}",
            address % 8,
            u8::from(observed == expected),
        );
    }

    // Case 5: the null address keeps its own named refusal.
    let mut table = DescriptorTableBuilder::new(DescriptorTableKind::ShaderResourceView);
    let error = table
        .push_address(0)
        .expect_err("a zero descriptor address is still refused");
    assert!(
        error.to_string().contains("descriptor address must be nonzero"),
        "the null address keeps its own word: {error}"
    );
    eprintln!(
        "c54align verdict: case=zero-refused refused=1 word=\"descriptor address must be nonzero\""
    );

    // Case 6: a range past the registered backing is still refused end to end,
    // by name, with the reply and the census bucket.
    device::reset_buffer_range_miss_census();
    let reply = transport
        .submit_v3(
            &pass(PIPELINE_U32, 0, PAGE_BYTES as u64 + 4, 5),
            &allocations,
        )
        .expect("an over-long descriptor range answers a reply");
    assert_eq!(
        reply.status,
        ReplyStatus::UnknownHandle,
        "an over-long range is refused, not clamped"
    );
    let census = device::buffer_range_miss_census();
    let bucket = census
        .iter()
        .find(|row| row.site == "descriptor-table")
        .unwrap_or_else(|| panic!("the refused table names its site: {census:?}"));
    assert_eq!(bucket.why, "past-the-end", "the census names the reason");
    assert_eq!(bucket.offset, 0);
    assert_eq!(bucket.length, PAGE_BYTES as u64 + 4);
    eprintln!(
        "c54align verdict: case=range-refused status=UnknownHandle site={} why={} \
         offset={} length={} refused=1",
        bucket.site, bucket.why, bucket.offset, bucket.length
    );
}
