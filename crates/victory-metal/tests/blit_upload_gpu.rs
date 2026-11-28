//! Hardware proof for the ADR-069 texture upload path (host half).
//!
//! Every case uploads bytes generated in this test through
//! [`TextureRegistry::upload_texture_region`] (which encodes
//! `blit::upload_texture_bytes`) and reads them back through the same pitched
//! shared-buffer blit, then compares the exact texel bytes. Cases:
//!
//! 1. RGBA8UNORM 2D with a row pitch that is not the exact row size (6 texels,
//!    32-byte pitch) into a sub-rectangle origin of `(1, 1, 0)`.
//! 2. RGBA16F 2D, every 8-byte texel compared byte for byte.
//! 3. BC1 and BC3 2D, every block byte compared (skipped with a clear message
//!    when the device rejects BC textures).
//! 4. One depth slice of a 3D RGBA8 texture.
//! 5. `copy_texture_region` 2D -> 2D preserves a sub-rectangle.
//!
//! The tests take `/tmp/victory-gpu.lock` themselves (an atomic `mkdir`) and
//! run with `--test-threads=1` directly, never under `.swarm/bin/gpu-lock`:
//!
//! ```text
//! export PATH="/opt/homebrew/opt/rustup/bin:$PATH"
//! cargo test --locked -p victory-metal --target aarch64-apple-darwin \
//!   --test blit_upload_gpu -- --test-threads=1 --nocapture
//! ```
//!
//! With no Metal device, or when another run holds the lock, a case prints
//! `PARTIAL` and returns instead of failing.

#![cfg(target_os = "macos")]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, SystemTime};

use victory_metal::macos::device::DirectMetalTransport;
use victory_metal::macos::registry::{
    TextureDesc, TextureDimension, TextureFormat, TextureRegistry, TextureSubresource, TextureUsage,
};

// ------------------------------------------------------------------ GPU lock

struct GpuLock {
    path: PathBuf,
}

impl GpuLock {
    /// Takes `/tmp/victory-gpu.lock` (an atomic `mkdir`), reclaiming a lock
    /// whose recorded PID is gone. `None` after five minutes of a live holder.
    fn acquire() -> Option<Self> {
        let path = PathBuf::from("/tmp/victory-gpu.lock");
        let deadline = SystemTime::now() + Duration::from_secs(300);
        loop {
            match fs::create_dir(&path) {
                Ok(()) => {
                    let pid = std::process::id();
                    let _ = fs::write(path.join("owner"), format!("{pid} 0\n"));
                    return Some(Self { path });
                }
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                    if lock_is_stale(&path) {
                        let _ = fs::remove_dir_all(&path);
                        continue;
                    }
                    if SystemTime::now() >= deadline {
                        return None;
                    }
                    std::thread::sleep(Duration::from_secs(1));
                }
                Err(_) => return None,
            }
        }
    }
}

impl Drop for GpuLock {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn lock_is_stale(path: &Path) -> bool {
    let owner = fs::read_to_string(path.join("owner")).unwrap_or_default();
    let pid = owner
        .split_whitespace()
        .next()
        .and_then(|pid| pid.parse::<u32>().ok());
    let Some(pid) = pid else {
        // No parseable owner: reclaim only an old directory.
        return fs::metadata(path)
            .and_then(|metadata| metadata.modified())
            .ok()
            .and_then(|modified| modified.elapsed().ok())
            .is_some_and(|age| age > Duration::from_secs(900));
    };
    !Command::new("kill")
        .args(["-0", &pid.to_string()])
        .status()
        .map(|status| status.success())
        .unwrap_or(false)
}

/// Takes the GPU lock and opens the device, or prints `PARTIAL` and returns.
fn gpu(case: &str) -> Option<(GpuLock, DirectMetalTransport)> {
    let Some(lock) = GpuLock::acquire() else {
        eprintln!("PARTIAL {case}: another GPU run holds /tmp/victory-gpu.lock; proof skipped");
        return None;
    };
    let Some(transport) = DirectMetalTransport::new().ok() else {
        eprintln!("PARTIAL {case}: no Metal device is available; proof skipped");
        return None;
    };
    Some((lock, transport))
}

// --------------------------------------------------------------- descriptors

fn desc(
    width: u32,
    height: u32,
    depth: u32,
    dimension: TextureDimension,
    format: TextureFormat,
    usage: TextureUsage,
) -> TextureDesc {
    TextureDesc {
        width,
        height,
        depth,
        mip_levels: 1,
        sample_count: 1,
        array_layers: 1,
        dimension,
        format,
        usage,
        label: None,
    }
}

fn rgba8(width: u32, height: u32) -> TextureDesc {
    desc(
        width,
        height,
        1,
        TextureDimension::D2,
        TextureFormat::Rgba8Unorm,
        TextureUsage::sampled(),
    )
}

fn level0() -> TextureSubresource {
    TextureSubresource::single(0, 0)
}

fn first_texel(bytes: &[u8], bytes_per_row: usize, row: usize, x: usize) -> [u8; 4] {
    let base = row * bytes_per_row + x * 4;
    [
        bytes[base],
        bytes[base + 1],
        bytes[base + 2],
        bytes[base + 3],
    ]
}

// --------------------------------------------------------------- case 1: RGBA8

#[test]
fn rgba8_padded_pitch_and_sub_rectangle_upload_is_exact() {
    const EDGE: u32 = 8;
    const WIDTH: u32 = 6;
    const HEIGHT: u32 = 5;
    let Some((_lock, transport)) = gpu("rgba8") else {
        return;
    };
    let mut registry = TextureRegistry::new(&transport).expect("texture registry");
    registry
        .register(1, rgba8(EDGE, EDGE))
        .expect("8x8 RGBA8 texture must create");

    // Background: a full-level upload writes every texel so the sub-rectangle
    // case has a known value outside its box.
    let background = [0x11u8, 0x22, 0x33, 0xFF];
    let mut background_bytes = vec![0u8; (EDGE * EDGE * 4) as usize];
    for texel in background_bytes.chunks_exact_mut(4) {
        texel.copy_from_slice(&background);
    }
    registry
        .upload_texture_region(
            1,
            level0(),
            &background_bytes,
            (EDGE * 4) as usize,
            [0, 0, 0],
            [EDGE, EDGE, 1],
        )
        .expect("full-level background upload must complete");

    // Foreground: 6x5 texels with a 32-byte pitch (exact row is 24 bytes).
    let pitch = 32usize;
    let foreground = |x: u32, y: u32| [0x80 + x as u8, 0x40 + y as u8, 0x00, 0xFF];
    let mut foreground_bytes = vec![0xA5u8; pitch * HEIGHT as usize];
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let base = y as usize * pitch + x as usize * 4;
            foreground_bytes[base..base + 4].copy_from_slice(&foreground(x, y));
        }
    }
    registry
        .upload_texture_region(
            1,
            level0(),
            &foreground_bytes,
            pitch,
            [1, 1, 0],
            [WIDTH, HEIGHT, 1],
        )
        .expect("sub-rectangle upload with a padded pitch must complete");

    let read = registry
        .read_texture_region(1, level0(), [0, 0, 0], [EDGE, EDGE, 1])
        .expect("RGBA8 readback must complete");
    assert_eq!(read.bytes.len(), read.bytes_per_row * EDGE as usize);
    for y in 0..EDGE {
        for x in 0..EDGE {
            let inside = (1..1 + WIDTH).contains(&x) && (1..1 + HEIGHT).contains(&y);
            let expected = if inside {
                foreground(x - 1, y - 1)
            } else {
                background
            };
            assert_eq!(
                first_texel(&read.bytes, read.bytes_per_row, y as usize, x as usize),
                expected,
                "texel ({x},{y})"
            );
        }
    }
    eprintln!(
        "put rgba8unorm 8x8 <- {WIDTH}x{HEIGHT} at (1,1) pitch {pitch}: \
         first {:?} last {:?} exit 0",
        first_texel(&read.bytes, read.bytes_per_row, 1, 1),
        first_texel(
            &read.bytes,
            read.bytes_per_row,
            1 + HEIGHT as usize - 1,
            WIDTH as usize
        )
    );
}

// -------------------------------------------------------------- case 2: RGBA16F

#[test]
fn rgba16f_upload_preserves_every_half_float_byte() {
    const WIDTH: u32 = 5;
    const HEIGHT: u32 = 3;
    let Some((_lock, transport)) = gpu("rgba16f") else {
        return;
    };
    let mut registry = TextureRegistry::new(&transport).expect("texture registry");
    registry
        .register(
            2,
            desc(
                WIDTH,
                HEIGHT,
                1,
                TextureDimension::D2,
                TextureFormat::Rgba16Float,
                TextureUsage::sampled(),
            ),
        )
        .expect("RGBA16F texture must create");

    // Every half is a distinct bit pattern (1.0 + index) so a byte swap or a
    // 32-bit reinterpretation changes the readback.
    let pitch = (WIDTH * 8) as usize;
    let mut source = vec![0u8; pitch * HEIGHT as usize];
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            for channel in 0..4u32 {
                let bits: u16 = 0x3C00 + (y * WIDTH * 4 + x * 4 + channel) as u16;
                let base = y as usize * pitch + (x as usize * 4 + channel as usize) * 2;
                source[base..base + 2].copy_from_slice(&bits.to_le_bytes());
            }
        }
    }
    registry
        .upload_texture_region(2, level0(), &source, pitch, [0, 0, 0], [WIDTH, HEIGHT, 1])
        .expect("RGBA16F upload must complete");

    let read = registry
        .read_texture_region(2, level0(), [0, 0, 0], [WIDTH, HEIGHT, 1])
        .expect("RGBA16F readback must complete");
    for y in 0..HEIGHT as usize {
        assert_eq!(
            &read.bytes[y * read.bytes_per_row..y * read.bytes_per_row + pitch],
            &source[y * pitch..(y + 1) * pitch],
            "RGBA16F row {y}"
        );
    }
    eprintln!(
        "put rgba16float {WIDTH}x{HEIGHT} pitch {pitch}: first texel 16 bytes {:?} exit 0",
        &read.bytes[..16]
    );
}

// ---------------------------------------------------------- case 3: BC1 / BC3

fn block_case(
    format: TextureFormat,
    block_bytes: usize,
    label: &str,
    id: u64,
) -> Option<(GpuLock, DirectMetalTransport, TextureRegistry)> {
    const EDGE: u32 = 8;
    let (lock, transport) = gpu(label)?;
    if !transport.format_support().bc_texture_compression {
        eprintln!("PARTIAL {label}: device reports no BC texture compression; proof skipped");
        return None;
    }
    let mut registry = TextureRegistry::new(&transport).expect("texture registry");
    if let Err(error) = registry.register(
        id,
        desc(
            EDGE,
            EDGE,
            1,
            TextureDimension::D2,
            format,
            TextureUsage::sampled(),
        ),
    ) {
        eprintln!("PARTIAL {label}: device rejected the format: {error}; proof skipped");
        return None;
    }
    // An 8x8 texture is 2x2 blocks: two block rows of `edge_blocks * block_bytes`.
    let pitch = (EDGE as usize / 4) * block_bytes;
    let mut source = vec![0u8; pitch * (EDGE as usize / 4)];
    for (index, byte) in source.iter_mut().enumerate() {
        *byte = (0x40u16.wrapping_add(index as u16) & 0xFF) as u8;
    }
    registry
        .upload_texture_region(id, level0(), &source, pitch, [0, 0, 0], [EDGE, EDGE, 1])
        .expect("block-compressed upload must complete");
    let read = registry
        .read_texture_region(id, level0(), [0, 0, 0], [EDGE, EDGE, 1])
        .expect("block-compressed readback must complete");
    for row in 0..(EDGE as usize / 4) {
        assert_eq!(
            &read.bytes[row * read.bytes_per_row..row * read.bytes_per_row + pitch],
            &source[row * pitch..(row + 1) * pitch],
            "{label} block row {row}"
        );
    }
    eprintln!(
        "put {label} 8x8 pitch {pitch}: first block bytes {:?} last block bytes {:?} exit 0",
        &read.bytes[..block_bytes],
        &read.bytes[(EDGE as usize / 4 - 1) * read.bytes_per_row
            ..(EDGE as usize / 4 - 1) * read.bytes_per_row + block_bytes]
    );
    Some((lock, transport, registry))
}

#[test]
fn bc1_upload_preserves_every_block_byte() {
    let Some((_lock, _transport, _registry)) = block_case(TextureFormat::Bc1Rgba, 8, "bc1", 3)
    else {
        return;
    };
}

#[test]
fn bc3_upload_preserves_every_block_byte() {
    let Some((_lock, _transport, _registry)) = block_case(TextureFormat::Bc3Rgba, 16, "bc3", 4)
    else {
        return;
    };
}

// -------------------------------------------------------------- case 4: 3D slice

#[test]
fn one_3d_slice_uploads_exactly() {
    const EDGE: u32 = 4;
    const DEPTH: u32 = 3;
    let Some((_lock, transport)) = gpu("texture3d") else {
        return;
    };
    let mut registry = TextureRegistry::new(&transport).expect("texture registry");
    registry
        .register(
            5,
            desc(
                EDGE,
                EDGE,
                DEPTH,
                TextureDimension::D3,
                TextureFormat::Rgba8Unorm,
                TextureUsage::sampled(),
            ),
        )
        .expect("3D RGBA8 texture must create");

    // Fill depth slice 1 with a pattern; slices 0 and 2 stay untouched (their
    // private-texture contents are undefined, so only slice 1 is asserted).
    let pitch = (EDGE * 4) as usize;
    let mut source = vec![0u8; pitch * EDGE as usize];
    for y in 0..EDGE {
        for x in 0..EDGE {
            let base = y as usize * pitch + x as usize * 4;
            source[base..base + 4].copy_from_slice(&[0x70 + x as u8, 0x90 + y as u8, 0xC0, 0xFF]);
        }
    }
    registry
        .upload_texture_region(5, level0(), &source, pitch, [0, 0, 1], [EDGE, EDGE, 1])
        .expect("one 3D slice upload must complete");

    let read = registry
        .read_texture_region(5, level0(), [0, 0, 1], [EDGE, EDGE, 1])
        .expect("3D slice readback must complete");
    for y in 0..EDGE as usize {
        assert_eq!(
            &read.bytes[y * read.bytes_per_row..y * read.bytes_per_row + pitch],
            &source[y * pitch..(y + 1) * pitch],
            "3D slice z=1 row {y}"
        );
    }
    eprintln!(
        "put texture3d 4x4x3 z=1 pitch {pitch}: first texel {:?} exit 0",
        first_texel(&read.bytes, read.bytes_per_row, 0, 0)
    );
}

// ------------------------------------------------------ case 5: 2D -> 2D copy

#[test]
fn copy_texture_region_preserves_a_sub_rectangle() {
    const EDGE: u32 = 8;
    let Some((_lock, transport)) = gpu("copy_region") else {
        return;
    };
    let mut registry = TextureRegistry::new(&transport).expect("texture registry");
    registry
        .register(6, rgba8(EDGE, EDGE))
        .expect("source texture");
    registry
        .register(7, rgba8(EDGE, EDGE))
        .expect("destination texture");

    let pitch = (EDGE * 4) as usize;
    let mut source = vec![0u8; pitch * EDGE as usize];
    for y in 0..EDGE {
        for x in 0..EDGE {
            let base = y as usize * pitch + x as usize * 4;
            source[base..base + 4].copy_from_slice(&[x as u8, y as u8, 0x5A, 0xFF]);
        }
    }
    registry
        .upload_texture_region(6, level0(), &source, pitch, [0, 0, 0], [EDGE, EDGE, 1])
        .expect("source upload");

    let background = [0x08u8, 0x09, 0x0A, 0xFF];
    let mut destination = vec![0u8; pitch * EDGE as usize];
    for texel in destination.chunks_exact_mut(4) {
        texel.copy_from_slice(&background);
    }
    registry
        .upload_texture_region(7, level0(), &destination, pitch, [0, 0, 0], [EDGE, EDGE, 1])
        .expect("destination background upload");

    // Copy source (2,3) size (3,2) to destination (4,1).
    registry
        .copy_region(
            (6, level0()),
            [2, 3, 0],
            (7, level0()),
            [4, 1, 0],
            [3, 2, 1],
        )
        .expect("2D -> 2D sub-rectangle copy must complete");

    let read = registry
        .read_texture_region(7, level0(), [0, 0, 0], [EDGE, EDGE, 1])
        .expect("destination readback");
    for y in 0..EDGE as usize {
        for x in 0..EDGE as usize {
            let inside = (4..7).contains(&x) && (1..3).contains(&y);
            let expected = if inside {
                let source_base = (y - 1 + 3) * pitch + (x - 4 + 2) * 4;
                [
                    source[source_base],
                    source[source_base + 1],
                    source[source_base + 2],
                    source[source_base + 3],
                ]
            } else {
                background
            };
            assert_eq!(
                first_texel(&read.bytes, read.bytes_per_row, y, x),
                expected,
                "destination texel ({x},{y})"
            );
        }
    }
    eprintln!(
        "copy_texture_region 8x8 (2,3)+(3,2) -> (4,1): first {:?} last {:?} exit 0",
        first_texel(&read.bytes, read.bytes_per_row, 1, 4),
        first_texel(&read.bytes, read.bytes_per_row, 2, 6)
    );
}
