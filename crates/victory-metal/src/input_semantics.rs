//! Optional semantic identities immediately before a guest VMVD chunk.
//!
//! Each identity contains a 128-bit BLAKE3 digest of the ASCII-case-folded
//! name and the little-endian semantic index. Identities follow declaration
//! order. The host removes this metadata before decoding pipeline state for
//! the Metal registry. No semantic strings enter traces.

/// Serialized identity length.
pub const ID_LEN: usize = 20;
/// Footer marking the optional list of identities.
pub const MAGIC: [u8; 4] = *b"VMIS";

/// Stable identity for a D3D input element.
pub fn identity(name: &[u8], index: u32) -> [u8; ID_LEN] {
    let mut id = [0; ID_LEN];
    let name = name.to_ascii_uppercase();
    id[..16].copy_from_slice(&blake3::hash(&name).as_bytes()[..16]);
    id[16..].copy_from_slice(&index.to_le_bytes());
    id
}
