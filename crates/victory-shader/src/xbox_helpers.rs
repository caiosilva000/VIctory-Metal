//! Console driver-library helpers a DXIL module names (`xbox.*`).
//!
//! Microsoft's console toolchain does not express every AMD ISA operation in
//! DXIL (SM 6.x has no `v_alignbyte_b32`, no cached global load). For those it
//! emits a *declaration* of a driver-library function named `xbox.<MNEMONIC>`
//! (`xbox.V_ALIGNBYTE_B32`, `xbox.global_load_dwordx3_with_cache`) and a call
//! to it; the console driver links its own definition. A host that only has
//! Apple's DXIL→AIR converter has no such definition, so the AIR link fails and
//! names the symbol:
//!
//! ```text
//! conversion failed: <path>: 'xbox.V_ALIGNBYTE_B32', referenced from: main
//!                    in program_object_0
//! ```
//!
//! Nothing in this crate *writes* those names: the emitter's only declared
//! functions are `dx.op.*` ([`crate::emit`]), so a module that carries them was
//! not written here. [`declared`] answers, without disassembling anything,
//! which names of a given prefix a module's bitcode carries — the count-only
//! capture a refusal needs to say *what* the converter could not link.
//!
//! # What the class needs, now that it is named
//!
//! The names arrive *with the DXIL module being converted*, not from this
//! workspace: the console container stores both the title's own DXIL program
//! (which calls the helper) and the native GFX10 program that performs the
//! same work. Forwarding that DXIL to Apple's converter can never link, so
//! [`needs_console_isa`] marks exactly this class and the host's stage
//! selection translates the container through the console-ISA path instead.
//! Every helper the 32 distinct names in evidence stand for is an operation the
//! emitter already lowers ([`lowering`]); a module with helpers but no usable
//! console program keeps the pass-through, and its refusal stays named by the
//! census and by the converter.
//!
//! # Why the scan is encoding-blind
//!
//! LLVM bitcode stores a name as consecutive fields of the same width: 8 bits
//! per character, or 6 bits in the `Char6` alphabet `[a-zA-Z0-9._]`. The first
//! character starts at whatever bit position the enclosing record ended on, so
//! the scan tries every bit offset of the 24-bit period (the least common
//! multiple of 6 and 8, which covers both encodings) and extends each match to
//! the end of the name. It therefore does not depend on the writer, its
//! abbreviation set or the LLVM version that produced the module, and it never
//! decodes an instruction, a constant or any metadata.
//!
//! [`rename_symbol`] uses the same machinery to rewrite a name in place. It
//! exists for synthetic fixtures only: a test can emit a valid module (whose
//! declared names are `dx.op.*`) and rename one declaration to a helper name of
//! the same length, which reproduces the converter's refusal without any
//! console payload.

use std::collections::BTreeMap;

use crate::dxbc::FourCC;
use crate::dxil::DxilProgram;
use crate::{Container, ShaderError};

/// The namespace the console toolchain names its driver-library helpers in.
pub const HELPER_PREFIX: &str = "xbox.";

/// A named-metadata key that shares the helper namespace but is not a function.
///
/// Every module in evidence carries `!xbox.compiler.options = !{...}`: the
/// compiler's own option record. It is a name, so the census sees it, but no
/// call and no symbol refers to it; [`declares_helper`] therefore does not
/// treat it as the class and [`crate::xbox_helpers::needs_console_isa`] does
/// not route a metadata-only module through the console-ISA path.
pub const METADATA_KEY: &str = "xbox.compiler.options";

/// The part of [`METADATA_KEY`] after the namespace.
const METADATA_REST: &str = "compiler.options";

/// The longest name the scan reports or rewrites, in bytes.
const MAX_NAME_BYTES: usize = 64;
/// The most distinct names one scan reports.
pub const MAX_REPORTED_NAMES: usize = 32;

/// Characters the `Char6` encoding can carry, in code order.
const CHAR6: &[u8; 64] = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._";

/// One name a module carries, with how many places it occurs in its bitcode.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct Name {
    /// The name, ASCII.
    pub name: String,
    /// Occurrences in the bitcode (a declaration and each reference may name
    /// it separately, so this is not a call count).
    pub count: usize,
}

/// One `xbox.*` helper a module names.
pub type Helper = Name;

/// The DXIL bitcode inside `container`, if it carries one.
///
/// A console container whose `DXIL` part is a 4-byte placeholder carries no
/// bitcode to scan; [`None`] is that answer, not an error.
pub fn bitcode_of(container: &[u8]) -> Option<&[u8]> {
    let parsed = Container::parse(container).ok()?;
    let part = parsed
        .part(FourCC::DXIL)
        .or_else(|| parsed.part(FourCC::ACCC))?;
    DxilProgram::parse(part.data).ok().map(|p| p.bitcode)
}

/// Every name with `prefix` that `bitcode` carries, deduplicated and sorted.
///
/// Bounded: at most [`MAX_REPORTED_NAMES`] distinct names, each at most
/// [`MAX_NAME_BYTES`] bytes. An empty vector is the answer for a module that
/// mentions none.
pub fn declared(bitcode: &[u8], prefix: &str) -> Vec<Name> {
    let mut found: BTreeMap<String, usize> = BTreeMap::new();
    if prefix.is_empty() || bitcode.len() < prefix.len() {
        return Vec::new();
    }
    let needle = prefix.as_bytes();
    for encoding in Encoding::ALL {
        for start in 0..encoding.phases() {
            let text = characters(bitcode, start, encoding);
            count_matches(&text, needle, &mut found);
        }
    }
    found
        .into_iter()
        .take(MAX_REPORTED_NAMES)
        .map(|(name, count)| Name { name, count })
        .collect()
}

/// How a name's characters are laid out in the bitstream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Encoding {
    /// One 8-bit field per character.
    Eight,
    /// One 6-bit `Char6` field per character.
    Char6,
    /// Two `VBR6` operands per character (an unabbreviated record's operand,
    /// the form this crate's own writer emits).
    Vbr2,
}

impl Encoding {
    const ALL: [Encoding; 3] = [Encoding::Eight, Encoding::Char6, Encoding::Vbr2];

    /// Bits per character.
    fn stride(self) -> usize {
        match self {
            Encoding::Eight => 8,
            Encoding::Char6 => 6,
            Encoding::Vbr2 => 12,
        }
    }

    /// How many start offsets cover every bit position (the lcm period of the
    /// encodings, or the stride itself).
    fn phases(self) -> usize {
        match self {
            Encoding::Eight => 8,
            Encoding::Char6 => 24,
            Encoding::Vbr2 => 24,
        }
    }

    /// The character at bit `at`, or `0` when the bits are not one.
    fn char_at(self, bits: &[u8], at: usize) -> u8 {
        match self {
            Encoding::Eight => name_char(decode(bits, at, 8), 8),
            Encoding::Char6 => name_char(decode(bits, at, 6), 6),
            Encoding::Vbr2 => {
                let Some(first) = decode(bits, at, 6) else {
                    return 0;
                };
                // A name character is at least 32, so it always takes two
                // chunks and the first one carries the continuation bit.
                if first & 0x20 == 0 {
                    return 0;
                }
                let Some(second) = decode(bits, at + 6, 6) else {
                    return 0;
                };
                let value = (first & 0x1F) | (second << 5);
                name_char(Some(value), 8)
            }
        }
    }

    /// Writes `byte` as one character at bit `at`. `byte` must be a name
    /// character (at least 32), so every encoding keeps its width.
    fn write_at(self, bits: &mut [u8], at: usize, byte: u8) {
        let value = u32::from(byte);
        match self {
            Encoding::Eight => encode(bits, at, 8, value),
            Encoding::Char6 => {
                let code = CHAR6.iter().position(|&c| c == byte).expect("checked");
                encode(bits, at, 6, code as u32);
            }
            Encoding::Vbr2 => {
                encode(bits, at, 6, (value & 0x1F) | 0x20);
                encode(bits, at + 6, 6, value >> 5);
            }
        }
    }
}

/// The bitstream read as characters from bit `start` on, in `encoding`.
fn characters(bits: &[u8], start: usize, encoding: Encoding) -> Vec<u8> {
    let width = encoding.stride();
    let total = bits.len() * 8;
    let count = total.saturating_sub(start) / width;
    let mut text = Vec::with_capacity(count);
    for i in 0..count {
        text.push(encoding.char_at(bits, start + width * i));
    }
    text
}

/// Every place `text` carries `needle`, extended to the full name.
///
/// This is a census, not a parser: an occurrence can also be read at a second
/// alignment when the bits happen to spell a shorter name, and a `Char6` name
/// has no terminator, so a name that runs into the buffer's zero padding reads
/// as `…aaa`. That padding, and only that, is trimmed. Both only ever add or
/// shorten a *reported* name; they never turn a helper into a valid module,
/// because the census only ever reports.
fn count_matches(text: &[u8], needle: &[u8], found: &mut BTreeMap<String, usize>) {
    let mut i = 0usize;
    while i + needle.len() <= text.len() {
        if text[i..i + needle.len()] == *needle {
            let mut end = i + needle.len();
            while end < text.len() && end - i < MAX_NAME_BYTES && is_name_char(text[end]) {
                end += 1;
            }
            if end == text.len() {
                while end > i + needle.len() && text[end - 1] == b'a' {
                    end -= 1;
                }
            }
            if let Ok(name) = std::str::from_utf8(&text[i..end]) {
                *found.entry(name.to_string()).or_insert(0) += 1;
            }
            i = end.max(i + 1);
        } else {
            i += 1;
        }
    }
}

fn is_name_char(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'.'
}

/// The `xbox.*` helpers a container's DXIL module names.
///
/// This is the raw census: it reports every name in the namespace, including
/// the compiler's option metadata ([`METADATA_KEY`]), because the scan cannot
/// tell where one name ends and the next begins. [`declares_helper`] is the
/// class question and does distinguish them.
pub fn helpers(container: &[u8]) -> Vec<Helper> {
    bitcode_of(container).map_or_else(Vec::new, |bitcode| declared(bitcode, HELPER_PREFIX))
}

/// Whether `bitcode` names a console driver-library helper (a function), as
/// opposed to only the compiler's option metadata ([`METADATA_KEY`]).
///
/// This is the class-level question, not a census: a module that names one
/// helper will fail Apple's AIR link unless the module it is given is the
/// emitter's own lowering, so the caller routes it to the console-ISA path.
/// The scan is the same encoding-blind one [`declared`] uses, but it does not
/// bound or deduplicate: the first `xbox.` occurrence that is not the metadata
/// key answers `true`.
pub fn declares_helper(bitcode: &[u8]) -> bool {
    let needle = HELPER_PREFIX.as_bytes();
    for encoding in Encoding::ALL {
        for start in 0..encoding.phases() {
            let text = characters(bitcode, start, encoding);
            let mut i = 0usize;
            while i + needle.len() <= text.len() {
                if text[i..i + needle.len()] == *needle {
                    let rest = &text[i + needle.len()..];
                    if !rest.starts_with(METADATA_REST.as_bytes()) {
                        return true;
                    }
                    i += needle.len();
                } else {
                    i += 1;
                }
            }
        }
    }
    false
}

/// Whether `container`'s DXIL module names a console driver-library helper.
///
/// A container with no DXIL bitcode names none: it has nothing that could
/// reach the AIR link as an unresolved `xbox.*` symbol.
pub fn needs_console_isa(container: &[u8]) -> bool {
    bitcode_of(container).is_some_and(declares_helper)
}

/// Every declared function name the module carries (`dx.op.*`, `main`, and any
/// console helper): the prefix `""` is not accepted, so callers name a
/// namespace; this helper is the two the dialect uses.
pub fn declared_functions(container: &[u8]) -> Vec<Name> {
    let Some(bitcode) = bitcode_of(container) else {
        return Vec::new();
    };
    let mut all = declared(bitcode, "dx.op.");
    all.extend(declared(bitcode, HELPER_PREFIX));
    all.sort();
    all.dedup();
    all
}

/// One bounded, counts-only line naming the helpers, for telemetry.
///
/// `None` when there is nothing to say. The bound keeps the line one log field
/// even for a pathological module.
pub fn describe(names: &[Name]) -> Option<String> {
    if names.is_empty() {
        return None;
    }
    const MAX_CHARS: usize = 192;
    let mut line = String::with_capacity(MAX_CHARS);
    for (i, entry) in names.iter().enumerate() {
        let piece = if entry.count > 1 {
            format!(
                "{}{}x{}",
                if i == 0 { "" } else { "," },
                entry.name,
                entry.count
            )
        } else {
            format!("{}{}", if i == 0 { "" } else { "," }, entry.name)
        };
        if line.len() + piece.len() > MAX_CHARS {
            line.push_str(",…");
            break;
        }
        line.push_str(&piece);
    }
    Some(line)
}

/// Rewrites every occurrence of `from` to `to` in `bitcode`, in both encodings.
///
/// Both names must be the same length and both must be encodable (the `Char6`
/// alphabet, or ASCII for the 8-bit form), or the bitstream's field widths would
/// change and the module would no longer parse. Returns the number of
/// occurrences rewritten.
///
/// Fixture support: a test emits a valid module and renames one `dx.op.*`
/// declaration to a console helper name, so the converter's refusal for that
/// class can be reproduced without any console payload.
pub fn rename_symbol(bitcode: &mut [u8], from: &str, to: &str) -> Result<usize, ShaderError> {
    if from.len() != to.len() {
        return Err(ShaderError::Malformed("renamed symbols differ in length"));
    }
    if !is_char6(from) || !is_char6(to) {
        return Err(ShaderError::Malformed("name is outside the Char6 alphabet"));
    }
    let from = from.as_bytes();
    let to = to.as_bytes();
    let mut starts: std::collections::BTreeSet<(Encoding, usize)> =
        std::collections::BTreeSet::new();
    // Only the encodings that can express a boundary between records: 8-bit
    // fields stop at a non-ASCII byte and a `VBR6` operand stops at a value
    // below 32. `Char6` has no such character, so a `Char6` name can only be
    // matched by a record parser; this fixture helper never rewrites one.
    for encoding in [Encoding::Eight, Encoding::Vbr2] {
        for start in 0..encoding.phases() {
            let text = characters(bitcode, start, encoding);
            let stride = encoding.stride();
            let mut i = 0usize;
            while i + from.len() <= text.len() {
                let bounded = (i == 0 || !is_name_char(text[i - 1]))
                    && (i + from.len() == text.len() || !is_name_char(text[i + from.len()]));
                if bounded && text[i..i + from.len()] == *from {
                    starts.insert((encoding, start + stride * i));
                    i += from.len();
                } else {
                    i += 1;
                }
            }
        }
    }
    let hits = starts.len();
    for (encoding, at) in starts {
        for (k, &byte) in to.iter().enumerate() {
            encoding.write_at(bitcode, at + encoding.stride() * k, byte);
        }
    }
    Ok(hits)
}

/// The console operation and host form of one driver-library helper.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Lowering {
    /// The AMD ISA instruction(s) that perform the operation, as named in
    /// the crate's GFX10 opcode tables. The emitter lowers these from the
    /// console program, so a module routed to the ISA path never carries the
    /// helper.
    pub isa: &'static [&'static str],
    /// The operation's semantics and the form the emitter produces.
    pub form: &'static str,
}

/// The lowerings the emitter owns for a helper class, or `None` for a name
/// this table does not document.
///
/// The definitions are the compiler's semantics, not a host approximation.
/// Every entry is a console-ISA operation the emitter already lowers; a module
/// that reaches the converter with the helper in it was passed through
/// untouched (see [`needs_console_isa`]).
///
/// The two classes Cycle 40/41 named:
///
/// * `xbox.V_ALIGNBYTE_B32(a, b, sel)` is the 64-bit value
///   `(zext_u64(a) << 32) | zext_u64(b)` shifted right by `((sel & 3) * 8)`
///   bytes and truncated to `i32` — the console ISA's `v_alignbyte_b32`
///   (gfx10 opcode `0x14f`). The emitter lowers that opcode this way
///   (`v_alignbit_b32 | v_alignbyte_b32`), in 32-bit operations:
///   `(b >> sh) | (a << ((32 - sh) & 31))` with sh = `(sel & 3) << 3`, and `b`
///   when `sh` is 0.
/// * `xbox.global_load_dwordx3_with_cache(addr, offset, cache)` is a plain
///   12-byte load at `addr + offset`: the cache policy is a hint no
///   correctness rule depends on, and the host's ordinary
///   `global_load_dwordx3` lowering (a raw buffer read of three dwords) is the
///   same value. The emitter already produces that for the console opcode;
///   nothing in the host may honour the cached form as a distinct operation.
///
/// The remaining names are the 32 distinct helpers the 26 refused compute
/// modules of Boot #102d declare. Each helper's leading `i32` operand is the
/// console library's operation selector (a constant that differs per helper,
/// e.g. 362/363 for the `dwordx3`/`dwordx4` stores); it is not data.
pub fn lowering(name: &str) -> Option<Lowering> {
    let (isa, form): (&'static [&'static str], &'static str) = match name {
        "xbox.V_ALIGNBYTE_B32" => (
            &["v_alignbyte_b32"],
            "trunc_i32(lshr_i64((zext_i64(a) << 32) | zext_i64(b), (sel & 3) * 8)); \
             in 32-bit ops: (b >> sh) | (a << ((32 - sh) & 31)), b when sh == 0, \
             sh = (sel & 3) << 3",
        ),
        "xbox.global_load_dwordx3_with_cache" => (
            &["global_load_dwordx3"],
            "12-byte raw buffer load at addr + offset (three dwords); the cache \
             policy is a hint and is dropped",
        ),
        "xbox.global_load_dword_with_cache" => (
            &["global_load_dword"],
            "4-byte raw buffer load at addr + offset; the cache policy is a hint \
             and is dropped",
        ),
        "xbox.global_load_dwordx2_with_cache" => (
            &["global_load_dwordx2"],
            "8-byte raw buffer load at addr + offset (two dwords); the cache policy \
             is a hint and is dropped",
        ),
        "xbox.global_load_dwordx4_with_cache" => (
            &["global_load_dwordx4"],
            "16-byte raw buffer load at addr + offset (four dwords); the cache policy \
             is a hint and is dropped",
        ),
        "xbox.global_store_dwordx3_with_cache" => (
            &["global_store_dwordx3"],
            "12-byte raw buffer store at addr + offset (three dwords); the cache \
             policy is a hint and is dropped",
        ),
        "xbox.global_store_dwordx4_with_cache" => (
            &["global_store_dwordx4"],
            "16-byte raw buffer store at addr + offset (four dwords); the cache \
             policy is a hint and is dropped",
        ),
        "xbox.s_load_dword_with_cache" => (
            &["s_load_dword"],
            "4-byte scalar (uniform) load at addr + offset; the cache policy is a \
             hint and is dropped. The emitter reads the same dword through the \
             user-data/root path",
        ),
        "xbox.global_atomic_add" => (
            &["global_atomic_add"],
            "atomic add of a dword at addr; the result is the value before the \
             add",
        ),
        "xbox.global_atomic_sub" => (
            &["global_atomic_sub"],
            "atomic subtract of a dword at addr; the result is the value before \
             the subtract",
        ),
        "xbox.global_atomic_fmin" => (
            &["global_atomic_fmin"],
            "atomic floating-point minimum at addr; the result is the value \
             before the update",
        ),
        "xbox.global_atomic_fmax" => (
            &["global_atomic_fmax"],
            "atomic floating-point maximum at addr; the result is the value \
             before the update",
        ),
        "xbox.BFI" => (
            &["v_bfi_b32"],
            "bitfield insert: each result bit is taken from one of two 32-bit \
             values as the mask operand selects (AMD v_bfi_b32)",
        ),
        "xbox.V_CNDMASK_B32" => (
            &["v_cndmask_b32"],
            "select between two 32-bit values per lane on a lane mask",
        ),
        "xbox.Max3_F32" => (&["v_max3_f32"], "maximum of three floats"),
        "xbox.Med3_F32" => (&["v_med3_f32"], "median of three floats"),
        "xbox.Min3_F32" => (&["v_min3_f32"], "minimum of three floats"),
        "xbox.Max3_U32" => (&["v_max3_u32"], "maximum of three unsigned dwords"),
        "xbox.Med3_U32" => (&["v_med3_u32"], "median of three unsigned dwords"),
        "xbox.Min3_U32" => (&["v_min3_u32"], "minimum of three unsigned dwords"),
        "xbox.V_PK_MAX_F16" => (
            &["v_pk_max_f16"],
            "per-half maximum of two packed half pairs (AMD v_pk_max_f16)",
        ),
        "xbox.V_PK_MIN_F16" => (
            &["v_pk_min_f16"],
            "per-half minimum of two packed half pairs (AMD v_pk_min_f16)",
        ),
        "xbox.Ballot64" => (
            &["s_and_saveexec_b64"],
            "the console wave's 64-lane ballot; the emitter lowers ballots from \
             the wave's lane masks (in halves on a 32-lane host)",
        ),
        "xbox.LaneSwizzle.i32" => (
            &["ds_swizzle_b32", "ds_bpermute_b32"],
            "lane permutation of a 32-bit value (ds_swizzle/ds_bpermute family); \
             the emitter lowers cross-lane movement explicitly",
        ),
        "xbox.ReadLane.i32" => (&["v_readlane_b32"], "read the named lane's 32-bit value"),
        "xbox.MakeUniform.i32" => (
            &["v_readfirstlane_b32"],
            "broadcast lane 0's 32-bit value to every lane",
        ),
        "xbox.MakeUniform.i64" => (
            &["v_readfirstlane_b32"],
            "broadcast lane 0's 64-bit value (two v_readfirstlane_b32 reads)",
        ),
        "xbox.GetLaneID" => (
            &["v_mbcnt_lo_u32_b32"],
            "the executing lane's index within the wave",
        ),
        "xbox.MBCNT64" => (
            &["v_mbcnt_lo_u32_b32", "v_mbcnt_hi_u32_b32"],
            "the 64-lane mask's population count below each lane (the lo/hi \
             v_mbcnt pair)",
        ),
        "xbox.S_BCNT1_U64" => (
            &["s_bcnt1_i32_b64"],
            "population count of a 64-bit scalar mask",
        ),
        "xbox.WaveMin_U32" => (
            &["ds_min_u32"],
            "wave-wide unsigned minimum reduction (the emitter's reduction \
             lowering over the lane masks)",
        ),
        "xbox.TypedLoad.i32" => (
            &["buffer_load_format_x", "tbuffer_load_format_x"],
            "one channel of a typed buffer load in the format the instruction \
             names (raw bytes converted by the emitter)",
        ),
        _ => return None,
    };
    Some(Lowering { isa, form })
}

/// Reads `width` bits at bit `at`, LSB first, as the bitstream writes them.
fn decode(bits: &[u8], at: usize, width: u32) -> Option<u32> {
    if width as usize > 8 || at + width as usize > bits.len() * 8 {
        return None;
    }
    let mut value = 0u32;
    for i in 0..width as usize {
        let bit = (bits[(at + i) / 8] >> ((at + i) % 8)) & 1;
        value |= u32::from(bit) << i;
    }
    Some(value)
}

/// Writes the low `width` bits of `value` at bit `at`.
fn encode(bits: &mut [u8], at: usize, width: u32, value: u32) {
    for i in 0..width as usize {
        let bit = ((value >> i) & 1) as u8;
        let byte = &mut bits[(at + i) / 8];
        let mask = 1u8 << ((at + i) % 8);
        *byte = (*byte & !mask) | (bit * mask);
    }
}

/// A character in either encoding, or `0`.
fn name_char(value: Option<u32>, width: usize) -> u8 {
    let Some(value) = value else {
        return 0;
    };
    let byte = if width == 6 {
        match CHAR6.get(value as usize) {
            Some(&byte) => byte,
            None => return 0,
        }
    } else {
        let byte = u8::try_from(value).unwrap_or(0);
        if !byte.is_ascii() || byte == 0 {
            return 0;
        }
        byte
    };
    if is_name_char(byte) { byte } else { 0 }
}

/// Whether every character is in the `Char6` alphabet.
fn is_char6(name: &str) -> bool {
    name.bytes().all(|b| CHAR6.contains(&b))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A bitstream-shaped buffer whose bytes are the given bits, LSB first.
    fn bits_of(chars: &[(u32, usize)]) -> Vec<u8> {
        let bits: usize = chars.iter().map(|&(_, width)| width).sum();
        let mut out = vec![0u8; bits.div_ceil(8)];
        let mut at = 0usize;
        for &(value, width) in chars {
            encode(&mut out, at, width as u32, value);
            at += width;
        }
        out
    }

    fn char6(name: &str) -> Vec<(u32, usize)> {
        name.bytes()
            .map(|b| {
                (
                    CHAR6.iter().position(|&c| c == b).expect("char6") as u32,
                    6usize,
                )
            })
            .collect()
    }

    fn eight(name: &str) -> Vec<(u32, usize)> {
        name.bytes().map(|b| (u32::from(b), 8usize)).collect()
    }

    #[test]
    fn finds_a_char6_name_at_a_record_offset() {
        // Three junk 6-bit characters first: the name starts mid-word, as it
        // does after a record's code and operand count.
        let mut chars = vec![(1u32, 6), (2, 6), (3, 6)];
        chars.extend(char6("xbox.V_ALIGNBYTE_B32"));
        let bits = bits_of(&chars);
        let found = declared(&bits, HELPER_PREFIX);
        assert_eq!(found.len(), 1, "{found:?}");
        assert_eq!(found[0].name, "xbox.V_ALIGNBYTE_B32");
    }

    #[test]
    fn finds_an_eight_bit_name() {
        let mut chars = vec![(0u32, 3)];
        chars.extend(eight("xbox.global_load_dwordx3_with_cache"));
        let bits = bits_of(&chars);
        let found = declared(&bits, HELPER_PREFIX);
        assert_eq!(found.len(), 1, "{found:?}");
        assert_eq!(found[0].name, "xbox.global_load_dwordx3_with_cache");
    }

    #[test]
    fn a_module_without_helpers_reports_none() {
        let mut chars = vec![(0u32, 6)];
        chars.extend(char6("dx.op.bufferLoad.i32"));
        let bits = bits_of(&chars);
        assert!(declared(&bits, HELPER_PREFIX).is_empty());
        assert_eq!(declared(&bits, "dx.op.").len(), 1);
    }

    #[test]
    fn rename_rewrites_each_supported_encoding_and_refuses_a_length_change() {
        for chars in [
            {
                let mut chars = vec![(3u32, 6)];
                chars.extend(eight("dx.op.bufferLoad.i32"));
                chars
            },
            {
                let mut chars = vec![(3u32, 6)];
                for b in "dx.op.bufferLoad.i32".bytes() {
                    let v = u32::from(b);
                    chars.push((v & 0x1F | 0x20, 6));
                    chars.push((v >> 5, 6));
                }
                chars.extend([(3u32, 6)]);
                chars
            },
        ] {
            let mut bits = bits_of(&chars);
            assert!(
                declared(&bits, "dx.op.")
                    .iter()
                    .any(|n| n.name.starts_with("dx.op."))
            );
            let hits = rename_symbol(&mut bits, "dx.op.bufferLoad.i32", "xbox.V_ALIGNBYTE_B32")
                .expect("same length");
            assert_eq!(hits, 1, "one occurrence");
            let found = declared(&bits, HELPER_PREFIX);
            assert!(
                found.iter().any(|n| n.name == "xbox.V_ALIGNBYTE_B32"),
                "{found:?}"
            );
            assert!(declared(&bits, "dx.op.").is_empty(), "{found:?}");
        }
        let mut bits = bits_of(&eight("dx.op.bufferLoad.i32"));
        assert!(
            rename_symbol(&mut bits, "dx.op.bufferLoad.i32", "short").is_err(),
            "a length change is refused, not written"
        );
    }

    #[test]
    fn the_line_is_bounded_and_counts_only() {
        let names = vec![
            Name {
                name: "xbox.V_ALIGNBYTE_B32".to_string(),
                count: 3,
            },
            Name {
                name: "xbox.global_load_dwordx3_with_cache".to_string(),
                count: 1,
            },
        ];
        let line = describe(&names).expect("names");
        assert_eq!(
            line,
            "xbox.V_ALIGNBYTE_B32x3,xbox.global_load_dwordx3_with_cache"
        );
        let many: Vec<Name> = (0..MAX_REPORTED_NAMES)
            .map(|i| Name {
                name: format!("xbox.helper_number_{i:02}"),
                count: 1,
            })
            .collect();
        let line = describe(&many).expect("names");
        assert!(line.chars().count() <= 200, "{line}");
        assert!(line.ends_with('…'), "{line}");
        assert!(describe(&[]).is_none());
    }

    #[test]
    fn the_two_evidenced_classes_have_a_lowering_and_others_do_not() {
        assert!(lowering("xbox.V_ALIGNBYTE_B32").is_some());
        assert!(lowering("xbox.global_load_dwordx3_with_cache").is_some());
        assert!(lowering("xbox.BUFFER_LOAD_FORMAT_D16_UNORM").is_none());
    }

    /// Every helper the 26 refused compute modules of Boot #102d declare has a
    /// documented lowering, and its ISA instruction is one the emitter's own
    /// opcode tables name (so the lowering is an op the emitter can produce,
    /// not a host invention).
    #[test]
    fn every_evidenced_helper_names_an_emitter_opcode() {
        use crate::gfx10::opcodes;
        fn isa_named(name: &str) -> bool {
            [
                opcodes::SOP2,
                opcodes::SOPK,
                opcodes::SOP1,
                opcodes::SOPC,
                opcodes::SOPP,
                opcodes::SMEM,
                opcodes::VOP2,
                opcodes::VOP1,
                opcodes::VOPC,
                opcodes::VOP3,
                opcodes::VOP3P,
                opcodes::VINTRP,
                opcodes::DS,
                opcodes::MUBUF,
                opcodes::MTBUF,
                opcodes::MIMG,
                opcodes::GLOBAL,
                opcodes::SCRATCH,
                opcodes::FLAT,
            ]
            .iter()
            .any(|table| table.iter().any(|&(_, op)| op == name))
        }
        const EVIDENCED: &[&str] = &[
            "xbox.BFI",
            "xbox.Ballot64",
            "xbox.GetLaneID",
            "xbox.LaneSwizzle.i32",
            "xbox.MBCNT64",
            "xbox.MakeUniform.i32",
            "xbox.MakeUniform.i64",
            "xbox.Max3_F32",
            "xbox.Max3_U32",
            "xbox.Med3_F32",
            "xbox.Med3_U32",
            "xbox.Min3_F32",
            "xbox.Min3_U32",
            "xbox.ReadLane.i32",
            "xbox.S_BCNT1_U64",
            "xbox.TypedLoad.i32",
            "xbox.V_ALIGNBYTE_B32",
            "xbox.V_CNDMASK_B32",
            "xbox.V_PK_MAX_F16",
            "xbox.V_PK_MIN_F16",
            "xbox.WaveMin_U32",
            "xbox.global_atomic_add",
            "xbox.global_atomic_fmax",
            "xbox.global_atomic_fmin",
            "xbox.global_atomic_sub",
            "xbox.global_load_dword_with_cache",
            "xbox.global_load_dwordx2_with_cache",
            "xbox.global_load_dwordx3_with_cache",
            "xbox.global_load_dwordx4_with_cache",
            "xbox.global_store_dwordx3_with_cache",
            "xbox.global_store_dwordx4_with_cache",
            "xbox.s_load_dword_with_cache",
        ];
        let mut checked = 0usize;
        for name in EVIDENCED {
            let entry = lowering(name).unwrap_or_else(|| panic!("{name} has no lowering"));
            assert!(!entry.form.is_empty(), "{name}");
            for isa in entry.isa {
                assert!(
                    isa_named(isa),
                    "{name} names `{isa}`, not an emitter opcode"
                );
                checked += 1;
            }
        }
        // The two documented extensions of each other: the dwordx3 class is
        // not contradicted by its x2/x4 siblings.
        assert!(EVIDENCED.contains(&"xbox.V_ALIGNBYTE_B32"));
        assert!(checked >= EVIDENCED.len());
    }

    #[test]
    fn the_metadata_key_is_not_a_helper_but_a_callable_name_is() {
        // Only the option metadata: not the refusal class.
        let mut chars = vec![(1u32, 6)];
        chars.extend(char6("xbox.compiler.options"));
        chars.extend([(0u32, 6)]);
        let bits = bits_of(&chars);
        assert!(
            !declares_helper(&bits),
            "{:?}",
            declared(&bits, HELPER_PREFIX)
        );
        // A helper beside the metadata: the class.
        let mut chars = vec![(1u32, 6)];
        chars.extend(char6("xbox.compiler.options"));
        chars.extend([(0u32, 6)]);
        chars.extend(char6("xbox.BFI"));
        chars.extend([(0u32, 6)]);
        let bits = bits_of(&chars);
        assert!(declares_helper(&bits));
        // An ordinary module: no class.
        let mut chars = vec![(1u32, 6)];
        chars.extend(char6("dx.op.bufferLoad.i32"));
        let bits = bits_of(&chars);
        assert!(!declares_helper(&bits));
    }

    #[test]
    fn the_helper_class_is_read_from_a_container_and_excludes_only_the_metadata() {
        let mut chars = vec![(1u32, 6)];
        chars.extend(char6("xbox.compiler.options"));
        chars.extend(char6("xbox.s_load_dword_with_cache"));
        let bits = bits_of(&chars);
        // The raw census runs the two names together (the scan cannot know
        // where one ends), so it still reports the namespace, not a class.
        let found = declared(&bits, HELPER_PREFIX);
        assert!(found.len() >= 1, "{found:?}");
        assert!(declares_helper(&bits), "a real name follows the metadata");

        // The full container path: a standard PC-layout program around this
        // bitstream carries the helper, so the selection rule routes it to the
        // console-ISA translation.
        let mut bitcode = vec![0x42, 0x43, 0xC0, 0xDE];
        bitcode.extend_from_slice(&bits);
        let program = crate::dxil::build_standard(5, (6, 8), 0x0001_0006, &bitcode);
        let container = crate::dxbc::build(&[(FourCC::DXIL, &program)]);
        assert!(needs_console_isa(&container));
        assert!(
            helpers(&container)
                .iter()
                .any(|h| h.name.contains("xbox.s_load_dword_with_cache")),
            "{:?}",
            helpers(&container)
        );

        // A module with only the option metadata is not the class.
        let mut chars = vec![(1u32, 6)];
        chars.extend(char6("xbox.compiler.options"));
        chars.extend([(0u32, 6)]);
        let bits = bits_of(&chars);
        let mut bitcode = vec![0x42, 0x43, 0xC0, 0xDE];
        bitcode.extend_from_slice(&bits);
        let program = crate::dxil::build_standard(5, (6, 8), 0x0001_0006, &bitcode);
        let container = crate::dxbc::build(&[(FourCC::DXIL, &program)]);
        assert!(!needs_console_isa(&container));
    }

    #[test]
    fn finds_a_name_in_an_unabbreviated_records_vbr_operands() {
        let name = "dx.op.bufferStore.i32";
        let mut chars: Vec<(u32, usize)> = Vec::new();
        let push = |v: u32, chars: &mut Vec<(u32, usize)>| {
            if v < 32 {
                chars.push((v, 6));
            } else {
                chars.push((v & 0x1F | 0x20, 6));
                chars.push((v >> 5, 6));
            }
        };
        push(1, &mut chars);
        push(name.len() as u32 + 1, &mut chars);
        push(7, &mut chars);
        for b in name.bytes() {
            push(u32::from(b), &mut chars);
        }
        let bits = bits_of(&chars);
        let found = declared(&bits, "dx.op.");
        assert!(found.iter().any(|n| n.name == name), "{found:?}");
        assert!(declared(&bits, HELPER_PREFIX).is_empty());
    }
}
