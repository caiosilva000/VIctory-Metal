//! C55: the `+4294967296` term in `no shared xmem range for
//! 0x44a00000+4294967296`, and the rule that a null handle is never a binding.
//!
//! Boots 176–178 logged, immediately before the `+0x23cf683` null write:
//!
//! ```text
//! a translated table entry could not be resolved
//!   error=no shared xmem range for 0x44a00000+4294967296
//! ```
//!
//! The `2^32` looked like a 32-bit component carried into a 64-bit sum. It is
//! not: `4294967296` is exactly [`MAX_RESOURCE_LEN`] (`1 << 32`), the wire's
//! largest binding length, and the only guest-side producer of that exact value
//! is the raw RDNA 2 buffer-descriptor decode, which saturates
//! `NUM_RECORDS × STRIDE` and clamps it to the wire maximum. `0x44a00000` is a
//! real guest address in the same boot (the same range is refused separately as
//! `title-mapped address has no host-visible backing`), so the length, not the
//! address, is at the cap.
//!
//! These tests are unit-level and touch no device, window or GPU.

use std::sync::Mutex;

use victory_gpu::native_metal::bindings::{
    self, DescriptorEntry, DescriptorSlot, GuestBinding, GuestMapping, GuestRange, GuestRangeResolver,
    ResolveError,
};
use victory_metal::wire::MAX_RESOURCE_LEN;
use victory_metal::wire_v3::DescriptorKind;

/// The page the guest range resolver rounds backing windows to.
const PAGE: u64 = 64 * 1024;

/// The address every one of the three boots named.
const LOGGED_ADDRESS: u64 = 0x44a0_0000;

/// One raw RDNA 2 buffer descriptor (`V#`) as 32-byte words.
fn buffer_descriptor(address: u64, stride: u64, records: u64) -> [u32; 8] {
    let mut words = [0u32; 8];
    words[0] = address as u32;
    // Bits 15:0 hold address bits 47:32; bits 29:16 hold STRIDE.
    words[1] = (address >> 32) as u32 & 0xFFFF | ((stride as u32) & 0x3FFF) << 16;
    words[2] = records as u32;
    words
}

/// The live buffer binding a raw descriptor decodes to.
fn decoded_binding(words: &[u32; 8]) -> GuestBinding {
    match bindings::rdna2_view_descriptor_slot(words) {
        DescriptorSlot::Live(_, binding) => binding,
        other => panic!("a buffer descriptor must decode live, got {other:?}"),
    }
}

/// A resolver that answers every range as unbacked and records what it was
/// asked for, so a test can prove the exact `(address, len)` pair that reached
/// the share table.
#[derive(Default)]
struct Unbacked {
    asked: Mutex<Vec<(u64, u64)>>,
}

impl Unbacked {
    fn asked(&self) -> Vec<(u64, u64)> {
        self.asked.lock().unwrap_or_else(|error| error.into_inner()).clone()
    }
}

impl GuestRangeResolver for Unbacked {
    fn resolve(&self, address: u64, len: u64) -> Result<GuestRange, ResolveError> {
        self.asked
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .push((address, len));
        Err(ResolveError::Unmapped { address, len })
    }

    fn retain(&self, _: &GuestRange) -> Result<u64, ResolveError> {
        Err(ResolveError::Retain("a test range has no pin"))
    }

    fn retire(&self, _: u64) -> Result<(), ResolveError> {
        Err(ResolveError::Retire("a test pin was never taken"))
    }

    fn mappings(&self) -> Vec<GuestMapping> {
        Vec::new()
    }
}

/// A resolver that answers one share window of `size` bytes at byte offset 0.
struct OneWindow {
    size: u64,
    asked: Mutex<Vec<(u64, u64)>>,
}

impl GuestRangeResolver for OneWindow {
    fn resolve(&self, address: u64, len: u64) -> Result<GuestRange, ResolveError> {
        self.asked
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .push((address, len));
        Ok(GuestRange {
            allocation_id: 7,
            generation: victory_metal::guest_ipc::REGISTRATION_GENERATION,
            byte_offset: 0,
            size: self.size,
        })
    }

    fn retain(&self, _: &GuestRange) -> Result<u64, ResolveError> {
        Ok(1)
    }

    fn retire(&self, _: u64) -> Result<(), ResolveError> {
        Ok(())
    }
}

/// The `2^32` is the wire's length cap, not a carry out of a 32-bit sum:
/// `NUM_RECORDS × STRIDE` for an unbounded descriptor is far above `1 << 32`,
/// and the decoded binding length is exactly [`MAX_RESOURCE_LEN`].
#[test]
fn the_four_gib_length_is_the_wire_cap_not_a_32_bit_carry() {
    assert_eq!(MAX_RESOURCE_LEN, 1 << 32);
    assert_eq!(MAX_RESOURCE_LEN, u64::from(u32::MAX) + 1);

    // An unbounded descriptor (`NUM_RECORDS = 0xFFFFFFFF`, stride 4), the
    // encoding a dynamic buffer resource uses for "to the end".
    let words = buffer_descriptor(LOGGED_ADDRESS, 4, u64::from(u32::MAX));
    let binding = decoded_binding(&words);

    assert_eq!(binding.address, LOGGED_ADDRESS, "the address is not truncated");
    assert_eq!(
        binding.len,
        MAX_RESOURCE_LEN,
        "the length is the wire cap, not 2^32 worth of address bits"
    );
    assert!(
        binding.len > u64::from(u32::MAX),
        "a length above a 32-bit range survives the decode"
    );
    // What the descriptor itself asks for, in 64 bits: the clamp is the reason
    // the reported length is exactly 2^32.
    let requested = 4u64 * u64::from(u32::MAX);
    assert!(requested > MAX_RESOURCE_LEN, "the descriptor overshoots the cap");
    assert_ne!(requested, MAX_RESOURCE_LEN, "the cap, not the product, is 2^32");
}

/// The address is composed from all 48 bits a `V#` carries, so a value with
/// bit 32 set is not folded back into the low half (the failure mode the
/// `+4294967296` was suspected of).
#[test]
fn a_descriptor_address_keeps_its_high_bits() {
    for high in [0u64, 1, 0xFFFF] {
        let address = LOGGED_ADDRESS | high << 32;
        let words = buffer_descriptor(address, 4, 16);
        assert_eq!(
            decoded_binding(&words).address,
            address,
            "the 48-bit address is composed, not truncated to 32 bits"
        );
    }
}

/// A descriptor whose product is below the cap keeps its exact 64-bit length
/// (here 4,000,000,000 bytes, above `2^31`): no rounding, no truncation.
#[test]
fn a_bounded_descriptor_length_is_kept_exactly() {
    let stride = 4_000u64;
    let records = 1_000_000u64;
    let words = buffer_descriptor(LOGGED_ADDRESS, stride, records);
    let binding = decoded_binding(&words);
    assert_eq!(binding.len, stride * records);
    assert!(binding.len > 1 << 31 && binding.len < MAX_RESOURCE_LEN);
}

/// The refusal line the boots logged is exactly this pair, formatted by the
/// share resolver's own error: `0x44a00000` plus `4294967296`.
#[test]
fn the_logged_refusal_is_this_exact_pair() {
    let error = ResolveError::Unmapped {
        address: LOGGED_ADDRESS,
        len: MAX_RESOURCE_LEN,
    };
    assert_eq!(
        error.to_string(),
        "no shared xmem range for 0x44a00000+4294967296"
    );
}

/// The decoded length reaches the share resolver verbatim: the table encoder
/// does not re-fit it into 32 bits, and the resolver's refusal is what the
/// boot logged.
#[test]
fn the_decoded_length_reaches_the_resolver_verbatim() {
    let words = buffer_descriptor(LOGGED_ADDRESS, 4, u64::from(u32::MAX));
    let binding = decoded_binding(&words);
    let resolver = Unbacked::default();

    let error = bindings::descriptor_table_typed(
        &resolver,
        0x1000,
        0,
        0,
        DescriptorKind::Srv,
        &[DescriptorEntry::Buffer(binding)],
    )
    .unwrap_err();

    assert_eq!(
        resolver.asked(),
        vec![(LOGGED_ADDRESS, MAX_RESOURCE_LEN)],
        "the share table was asked for the exact 64-bit pair"
    );
    assert_eq!(
        error.to_string(),
        "no shared xmem range for 0x44a00000+4294967296"
    );
}

/// A descriptor the resolver can back produces a binding whose wire length is
/// the same 64-bit value: the cap is a refusal bound, not a value the encoder
/// re-derives.
#[test]
fn a_backed_descriptor_keeps_its_64_bit_wire_length() {
    // 3.93 GB, above `2^31` and a whole number of share pages.
    const BACKED: u64 = PAGE * 60_000;
    let words = buffer_descriptor(LOGGED_ADDRESS, 4_096, 960_000);
    let binding = decoded_binding(&words);
    assert_eq!(binding.len, BACKED);
    let resolver = OneWindow {
        size: BACKED,
        asked: Mutex::new(Vec::new()),
    };

    let (table, tokens) = bindings::descriptor_table_typed(
        &resolver,
        0x1000,
        0,
        0,
        DescriptorKind::Srv,
        &[DescriptorEntry::Buffer(binding)],
    )
    .expect("a backed range resolves")
    .into_parts();

    assert_eq!(tokens.len(), 1);
    match &table.bindings[0] {
        victory_metal::wire_v3::DescriptorTableEntryV3::Buffer(encoded) => {
            assert_eq!(encoded.length, BACKED);
            assert!(encoded.length > 1 << 31, "a 64-bit length, not a u32");
            assert_eq!(encoded.offset, 0);
        }
        other => panic!("a buffer entry stays a buffer, got {other:?}"),
    }
}

/// A length larger than the backing window is refused by name even when the
/// address is backed: the wire's 4 GiB cap alone never makes a range bindable,
/// so the `+4294967296` refusal was a real refusal and not a lost address bit.
#[test]
fn a_length_past_the_backing_window_is_refused() {
    let words = buffer_descriptor(LOGGED_ADDRESS, 4, u64::from(u32::MAX));
    let binding = decoded_binding(&words);
    let resolver = OneWindow {
        size: PAGE,
        asked: Mutex::new(Vec::new()),
    };
    let error = bindings::descriptor_table_typed(
        &resolver,
        0x1000,
        0,
        0,
        DescriptorKind::Srv,
        &[DescriptorEntry::Buffer(binding)],
    )
    .unwrap_err();
    assert_eq!(
        error.to_string(),
        "invalid guest binding: the guest range leaves the backing window it resolved to"
    );
}

/// A zero address or length is a named refusal, never a binding of address 0:
/// the Wire frame must not carry a range the host would read as "no resource".
#[test]
fn a_zero_descriptor_range_is_refused_by_name() {
    let resolver = OneWindow {
        size: PAGE,
        asked: Mutex::new(Vec::new()),
    };
    for binding in [
        GuestBinding { address: 0, len: 64 },
        GuestBinding { address: LOGGED_ADDRESS, len: 0 },
        GuestBinding {
            address: LOGGED_ADDRESS,
            len: MAX_RESOURCE_LEN + 1,
        },
    ] {
        let error = bindings::descriptor_table_typed(
            &resolver,
            0x1000,
            0,
            0,
            DescriptorKind::Srv,
            &[DescriptorEntry::Buffer(binding)],
        )
        .unwrap_err();
        assert!(
            matches!(error, ResolveError::Invalid(_) | ResolveError::Unsupported(_)),
            "a null or oversized range is refused, got {error}"
        );
        assert!(
            error.to_string().contains("zero") || error.to_string().contains("too large"),
            "the refusal names the reason: {error}"
        );
    }
    assert!(
        resolver.asked.lock().unwrap().is_empty(),
        "a refused range never reaches the share table"
    );
}
