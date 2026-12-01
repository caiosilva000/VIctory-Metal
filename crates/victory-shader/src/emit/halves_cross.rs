//! Phase-safe cross-half lowering for a console wave64 on a host whose waves
//! are 32 lanes at most (NVIDIA, Intel; Apple Silicon's simdgroups), and the
//! exact threadgroup budget that bounds it.
//!
//! # The design, in five lines
//!
//! 1. A console wave of 64 lanes is two host waves of 32 inside one
//!    threadgroup: host wave `2w + h` holds console wave `w`'s lanes
//!    `32h..32h + 31`, because the flat thread id is relabelled into a
//!    32-aligned run per host wave (`Lower::relabelled_flat`, in
//!    `lower/halves.rs`). Host lane `n` is console lane `32h + n`, so what a
//!    lane reads of its own half is exact and needs no exchange.
//! 2. What a lane reads of the other half goes through one named threadgroup
//!    array, [`STAGE_NAME`], with [`STAGE_DWORDS_PER_WAVE`] dwords per console
//!    wave of the group: each host wave stores its own copy in the slot of
//!    its own wave and reads its console wave's two slots back.
//! 3. The exchange is one emitter point (`Lower::exchange_halves`) and one
//!    code sequence: `barrier` (with the threadgroup fence) -> store ->
//!    `barrier` (with the threadgroup fence) -> load. The second barrier
//!    publishes the store; the leading barrier separates the load of an
//!    earlier exchange from the store of the next one.
//! 4. The phases cannot interleave: a group barrier is emitted only in a
//!    block `barriers::in_step` (or, for a group that is one console wave,
//!    `in_step_one_wave`) proves every lane of the group runs together, the
//!    same number of times. Where no such block exists the instruction keeps
//!    its refusal word instead of taking a barrier that could hang or read
//!    another pass's value.
//! 5. The budget is exact: `4 * (LDS dwords + 2 * ceil(threads / 64)) <=
//!    32768` bytes of threadgroup memory per pipeline, i.e. 8 bytes of
//!    staging per console wave of the group, at most 128 bytes for the
//!    largest compute group (1,024 threads, 16 console waves).
//!
//! # Where a 64-lane console wave maps
//!
//! The console runs one wave64 per group of 64 consecutive flat thread ids.
//! On a 32-lane host the same flat id runs in a 32-lane wave, so a console
//! wave is two host waves: wave `2w + h` (flat ids `32 (2w + h)` on) holds
//! console wave `w`'s half `h`. `Lower::relabelled_flat` makes that explicit
//! by relabelling the flat id to `32 (2w + h) + n` from the host wave's own
//! first lane; `Lower::console_lane` then recovers `32h + n`, and every
//! within-half read (DPP, `ds_swizzle`, `ds_bpermute_b32`, a lane's own bit of
//! a mask held as a number, `v_writelane_b32`) is exact without an exchange.
//!
//! # Where the exchange happens
//!
//! In [`STAGE_NAME`], a `[n x i32]` in threadgroup address space 3, where
//! `n = 2 * ceil(threads / 64)`: slot `s = flat >> 5` belongs to host wave
//! `s`, so console wave `w`'s half `h` owns slot `2w + h`, and the lower and
//! upper slots of a console wave are `s & !1` and `s | 1`. Each half stores
//! the value it holds (`own`) in its own slot and reads both slots of its
//! console wave back. A value equal in every lane of the group holds both
//! slots in both halves, which is why a ballot of the lanes' bits and a
//! half-wide reduction are each a single `own` per half.
//!
//! A group whose last console wave has no upper half (a group that is not a
//! multiple of 64) has no writer for that wave's upper slot. The exchange
//! reads a written slot there instead (`s & !1`) and selects the identity
//! (`missing`) over it, so every threadgroup read is of a value some lane
//! stored, never of uninitialised staging.
//!
//! # Why the phases cannot interleave
//!
//! A `barrier` in DXIL has group scope: every thread of the group must reach
//! it, or the dispatch hangs. `barriers::in_step` marks only blocks outside
//! the region of every branch whose condition may differ between waves, and
//! `in_step_one_wave` extends that for a group that is one console wave by
//! proving first-lane and lane reads of wave-uniform values. The exchange is
//! emitted only inside such a block (`Lower::across_here`, `Lower::across_at`),
//! and its store and load are in the same block with a barrier on either
//! side, so:
//!
//! * every host wave reaches the same barrier the same number of times, the
//!   same pass through a loop included;
//! * no store of exchange `k + 1` can precede the load of exchange `k` of any
//!   lane (the leading barrier of `k + 1` is after that load);
//! * no load of exchange `k` can precede the store of `k` of any lane (the
//!   second barrier of `k` is after that store, and barriers carry the
//!   threadgroup memory fence, `mem_flags::mem_threadgroup`, mode `1 | 8`).
//!
//! # The families and what stays refused
//!
//! | # | family | admitted | still refused, word unchanged |
//! |---|--------|----------|-------------------------------|
//! | 1 | a lane mask read as data | the ballot of both halves in a `step` block, at the block writing the mask or the block the read starts in | a read in a per-lane region or a loop whose count differs between console waves: `MASK_ACROSS` (`lower::halves::MASK_ACROSS`) |
//! | 2 | LDS one console wave shares without barriers | a group barrier before each read of another lane's write and each overwrite of a read still due, in `step` blocks; a read of the lane's own place (the same address value, offset and width as every write since the last barrier) needs none at all | a read in a block no proof covers, and a read of another lane's dword in such a block: `LDS_ACROSS` (`halves::LDS_ACROSS`) |
//! | 3 | a whole-wave reduction | each half's own operation, the exchange, the combine (a prefix adds the lower half's total in the upper one) | a reduction in a block no proof covers, and the 16-bit form: `REDUCTION_ACROSS` (`halves::REDUCTION_ACROSS`) |
//! | 4 | a first-lane read | the lower half's first lane, exchanged, in a `step` block; no exchange for a wave-uniform value | a per-lane value where no such block exists: `FIRST_ACROSS` (`halves::FIRST_ACROSS`) |
//! | 5 | a lane read that may cross the halves | a constant console lane, or a lane index one value for the group, through the per-half read and exchange | a per-lane lane index (the exchange carries one value per half, not a 64-lane permutation): `LANE_READ_ACROSS` (`halves::LANE_READ_ACROSS`) |
//!
//! The staging budget closes family 3's last case as well: a reduction whose
//! exchange would not fit beside the program's LDS keeps [`NO_STAGE`] rather
//! than overflowing the host's threadgroup memory.
//!
//! # Cycle 57: what the census leaves, and why no barrier block serves it
//!
//! Boot #180's census (`.swarm/logs/c56-boot180/guest.log`) is 92 distinct
//! refusal *sites* — a place and a word, not a shader: `mask-across` 50,
//! `reduction-across` 16, `first-across` 12, the lane-mask class 8,
//! `lane-read-across` 3, `lds-across` 1, plus one mesh and one descriptor site.
//! Every shape admitted above has its read in a block `barriers::in_step`
//! proves; every residual shape's read is in one it does not — a lane branch's
//! region, or a loop whose pass count differs between console waves — where a
//! group barrier is skipped by the lanes that did not take the branch (the
//! dispatch hangs) or separates two passes of one loop (a stale value). **No
//! safe barrier block serves them**, so cycle 57 admits no new shape of these
//! families; the transport left to build is either an address-disjointness
//! proof that two halves never touch one dword, or running a console wave as
//! two lanes per host lane so that no value ever crosses.
//!
//! `victory-shader`'s `tests/c57_wave64_mask_reduce.rs` censuses the families as
//! values (fixtures, verdict lines, the staging bound, and the boot's three
//! counts); `lower/halves.rs`'s
//! `the_residual_refusals_are_blocks_no_barrier_can_enter` proves the `in_step`
//! half of the sentence, family by family. The lane-mask class's two words name
//! no wave size and its sites are `emit::lower`'s mask tables: it is a missing
//! *mask representation*, not a missing barrier.
//!
//! # Family 2's own place
//!
//! A read whose address value, offset and width are the ones every write since
//! the last barrier went to, *by the same lanes*, reads *that lane's* dword,
//! not another lane's: the place is the same in every lane, and a lane's own
//! LDS accesses are ordered without any barrier.
//! `barriers::split_wave_barriers` admits it in a `step` block or outside one,
//! which is what closes a lane's own scratch dword in code no group barrier
//! can reach; a read of *another* lane's dword in such code keeps
//! [`LDS_ACROSS`], and so does a broadcast (a write under a narrower EXEC).
//! Two lanes writing one LDS dword make the console program undefined, so
//! nothing well-defined changes there.
//!
//! # The bound
//!
//! The host's threadgroup memory per group is 32 KiB (the D3D12 and Metal
//! bound). A compute program already declares `LDS dwords` of it for its own
//! `ds_*` accesses; the staging adds `2 dwords` (8 bytes) per console wave of
//! the group and is shared by every exchange in the program, so a pipeline
//! fits when
//!
//! ```text
//! 4 * (LDS dwords + 2 * ceil(threads / 64)) <= 32768
//! ```
//!
//! The largest legal group (1,024 threads, 16 console waves) therefore spends
//! 128 bytes of staging, and a program that declares all 32 KiB of LDS has no
//! room for any cross-half value: it keeps [`NO_STAGE`].

/// Console lanes per wave: a wave64's 64 lanes, two host waves of 32.
const CONSOLE_WAVE: u32 = 64;

/// The threadgroup array the two halves pass values through. It is named in
/// the emitted module (a threadgroup `[n x i32]`), never bound by the host,
/// and sized by [`stage_dwords`].
pub(super) const STAGE_NAME: &str = "half_stage";

/// Dwords of staging one console wave of the group owns: one per half.
pub(super) const STAGE_DWORDS_PER_WAVE: u32 = 2;

/// The threadgroup dwords a compute program may declare, at most: 32 KiB,
/// the D3D12 and Metal threadgroup-memory bound.
pub(super) const GROUP_SHARED_DWORDS: u32 = 8192;

/// Why a cross-half value cannot be passed: the staging does not fit beside
/// the program's own LDS, so the pipeline's threadgroup memory is full.
pub(super) const NO_STAGE: &str =
    "no group-shared memory left to pass values between 32-lane halves";

/// The staging dwords a group of `threads` threads needs: two per console
/// wave, the upper slot of a wave with no upper half included (it is read
/// from a written slot instead, see the module note).
pub(super) fn stage_dwords(threads: u32) -> u32 {
    threads.div_ceil(CONSOLE_WAVE) * STAGE_DWORDS_PER_WAVE
}

/// The staging bytes a group of `threads` threads needs. Reporting and test
/// helper: the bound itself is [`stage_dwords`] against
/// [`GROUP_SHARED_DWORDS`].
#[cfg(test)]
pub(super) fn stage_bytes(threads: u32) -> u32 {
    stage_dwords(threads) * 4
}

/// Whether a group of `threads` threads can pass values between its halves
/// beside `lds_dwords` of LDS: the program-level form of the bound, the one
/// the exchange asks before it emits the staging buffer.
pub(super) fn stage_fits(threads: u32, lds_dwords: u32) -> bool {
    lds_dwords + stage_dwords(threads) <= GROUP_SHARED_DWORDS
}

#[cfg(test)]
mod tests {
    use super::{
        GROUP_SHARED_DWORDS, STAGE_DWORDS_PER_WAVE, STAGE_NAME, stage_bytes, stage_dwords,
        stage_fits,
    };

    /// Two dwords per console wave: a group of 64 or fewer threads is one
    /// console wave and owns two, and every further 64 threads adds two.
    #[test]
    fn staging_is_two_dwords_per_console_wave() {
        assert_eq!(STAGE_DWORDS_PER_WAVE, 2);
        for (threads, dwords) in [
            (1, 2),
            (32, 2),
            (33, 2),
            (64, 2),
            (65, 4),
            (96, 4),
            (128, 4),
            (192, 6),
            (1024, 32),
        ] {
            assert_eq!(stage_dwords(threads), dwords, "group of {threads}");
            assert_eq!(stage_bytes(threads), dwords * 4, "group of {threads}");
        }
    }

    /// The staging is 8 bytes per console wave: 8 bytes for a one-wave group,
    /// 128 bytes for the largest group a compute dispatch may declare.
    #[test]
    fn staging_bytes_are_bounded_by_the_largest_group() {
        assert_eq!(stage_bytes(64), 8, "one console wave");
        assert_eq!(stage_bytes(1024), 128, "sixteen console waves");
        let largest = (1..=1024).map(stage_bytes).max().expect("a group");
        assert_eq!(largest, 128, "no legal group needs more than 128 bytes");
    }

    /// The budget counts the program's LDS and the staging together against
    /// the 32 KiB threadgroup bound, exactly.
    #[test]
    fn the_budget_is_exact() {
        assert_eq!(GROUP_SHARED_DWORDS, 8192, "32 KiB");
        // A group of 128 threads stages 4 dwords: 8,188 + 4 is exactly the
        // bound, 8,189 + 4 is over it, and all 8,192 of LDS is over it.
        assert!(stage_fits(128, 8188));
        assert!(!stage_fits(128, 8189));
        assert!(!stage_fits(128, GROUP_SHARED_DWORDS));
        // A program with no LDS only spends the staging.
        assert!(stage_fits(1024, 0));
        assert!(stage_fits(1024, 8160));
        assert!(!stage_fits(1024, 8161));
        // The bytes the module declares are the LDS and the staging together.
        let declared = |threads, lds_dwords| (lds_dwords + stage_dwords(threads)) * 4;
        assert_eq!(declared(1024, 0), 128, "staging alone, largest group");
        assert_eq!(declared(64, GROUP_SHARED_DWORDS), 32_776, "over the bound");
        // A one-console-wave program with all 32 KiB of LDS has no room; two
        // dwords short of it is exactly full.
        assert!(!stage_fits(64, GROUP_SHARED_DWORDS));
        assert!(stage_fits(64, GROUP_SHARED_DWORDS - 2), "exactly full");
    }

    /// The staging buffer is a plain identifier, so the emitted module can
    /// name it without quoting.
    #[test]
    fn the_stage_name_is_an_identifier() {
        assert!(!STAGE_NAME.is_empty());
        assert!(
            STAGE_NAME
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_'),
            "{STAGE_NAME}"
        );
    }
}
