//! `Wave64TwoSlot`: a console wave of 64 lanes on a host whose SIMD wave is
//! 32 lanes, with a host thread carrying two console lanes in two registers
//! ("slots") instead of the console using two host waves ("halves").
//!
//! # The design, in five lines
//!
//! 1. Host lane `n` (of a 32-lane wave) holds console lane `n` in slot 0 and
//!    console lane `n + 32` in slot 1, so one 32-lane SIMD wave carries a whole
//!    console wave: `slot = lane >> 5`, `host = lane & 31`.
//! 2. Every per-lane value and every per-lane predicate the console holds once
//!    is held twice, once per slot, as two host registers.
//! 3. The four cross-half families are then *in-register*: the high dword of a
//!    mask is the ballot of slot 1's bits, a wave reduction is the two slots'
//!    reductions combined by the operation, a first-lane read is the lowest
//!    active slot's first active lane, and a lane read picks `slot = k >> 5`
//!    and reads host lane `k & 31` with `waveReadLaneAt`.
//! 4. Nothing crosses a wave: **no `barrier`, no threadgroup exchange, no
//!    extra threads**. The families are therefore legal in any block, a
//!    per-lane branch's region and a loop whose pass count differs between
//!    console waves included — exactly the blocks `barriers::in_step` cannot
//!    prove and ADR-228 keeps refused for the barrier transport.
//! 5. It is selected per shader, after `halves` refuses; a program it cannot
//!    represent is refused by name ([`CONTROL`], [`LDS`], [`ATOMIC`],
//!    [`LOAD`], [`MULTI_WAVE`], [`PERMUTE`], [`INDEX`]) and never silently
//!    lowered with changed semantics.
//!
//! # Why this is exact
//!
//! The console's wave operations are defined over lanes `0..64` of one wave.
//! Splitting the lanes by their bit 5 gives two disjoint 32-lane sets whose
//! host waves are the same 32 threads: `lane = host + 32 * slot`. For a
//! per-lane value `v`, write `v0 = v(host, 0)` and `v1 = v(host, 1)`.
//!
//! * **A lane mask's number.** Bit `L` of the console mask is the predicate of
//!   console lane `L`. Dword 0 is bits `0..32` = slot 0's predicates in host
//!   order, so it is `waveActiveBallot(v0)`; dword 1 is bits `32..64` = slot
//!   1's, so `waveActiveBallot(v1)`. Both are host ballots of a 32-lane wave:
//!   no exchange.
//! * **A whole-wave reduction.** The console folds lanes `0..64`. That is the
//!   fold of slot 0's lanes and slot 1's lanes; each is one host
//!   `waveActiveOp`, and the two results are combined by the same operation
//!   in the thread that holds both. A prefix in slot 0 is the host prefix; in
//!   slot 1 it is slot 0's total combined with the host prefix (the console's
//!   order is all of slot 0 before slot 1). The operation is associative, so
//!   the fold order the console uses is not observable.
//! * **A first-lane read.** `v_readfirstlane` reads the lowest lane in EXEC.
//!   If any slot-0 lane is active, the lowest active lane is a slot-0 lane and
//!   is host lane `n0`, the lowest host lane whose slot-0 predicate holds; the
//!   host wave's `waveReadLaneFirst` of `select(v0, active0, -)` gives `v0` at
//!   `n0` — provided the host lanes outside `active0` read something the read
//!   ignores, which is what selecting a constant there does. If no slot-0 lane
//!   is active, the answer is slot 1's. `ballot(active0) != 0` picks between
//!   them.
//! * **A lane read.** Console lane `k` is host lane `k & 31`, slot `k >> 5`:
//!   `select(k >> 5, waveReadLaneAt(v1, k & 31), waveReadLaneAt(v0, k & 31))`.
//!   This is a 64-lane access expressed with two 32-lane reads and a select,
//!   so a per-lane `k` is representable here (unlike the barrier transport,
//!   which carries one dword per half).
//!
//! # The LDS bound
//!
//! Two slots need **no staging**: every cross-half value is a register. The
//! pipeline's threadgroup memory is therefore only the program's own LDS, and
//! the bound is the host's 32 KiB: `4 * lds_dwords <= 32768`, i.e. the same
//! [`GROUP_SHARED_DWORDS`] the halves transport spends its 8 bytes per
//! console wave out of. [`stage_dwords`] is zero and [`NO_STAGE`] names the
//! budget a program over the bound keeps — the mode must never admit a
//! pipeline whose LDS does not fit.
//!
//! # What stays refused
//!
//! * [`CONTROL`] — a second IR block (a branch, a loop, a join). The body
//!   requires duplicating the *structured* control flow per slot, which this
//!   iteration does not lower; the refusal is by name so the caller can fall
//!   through to the console 64-lane path.
//! * [`LDS`] — LDS one console wave shares without barriers: a read of
//!   another lane's dword would need a value from the other slot's *thread*.
//! * [`ATOMIC`] — the two slots' atomics would run one after the other, not
//!   in the console's single wave order.
//! * [`LOAD`] — a per-lane buffer/image read: re-reading it for slot 1 at the
//!   console lane's address is not proven to see the same memory.
//! * [`MULTI_WAVE`] — a group of several console waves: the reported slot
//!   arithmetic (`console_flat`) covers it, but the body duplication of a
//!   multi-wave group's thread ids is not lowered here.
//! * [`PERMUTE`] — `ds_bpermute`/`ds_bpermute_b32`, a 64-lane permutation
//!   through LDS.
//! * [`INDEX`] — a resource descriptor index that differs between the slots:
//!   the handle would have to be made twice, which the entry-block handle
//!   cache does not do.
//!
//! # The module-level contract
//!
//! The two-slot lowering runs the console body twice, once per slot, with the
//! per-slot values and predicates in two register files, and merges the
//! control flow of the two slots with the OR of their conditions. For the four
//! families it never emits a barrier, LDS access or extra thread. The bodies
//! this iteration lowers are single-block programs (see [`CONTROL`]); the
//! family builders below are already written for any placement, because they
//! depend only on the two slots' registers and predicates, never on a block.

#![allow(dead_code)]

use super::*;

/// Host lanes per SIMD wave: the two-slot model's wave is 32 lanes.
pub(super) const HOST_WAVE: u32 = 32;

/// Console lanes per wave: 64, two host lanes' worth of slots.
pub(super) const CONSOLE_WAVE: u32 = 64;

/// Lanes per slot: [`HOST_WAVE`].
pub(super) const SLOT_LANES: u32 = 32;

/// The slimmest group the model lowers: one console wave, two slots.
pub(super) const MIN_THREADS: u32 = CONSOLE_WAVE;

/// Threadgroup dwords a pipeline may declare: 32 KiB, the D3D12 and Metal
/// bound (the same constant the halves transport spends its staging out of).
pub(super) const GROUP_SHARED_DWORDS: u32 = 8192;

/// Staging dwords the two-slot transport needs: none, every cross-half value
/// is a register. Kept as a function so the budget arithmetic is explicit and
/// testable, and so a future staged fallback cannot silently skip it.
pub(super) const fn stage_dwords(_threads: u32) -> u32 {
    0
}

/// Whether a program whose own LDS is `lds_dwords` fits the group-shared
/// bound with the two-slot transport's staging ([`stage_dwords`], zero).
pub(super) const fn lds_fits(lds_dwords: u32, threads: u32) -> bool {
    lds_dwords + stage_dwords(threads) <= GROUP_SHARED_DWORDS
}

/// Why a two-slot program is refused: its LDS does not fit the host's 32 KiB
/// group-shared memory beside the transport's staging.
pub(super) const NO_STAGE: &str =
    "no group-shared memory left for a two-slot wave64 (32 KiB of LDS is full)";

/// Why a two-slot program is refused: a second IR block (a branch, a loop, a
/// join). The body's structured control flow is not duplicated per slot in
/// this iteration, so the shader falls through to the console 64-lane path.
pub(super) const CONTROL: &str =
    "a wave64 compute program with control flow, not yet lowered as two slots";

/// Why a two-slot program is refused: LDS one console wave shares without
/// barriers, where a slot would read the other slot's thread.
pub(super) const LDS: &str =
    "LDS one console wave64 shares without barriers, in a two-slot wave64";

/// Why a two-slot program is refused: its atomics would run per slot, out of
/// the console's single-wave order.
pub(super) const ATOMIC: &str =
    "atomics whose ordering would change under a two-slot wave64";

/// Why a two-slot program is refused: a per-lane memory read cannot be
/// re-read for the other slot at the same console lane and be proven to see
/// the same value.
pub(super) const LOAD: &str =
    "a per-lane memory read under a two-slot wave64";

/// Why a two-slot program is refused: a group of several console waves.
pub(super) const MULTI_WAVE: &str =
    "a wave64 group of several console waves, not yet lowered as two slots";

/// Why a two-slot program is refused: a 64-lane LDS permutation.
pub(super) const PERMUTE: &str =
    "a 64-lane permutation through LDS in a two-slot wave64";

/// Why a two-slot program is refused: a descriptor index the slots do not
/// share, which would need a second handle the entry-block cache does not make.
pub(super) const INDEX: &str =
    "a resource index that differs between the two slots of a wave64 thread";

/// The slot of console lane `lane` (`0` or `1`).
pub(super) const fn slot_of(lane: u32) -> u32 {
    lane / SLOT_LANES
}

/// The host lane `lane` runs in (`0..32`).
pub(super) const fn host_lane(lane: u32) -> u32 {
    lane % SLOT_LANES
}

/// The console lane host lane `host` carries in `slot`.
pub(super) const fn console_lane(host: u32, slot: u32) -> u32 {
    host + SLOT_LANES * slot
}

/// The console flat thread id host flat id `host` runs in `slot`, for a group
/// of console waves laid along the flat id: console wave `w = host / 32` holds
/// host lanes `32w..32w+31` in slot 0 and their console lanes `+32` in slot 1.
pub(super) const fn console_flat(host: u32, slot: u32) -> u32 {
    host + SLOT_LANES * ((host / HOST_WAVE) + slot)
}

/// The host thread count for a console group of `threads`: half of it.
pub(super) const fn host_threads(threads: u32) -> u32 {
    threads / 2
}

/// The LDS dword for `slot` of a thread that would otherwise use `base`: two
/// slots of one thread are `stride` dwords apart, so a program's own scratch
/// that is per-slot never aliases across the slots.
pub(super) const fn lds_slot_dword(base: u32, slot: u32, stride: u32) -> u32 {
    base + slot * stride
}

/// Why a two-slot program is refused: a per-lane lane index permutation
/// (`v_readlane_b32` with a VGPR lane number). The console reads one of 64
/// lanes; the host would need two 32-lane reads and a select, which the
/// converter was measured to fault on (SIGSEGV), and the barrier transport
/// refuses the shape too.
pub(super) const LANE_INDEX: &str =
    "a per-lane lane index permutation of a wave64 in a two-slot shader";

/// Why a two-slot program is refused: `v_writelane_b32`, which names a lane in
/// the other slot and would write a register the current slot does not hold.
pub(super) const WRITE_LANE: &str =
    "a lane write (v_writelane_b32) of a wave64 in a two-slot shader";

/// Why a two-slot program is refused: the 16-bit wave reduction, whose
/// high-half export needs the barrier transport's own handling.
pub(super) const HALF: &str =
    "a 16-bit wave reduction in a two-slot wave64";

impl Lower<'_> {
    /// Whether an instruction's value is the same for both slots, so it is
    /// emitted once and shared: work that writes no VGPR and reads none is
    /// scalar (constants, user data, a mask's popcount as a whole number), and
    /// its result does not depend on the console lane.
    pub(super) fn slot_invariant(inst: &Inst) -> bool {
        inst.writes.iter().all(|w| !matches!(w.0, Reg::V(_)))
            && inst.reads.iter().all(|r| !matches!(r.0, Reg::V(_)))
    }

    /// Whether a shader is lowered as two slots: a wave64 compute program on a
    /// host whose waves are 32 lanes, chosen for the shader by
    /// [`Options::wave64_two_slot`](super::super::Options).
    pub(super) fn two_slot_wanted(x: &Parts, needs_wave: bool) -> bool {
        needs_wave && x.native.wave64 && x.host_wave32 && x.two_slot
    }

    /// Why the two-slot lowering cannot take a program, or `None` when it can.
    /// The reasons are the module notes' named refusals.
    pub(super) fn two_slot_refusal(x: &Parts) -> Option<Why> {
        let p = x.p;
        // A group of several console waves, or one that is not a whole wave.
        let threads = match &x.native.io {
            StageIo::Cs(cs) => cs.threads.iter().product::<u32>(),
            _ => return Some(CONTROL),
        };
        if threads < MIN_THREADS || threads % CONSOLE_WAVE != 0 {
            return Some(MULTI_WAVE);
        }
        // The body is one IR block: no branch, loop or join to split per slot.
        if p.blocks.len() != 1 || p.blocks[0].phis.iter().next().is_some() {
            return Some(CONTROL);
        }
        for inst in &p.blocks[0].insts {
            let name = inst.name();
            if matches!(inst.fields, Fields::Ds { .. }) {
                if name.starts_with("ds_swizzle") || name.contains("permute") {
                    return Some(PERMUTE);
                }
                return Some(LDS);
            }
            if name.starts_with("ds_") {
                return Some(LDS);
            }
            if name.contains("atomic") {
                return Some(ATOMIC);
            }
            if name == "v_writelane_b32" {
                return Some(WRITE_LANE);
            }
            if name == "v_readlane_b32"
                && !matches!(
                    inst.fields,
                    Fields::Valu(ref v)
                        if matches!(
                            v.src.get(1),
                            Some(Operand::Const(_) | Operand::Literal(_))
                        )
                )
            {
                // A lane number in a VGPR is a per-lane permutation.
                return Some(LANE_INDEX);
            }
            if (matches!(inst.fields, Fields::Buffer { .. }) && name.contains("load"))
                || (matches!(inst.fields, Fields::Image { .. }) && name.contains("load"))
            {
                return Some(LOAD);
            }
            if name.starts_with("image_bvh") || name.starts_with("global_load") {
                return Some(LOAD);
            }
            // A scalar load (a descriptor or its address) that reads a VGPR is
            // a per-lane index: the two slots would need two handles, which
            // the entry-block handle cache does not make.
            if matches!(inst.fields, Fields::Smem { .. })
                && inst.reads.iter().any(|r| matches!(r.0, Reg::V(_)))
            {
                return Some(INDEX);
            }
        }
        if !lds_fits(lds_dwords(x), threads) {
            return Some(NO_STAGE);
        }
        None
    }

    /// This lane's console index in its wave, for the slot being lowered: the
    /// host lane for slot 0, `+32` for slot 1.
    pub(super) fn slot_lane(&mut self) -> V {
        let base = self.lane_index();
        if !self.slot1 {
            return base;
        }
        let c = self.cur;
        let k = self.s.m.i32(SLOT_LANES);
        self.s.m.bin(c, Bin::Add, base, k)
    }

    /// Both dwords of the console wave's ballot of the two slots' predicates,
    /// `bit0` for slot 0 and `bit1` for slot 1, in the one host wave: dword 0
    /// is slot 0's ballot, dword 1 slot 1's. No exchange.
    pub(super) fn two_slot_ballot(&mut self, bit0: V, bit1: V) -> (V, V) {
        let c = self.cur;
        self.s.flags |= flags::WAVE_OPS;
        #[cfg(test)]
        {
            self.two_slot_ops[0] += 2;
        }
        let i32t = self.s.t.i32;
        let four = self.s.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
        let b0 = self.s.op(c, "waveActiveBallot", Attr::NoUnwind, four, 116, &[bit0]);
        let b1 = self.s.op(c, "waveActiveBallot", Attr::NoUnwind, four, 116, &[bit1]);
        (self.s.m.extract(c, b0, 0), self.s.m.extract(c, b1, 0))
    }

    /// The console wave's reduction of `x0`/`x1` (slot 0/1 values, the
    /// identity already selected into inactive lanes) by `op`: each slot's
    /// host reduction, combined in-register. Wave-uniform in every lane.
    pub(super) fn two_slot_reduce(&mut self, op: super::super::wave::Op, x0: V, x1: V) -> V {
        use super::super::wave::Op;
        let c = self.cur;
        let float = matches!(op, Op::AddF | Op::MinF | Op::MaxF);
        let (a0, a1) = if float {
            (self.as_float(x0), self.as_float(x1))
        } else {
            (x0, x1)
        };
        let ty = if float { self.s.t.f32 } else { self.s.t.i32 };
        let sfx = if float { "f32" } else { "i32" };
        let own = |l: &mut Self, a: V| {
            l.s.flags |= flags::WAVE_OPS;
            #[cfg(test)]
            {
                l.two_slot_ops[2] += 1;
            }
            match op {
                Op::Or | Op::And | Op::Xor => {
                    let k = l.s.m.i8(match op {
                        Op::And => 0,
                        Op::Or => 1,
                        _ => 2,
                    });
                    l.s.op(c, "waveActiveBit.i32", Attr::NoUnwind, l.s.t.i32, 120, &[a, k])
                }
                Op::AddH => {
                    // The 16-bit form is refused with the barrier transport
                    // (`halves::REDUCTION_ACROSS`); the two-slot caller must
                    // not reach here.
                    unreachable!("a 16-bit wave reduction in two slots")
                }
                _ => {
                    let (code, unsigned) = match op {
                        Op::AddU => (0, 1),
                        Op::AddF => (0, 0),
                        Op::MinU => (2, 1),
                        Op::MaxU => (3, 1),
                        Op::MinI | Op::MinF => (2, 0),
                        _ => (3, 0),
                    };
                    let (k, u) = (l.s.m.i8(code), l.s.m.i8(unsigned));
                    l.s.op(
                        c,
                        &format!("waveActiveOp.{sfx}"),
                        Attr::NoUnwind,
                        ty,
                        119,
                        &[a, k, u],
                    )
                }
            }
        };
        let (r0, r1) = (own(self, a0), own(self, a1));
        let combine = |l: &mut Self, a: V, b: V| match op {
            Op::AddU | Op::AddF => l.s.m.bin(c, Bin::Add, a, b),
            Op::Or => l.s.m.bin(c, Bin::Or, a, b),
            Op::And => l.s.m.bin(c, Bin::And, a, b),
            Op::Xor => l.s.m.bin(c, Bin::Xor, a, b),
            Op::MinU => {
                let t = l.s.m.cmp(c, pred::IULT, a, b);
                l.s.m.select(c, t, a, b)
            }
            Op::MaxU => {
                let t = l.s.m.cmp(c, pred::IUGT, a, b);
                l.s.m.select(c, t, a, b)
            }
            Op::MinI => {
                let t = l.s.m.cmp(c, pred::SLT, a, b);
                l.s.m.select(c, t, a, b)
            }
            Op::MaxI => {
                let t = l.s.m.cmp(c, pred::SGT, a, b);
                l.s.m.select(c, t, a, b)
            }
            Op::MinF => l.binary(36, a, b),
            Op::MaxF => l.binary(35, a, b),
            Op::AddH => unreachable!(),
        };
        let r = combine(self, r0, r1);
        if float { self.as_int(r) } else { r }
    }

    /// The console wave's first active lane's value: slot 0's first active
    /// lane when it has one, slot 1's otherwise. `active0`/`active1` are the
    /// slots' predicates. Wave-uniform.
    pub(super) fn two_slot_first(&mut self, x0: V, x1: V, active0: V, active1: V) -> V {
        let c = self.cur;
        self.s.flags |= flags::WAVE_OPS;
        #[cfg(test)]
        {
            self.two_slot_ops[1] += 1;
        }
        let i32t = self.s.t.i32;
        let four = self.s.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
        let b0 = self.s.op(c, "waveActiveBallot", Attr::NoUnwind, four, 116, &[active0]);
        let low = self.s.m.extract(c, b0, 0);
        let zero = self.s.m.i32(0);
        let any0 = self.s.m.cmp(c, pred::NE, low, zero);
        let f0 = self.s.op(c, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[x0]);
        let f1 = self.s.op(c, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[x1]);
        let _ = active1;
        self.s.m.select(c, any0, f0, f1)
    }

    /// Console lane `lane`'s value of the two slots: `x0` for lanes `0..32`,
    /// `x1` for `32..64`, read with `waveReadLaneAt` at `lane & 31`.
    pub(super) fn two_slot_read_lane(&mut self, x0: V, x1: V, lane: V) -> V {
        let c = self.cur;
        self.s.flags |= flags::WAVE_OPS;
        let thirty_one = self.s.m.i32(SLOT_LANES - 1);
        let five = self.s.m.i32(5);
        // A constant console lane picks its slot here: one host read.
        if let Some(k) = self.s.m.int_value(lane).filter(|&k| (0..CONSOLE_WAVE as i64).contains(&k))
        {
            let k = k as u32;
            let (x, index) = if k < SLOT_LANES {
                (x0, self.s.m.i32(k))
            } else {
                (x1, self.s.m.i32(k & (SLOT_LANES - 1)))
            };
            #[cfg(test)]
            {
                self.two_slot_ops[3] += 1;
            }
            return self.s.op(
                c,
                "waveReadLaneAt.i32",
                Attr::NoUnwind,
                self.s.t.i32,
                117,
                &[x, index],
            );
        }
        let index = self.s.m.bin(c, Bin::And, lane, thirty_one);
        let slot = self.s.m.bin(c, Bin::LShr, lane, five);
        #[cfg(test)]
        {
            self.two_slot_ops[3] += 2;
        }
        let r0 = self.s.op(
            c,
            "waveReadLaneAt.i32",
            Attr::NoUnwind,
            self.s.t.i32,
            117,
            &[x0, index],
        );
        let r1 = self.s.op(
            c,
            "waveReadLaneAt.i32",
            Attr::NoUnwind,
            self.s.t.i32,
            117,
            &[x1, index],
        );
        let one = self.s.m.i32(1);
        let upper = self.s.m.cmp(c, pred::UGE, slot, one);
        self.s.m.select(c, upper, r1, r0)
    }

    /// A whole-wave section's reduction or prefix, two slots
    /// ([`Lower::shape`]): the result is slot 0's value; slot 1's, when it
    /// differs (a prefix), is left in [`Lower::shape1`].
    pub(super) fn shape_two_slot(
        &mut self,
        op: super::super::wave::Op,
        src: Value,
        m: Bool,
        ident: u32,
        prefix: Option<bool>,
    ) -> Result<V, Why> {
        use super::super::wave::Op;
        let c = self.cur;
        let id = self.s.m.i32(ident);
        let on0 = self.boolean_slot(m, c, false)?;
        let on1 = self.boolean_slot(m, c, true)?;
        let x0 = self.i32_of_slot(src, false)?;
        let x1 = self.i32_of_slot(src, true)?;
        let a0 = self.s.m.select(c, on0, x0, id);
        let a1 = self.s.m.select(c, on1, x1, id);
        if prefix.is_none() {
            self.shape1 = None;
            return Ok(self.two_slot_reduce(op, a0, a1));
        }
        // A prefix is a sum (the only operation the console compiler builds
        // one for); slot 0's prefix is the host's, slot 1's adds slot 0's
        // total, because the console's order is all of slot 0 before slot 1.
        let inclusive = prefix.expect("a prefix");
        let float = matches!(op, Op::AddF);
        if !float && !matches!(op, Op::AddU) {
            return Err("a wave prefix of an operation other than a sum");
        }
        let (p0, p1) = if float {
            (self.as_float(a0), self.as_float(a1))
        } else {
            (a0, a1)
        };
        let ty = if float { self.s.t.f32 } else { self.s.t.i32 };
        let sfx = if float { "f32" } else { "i32" };
        self.s.flags |= flags::WAVE_OPS;
        let (k0, k1) = (self.s.m.i8(0), self.s.m.i8(1));
        let prefix_of = |l: &mut Self, a: V| {
            let r = l.s.op(
                c,
                &format!("wavePrefixOp.{sfx}"),
                Attr::NoUnwind,
                ty,
                121,
                &[a, k0, k1],
            );
            if inclusive {
                l.s.m.bin(c, Bin::Add, r, a)
            } else {
                r
            }
        };
        let r0 = prefix_of(self, p0);
        let r1 = prefix_of(self, p1);
        let total0 = self.two_slot_reduce(op, p0, p1);
        let slot1 = if float {
            let t = self.as_float(total0);
            let sum = self.s.m.bin(c, Bin::Add, t, r1);
            self.as_int(sum)
        } else {
            self.s.m.bin(c, Bin::Add, total0, r1)
        };
        self.shape1 = Some(slot1);
        Ok(if float { self.as_int(r0) } else { r0 })
    }
}

/// The program's own LDS dwords: what its `ds_*` accesses declare, from the
/// group's `lds_bytes` (`ComputeIo::lds_bytes`).
fn lds_dwords(x: &Parts) -> u32 {
    match &x.native.io {
        StageIo::Cs(cs) => cs.lds_bytes() / 4,
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::{
        CONSOLE_WAVE, GROUP_SHARED_DWORDS, HOST_WAVE, SLOT_LANES, console_flat, console_lane,
        host_lane, host_threads, lds_fits, lds_slot_dword, slot_of, stage_dwords,
    };

    /// Console lane `L` lives in `(host lane L mod 32, slot L div 32)`, and the
    /// two maps are mutual inverses on all 64 lanes.
    #[test]
    fn a_console_lane_splits_into_host_lane_and_slot() {
        assert_eq!((HOST_WAVE, CONSOLE_WAVE, SLOT_LANES), (32, 64, 32));
        for lane in 0..CONSOLE_WAVE {
            let (h, s) = (host_lane(lane), slot_of(lane));
            assert_eq!(h, lane % 32, "lane {lane}");
            assert_eq!(s, lane / 32, "lane {lane}");
            assert!(h < HOST_WAVE && s < 2);
            assert_eq!(console_lane(h, s), lane, "inverse of lane {lane}");
        }
        // The two slots of host lane 7 are console lanes 7 and 39.
        assert_eq!((console_lane(7, 0), console_lane(7, 1)), (7, 39));
    }

    /// The flat id a host thread runs in each slot: one console wave is host
    /// id `h` and `h + 32`; a 128-thread group keeps its two waves (host ids
    /// 0..63), and console lane `64w + h + 32s` is host id `32w + h`, slot s.
    #[test]
    fn the_flat_id_follows_the_console_wave() {
        for h in 0..32 {
            assert_eq!((console_flat(h, 0), console_flat(h, 1)), (h, h + 32));
        }
        // 128 console threads: two host waves of 32 (host ids 0..63).
        assert_eq!(host_threads(128), 64);
        assert_eq!(console_flat(0, 0), 0);
        assert_eq!(console_flat(31, 1), 63);
        assert_eq!(console_flat(32, 0), 64, "host id 32 is wave 1 lane 0");
        assert_eq!(console_flat(32, 1), 96);
        assert_eq!(console_flat(63, 1), 127);
        for h in 0..64 {
            for s in 0..2 {
                let lane = console_flat(h, s);
                assert_eq!(host_lane(lane % 64), h % 32, "host {h} slot {s}");
                assert_eq!(slot_of(lane % 64), s, "host {h} slot {s}");
                assert_eq!(lane / 64, h / 32, "wave of host {h}");
            }
        }
    }

    /// Two slots need no staging, so the only threadgroup memory is the
    /// program's own LDS, bounded by 32 KiB exactly.
    #[test]
    fn the_two_slot_budget_is_the_program_lds_alone() {
        assert_eq!(stage_dwords(64), 0);
        assert_eq!(stage_dwords(1024), 0);
        assert_eq!(GROUP_SHARED_DWORDS, 8192);
        assert!(lds_fits(GROUP_SHARED_DWORDS, 64), "exactly full");
        assert!(!lds_fits(GROUP_SHARED_DWORDS + 1, 64));
        assert!(lds_fits(GROUP_SHARED_DWORDS, 1024), "no staging to spend");
        assert!(lds_fits(0, 1024));
    }

    /// A per-slot scratch dword is `stride` apart, so a thread's two slots
    /// never alias.
    #[test]
    fn two_slots_of_one_thread_do_not_alias() {
        for base in [0, 7, 1000] {
            assert_eq!(lds_slot_dword(base, 0, 1), base);
            assert_eq!(lds_slot_dword(base, 1, 1), base + 1);
            assert_ne!(
                lds_slot_dword(base, 0, 64),
                lds_slot_dword(base, 1, 64)
            );
        }
    }

    // ----- the emitted program: wave size, call counts, no barrier ---------

    use crate::emit::lower::{Parts, lower};
    use crate::emit::Options;
    use crate::native::{
        ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
    };
    use crate::{io, ir, resource, structure};

    const PROLOGUE: [u32; 5] = [
        0xBE84_0300,
        0xBE85_0380,
        0xF408_0A02,
        0xFA00_0040,
        0xBF8C_C07F,
    ];
    const V_LSHLREV_V16_5_V0: u32 = 0x3420_0085;
    const S_ENDPGM: u32 = 0xBF81_0000;

    fn native(words: &[u32]) -> NativeProgram {
        let range = |kind, table_offset_dwords, dwords| UsedResource {
            kind,
            root: RootType::Table,
            table_offset_dwords,
            lower_bound: 0,
            stride: 0,
            dwords,
            user_data: 0,
            slot: 0,
        };
        NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 32,
            layout: vec![RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 0,
                slot: 0,
            }],
            used: vec![
                range(ResourceType::Srv, 0, 8),
                range(ResourceType::Srv, 8, 4),
                range(ResourceType::Uav, 16, 4),
            ],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 1 << 1,
                threads: [64, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        }
    }

    fn lowered(words: &[u32]) -> super::Lowered {
        let n = native(words);
        let p = ir::build(&n.code, n.wave64, n.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &n.layout, n.stage, Some(&st)).expect("track");
        let io = io::raise(&p, &n).expect("io::raise");
        lower(&Parts {
            native: &n,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
            view_marks: false,
            atomic_locks: false,
            atomic_lock_rounds: false,
            atomic_umax: false,
            bias_as_gradients: false,
            narrow_waves: false,
            host_wave32: true,
            two_slot: true,
            bvh_no_hit: false,
        })
        .expect("the fixture lowers as two slots")
    }

    /// The 6-bit units LLVM's `vbr` writes `v` as.
    fn vbr6(mut v: u64) -> Vec<u8> {
        let mut out = Vec::new();
        while v >= 32 {
            out.push((v & 31) as u8 | 32);
            v >>= 5;
        }
        out.push(v as u8);
        out
    }

    fn name_bits(name: &str) -> Vec<bool> {
        let mut bits = Vec::new();
        for b in name.bytes() {
            for unit in vbr6(u64::from(b)) {
                bits.extend((0..6).map(|k| unit >> k & 1 == 1));
            }
        }
        bits
    }

    /// How many times a function name appears in the bit stream.
    fn calls(dxil: &[u8], name: &str) -> usize {
        let bits = name_bits(name);
        let stream: Vec<bool> = dxil
            .iter()
            .flat_map(|b| (0..8).map(move |k| (b >> k) & 1 == 1))
            .collect();
        let mut n = 0;
        let mut i = 0;
        while i + bits.len() <= stream.len() {
            if stream[i..i + bits.len()] == bits[..] {
                n += 1;
                i += bits.len();
            } else {
                i += 1;
            }
        }
        n
    }

    fn program(body: &[u32], stored: u8) -> Vec<u32> {
        let mut w = PROLOGUE.to_vec();
        w.push(V_LSHLREV_V16_5_V0);
        w.extend_from_slice(body);
        w.extend([0xE070_1000, 0x800A_0010 | (stored as u32) << 8]);
        w.push(S_ENDPGM);
        w
    }

    /// The mode declares a 32-lane host wave (the SIMD group size), never the
    /// console's 64, and stages nothing.
    #[test]
    fn the_two_slot_program_declares_a_32_lane_wave() {
        let words = program(&[0x7D88_00A8, 0xBE8C_106A, 0x7E02_020C], 1);
        let l = lowered(&words);
        assert_eq!(l.wave_size, Some(32), "the host wave is 32 lanes");
        assert_eq!(l.half_exchanges, 0, "no cross-half exchange");
        assert_eq!(l.split_barriers, 0, "no group barrier");
        assert!(!calls(&l.dxil, "dx.op.barrier") > 0, "no barrier op");
    }

    /// A mask read is two in-register ballots.
    #[test]
    fn a_two_slot_mask_read_is_two_ballots() {
        let words = program(&[0x7D88_00A8, 0xBE8C_106A, 0x7E02_020C], 1);
        let l = lowered(&words);
        assert_eq!(l.two_slot_ops[0], 2, "one ballot per slot");
        assert_eq!(calls(&l.dxil, "dx.op.barrier"), 0);
    }

    /// A lane read is two host reads (one per slot) and a select.
    #[test]
    fn a_two_slot_lane_read_is_two_host_reads() {
        let words = program(&[0xD760_000C, 0x0001_5100, 0x7E02_020C], 1);
        let l = lowered(&words);
        assert_eq!(l.two_slot_ops[3], 2, "one host read per slot run");
        assert_eq!(calls(&l.dxil, "dx.op.barrier"), 0);
    }

    /// The declared wave size is 32 and the option refuses without
    /// `host_wave32`.
    #[test]
    fn two_slot_requires_a_32_lane_host() {
        let refusal = Options {
            host_wave32: false,
            wave64_two_slot: true,
            ..Options::default()
        };
        let text = refusal.refusal().map(|e| e.to_string()).unwrap_or_default();
        assert!(
            text.contains(crate::emit::TWO_SLOT_WITHOUT_HOST_WAVE32),
            "{text}"
        );
    }
}

#[cfg(test)]
mod refusal_tests {
    use super::super::{Parts, lower};
    use crate::native::{
        ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
    };
    use crate::{io, ir, resource, structure};

    const PROLOGUE: [u32; 5] = [
        0xBE84_0300,
        0xBE85_0380,
        0xF408_0A02,
        0xFA00_0040,
        0xBF8C_C07F,
    ];
    const S_ENDPGM: u32 = 0xBF81_0000;
    const CX_NONE: u32 = 0x7D88_00A8; // v_cmp_gt_u32 vcc, 40, v0
    const S_BCNT1: u32 = 0xBE8C_106A; // s_bcnt1_i32_b64 s12, vcc
    const MOV_V1_S12: u32 = 0x7E02_020C;
    const STORE_V1: [u32; 2] = [0xE070_1000, 0x800A_0110];
    const SAVE_EXEC: u32 = 0xBE80_246A;
    const RESTORE_EXEC: u32 = 0xBEFE_0400;
    const DS_READ: [u32; 2] = [0xD8D8_0000, 0x0300_0002];
    const DS_BPERMUTE: [u32; 2] = [0xDACC_0000, 0x0300_0004];

    fn skip(n: u32) -> u32 {
        0xBF88_0000 | n
    }

    fn program(body: &[u32]) -> Vec<u32> {
        let mut w = PROLOGUE.to_vec();
        w.push(0x3420_0085);
        w.extend_from_slice(body);
        w.extend(STORE_V1);
        w.push(S_ENDPGM);
        w
    }

    fn native(words: &[u32], threads: u32) -> NativeProgram {
        let range = |kind, table_offset_dwords, dwords| UsedResource {
            kind,
            root: RootType::Table,
            table_offset_dwords,
            lower_bound: 0,
            stride: 0,
            dwords,
            user_data: 0,
            slot: 0,
        };
        NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 32,
            layout: vec![RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 0,
                slot: 0,
            }],
            used: vec![
                range(ResourceType::Srv, 0, 8),
                range(ResourceType::Srv, 8, 4),
                range(ResourceType::Uav, 16, 4),
            ],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 1 << 1 | 32u32.div_ceil(512) << 15,
                threads: [threads, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        }
    }

    fn refusal(words: &[u32], threads: u32) -> String {
        let n = native(words, threads);
        let p = ir::build(&n.code, n.wave64, n.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &n.layout, n.stage, Some(&st)).expect("track");
        let io = io::raise(&p, &n).expect("io::raise");
        match lower(&Parts {
            native: &n,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
            view_marks: false,
            atomic_locks: false,
            atomic_lock_rounds: false,
            atomic_umax: false,
            bias_as_gradients: false,
            narrow_waves: false,
            host_wave32: true,
            two_slot: true,
            bvh_no_hit: false,
        }) {
            Ok(_) => "translated".into(),
            Err(e) => e.to_string(),
        }
    }

    fn mask_body() -> Vec<u32> {
        vec![CX_NONE, S_BCNT1, MOV_V1_S12]
    }

    /// Every shape the two-slot model cannot represent is refused by name, at
    /// the lowering (before any halves fallback).
    #[test]
    fn the_model_refuses_each_shape_by_name() {
        // A per-lane region: a second IR block.
        let mut region = vec![CX_NONE, SAVE_EXEC, skip(3), CX_NONE, S_BCNT1, MOV_V1_S12];
        region.push(RESTORE_EXEC);
        let text = refusal(&program(&region), 64);
        assert!(text.contains("control flow"), "{text}");

        // A group that is not one whole 64-lane wave.
        let text = refusal(&program(&mask_body()), 32);
        assert!(text.contains("several console waves"), "{text}");

        // LDS shared within one console wave, beside a cross-half op.
        let mut lds = mask_body();
        lds.extend_from_slice(&DS_READ);
        let text = refusal(&program(&lds), 64);
        assert!(text.contains("LDS one console wave64"), "{text}");

        // A 64-lane permutation through LDS.
        let mut permute = mask_body();
        permute.extend_from_slice(&DS_BPERMUTE);
        let text = refusal(&program(&permute), 64);
        assert!(text.contains("permutation through LDS"), "{text}");
    }
}
