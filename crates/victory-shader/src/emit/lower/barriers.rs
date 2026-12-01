//! Where group barriers can go when the host splits a compute group into
//! waves the console's lockstep did not have: the blocks every lane of the
//! group runs together ([`in_step`]), and the barriers a group that is one
//! console wave needs between its lanes' LDS accesses
//! ([`split_wave_barriers`]).

use super::*;

/// Where a compute group that is one console wave needs group barriers
/// when the host splits it into narrower waves: (block, instruction) to
/// sync before, instruction index = the block's length for its end.
///
/// The console runs such a group in lockstep, so its compiler leaves out
/// the barriers between one lane's LDS access and another's. Here a read
/// (or atomic) of LDS that a write or atomic may have changed since the last
/// barrier gets one before it, and so does a write (or atomic) after a read
/// or atomic since then, so that it cannot overwrite what another lane has
/// yet to read. (A write after a write, which the console orders too, gets
/// none.) Barriers need every lane of the group, so they go only in blocks
/// every lane runs together, the same number of times ([`in_step`]): once,
/// or in a loop on a count every host wave computes alike. Such a block that
/// leads into code only some lanes run syncs at its end where that code
/// could otherwise read a write, or overwrite a read, made before it.
///
/// `wave_unif`: the VGPR values [`halves::lane_uniform`] proved the same in
/// every lane of the console wave. A first-lane read of one, unguarded in a
/// block every lane runs together, gives both host halves its console wave's
/// value: this function is for a group that is one console wave, so that
/// value is the group's too. It is not a group-wide property in general -- a
/// group of several console waves computes one per wave -- so these values
/// must not be passed to [`in_step`].
///
/// `None`: a read in divergent code may see a write made in divergent code
/// since the last barrier. A write in divergent code after a read there gets
/// no barrier, as before.
///
/// # A lane's own LDS place
///
/// The barriers above order *other* lanes' accesses. A read at the place the
/// same lanes wrote is that lane's own write read back: the address value, the
/// offset, the width and the lanes (the block's reach and the instruction's own
/// EXEC narrowing) are equal, so every lane that reads wrote that same dword
/// itself, and a lane's own accesses are ordered without any barrier. Such a
/// read (and the matching write's relation to an earlier read) needs none, in
/// a `step` block or not. A write by *other* lanes at the same place — a
/// broadcast under a narrower EXEC — is not discharged and keeps its barrier
/// or its refusal. Two lanes writing one LDS dword make the console program
/// undefined, so nothing well-defined changes there either. Only a plain
/// `ds_read*`/`ds_write*` with a known width and one address has a place: an
/// atomic, a two-address access or an access at an address the pass cannot
/// name has none, and is ordered as before.
pub(crate) fn split_wave_barriers(
    p: &Program,
    st: &Structured,
    wave_unif: &HashSet<Value>,
) -> Option<Set<(usize, usize)>> {
    /// One LDS place: the address each lane computes, the constant offset and
    /// the bytes touched. Equal places touch the same dword in every lane.
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    struct Place {
        addr: Value,
        offset: u32,
        bytes: u32,
    }
    /// A place and the lanes that run the access: `lanes` is what holds in
    /// every lane entering the block, and the EXEC narrowing the instruction
    /// itself runs under (`None`: no narrowing of its own). Two accesses with
    /// equal `Own` run in exactly the same lanes, so a read of that place reads
    /// the reader's own write.
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    struct Own {
        place: Place,
        lanes: (Bool, Option<Bool>),
    }
    /// LDS accesses since the last barrier.
    #[derive(Clone, Copy, Default, PartialEq)]
    struct Since {
        read: bool,
        written: bool,
        /// Where every write since the barrier went, when they all share it.
        writes: Option<Own>,
        /// Where every read since the barrier came from, when they all
        /// share it.
        reads: Option<Own>,
    }
    /// The merge of two reaching paths: `None` unless both are the same own
    /// dword, or one path reaches with no access of that kind at all.
    fn merge(any_a: bool, a: Option<Own>, any_b: bool, b: Option<Own>) -> Option<Own> {
        match (any_a, any_b) {
            (false, false) => None,
            (true, false) => a,
            (false, true) => b,
            (true, true) if a == b => a,
            _ => None,
        }
    }
    impl Since {
        fn or(self, o: Since) -> Since {
            Since {
                read: self.read || o.read,
                written: self.written || o.written,
                writes: merge(self.written, self.writes, o.written, o.writes),
                reads: merge(self.read, self.reads, o.read, o.reads),
            }
        }
        fn after(self, a: Access) -> Since {
            Since {
                read: self.read || a.reads,
                written: self.written || a.writes,
                writes: if a.writes {
                    merge(self.written, self.writes, true, a.own)
                } else {
                    self.writes
                },
                reads: if a.reads {
                    merge(self.read, self.reads, true, a.own)
                } else {
                    self.reads
                },
            }
        }
    }
    /// What an LDS access does and, for a plain read or write, whose dword.
    #[derive(Clone, Copy)]
    struct Access {
        reads: bool,
        writes: bool,
        own: Option<Own>,
    }
    // The own dword of a plain `ds_read*`/`ds_write*`: one address, one
    // constant offset, a width from the opcode, and the lanes the instruction
    // runs under. An atomic, a two-address access, a `ds_swizzle`/`ds_bpermute`
    // and an access without an address have none.
    let own = |inst: &Inst, lanes: (Bool, Option<Bool>)| -> Option<Own> {
        let name = inst.name();
        let plain = match (name.starts_with("ds_read"), name.starts_with("ds_write")) {
            (true, false) | (false, true) => true,
            _ => false,
        };
        if !plain || name.contains("2addr") {
            return None;
        }
        let bytes = if name.ends_with("b128") {
            16
        } else if name.ends_with("b64") {
            8
        } else if name.ends_with("b32") {
            4
        } else if name.ends_with("u16") || name.ends_with("i16") {
            2
        } else if name.ends_with("u8") || name.ends_with("i8") {
            1
        } else {
            return None;
        };
        let Fields::Ds {
            addr: Some(Operand::Vector { reg, .. }),
            offset0,
            offset1,
            ..
        } = &inst.fields
        else {
            return None;
        };
        let addr = inst.read(Reg::V(*reg))?;
        Some(Own {
            place: Place {
                addr,
                offset: u32::from(*offset0) | u32::from(*offset1) << 8,
                bytes,
            },
            lanes,
        })
    };
    // What an LDS access does; an atomic does both, and what the pass cannot
    // name has no own dword.
    let access = |inst: &Inst, lanes: (Bool, Option<Bool>)| -> Option<Access> {
        let name = inst.name();
        if !matches!(inst.fields, Fields::Ds { .. })
            || name.starts_with("ds_swizzle")
            || name.contains("permute")
        {
            return None;
        }
        Some(Access {
            reads: !name.starts_with("ds_write"),
            writes: !name.starts_with("ds_read"),
            own: own(inst, lanes),
        })
    };
    let n = p.blocks.len();
    let succ = |b: usize| p.blocks[b].exit.successors();
    let step = in_step_one_wave(p, st, wave_unif);
    let divergent_writes = (0..n).any(|b| {
        !step[b]
            && p.blocks[b]
                .insts
                .iter()
                .enumerate()
                .any(|(i, inst)| {
                    access(inst, (st.reach[b], st.guards[b][i])).is_some_and(|a| a.writes)
                })
    });
    let order = crate::ir::reverse_postorder(&p.blocks);
    let mut out = vec![Since::default(); n];
    loop {
        let mut at = Set::default();
        let mut changed = false;
        for &b in &order {
            let mut since = p.blocks[b]
                .preds
                .iter()
                .fold(Since::default(), |a, &q| a.or(out[q]));
            for (i, inst) in p.blocks[b].insts.iter().enumerate() {
                if inst.name() == "s_barrier" {
                    since = Since::default();
                }
                let Some(a) = access(inst, (st.reach[b], st.guards[b][i])) else {
                    continue;
                };
                // A read of what another lane may have written; a write over
                // what another lane may have yet to read. A read of the dword
                // the same lanes wrote reads this lane's own write, and a
                // write over the dword the same lanes read overwrites only
                // this lane's own read: neither needs another lane, so neither
                // needs a barrier.
                let stale = a.reads && since.written && !(a.own.is_some() && since.writes == a.own);
                let early = a.writes && since.read && !(a.own.is_some() && since.reads == a.own);
                if stale || early {
                    if step[b] {
                        at.insert((b, i));
                        since = Since::default();
                    } else if stale {
                        return None;
                    }
                }
                since = since.after(a);
            }
            if step[b]
                && succ(b).iter().any(|&s| !step[s])
                && (since.written || since.read && divergent_writes)
            {
                at.insert((b, p.blocks[b].insts.len()));
                since = Since::default();
            }
            // What reaches a block only grows, so this ends; barriers placed
            // for more than reaches it are still right.
            let since = out[b].or(since);
            changed |= std::mem::replace(&mut out[b], since) != since;
        }
        if !changed {
            return Some(at);
        }
    }
}

/// Per block, whether every lane of the group runs it together, the same
/// number of times, however the host splits the group into waves, so that a
/// group barrier can go there: outside the region of every branch whose
/// condition may differ between waves ([`halves::branch_regions`]). That is
/// a per-lane branch, or one on a scalar not computed alike in every wave.
/// Every block each lane runs once ([`once_per_lane`]) is one; so is a loop
/// whose count every wave computes alike, from the group's inputs,
/// constants and scalar loads through scalar code (not from lane masks,
/// other lanes' values or hardware state). Such a scalar is the same in
/// every console wave of the group too.
///
/// Scalars are assumed alike until shown otherwise (a loop counter needs
/// itself), and the regions and the scalars are narrowed together to a
/// fixed point. With an indirect branch, the blocks each lane runs once.
pub(crate) fn in_step(p: &Program, st: &Structured) -> Vec<bool> {
    in_step_impl(p, st, None)
}

/// [`in_step`] for a group that is one console wave, with `wave_unif`: VGPR
/// values [`halves::lane_uniform`] proved the same in every lane of the
/// console wave. A first-lane read of one, unguarded where every lane runs
/// together, gives both of its host halves the console's value, so a loop on
/// it runs as many times in each. So does a lane read into a scalar: every
/// lane of the console wave asks for the same console lane, or reads a value
/// every lane holds. Only the console wave's uniformity is needed here
/// because the group is that one wave; a group of several waves must use
/// [`in_step`], where such a read is not alike.
///
/// "Unguarded" is about EXEC divergence (`Structured::guards`): a scalar
/// branch on alike values does not diverge EXEC, so the instruction has no
/// guard and its block stays [`in_step`]; one on a value that may differ
/// between host waves drops the block from `step`. An EXEC narrowing with no
/// branch is the same question: a guard over scalars already proved alike
/// (an `s_cselect` of a uniform compare, say) enters or skips in both halves
/// together and is admitted; one over a lane mask, a per-lane value or a
/// scalar not shown alike is not. A guard left by a lane-dependent branch is
/// therefore still refused with the reason it had.
pub(super) fn in_step_one_wave(
    p: &Program,
    st: &Structured,
    wave_unif: &HashSet<Value>,
) -> Vec<bool> {
    in_step_impl(p, st, Some(wave_unif))
}

fn in_step_impl(
    p: &Program,
    st: &Structured,
    wave_unif: Option<&HashSet<Value>>,
) -> Vec<bool> {
    let Some(regions) = halves::branch_regions(st) else {
        return once_per_lane(p);
    };
    let n = p.blocks.len();
    let scalar = |r: Reg| matches!(r, Reg::S(_) | Reg::Scc);
    // Not EXEC or VCC: lane masks.
    let mask = |r: Reg| matches!(r, Reg::S(k) if [EXEC, EXEC + 1, VCC, VCC + 1].contains(&k));
    // Scalar writes no host wave can compute alike: other lanes' values,
    // hardware state, atomics, coherent loads (the group may write them).
    let own = |inst: &Inst| {
        let name = inst.name();
        match &inst.fields {
            Fields::Sop { .. } => {
                name.starts_with("s_getreg")
                    || name.starts_with("s_sendmsg")
                    || name.contains("waveid")
            }
            Fields::Smem { cache, .. } => {
                !(name.starts_with("s_load") || name.starts_with("s_buffer_load")) || cache.glc
            }
            _ => true,
        }
    };
    let mut alike: Set<Value> = p
        .inputs
        .iter()
        .filter(|(r, _)| scalar(*r))
        .map(|(_, v)| *v)
        .chain(p.blocks.iter().flat_map(|b| {
            b.phis
                .iter()
                .filter(|f| scalar(f.reg))
                .map(|f| f.value)
                .chain(
                    b.insts
                        .iter()
                        .flat_map(|i| i.writes.iter().filter(|w| scalar(w.0)).map(|w| w.1)),
                )
        }))
        .collect();
    loop {
        let mut step = vec![true; n];
        for (d, region) in &regions {
            let LaneExit::Branch { when, .. } = st.exits[*d] else {
                continue;
            };
            let together = st
                .bools
                .support(when)
                .iter()
                .all(|a| matches!(a, Atom::Uniform(v) if alike.contains(v)));
            if !together {
                for (b, &r) in region.iter().enumerate() {
                    step[b] &= !r;
                }
            }
        }
        let mut next: Set<Value> = p
            .inputs
            .iter()
            .filter(|(r, _)| scalar(*r))
            .map(|(_, v)| *v)
            .collect();
        for (b, block) in p.blocks.iter().enumerate() {
            // Every host wave enters by the same edge.
            let entered = step[b] && block.preds.iter().all(|&q| step[q]);
            for phi in &block.phis {
                if scalar(phi.reg) && entered && phi.args.iter().all(|a| alike.contains(a)) {
                    next.insert(phi.value);
                }
            }
            for (i, inst) in block.insts.iter().enumerate() {
                // A guard (an EXEC narrowing without a branch) under which
                // every lane still enters or none does: its condition is over
                // scalars already proved alike, so both host halves run the
                // instruction or neither does. A guard over a lane mask, a
                // per-lane value or a scalar not shown alike is not: the
                // halves execute it different numbers of times. Only the
                // scalar destinations of such reads are admitted below; a
                // mask read as data is a ballot's business, not this proof's.
                let guard_alike = st.guards[b][i].is_none_or(|g| {
                    st.bools
                        .support(g)
                        .iter()
                        .all(|a| matches!(a, Atom::Uniform(v) if alike.contains(v)))
                });
                // A first-lane read of a vector every lane of the console
                // wave holds gives both host waves the console's value, but
                // only where every lane runs together: under a lane-dependent
                // guard the halves read different first lanes. A guard on
                // alike scalars is fine: every lane enters or none does. Only
                // for a one-wave group (`wave_unif`): a group of several
                // console waves has one such value per wave. (`v_readlane`
                // with a constant lane is handled below.)
                let first = wave_unif.is_some_and(|unif| {
                    inst.name() == "v_readfirstlane_b32"
                        && entered
                        && guard_alike
                        && inst.reads.iter().all(|&(r, v)| match r {
                            Reg::V(_) => unif.contains(&v),
                            // The lane mask is the read's own active set: an
                            // unguarded instruction in a `step` block runs it
                            // with every lane active in both host waves.
                            _ => mask(r) || scalar(r) && alike.contains(&v),
                        })
                });
                // A lane read into a scalar is one value for the whole
                // console wave: all its lanes ask for the same console lane
                // (a constant one, or one the host waves compute alike), or
                // the source is a value every lane of the console wave holds,
                // so whichever lane each half reads is the same. Unguarded,
                // or guarded only by alike scalars, where every lane runs
                // together, it is alike in both host halves of a one-wave
                // group; a group of several waves has one such value per wave.
                // The source may come from a lane: a constant lane reads the
                // one console lane by itself.
                let lane_read = wave_unif.is_some_and(|unif| {
                    if inst.name() != "v_readlane_b32" || !entered || !guard_alike {
                        return false;
                    }
                    let Fields::Valu(v) = &inst.fields else {
                        return false;
                    };
                    let source_uniform = match v.src.first() {
                        Some(&Operand::Vector { reg, .. }) => {
                            inst.read(Reg::V(reg)).is_some_and(|x| unif.contains(&x))
                        }
                        _ => false,
                    };
                    let lane_uniform = match v.src.get(1) {
                        Some(&op) => match crate::resource::lane_of(op) {
                            // A constant console lane: every lane reads it.
                            Some(_) => true,
                            // A lane shown the same in every host wave.
                            None => match op {
                                Operand::Scalar { code, .. } if code != NULL => inst
                                    .read(Reg::S(code))
                                    .is_some_and(|x| scalar(Reg::S(code)) && alike.contains(&x)),
                                _ => false,
                            },
                        },
                        None => false,
                    };
                    source_uniform || lane_uniform
                });
                let from = first
                    || lane_read
                    || inst
                        .reads
                        .iter()
                        .all(|&(r, v)| scalar(r) && !mask(r) && alike.contains(&v));
                if from && (!own(inst) || first || lane_read) {
                    next.extend(inst.writes.iter().filter(|w| scalar(w.0)).map(|w| w.1));
                }
            }
        }
        if next.len() == alike.len() {
            return step;
        }
        alike = next;
    }
}

/// Per block, whether each lane of the group runs it exactly once: no cycle
/// passes through it, and every path from the entry to an end does. A group
/// barrier needs every lane of the group, so it can go only in these.
pub(crate) fn once_per_lane(p: &Program) -> Vec<bool> {
    let n = p.blocks.len();
    let succ = |b: usize| p.blocks[b].exit.successors();
    // Blocks reachable from `from`'s successors (or from `from` itself when
    // `start`), never entering `avoid`.
    let reach = |from: usize, start: bool, avoid: Option<usize>| {
        let mut seen = vec![false; n];
        let mut stack = if start { vec![from] } else { succ(from) };
        while let Some(b) = stack.pop() {
            if Some(b) == avoid || std::mem::replace(&mut seen[b], true) {
                continue;
            }
            stack.extend(succ(b));
        }
        seen
    };
    (0..n)
        .map(|b| {
            let ends_around = b != 0
                && reach(0, true, Some(b))
                    .iter()
                    .enumerate()
                    .any(|(q, &r)| r && succ(q).is_empty());
            !reach(b, false, None)[b] && !ends_around
        })
        .collect()
}
