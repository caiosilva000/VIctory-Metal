//! Numeric, asset-free translation diagnostics (task C30).
//!
//! Five translated drawing pipelines pass zero visibility samples while every
//! synthetic fixture of this repository covers its target, so the open question
//! is what this translator actually did with the console vertex programs. A
//! [`TranslationStats`] is that report: **counts and public AMD RDNA2/GCN ISA
//! mnemonic classes only**, never instruction bytes, never a decoded listing,
//! never a path. [`translation_stats`] summarises a container; a caller that
//! only holds the decoded program uses [`program_translation_stats`].
//!
//! A container the translation passes refuse is not silence: a boot has to
//! know which seam refused it. [`StatsUnavailable`] is that class — not a
//! container, not a vertex program, no program, or a refused translation — and
//! [`translation_stats_or_reason`] carries it beside the summary.
//! [`stage_translation_summary`] is the whole report a pipeline publishes for
//! one stage: the container path when it can state one, otherwise the
//! container's decoded [`program_words`] — and, for a payload that is not a
//! container at all (the stage envelope the guest hands the translator on the
//! live path), the payload's own bytes read as little-endian `u32` program
//! words — through [`program_translation_stats`]. [`StatsSource`] is which
//! intake answered, so the line's `src=` tag says where the numbers came from
//! (both word paths count every load unbound, so their `zero=` is
//! over-counted).
//!
//! A word payload may carry a bounded prefix before the code (a length, a stage
//! tag, a hash). When the decode at offset 0 states no instruction,
//! [`stage_translation_summary`] probes offsets 1..=`MAX_PROGRAM_WORD_OFFSET`
//! and accepts the first one that decodes to a non-zero instruction count; the
//! tag names the offset that won (`src=program` at 0, `src=program+3` after
//! three skipped words). No offset that decodes still refuses by name rather
//! than fabricating a census.
//!
//! # The emit seam
//!
//! [`stage_translation_summary`] is a *reconstruction*: it parses bytes a caller
//! still holds. The translation itself holds more than bytes — the decoded
//! program, the IR it built, the root signature, the tracked resources and the
//! raised stage data — so the number producing seam is the emitter
//! ([`super::emit_shader`] / [`super::translate_shader`]). Those entry points
//! compute a [`TranslationStats`] where the instructions are in memory
//! ([`emitted_translation_stats`]) and attach it, with its [`StatsSource`], to
//! the translated artifact ([`super::TranslatedShader`]), so no consumer parses
//! the payload again. On that path `unavailable` is reachable for exactly one
//! class: [`StatsUnavailable::Undecodable`], the words the decoder states no
//! instruction for. A program the emitter lowered has decoded by definition, so
//! the class is the fail-closed answer, never a fabricated zero.
//!
//! The container and word seams stay: a caller that only holds bytes (the
//! stage-selection memo, a warm cache entry from before this seam) still gets a
//! row, tagged `src=container`, `src=program` or `src=program+<n>`. A row
//! rendered by the emitter is tagged `src=emit`. [`TranslationStats::stage_line`]
//! is the stable rendering of one stage for a publication, and
//! [`TranslationStats::summary_line`] the numeric part of it.
//!
//! The emit seam decodes the program's own patched words once, beside the
//! lowering that already decoded them; that is a translation-time cost, never a
//! per-draw one, and it buys a row nothing has to re-parse.
//!
//! # Where the numbers come from
//!
//! The instruction census is the decoder's (`gfx10::decode`: what the program
//! holds, all classes). Everything about the *translation* is the tree's own
//! classification rather than a second one:
//!
//! * the export facts ([`TranslationStats::exp_pos0_count`], `compr`, `en`,
//!   `done`) are the `exp` fields `io::raise` reads (`Fields::Exp`, target 12
//!   for `pos0`: `io`, "Vertex shaders ... `exp pos0` is the position");
//! * the input registers ([`TranslationStats::vertex_id_vgpr`],
//!   `instance_id_vgpr`, `reads_sgpr_mask`) are `Io::inputs` (`io::raise`'s
//!   vertex arm: the vertex id in v0, the instance id in v3) and the live-in
//!   registers `ir::Program::inputs`, which is also what
//!   `lower::Lower::inputs` reads;
//! * "unimplemented" is the set of classes `Lower::inst` has no arm for, which
//!   it answers with `Err` and a stub: the instruction's writes become
//!   `Val::Missing` (`emit/lower.rs`, `Lower::inst`'s `Err(why) if effect`
//!   split). See [`unimplemented`] for the exact classes and the site that
//!   refuses them;
//! * "zero stub" is a read of one of the load classes whose value the
//!   translation cannot take from any resource: `Lower::inst` leaves it
//!   `Val::Missing` (a root-signature dword no parameter holds,
//!   `Lower::user_data_smem`; a heap descriptor whose words the program reads
//!   as numbers, `Lower::view_addresses`; an untracked descriptor,
//!   `Lower::smem`). What the host's null view or absent root constant
//!   supplies in that case is 0; see [`ZeroStubClass`] and [`zero_stub`]. A
//!   user-data dword a constants block or a heap base holds is resolved first
//!   and is a read, not a zero: the declaration the layout states decides. A
//!   sampler descriptor the sampling instruction resolves from a sampler-heap
//!   load is a read too (the heap base's defined zero indexes the host's
//!   directly indexed sampler heap). The `s_getpc_b64` pair is **not** a stub:
//!   the emission defines the program counter and the 0 above it.
//!
//! # The clip-space evaluator
//!
//! [`TranslationStats::clip_eval`] answers the question the visibility counter
//! could not: for a vertex program whose only external input is the vertex id
//! (`p1`'s shape: no vertex buffer, no descriptor table, no root constant),
//! what clip-space `(x, y, z, w)` does the *translated arithmetic* produce for
//! `vid = 0, 1, 2`? The pass interprets the decoded IR itself ([`Machine`])
//! over a bounded set of arithmetic classes, with the console vertex ABI as the
//! initial register state (v0 the vertex id, v3 the instance id, `io::raise`'s
//! `StageIo::Vs` arm). Every value it cannot state exactly is a bounded blocker
//! name — `"sgpr"`, `"memory"`, `"fetch"`, `"undefined_vgpr"`,
//! `"control_flow"`, ... — never a guess.
//!
//! A read the pass cannot take from any resource blocks the evaluator
//! (`"sgpr"`, `"memory"`, `"fetch"`) rather than standing in a value for it,
//! so a clip position is never reported from data the translator did not have.
//! The same reads are what [`TranslationStats::zero_stub_reads`] counts.
//!
//! A program with more than one basic block, a phi, or a class the evaluator
//! does not model yields [`TranslationStats::clip_eval_blocker`] instead of a
//! number.
//!
//! # Cost
//!
//! [`translation_stats`] mirrors [`super::position_sources`]: it re-runs the
//! decoder, the resource tracker and I/O raising, so a caller publishes it from
//! a container it already keeps rather than on a draw path.

use crate::ShaderError;
use crate::dxbc::{self, FourCC};
use crate::gfx10::{self, Fields, Instruction, Operand};
use crate::io;
use crate::ir::{Inst, Program, Reg};
use crate::native::{HwStage, NativeProgram, RootParam, RootType};
use crate::resource::{self, Resources};

/// The most mnemonics [`TranslationStats::unimplemented_mnemonics`] keeps.
const MAX_MNEMONICS: usize = 8;

/// The longest [`TranslationStats::summary_line`] may be.
const MAX_SUMMARY: usize = 240;

/// The longest [`TranslationStats::stage_line`] may be: the summary's bound, the
/// longest stage prefix (`stage=vs `, nine bytes) and the longest seam tag
/// (`src=program+8 `, fourteen).
///
/// A publication that composes more fields keeps its own bound
/// (`victory-gpu`'s row renderer does); this is the producer's.
pub const MAX_STAGE_LINE: usize = MAX_SUMMARY + 9 + 14;

/// The most leading words the word intake will skip when offset 0 states no
/// instruction: the guest's stage envelope may carry a length, a stage tag or a
/// hash before the code. The probe is bounded to this many words either way.
const MAX_PROGRAM_WORD_OFFSET: usize = 8;

/// The `src=` tag of a word path that skipped `n` leading words, for
/// `n` in `1..=MAX_PROGRAM_WORD_OFFSET` (offset 0 is the plain `program` tag).
const PROGRAM_OFFSET_TAGS: [&str; MAX_PROGRAM_WORD_OFFSET] = [
    "program+1",
    "program+2",
    "program+3",
    "program+4",
    "program+5",
    "program+6",
    "program+7",
    "program+8",
];

/// Where a zero-stub read looked and found no data, so the host supplies the
/// constant 0. The class names the site, not the value: an unavailable read
/// keeps its class and its count ([`TranslationStats::zero_stub_reads`]) even
/// when the code around it changes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ZeroStubClass {
    /// A user-data dword: the root-signature memory the layout does not cover,
    /// or a parameter that is not a constants block.
    UserData,
    /// A descriptor the resource tracker could not bind (an untracked table
    /// entry, a buffer load with no tracked descriptor).
    Descriptor,
    /// A read from title memory the host has no copy for.
    TitleMemory,
    /// The program's own constant table: a dword past the table, or a
    /// descriptor-heap dword read as a number.
    ConstantTable,
}

impl ZeroStubClass {
    /// The stable `[a-z_]` name a census publishes.
    pub fn name(self) -> &'static str {
        match self {
            Self::UserData => "user_data",
            Self::Descriptor => "descriptor",
            Self::TitleMemory => "title_memory",
            Self::ConstantTable => "constant_table",
        }
    }

    /// The summary field's short tag.
    fn tag(self) -> &'static str {
        match self {
            Self::UserData => "zud",
            Self::Descriptor => "zds",
            Self::TitleMemory => "ztm",
            Self::ConstantTable => "zct",
        }
    }

    /// Every class, in the order the summary states them.
    pub const ALL: [ZeroStubClass; 4] = [
        Self::UserData,
        Self::Descriptor,
        Self::TitleMemory,
        Self::ConstantTable,
    ];
}

/// Zero-stub reads by class. The totals sum to
/// [`TranslationStats::zero_stub_reads`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ZeroStubCounts {
    pub user_data: usize,
    pub descriptor: usize,
    pub title_memory: usize,
    pub constant_table: usize,
}

impl ZeroStubCounts {
    /// How many reads `class` accounts for.
    pub fn of(self, class: ZeroStubClass) -> usize {
        match class {
            ZeroStubClass::UserData => self.user_data,
            ZeroStubClass::Descriptor => self.descriptor,
            ZeroStubClass::TitleMemory => self.title_memory,
            ZeroStubClass::ConstantTable => self.constant_table,
        }
    }

    fn add(&mut self, class: ZeroStubClass) {
        match class {
            ZeroStubClass::UserData => self.user_data += 1,
            ZeroStubClass::Descriptor => self.descriptor += 1,
            ZeroStubClass::TitleMemory => self.title_memory += 1,
            ZeroStubClass::ConstantTable => self.constant_table += 1,
        }
    }
}

/// Numeric, asset-free summary of what the translator did to one shader
/// container. Counts and public ISA mnemonic classes only — never bytes.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TranslationStats {
    /// "vs" | "ps" | "cs" | "gs" | "hs" | "ds" | "ms" | "as".
    pub stage: Option<&'static str>,
    /// Decoded instructions (all classes).
    pub instruction_count: usize,
    /// Instructions lowered to a constant stub: a class `Lower::inst` has no
    /// arm for, whose writes become `Val::Missing`.
    pub unimplemented_op_count: usize,
    /// The same by mnemonic class, bounded to [`MAX_MNEMONICS`], descending.
    pub unimplemented_mnemonics: Vec<(&'static str, usize)>,
    /// `s_load*`/`s_buffer_load*`/`buffer_load*`/`tbuffer_load*`/`s_getpc*`
    /// reads the translation gives the constant 0 instead of data.
    pub zero_stub_reads: usize,
    /// [`Self::zero_stub_reads`] by the site the translation looked at
    /// ([`ZeroStubClass`]).
    pub zero_stub_classes: ZeroStubCounts,
    /// The bounded reasons inside the classes, by `(class, reason, count)`,
    /// at most [`MAX_MNEMONICS`] entries. A class's total is exact; a reason
    /// past the bound is counted in [`Self::zero_stub_classes`] only.
    pub zero_stub_reasons: Vec<(ZeroStubClass, &'static str, usize)>,
    /// The number of `exp pos0` instructions.
    pub exp_pos0_count: usize,
    /// Any `exp pos0` with `compr = 1` (fp16-packed export).
    pub exp_pos0_compr: bool,
    /// OR of the `en` field across every `exp pos0`.
    pub exp_pos0_en_mask: u8,
    /// Any `exp pos0` with `done = 1`.
    pub exp_pos0_done: bool,
    /// The number of `exp mrt0` instructions (export target 0).
    pub exp_mrt0_count: usize,
    /// Any `exp mrt0` with `compr = 1` (fp16-packed colour export).
    pub exp_mrt0_compr: bool,
    /// OR of the `en` field across every `exp mrt0`.
    pub exp_mrt0_en_mask: u8,
    /// `image_*` reads (stores and atomics excluded) and formatted buffer
    /// reads (`tbuffer_load_*`): the texture resources a fragment program
    /// reads.
    pub reads_texture_count: usize,
    /// `v_interp_*` reads: the interpolated inputs a fragment program reads.
    pub reads_interp_count: usize,
    /// `s_load_*`/`s_buffer_load_*` (and the other scalar-memory classes)
    /// a program reads.
    pub reads_smem_count: usize,
    /// The VGPR the program reads the vertex id from.
    pub vertex_id_vgpr: Option<u8>,
    /// The VGPR the program reads the instance id from.
    pub instance_id_vgpr: Option<u8>,
    /// Bit n set = the program reads `s<n>`, n in 0..32.
    pub reads_sgpr_mask: u32,
    /// `(x, y, z, w)` for `vid = 0, 1, 2` of a pure `SV_VertexID` program.
    pub clip_eval: Option<[[f32; 4]; 3]>,
    /// Why it is not constant; bounded, asset-free.
    pub clip_eval_blocker: Option<String>,
}

impl TranslationStats {
    /// One bounded single-line, asset-free rendering, e.g.
    /// `inst=41 unimpl=0 zero=3 exp0=1 compr=0 mask=15 vid=v0 iid=- sgpr=0x00000000 clip=eval`.
    ///
    /// Never longer than [`MAX_SUMMARY`] characters, never a newline, and never
    /// more than eight hex digits after a `0x` (the SGPR mask is the only hex
    /// number and is not a byte or a word of code).
    pub fn summary_line(&self) -> String {
        let vgpr = |r: Option<u8>| match r {
            Some(r) => format!("v{r}"),
            None => "-".to_string(),
        };
        let clip = match (&self.clip_eval, &self.clip_eval_blocker) {
            (Some(_), _) => "eval".to_string(),
            (None, Some(why)) => format!("none:{why}"),
            (None, None) => "none".to_string(),
        };
        let mut line = format!(
            "inst={} unimpl={} zero={} exp0={} compr={} mask={} vid={} iid={} sgpr=0x{:08x} clip={}{}",
            self.instruction_count,
            self.unimplemented_op_count,
            self.zero_stub_reads,
            self.exp_pos0_count,
            u8::from(self.exp_pos0_compr),
            self.exp_pos0_en_mask,
            vgpr(self.vertex_id_vgpr),
            vgpr(self.instance_id_vgpr),
            self.reads_sgpr_mask,
            clip,
            self.zero_stub_summary(),
        );
        line.truncate(MAX_SUMMARY);
        line
    }

    /// The zero stubs by class, each with its bounded reason when it has one:
    /// ` zud=0 zds=2:untracked ztm=0 zct=1:heap_dword`. Stable, `[a-z0-9_:=+]`
    /// only after the leading space, so it parses and never adds a path.
    ///
    /// Empty when there is no zero stub: `zero=0` already says so, and a row
    /// for a program with none keeps the length it had.
    pub fn zero_stub_summary(&self) -> String {
        if self.zero_stub_reads == 0 {
            return String::new();
        }
        // A row read back from a cache entry that predates the class
        // breakdown has the total but no classes. Say so by name instead of
        // printing four fabricated zeros.
        let classified = ZeroStubClass::ALL
            .into_iter()
            .map(|class| self.zero_stub_classes.of(class))
            .sum::<usize>();
        if classified != self.zero_stub_reads {
            return " zclass=unknown".to_string();
        }
        let mut line = String::new();
        for class in ZeroStubClass::ALL {
            let count = self.zero_stub_classes.of(class);
            line.push(' ');
            line.push_str(class.tag());
            line.push('=');
            line.push_str(&count.to_string());
            if count > 0 {
                let reasons: Vec<&str> = self
                    .zero_stub_reasons
                    .iter()
                    .filter(|e| e.0 == class)
                    .map(|e| e.1)
                    .collect();
                if !reasons.is_empty() {
                    line.push(':');
                    line.push_str(&reasons.join("+"));
                }
            }
        }
        line
    }

    /// The stable, bounded rendering of one stage: `stage=vs src=emit ` then
    /// [`Self::summary_line`], or just the `src=` tag when the stage is not
    /// known (a word payload summarised without one).
    ///
    /// `source` is which seam produced the numbers ([`StatsSource`]), so a
    /// reader can tell an emitter's row from one reconstructed out of the
    /// payload's bytes. Never longer than [`MAX_STAGE_LINE`], never a newline,
    /// never a path, an asset or a word of code.
    pub fn stage_line(&self, source: StatsSource) -> String {
        match self.stage {
            Some(stage) => format!(
                "stage={stage} src={} {}",
                source.name(),
                self.summary_line()
            ),
            None => format!("src={} {}", source.name(), self.summary_line()),
        }
    }
}

/// Why no summary could be stated for a container: a small, bounded,
/// asset-free class naming the seam that refused, so a caller publishes a
/// reason instead of a bare `null`.
///
/// The names are stable (`[a-z_]` only) and bounded, so a census can carry one
/// per pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StatsUnavailable {
    /// The bytes are not a `DXBC` container this crate parses, or the container
    /// carries no `DXIL`/`ACCC` part to read. Nothing in it is a console
    /// program this crate can reach.
    NotAContainer,
    /// The container's first program of a stage the emitter lowers is a pixel,
    /// compute, mesh or amplification program, not a vertex one.
    NotAVertexProgram,
    /// The container parses and carries a `DXIL`/`ACCC` part, but that part
    /// holds no program of a stage the emitter lowers (a PC container: a real
    /// DXIL module with no console program beside it), or the program carries
    /// no code words.
    NoProgram,
    /// A program part was found, but a translation pass refused it: the IR or
    /// range build, the resource tracker, I/O raising, or the decode.
    TranslationFailed,
    /// The emit path holds the program's own words, and the decoder states no
    /// instruction for them: a payload that did not decode.
    ///
    /// Unreachable for a program this crate emitted — the lowering decodes it
    /// before lowering it — so a row of this class is the fail-closed answer to
    /// words nobody could read, never a zero census.
    Undecodable,
}

impl StatsUnavailable {
    /// The stable, bounded class name a consumer publishes.
    pub fn name(self) -> &'static str {
        match self {
            Self::NotAContainer => "not_a_container",
            Self::NotAVertexProgram => "not_a_vertex_program",
            Self::NoProgram => "no_program",
            Self::TranslationFailed => "translation_failed",
            Self::Undecodable => "undecodable",
        }
    }
}

impl std::fmt::Display for StatsUnavailable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// `None` when the container is not a shader this crate translates, or is not a
/// vertex program. Mirrors [`super::position_sources`] in shape and cost model.
pub fn translation_stats(container: &[u8]) -> Result<Option<TranslationStats>, ShaderError> {
    translation_stats_classified(container, HwStage::Vs).map_err(|(_, error)| error)
}

/// [`translation_stats`] with the refusal classified, so a caller that reports
/// what it could not read names the seam ([`StatsUnavailable`]) instead of a
/// bare `null`.
///
/// `Ok(None)` is a container that parses and carries a program, but not a
/// vertex one ([`StatsUnavailable::NotAVertexProgram`]'s reason).
pub fn translation_stats_or_reason(
    container: &[u8],
) -> Result<Option<TranslationStats>, StatsUnavailable> {
    translation_stats_classified(container, HwStage::Vs).map_err(|(reason, _)| reason)
}

/// The classified summary: `Err` carries both the class a consumer publishes
/// and the exact [`ShaderError`] [`translation_stats`] returns for it.
///
/// `Ok(None)` is a container that parses and carries a program, but not one of
/// `wanted`'s stage (the class is [`StatsUnavailable::NotAVertexProgram`] for a
/// vertex query).
fn translation_stats_classified(
    container: &[u8],
    wanted: HwStage,
) -> Result<Option<TranslationStats>, (StatsUnavailable, ShaderError)> {
    let c = dxbc::Container::parse(container).map_err(|e| (StatsUnavailable::NotAContainer, e))?;
    let dxil = c
        .part(FourCC::DXIL)
        .or(c.part(FourCC::ACCC))
        .ok_or((
            StatsUnavailable::NotAContainer,
            ShaderError::Malformed("no DXIL part"),
        ))?;
    let programs = crate::native_programs(dxil.data)
        .map_err(|e| (StatsUnavailable::TranslationFailed, e))?
        .into_iter()
        .filter(|p| lowered_stage(p.stage))
        .collect::<Vec<_>>();
    if programs.is_empty() {
        return Err((
            StatsUnavailable::NoProgram,
            ShaderError::Unsupported {
                offset: 0,
                what: "a container without a vertex, pixel, compute, mesh or amplification program",
            },
        ));
    }
    let Some(native) = programs.into_iter().find(|p| p.stage == wanted) else {
        return Ok(None);
    };
    let failed = |e| (StatsUnavailable::TranslationFailed, e);
    // The same three passes `emit::prepare` runs, in the same order.
    let code = native.patched_code();
    let (p, st) = crate::range::build(&code, native.wave64, native.vgprs).map_err(failed)?;
    let res = resource::track(&p, &native.layout, native.stage, st.as_ref().ok()).map_err(failed)?;
    let io = io::raise(&p, &native).map_err(failed)?;
    let decoded = gfx10::decode(&code).map_err(failed)?;
    let ctx = Ctx {
        layout: &native.layout,
        res: Some(&res),
        io: Some(&io),
        stage: stage_name(native.stage),
        wave64: native.wave64,
    };
    Ok(Some(collect(&decoded, &p, &ctx)))
}

/// Which intake stated a [`TranslationStats`].
///
/// A publication carries the name beside the numbers, so evidence says where
/// they came from: the two word paths hold no root signature, descriptor
/// table or stage data, and their `zero=` is over-counted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StatsSource {
    /// The payload is a container this crate parses and its program of the
    /// stage answered: the root signature, resource tracker and stage data
    /// were available.
    Container,
    /// The payload's own little-endian program words answered at offset 0
    /// ([`program_translation_stats`]): nothing the program loads is bound.
    Program,
    /// The same words answered after `skipped` leading envelope words (a
    /// length, a stage tag, a hash) were skipped, `1..=MAX_PROGRAM_WORD_OFFSET`.
    ProgramAt(usize),
    /// The emitter computed the numbers where the decoded program is in memory
    /// ([`emitted_translation_stats`]): the root signature, the tracked
    /// resources and the raised stage data are its own, so its `zero=` counts
    /// only reads the translation really leaves unbound. Attached to
    /// [`super::TranslatedShader`] with the translation.
    Emit,
}

impl StatsSource {
    /// The stable, bounded tag a publication prefixes its line with.
    ///
    /// `container`, `program`, `emit`, then `program+<n>` for the words the
    /// bounded probe skipped; at most `program+8`, so the tag stays at most
    /// nine bytes.
    pub fn name(self) -> &'static str {
        match self {
            Self::Container => "container",
            Self::Program => "program",
            Self::Emit => "emit",
            Self::ProgramAt(skipped) if (1..=MAX_PROGRAM_WORD_OFFSET).contains(&skipped) => {
                PROGRAM_OFFSET_TAGS[skipped - 1]
            }
            // Unreachable through the probe; the stable base tag still names
            // the intake rather than inventing an offset.
            Self::ProgramAt(_) => "program",
        }
    }
}

/// The whole summary for one stage's program over both intakes.
///
/// The container path first: a payload this crate parses as a container
/// carries the root signature, the resource tracker and the stage data the word
/// path lacks. When it cannot state a summary — including the `not_a_container`
/// class the guest's stage envelope answers, which is not a container this
/// crate parses — the same bytes are read as little-endian `u32` program words
/// and [`program_translation_stats`] summarises them.
///
/// The word path is probed for a bounded leading prefix: when offset 0 states
/// no instruction, offsets 1..=`MAX_PROGRAM_WORD_OFFSET` are tried and the
/// first one that decodes is used, with [`StatsSource::ProgramAt`] naming the
/// words skipped.
///
/// `Err` is the class that refused both intakes. A summary is never fabricated
/// for a payload with no decoded instruction at any probed offset.
pub fn stage_translation_summary(
    payload: &[u8],
    stage: &'static str,
) -> Result<(TranslationStats, StatsSource), StatsUnavailable> {
    let wanted = lowered_stage_named(stage);
    let reason = match wanted {
        Some(wanted) => match translation_stats_classified(payload, wanted) {
            Ok(Some(stats)) => return Ok((stats, StatsSource::Container)),
            // The container parses and carries a program, just not one of this
            // stage: the class `translation_stats_or_reason` names for it.
            Ok(None) => stage_unavailable(stage),
            Err((reason, _)) => reason,
        },
        None => StatsUnavailable::NotAContainer,
    };
    let Some(words) = stage_program_words(payload, wanted) else {
        return Err(reason);
    };
    // A zero census at offset 0 is not a summary: probe a bounded prefix of
    // envelope words for the first offset that decodes. Nothing that decodes
    // anywhere is fabricated; nothing that decodes nowhere is reported.
    let Some((stats, source)) = probe_program(&words, stage) else {
        return Err(reason);
    };
    Ok((stats, source))
}

/// The summary of the first offset in `0..=MAX_PROGRAM_WORD_OFFSET` whose
/// decode states an instruction, with the intake that answered.
///
/// Offset 0 is the plain word path; a payload whose first words decode to
/// nothing (the stage envelope's length, stage tag or hash before the code) is
/// retried at 1, 2, ... up to the hard cap. The search is bounded to nine
/// decodes and runs only when the caller already reached the word path (the
/// container path never gets here), so it runs at most once per distinct
/// payload through the stage-selection memo.
///
/// `None` when no probed offset decodes to a non-zero instruction count.
fn probe_program(words: &[u32], stage: &'static str) -> Option<(TranslationStats, StatsSource)> {
    for skipped in 0..=MAX_PROGRAM_WORD_OFFSET {
        // A word offset past the end has no program: no later offset can.
        let tail = words.get(skipped..)?;
        let stats = program_translation_stats(tail, stage);
        if stats.instruction_count != 0 {
            let source = match skipped {
                0 => StatsSource::Program,
                skipped => StatsSource::ProgramAt(skipped),
            };
            return Some((stats, source));
        }
    }
    None
}

/// The class a container that parses but carries no program of `stage`
/// publishes.
fn stage_unavailable(stage: &'static str) -> StatsUnavailable {
    if stage == "vs" {
        StatsUnavailable::NotAVertexProgram
    } else {
        StatsUnavailable::NoProgram
    }
}

/// The program words of `payload` for `wanted`: a container's program of that
/// stage, or — when the payload is not a container this crate parses, which is
/// what the guest hands the translator on the live path — the payload itself as
/// little-endian `u32` words.
///
/// A payload that parses as a container is never read as words: its bytes are a
/// header and parts, not code. `None` is no program either way.
fn stage_program_words(payload: &[u8], wanted: Option<HwStage>) -> Option<Vec<u32>> {
    if dxbc::Container::parse(payload).is_ok() {
        let wanted = wanted?;
        let programs = container_programs(payload).ok()?;
        let words = words_of(&programs.iter().find(|p| p.stage == wanted)?.patched_code());
        return (!words.is_empty()).then_some(words);
    }
    // The stage envelope itself: a whole number of words, or no program.
    (payload.len().is_multiple_of(4) && !payload.is_empty()).then(|| words_of(payload))
}

/// `code` as little-endian `u32` program words, dropping a trailing partial
/// word.
fn words_of(code: &[u8]) -> Vec<u32> {
    code.as_chunks::<4>()
        .0
        .iter()
        .map(|word| u32::from_le_bytes(*word))
        .collect()
}

/// The whole summary for a vertex container, kept for callers that publish a
/// vertex line: [`stage_translation_summary`] over `"vs"`.
///
/// The returned line is the producer's [`TranslationStats::summary_line`]
/// prefixed with `src=container`, `src=program`, or `src=program+<n>` when the
/// bounded probe skipped `n` envelope words before the code, so a reader knows
/// the word paths counted every scalar and buffer read unbound (their `zero=`
/// is over-counted). `Err` is the class that refused both intakes; a summary is
/// never fabricated for a program with no decoded instructions.
pub fn vertex_translation_summary(container: &[u8]) -> Result<String, StatsUnavailable> {
    let (stats, source) = stage_translation_summary(container, "vs")?;
    Ok(format!("src={} {}", source.name(), stats.summary_line()))
}

/// The code words of the container's vertex console program: the same machine
/// code [`translation_stats`] decodes, without the root signature, resource
/// tracking or stage data a later pass can refuse.
///
/// This is the container-only form of [`stage_translation_summary`]'s word
/// path. The container's vertex program is selected by name, not by position,
/// so a container carrying several still answers for its vertex stage. The
/// words are all this path knows, so every load is unbound and
/// [`program_translation_stats`] over-counts `zero=`.
pub fn program_words(container: &[u8]) -> Result<Vec<u32>, StatsUnavailable> {
    let programs = container_programs(container)?;
    let native = programs
        .iter()
        .find(|p| p.stage == HwStage::Vs)
        .ok_or(StatsUnavailable::NotAVertexProgram)?;
    let words = words_of(&native.patched_code());
    if words.is_empty() {
        return Err(StatsUnavailable::NoProgram);
    }
    Ok(words)
}

/// The container's programs of the stages the emitter lowers.
fn container_programs(container: &[u8]) -> Result<Vec<NativeProgram>, StatsUnavailable> {
    let c = dxbc::Container::parse(container).map_err(|_| StatsUnavailable::NotAContainer)?;
    let dxil = c
        .part(FourCC::DXIL)
        .or(c.part(FourCC::ACCC))
        .ok_or(StatsUnavailable::NotAContainer)?;
    let programs = crate::native_programs(dxil.data)
        .map_err(|_| StatsUnavailable::TranslationFailed)?
        .into_iter()
        .filter(|p| lowered_stage(p.stage))
        .collect::<Vec<_>>();
    if programs.is_empty() {
        return Err(StatsUnavailable::NoProgram);
    }
    Ok(programs)
}

/// Whether the emitter lowers a program of this stage.
fn lowered_stage(stage: HwStage) -> bool {
    matches!(
        stage,
        HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms | HwStage::As
    )
}

/// The stage a [`TranslationStats::stage`] tag names, when the emitter lowers
/// it.
fn lowered_stage_named(name: &str) -> Option<HwStage> {
    Some(match name {
        "vs" => HwStage::Vs,
        "ps" => HwStage::Ps,
        "cs" => HwStage::Cs,
        "ms" => HwStage::Ms,
        "as" => HwStage::As,
        _ => return None,
    })
}

/// The same summary for a console program that has not been packed into a
/// container yet, for callers that only hold the decoded program.
///
/// No root signature, descriptor table or stage data is known here, so nothing
/// the program loads is bound: every root-signature or descriptor read is
/// counted in [`TranslationStats::zero_stub_reads`] and blocks the evaluator
/// with `"sgpr"`/`"memory"`/`"fetch"`. Pass the container to
/// [`translation_stats`] when its layout is available.
pub fn program_translation_stats(program: &[u32], stage: &'static str) -> TranslationStats {
    let code: Vec<u8> = program.iter().flat_map(|w| w.to_le_bytes()).collect();
    let Ok(decoded) = gfx10::decode(&code) else {
        return TranslationStats {
            stage: Some(stage),
            ..TranslationStats::default()
        };
    };
    let p = crate::ir::build(&code, false, 256).ok();
    let ctx = Ctx {
        layout: &[],
        res: None,
        io: None,
        stage,
        wave64: false,
    };
    match &p {
        Some(p) => collect(&decoded, p, &ctx),
        None => collect(&decoded, &EMPTY, &ctx),
    }
}

/// A program with no instructions, for a decode that produced IR the pass
/// cannot read: the census, the exports and the stage facts are still reported.
static EMPTY: Program = Program {
    wave64: false,
    blocks: Vec::new(),
    inputs: Vec::new(),
};

/// The summary the translation itself states, computed where the decoded
/// program is in memory (task C32): the same [`collect`] the container path
/// uses, over the program's own patched words, its IR, the raised stage data,
/// the tracked resources and the root signature the emitter lowered.
///
/// This is the seam a consumer should prefer: no payload is parsed again, so a
/// row exists for the words the guest hands the translator even when those
/// bytes are not a container at all. The numbers agree with [`collect`]'s by
/// construction; the only difference from [`program_translation_stats`] is that
/// the layout, the tracked resources and the stage data are known, so `zero=`
/// counts only the reads the translation really leaves unbound.
///
/// `Err` is [`StatsUnavailable::Undecodable`], the words no decoder states an
/// instruction for. A program the emitter lowered has decoded already, so this
/// is the fail-closed answer, never a zero census.
pub(crate) fn emitted_translation_stats(
    native: &NativeProgram,
    p: &Program,
    io: &io::Io,
    res: &Resources,
) -> Result<TranslationStats, StatsUnavailable> {
    let code = native.patched_code();
    let decoded = gfx10::decode(&code).map_err(|_| StatsUnavailable::Undecodable)?;
    if decoded.is_empty() {
        return Err(StatsUnavailable::Undecodable);
    }
    let ctx = Ctx {
        layout: &native.layout,
        res: Some(res),
        io: Some(io),
        stage: stage_name(native.stage),
        wave64: native.wave64,
    };
    Ok(collect(&decoded, p, &ctx))
}

/// The stage tag the container's [`HwStage`] publishes.
pub(crate) fn stage_name(stage: HwStage) -> &'static str {
    match stage {
        HwStage::Vs => "vs",
        HwStage::Ps => "ps",
        HwStage::Cs => "cs",
        HwStage::Gs => "gs",
        HwStage::Hs => "hs",
        HwStage::Ms => "ms",
        HwStage::As => "as",
        HwStage::Ls => "ls",
        HwStage::Es => "es",
    }
}

/// What the pass knows about the program's surroundings.
struct Ctx<'a> {
    /// The root signature's parameters (`NativeProgram::layout`); empty when
    /// unknown.
    layout: &'a [RootParam],
    /// The tracked addresses and descriptors; `None` when no layout is known,
    /// which is "nothing is bound".
    res: Option<&'a Resources>,
    io: Option<&'a io::Io>,
    stage: &'static str,
    wave64: bool,
}

fn collect(decoded: &[Instruction], p: &Program, ctx: &Ctx<'_>) -> TranslationStats {
    let mut stats = TranslationStats {
        stage: Some(ctx.stage),
        instruction_count: decoded.len(),
        ..TranslationStats::default()
    };

    // Exports: the `exp` fields `io::raise` reads (`Fields::Exp`, target 12
    // is a vertex stage's `pos0`, target 0 a fragment stage's `mrt0`).
    for inst in decoded {
        let Fields::Exp {
            target,
            src,
            compr,
            done,
            ..
        } = inst.fields(ctx.wave64)
        else {
            continue;
        };
        if !matches!(target, 0 | 12) {
            continue;
        }
        let mut mask = 0u8;
        for (channel, source) in src.iter().enumerate() {
            if source.is_some() {
                mask |= 1 << channel;
            }
        }
        if target == 12 {
            stats.exp_pos0_count += 1;
            stats.exp_pos0_compr |= compr;
            stats.exp_pos0_done |= done;
            stats.exp_pos0_en_mask |= mask;
        } else {
            stats.exp_mrt0_count += 1;
            stats.exp_mrt0_compr |= compr;
            stats.exp_mrt0_en_mask |= mask;
        }
    }

    // Unimplemented classes: what `Lower::inst` answers with a stub.
    for inst in decoded {
        let Some(name) = inst.name() else { continue };
        let fields = inst.fields(ctx.wave64);
        if unimplemented(name, &fields) {
            stats.unimplemented_op_count += 1;
            record(&mut stats.unimplemented_mnemonics, name);
        }
        // The reads a fragment program's row explains: what it samples, what it
        // interpolates and what it reads from scalar memory.
        match &fields {
            Fields::Image { .. } if !name.contains("store") => stats.reads_texture_count += 1,
            Fields::Buffer { format: Some(_), .. } => stats.reads_texture_count += 1,
            Fields::Vintrp { .. } => stats.reads_interp_count += 1,
            Fields::Smem { .. } => stats.reads_smem_count += 1,
            _ => {}
        }
    }
    stats
        .unimplemented_mnemonics
        .sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));

    // Inputs: the live-in registers and the I/O raising's meaning for them.
    stats.vertex_id_vgpr = input_vgpr(p, ctx, Input::VertexId);
    stats.instance_id_vgpr = input_vgpr(p, ctx, Input::InstanceId);
    for block in &p.blocks {
        for inst in &block.insts {
            for &(reg, _) in &inst.reads {
                if let Reg::S(n) = reg
                    && n < 32
                {
                    stats.reads_sgpr_mask |= 1 << n;
                }
            }
        }
    }

    // Zero stubs: reads the translation gives no source, by class and reason.
    for (b, block) in p.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            if let Some((class, reason)) = zero_stub(inst, (b, i), ctx) {
                stats.zero_stub_reads += 1;
                stats.zero_stub_classes.add(class);
                let at_bound = stats.zero_stub_reasons.len() >= MAX_MNEMONICS;
                match stats
                    .zero_stub_reasons
                    .iter_mut()
                    .find(|e| e.0 == class && e.1 == reason)
                {
                    Some(entry) => entry.2 += 1,
                    None if !at_bound => {
                        stats.zero_stub_reasons.push((class, reason, 1));
                    }
                    None => {}
                }
            }
        }
    }

    // The evaluator: only a vertex program exports a clip position.
    if ctx.stage == "vs" {
        let mut rows = Vec::with_capacity(3);
        let mut blocker = None;
        for vid in 0..3u32 {
            match Machine::new(ctx, vid).run(p) {
                Ok(values) => rows.push(values),
                // No `exp pos0`: there is no clip position to evaluate.
                Err("no_pos0") => {
                    rows.clear();
                    break;
                }
                Err(why) => blocker = blocker.or(Some(why)),
            }
        }
        match (rows.len(), blocker) {
            (3, _) => stats.clip_eval = Some([rows[0], rows[1], rows[2]]),
            (0, None) => {}
            (_, why) => stats.clip_eval_blocker = why.map(str::to_string),
        }
    }

    stats
}

/// The I/O meaning the pass asks about.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Input {
    VertexId,
    InstanceId,
}

/// The VGPR the program reads `input` from: `Io::inputs`' meaning when the
/// container's stage data is known, else the console vertex ABI `io::raise`
/// uses (v0 the vertex id, v3 the instance id).
fn input_vgpr(p: &Program, ctx: &Ctx<'_>, input: Input) -> Option<u8> {
    let wanted = |meaning: io::Input| match input {
        Input::VertexId => matches!(meaning, io::Input::VertexId),
        Input::InstanceId => matches!(meaning, io::Input::InstanceId),
    };
    let known = ctx.io.and_then(|io| {
        io.inputs.iter().find_map(|&(value, meaning)| {
            if !wanted(meaning) {
                return None;
            }
            p.inputs
                .iter()
                .find(|&&(_, v)| v == value)
                .and_then(|&(reg, _)| match reg {
                    Reg::V(n) => Some(n),
                    _ => None,
                })
        })
    });
    if known.is_some() {
        return known;
    }
    // Without stage data the console vertex ABI is the classification
    // (`io::raise`'s vertex arm). A register that is not live in is not read.
    let abi = match input {
        Input::VertexId => 0,
        Input::InstanceId => 3,
    };
    (ctx.stage == "vs" && p.inputs.iter().any(|&(r, _)| r == Reg::V(abi))).then_some(abi)
}

/// The ISA classes `Lower::inst` has no arm for: their writes are lowered to a
/// constant stub (`Val::Missing`), and the program is refused where the stub
/// reaches an export or a store.
///
/// Only classes the lowering refuses *as a whole* are listed, so the census
/// cannot drift from the emitter's behaviour on a name it does handle:
///
/// * `Fields::Flat` without a `global_` name: `Lower::inst` refuses with
///   `"flat memory"` (`flat_load_*`, `flat_store_*`, `scratch_*`: private
///   memory, which the host has no address space for);
/// * `Fields::Smem` other than `s_load_dword*`/`s_buffer_load_dword*`:
///   `Lower::smem` falls through to `Lower::descriptor_data`, which answers
///   `"a scalar memory read as data"` for these (`s_store_*`, `s_memtime`,
///   `s_atc_probe`, `s_dcache_*`, ...);
/// * `Fields::Vintrp` forms other than the three `Lower::interp` handles
///   (`v_interp_p1_f32`, `v_interp_p2_f32`, `v_interp_mov_f32`).
///
/// Every other class decodes to an arm of `Lower::inst`; a *name* that arm
/// still refuses is a refusal of the program (`ShaderError::Unsupported`), not
/// a silent stub, and is deliberately not counted here.
fn unimplemented(name: &str, fields: &Fields) -> bool {
    match fields {
        Fields::Flat { .. } => !name.starts_with("global_"),
        Fields::Smem { .. } => {
            !(name.starts_with("s_load_dword") || name.starts_with("s_buffer_load_dword"))
        }
        Fields::Vintrp { .. } => !matches!(
            name,
            "v_interp_p1_f32" | "v_interp_p2_f32" | "v_interp_mov_f32"
        ),
        _ => false,
    }
}

/// Adds one to `name`'s count, keeping at most [`MAX_MNEMONICS`] classes.
fn record(mnemonics: &mut Vec<(&'static str, usize)>, name: &'static str) {
    if let Some(entry) = mnemonics.iter_mut().find(|e| e.0 == name) {
        entry.1 += 1;
        return;
    }
    if mnemonics.len() < MAX_MNEMONICS {
        mnemonics.push((name, 1));
    }
}

/// Where the read at `site` finds no data, or `None` when it reads one.
///
/// The sites `emit/lower.rs` has:
///
/// * `s_getpc_b64`: `Lower::sop` writes the program counter in the low dword
///   and the constant 0 above it (`self.set(hi, Val::I32(zero))`), the code
///   address of a 32-bit layout: both are defined values, so neither is a
///   zero stub;
/// * `s_load_dword*`/`s_buffer_load_dword*`: a dword no root parameter holds
///   (`Lower::user_data_smem`), or a scalar address the tracker could not
///   trace (`Lower::descriptor_data`'s refusals). A root heap parameter's
///   dword is its 32-bit heap base, which the host defines as 0 and indexes
///   by descriptor, so it is a read; a descriptor load from the sampler heap
///   that the sampling instruction resolves is a read too, and only one whose
///   words the program reads as numbers is a zero;
/// * `buffer_load_*`/`tbuffer_load_format_*`: `Lower::buffer` has no
///   descriptor for an untracked site.
///
/// The user-data arm resolves each dword to the root parameter the layout says
/// holds it *before* it answers, so a dword a constants block or a heap base
/// supplies is a read, not a zero stub (`Lower::user` reads it, or returns the
/// defined 0 of a heap base). Only a dword no parameter holds, a heap
/// descriptor read as data, or a parameter that is not an address, is a named
/// zero.
fn zero_stub(
    inst: &Inst,
    site: resource::Site,
    ctx: &Ctx<'_>,
) -> Option<(ZeroStubClass, &'static str)> {
    let name = inst.name();
    match &inst.fields {
        // A code address is modeled at address 0: `s_getpc_b64`'s low dword
        // is the program counter and its high dword is the constant 0, both
        // defined by the emission (`Lower::sop`). Reading them is a read of
        // the translation's own code layout, not of missing shader data, so
        // the two dwords are not a zero stub. Loads *through* that address are
        // handled by the `Smem` arm below (`resource::CODE` reads the program's
        // own literals).
        Fields::Sop { .. } => None,
        Fields::Smem { .. } if is_scalar_read(name) => {
            let Some(res) = ctx.res else {
                return Some((
                    if name.starts_with("s_buffer_load") {
                        ZeroStubClass::Descriptor
                    } else {
                        ZeroStubClass::UserData
                    },
                    "no_layout",
                ));
            };
            // `s_buffer_load_*` names a descriptor, not the root signature's
            // memory (`Lower::smem` reads it from `res.descriptors`): a tracked
            // one is a read, and only an untracked one is a zero.
            if name.starts_with("s_buffer_load") {
                return (!res.descriptors.iter().any(|d| d.site == site))
                    .then_some((ZeroStubClass::Descriptor, "untracked"));
            }
            match res.scalar.iter().find(|(s, _)| *s == site).map(|(_, a)| a) {
                None => Some((ZeroStubClass::Descriptor, "untracked")),
                Some(address) => match address.param {
                    resource::CODE => None,
                    resource::MEMORY => None,
                    resource::USER_DATA => user_data_stub(inst, address, ctx),
                    param => match ctx.layout.get(param) {
                        // A resource-heap descriptor load is not a zero:
                        // `Lower::descriptor_data` resolves the descriptor
                        // (or its host view's address dwords) at the computed
                        // heap index, so the value is real host data.
                        //
                        // A sampler descriptor the program takes from the
                        // sampler heap is resolved the same way, by the
                        // sampling instruction's own `Source`
                        // (`Lower::handle` -> `heap_index`): the heap base is
                        // the defined zero of the host's directly indexed
                        // sampler heap, and the handle's index is
                        // `(base + offset) >> 4`. The descriptor's words are
                        // not read as data, so nothing is missing. A load no
                        // `Role::Sampler` descriptor names still reads the
                        // descriptor's words as numbers, which the host cannot
                        // supply (`Lower::view_addresses` refuses a sampler
                        // heap), and stays a named zero.
                        Some(p) if p.root == RootType::SamplerHeap => {
                            (!sampler_descriptor_at(ctx, site))
                                .then_some((ZeroStubClass::ConstantTable, "heap_dword"))
                        }
                        Some(_) => None,
                        None => Some((ZeroStubClass::Descriptor, "untracked")),
                    },
                },
            }
        }
        Fields::Buffer { .. } if name.ends_with("_inv") => None,
        Fields::Buffer { .. } => {
            let Some(res) = ctx.res else {
                return Some((ZeroStubClass::Descriptor, "no_layout"));
            };
            (!res.descriptors.iter().any(|d| d.site == site))
                .then_some((ZeroStubClass::Descriptor, "untracked"))
        }
        _ => None,
    }
}

/// Whether a `Role::Sampler` descriptor takes its words from the scalar load at
/// `site`. The sampling instruction resolves that descriptor through
/// `Lower::handle`, whose `heap_index` computes `(base + offset) >> 4` from the
/// heap's defined-zero base, so the load's own result dwords are never read as
/// data and the zero base is the intended value.
fn sampler_descriptor_at(ctx: &Ctx<'_>, site: resource::Site) -> bool {
    ctx.res.is_some_and(|res| {
        res.descriptors.iter().any(|d| {
            d.role == resource::Role::Sampler
                && d.source.leaves().iter().any(
                    |leaf| matches!(leaf, resource::Source::Loaded { load, .. } if *load == site),
                )
        })
    })
}

/// A scalar read from the root signature's memory: `None` when every dword it
/// loads is a root parameter `Lower::user` reads, otherwise the class and
/// reason of the first dword that is not.
///
/// A `UserData` address only exists for a program whose layout spills user data
/// through the pointer in user data 0-1 (`resource::Tracer::spill_loads`), so
/// that program uses title memory and `Lower::user` reads a root descriptor's
/// dword too. A constants block or a table always reads. A heap root
/// parameter's one dword is its 32-bit heap base, which the host defines as 0
/// and indexes by descriptor (`Lower::user`; module notes, "The heap bases of
/// dynamic resources are 0 and not listed"), so it is a read. A dword no
/// parameter covers is [`Lower::user_data_smem`]'s `Val::Missing`.
fn user_data_stub(
    inst: &Inst,
    address: &resource::Address,
    ctx: &Ctx<'_>,
) -> Option<(ZeroStubClass, &'static str)> {
    let count = scalar_read_dwords(inst.name()).unwrap_or(1);
    for k in 0..count {
        let index = address.offset / 4 + k;
        let Some((param, _dword)) = ctx.layout.iter().enumerate().find_map(|(i, p)| {
            let dword = index.checked_sub(p.user_data.into())?;
            (dword < p.sgprs).then_some((i, dword))
        }) else {
            return Some((ZeroStubClass::UserData, "uncovered_dword"));
        };
        match ctx.layout[param].root {
            RootType::Constants | RootType::Table | RootType::Descriptor => {}
            // The one dword a heap root parameter fills is its 32-bit heap
            // address (`native`'s `ResourceHeap`/`SamplerHeap`: "The 32-bit
            // address of the ... heap"). The host defines that base as 0 and
            // indexes the heap by descriptor (`Lower::user`; module notes,
            // "The heap bases of dynamic resources are 0 and not listed"), so
            // the translated value is the intended one, not missing data.
            RootType::ResourceHeap | RootType::SamplerHeap => {}
            _ => return Some((ZeroStubClass::UserData, "root_descriptor")),
        }
    }
    None
}

/// `s_load_dword*` or `s_buffer_load_dword*`: a scalar read with a result.
fn is_scalar_read(name: &str) -> bool {
    name.starts_with("s_load_dword") || name.starts_with("s_buffer_load_dword")
}

/// The dwords an `s_load_dword*` reads.
fn scalar_read_dwords(name: &str) -> Option<u32> {
    match name.strip_prefix("s_load_dword")? {
        "" => Some(1),
        "x2" => Some(2),
        "x4" => Some(4),
        "x8" => Some(8),
        "x16" => Some(16),
        _ => None,
    }
}

// --- the evaluator -------------------------------------------------------

/// The translated value of one register dword in the pass's evaluation.
#[derive(Clone, Copy, PartialEq)]
enum Ev {
    /// The program's own arithmetic on known inputs.
    Known(u32),
    /// The translator's constant 0: the upper dword of `s_getpc_b64`, and an
    /// export channel an instruction leaves disabled (the assembler's fill).
    Stub,
    /// Not constant: the bounded name of the first thing it needs.
    Needs(&'static str),
}

impl Ev {
    fn int(self) -> Result<u32, &'static str> {
        match self {
            Ev::Known(x) => Ok(x),
            Ev::Stub => Ok(0),
            Ev::Needs(why) => Err(why),
        }
    }

    fn float(self) -> Result<f32, &'static str> {
        self.int().map(f32::from_bits)
    }

    /// The value of a pair of `and`/`or`/... sources.
    fn bin(self, other: Ev, op: fn(u32, u32) -> u32) -> Ev {
        match (self.int(), other.int()) {
            (Ok(a), Ok(b)) => Ev::Known(op(a, b)),
            (Err(why), _) | (_, Err(why)) => Ev::Needs(why),
        }
    }
}

/// A shift kind for [`Ev::shift`].
#[derive(Clone, Copy)]
enum Shift {
    Left,
    Right,
    Arithmetic,
}

impl Ev {
    /// `self` shifted by `amount`'s low five bits. The hardware masks the count
    /// the same way.
    fn shift(self, amount: Ev, kind: Shift) -> Ev {
        match (self.int(), amount.int()) {
            (Ok(x), Ok(n)) => {
                let n = n & 31;
                Ev::Known(match kind {
                    Shift::Left => x << n,
                    Shift::Right => x >> n,
                    Shift::Arithmetic => ((x as i32) >> n) as u32,
                })
            }
            (Err(why), _) | (_, Err(why)) => Ev::Needs(why),
        }
    }
}

/// The evaluator's register state, and the clip position it exports.
struct Machine {
    vgpr: [Ev; 256],
    sgpr: [Ev; 128],
    /// The last `exp pos0`'s four channel values (`None`: the program exports
    /// no clip position).
    pos0: Option<[Ev; 4]>,
}

impl Machine {
    fn new(ctx: &Ctx<'_>, vid: u32) -> Self {
        let undefined = Ev::Needs("undefined_vgpr");
        let mut m = Machine {
            vgpr: [undefined; 256],
            sgpr: [Ev::Needs("sgpr"); 128],
            pos0: None,
        };
        if ctx.stage == "vs" {
            // `io::raise`'s vertex arm: the vertex id in v0, the primitive id
            // in v2, the instance id in v3.
            m.vgpr[0] = Ev::Known(vid);
            m.vgpr[2] = Ev::Needs("primitive_id");
            m.vgpr[3] = Ev::Needs("instance_id");
        }
        m
    }

    /// Runs the program and returns the clip position it exports.
    fn run(mut self, p: &Program) -> Result<[f32; 4], &'static str> {
        if p.blocks.len() > 1 || p.blocks.first().is_some_and(|b| !b.phis.is_empty()) {
            return Err("control_flow");
        }
        if let Some(block) = p.blocks.first() {
            for inst in &block.insts {
                self.exec(inst);
            }
        }
        let Some(pos0) = self.pos0 else {
            return Err("no_pos0");
        };
        // `PositionSource::Default`: D3D's assembler fills a clip-position
        // channel the program does not export with 0, and the fourth with 1
        // (`lower::PositionRow::fill_one`).
        let mut out = [0.0f32; 4];
        for (channel, value) in pos0.iter().enumerate() {
            out[channel] = match value {
                Ev::Known(bits) => f32::from_bits(*bits),
                // A channel the export disables: the assembler's fill.
                Ev::Stub if channel == 3 => 1.0,
                Ev::Stub => 0.0,
                Ev::Needs(why) => return Err(why),
            };
        }
        Ok(out)
    }

    fn write_operand(&mut self, dst: Option<&Operand>, value: Ev) {
        match dst {
            Some(&Operand::Vector { reg, dwords }) => {
                for k in 0..u16::from(dwords) {
                    self.vgpr[usize::from(reg.saturating_add(k as u8))] = value;
                }
            }
            Some(&Operand::Scalar { code, dwords }) => {
                for k in 0..u16::from(dwords) {
                    self.write_scalar(code.wrapping_add(k as u8), value);
                }
            }
            _ => {}
        }
    }

    fn write_scalar(&mut self, code: u8, value: Ev) {
        if usize::from(code) < 128 {
            self.sgpr[usize::from(code)] = value;
        }
    }

    fn operand(&self, op: &Operand) -> Ev {
        match *op {
            Operand::Const(code) => match resource::inline(code) {
                Some(x) => Ev::Known(x),
                // A read-only special source (vccz, execz, scc, ...).
                None => Ev::Needs("special_operand"),
            },
            Operand::Literal(x) => Ev::Known(x),
            Operand::Vector { reg, .. } => self.vgpr[usize::from(reg)],
            Operand::Scalar { code, .. } => self.scalar(code),
            Operand::Attr { .. } => Ev::Needs("interpolation"),
        }
    }

    fn scalar(&self, code: u8) -> Ev {
        match code {
            gfx10::NULL => Ev::Known(0),
            0..=105 => self.sgpr[usize::from(code)],
            _ => Ev::Needs("sgpr"),
        }
    }

    /// `src[k]`, negated and absolute-valued as the encoding says (VOP3).
    fn float_src(&self, v: &gfx10::Valu, k: usize) -> Result<f32, &'static str> {
        let op = v.src.get(k).ok_or("a missing operand")?;
        let mut x = self.operand(op).float()?;
        if v.abs >> k & 1 != 0 {
            x = x.abs();
        }
        if v.neg >> k & 1 != 0 {
            x = -x;
        }
        Ok(x)
    }

    fn int_src(&self, v: &gfx10::Valu, k: usize) -> Ev {
        v.src
            .get(k)
            .map(|op| self.operand(op))
            .unwrap_or(Ev::Needs("a missing operand"))
    }

    /// The float value of `src[k]`, or the blocker that stops it.
    fn float_of(&self, v: &gfx10::Valu, k: usize) -> Ev {
        match self.float_src(v, k) {
            Ok(x) => Ev::Known(x.to_bits()),
            Err(why) => Ev::Needs(why),
        }
    }

    fn exec(&mut self, inst: &Inst) {
        let name = inst.name();
        match &inst.fields {
            Fields::Sopp { .. } => {}
            Fields::Sop { dst, src, imm } => self.sop(name, dst, src, *imm),
            Fields::Smem { .. } => self.smem(inst),
            Fields::Valu(v) => self.valu(name, v),
            Fields::Vintrp { dst, .. } => {
                self.write_operand(Some(dst), Ev::Needs("interpolation"));
            }
            Fields::Exp {
                target, src, compr, ..
            } => self.export(*target, src, *compr),
            Fields::Buffer { data, .. } => {
                // A store's `data` is its value, not a destination.
                if name.contains("load") || name.contains("atomic") {
                    self.write_operand(data.as_ref(), Ev::Needs("fetch"));
                }
            }
            Fields::Image { data, .. } => {
                self.write_operand(Some(data), Ev::Needs("memory"));
            }
            Fields::Ds { dst, .. } | Fields::Flat { dst, .. } => {
                self.write_operand(dst.as_ref(), Ev::Needs("memory"));
            }
        }
    }

    fn sop(&mut self, name: &str, dst: &Option<Operand>, src: &[Operand], imm: Option<u16>) {
        let word = |m: &Self, k: usize| -> Ev {
            src.get(k)
                .map(|op| m.operand(op))
                .unwrap_or(Ev::Needs("a missing operand"))
        };
        let value = match name {
            "s_getpc_b64" => {
                // The code address is not modelled (the constant table it
                // reaches is data); the high dword is the translator's 0
                // (`Lower::sop`).
                if let Some(&Operand::Scalar { code, .. }) = dst.as_ref() {
                    self.write_scalar(code, Ev::Needs("pc"));
                    self.write_scalar(code.wrapping_add(1), Ev::Stub);
                }
                return;
            }
            "s_mov_b32" => word(self, 0),
            "s_movk_i32" => Ev::Known(imm.unwrap_or(0) as i16 as i32 as u32),
            "s_not_b32" => word(self, 0).bin(Ev::Known(u32::MAX), |a, b| a ^ b),
            "s_and_b32" => word(self, 0).bin(word(self, 1), |a, b| a & b),
            "s_or_b32" => word(self, 0).bin(word(self, 1), |a, b| a | b),
            "s_xor_b32" => word(self, 0).bin(word(self, 1), |a, b| a ^ b),
            "s_lshl_b32" => word(self, 0).shift(word(self, 1), Shift::Left),
            "s_lshr_b32" => word(self, 0).shift(word(self, 1), Shift::Right),
            "s_ashr_i32" => word(self, 0).shift(word(self, 1), Shift::Arithmetic),
            "s_add_i32" | "s_add_u32" => word(self, 0).bin(word(self, 1), u32::wrapping_add),
            "s_sub_i32" | "s_sub_u32" => word(self, 0).bin(word(self, 1), u32::wrapping_sub),
            "s_mul_i32" => word(self, 0).bin(word(self, 1), u32::wrapping_mul),
            _ => Ev::Needs("sgpr"),
        };
        self.write_operand(dst.as_ref(), value);
    }

    fn smem(&mut self, inst: &Inst) {
        let Fields::Smem { data, .. } = &inst.fields else {
            return;
        };
        let Some(&Operand::Scalar { code, .. }) = data.as_ref() else {
            return;
        };
        // A store's SDATA is its data, not a destination.
        if !is_scalar_read(inst.name()) {
            return;
        }
        let count = match inst.name().strip_prefix("s_load_dword") {
            Some("") => 1u8,
            Some("x2") => 2,
            Some("x4") => 4,
            Some("x8") => 8,
            Some("x16") => 16,
            // A scalar buffer load is one dword (or the `_x2`/`_x4` forms).
            _ => match inst.name().strip_prefix("s_buffer_load_dword") {
                Some("") | None => 1,
                Some("x2") => 2,
                Some("x4") => 4,
                Some("x8") => 8,
                Some("x16") => 16,
                Some(_) => 1,
            },
        };
        // The pass holds no descriptor or constant-table contents: a scalar
        // load's value is data it does not have. (The unbound ones are counted
        // by `zero_stub`.)
        let why = if inst.name().starts_with("s_buffer_load") {
            "memory"
        } else {
            "sgpr"
        };
        for k in 0..count {
            self.write_scalar(code.wrapping_add(k), Ev::Needs(why));
        }
    }

    fn valu(&mut self, name: &str, v: &gfx10::Valu) {
        if v.sdwa.is_some() || v.dpp.is_some() || v.opsel != 0 || v.omod != 0 || v.clamp {
            self.write_operand(v.dst.as_ref(), Ev::Needs("packed"));
            return;
        }
        let value = match name {
            "v_mov_b32" => self.int_src(v, 0),
            // A compare's destination is a lane mask; reading one as data is
            // what `Lower::mask_dword` refuses.
            "v_cndmask_b32" => Ev::Needs("lane_mask"),
            "v_cvt_f32_i32" => self
                .int_src(v, 0)
                .bin(Ev::Known(0), |x, _| (x as i32 as f32).to_bits()),
            "v_cvt_f32_u32" => self
                .int_src(v, 0)
                .bin(Ev::Known(0), |x, _| (x as f32).to_bits()),
            "v_cvt_i32_f32" => self
                .float_of(v, 0)
                .float()
                .map(|x| Ev::Known((x as i32) as u32))
                .unwrap_or_else(Ev::Needs),
            "v_cvt_u32_f32" => self
                .float_of(v, 0)
                .float()
                .map(|x| Ev::Known(x as u32))
                .unwrap_or_else(Ev::Needs),
            "v_not_b32" => self.int_src(v, 0).bin(Ev::Known(u32::MAX), |a, b| a ^ b),
            "v_add_f32" => self
                .float_of(v, 0)
                .bin_f32(self.float_of(v, 1), |a, b| a + b),
            "v_sub_f32" => self
                .float_of(v, 0)
                .bin_f32(self.float_of(v, 1), |a, b| a - b),
            "v_subrev_f32" => self
                .float_of(v, 0)
                .bin_f32(self.float_of(v, 1), |a, b| b - a),
            "v_mul_f32" | "v_mul_legacy_f32" => self
                .float_of(v, 0)
                .bin_f32(self.float_of(v, 1), |a, b| a * b),
            "v_min_f32" => self.float_of(v, 0).bin_f32(self.float_of(v, 1), f32::min),
            "v_max_f32" => self.float_of(v, 0).bin_f32(self.float_of(v, 1), f32::max),
            "v_fma_f32" | "v_mad_f32" => fma(
                self.float_of(v, 0),
                self.float_of(v, 1),
                self.float_of(v, 2),
            ),
            "v_fmac_f32" | "v_mac_f32" | "v_mac_legacy_f32" => {
                let dst = match v.dst.as_ref() {
                    Some(op) => self.operand(op),
                    None => Ev::Needs("a missing operand"),
                };
                fma(self.float_of(v, 0), self.float_of(v, 1), dst)
            }
            "v_and_b32" => self.int_src(v, 0).bin(self.int_src(v, 1), |a, b| a & b),
            "v_or_b32" => self.int_src(v, 0).bin(self.int_src(v, 1), |a, b| a | b),
            "v_xor_b32" => self.int_src(v, 0).bin(self.int_src(v, 1), |a, b| a ^ b),
            "v_xnor_b32" => self.int_src(v, 0).bin(self.int_src(v, 1), |a, b| !(a ^ b)),
            "v_add_u32" | "v_add_i32" | "v_add_nc_u32" => self
                .int_src(v, 0)
                .bin(self.int_src(v, 1), u32::wrapping_add),
            "v_sub_u32" | "v_sub_i32" | "v_sub_nc_u32" => self
                .int_src(v, 0)
                .bin(self.int_src(v, 1), u32::wrapping_sub),
            "v_subrev_nc_u32" => self
                .int_src(v, 0)
                .bin(self.int_src(v, 1), |a, b| b.wrapping_sub(a)),
            "v_mul_lo_u32" => self
                .int_src(v, 0)
                .bin(self.int_src(v, 1), u32::wrapping_mul),
            "v_mul_i32_i24" => self.int_src(v, 0).bin(self.int_src(v, 1), |a, b| {
                (a as i32 as i64 * b as i32 as i64) as u32
            }),
            "v_mul_u32_u24" => self.int_src(v, 0).bin(self.int_src(v, 1), |a, b| {
                (a & 0xFF_FFFF).wrapping_mul(b & 0xFF_FFFF)
            }),
            "v_min_u32" => self.int_src(v, 0).bin(self.int_src(v, 1), u32::min),
            "v_max_u32" => self.int_src(v, 0).bin(self.int_src(v, 1), u32::max),
            "v_min_i32" => self
                .int_src(v, 0)
                .bin(self.int_src(v, 1), |a, b| (a as i32).min(b as i32) as u32),
            "v_max_i32" => self
                .int_src(v, 0)
                .bin(self.int_src(v, 1), |a, b| (a as i32).max(b as i32) as u32),
            // The reverse forms take the shift amount in src0.
            "v_lshlrev_b32" => self.int_src(v, 1).shift(self.int_src(v, 0), Shift::Left),
            "v_lshrrev_b32" => self.int_src(v, 1).shift(self.int_src(v, 0), Shift::Right),
            "v_ashrrev_i32" => self
                .int_src(v, 1)
                .shift(self.int_src(v, 0), Shift::Arithmetic),
            "v_lshl_b32" => self.int_src(v, 0).shift(self.int_src(v, 1), Shift::Left),
            "v_lshr_b32" => self.int_src(v, 0).shift(self.int_src(v, 1), Shift::Right),
            "v_ashr_i32" => self
                .int_src(v, 0)
                .shift(self.int_src(v, 1), Shift::Arithmetic),
            _ => Ev::Needs("unsupported"),
        };
        self.write_operand(v.dst.as_ref(), value);
    }

    fn export(&mut self, target: u8, src: &[Option<Operand>; 4], compr: bool) {
        if target != 12 {
            return;
        }
        if compr {
            // Two channels per VGPR, as fp16 pairs: the pass does not unpack
            // them, so the clip position is not stated.
            self.pos0 = Some([Ev::Needs("compr"); 4]);
            return;
        }
        let mut values = [Ev::Stub; 4];
        for (i, source) in src.iter().enumerate() {
            // `en` clear: the export carries no value there (the assembler
            // fills the clip position's channels).
            if let Some(operand) = source {
                values[i] = self.operand(operand);
            }
        }
        self.pos0 = Some(values);
    }
}

impl Ev {
    /// `self op other` on the f32 both hold.
    fn bin_f32(self, other: Ev, op: fn(f32, f32) -> f32) -> Ev {
        match (self.float(), other.float()) {
            (Ok(a), Ok(b)) => Ev::Known(op(a, b).to_bits()),
            (Err(why), _) | (_, Err(why)) => Ev::Needs(why),
        }
    }
}

/// `a * b + c` in f32 (`v_fma_f32`/`v_mad_f32`, whose fusion the host's own
/// `fma` is).
fn fma(a: Ev, b: Ev, c: Ev) -> Ev {
    match (a.float(), b.float(), c.float()) {
        (Ok(a), Ok(b), Ok(c)) => Ev::Known(a.mul_add(b, c).to_bits()),
        (Err(why), _, _) | (_, Err(why), _) | (_, _, Err(why)) => Ev::Needs(why),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::{StageIo, Usage};

    /// A VOP1 word: `op vdst, src0`.
    fn vop1(op: u16, vdst: u32, src0: u32) -> u32 {
        0x7E00_0000 | u32::from(op) << 9 | vdst << 17 | src0
    }

    /// A VOP2 word: `op vdst, src0, v<vsrc1>`. The second source is always a
    /// VGPR (its 8-bit field), so only `src0` may be an inline constant.
    fn vop2(op: u16, vdst: u32, src0: u32, vsrc1: u32) -> u32 {
        u32::from(op) << 25 | vdst << 17 | vsrc1 << 9 | src0
    }

    /// A SOP1 word: `op sdst, ssrc0`.
    fn sop1(op: u16, sdst: u32, ssrc0: u32) -> u32 {
        0xBE80_0000 | u32::from(op) << 8 | sdst << 16 | ssrc0
    }

    /// `exp target, v<src0>-v<src3>` with the given `en` bits, `compr` and
    /// `done`. The source fields are plain VGPR indices (each is one byte).
    fn exp(target: u8, en: u32, compr: bool, done: bool, src: [u32; 4]) -> [u32; 2] {
        let w0 = 0xF800_0000
            | u32::from(target) << 4
            | en
            | u32::from(compr) << 10
            | u32::from(done) << 11
            | 1 << 12;
        let w1 = src[0] | src[1] << 8 | src[2] << 16 | src[3] << 24;
        [w0, w1]
    }

    const S_ENDPGM: u32 = 0xBF81_0000;
    /// The operand code of `v0`; add the VGPR index.
    const V: u32 = 256;
    /// Inline constants 1 and 2 (`128 + n`), and the floats 1.0 and 4.0.
    const K1: u32 = 129;
    const K2: u32 = 130;
    const F1: u32 = 242;

    /// `flat_load_dword v<vdst>, v0` (a FLAT-encoded private load).
    fn flat_load_dword(vdst: u32) -> [u32; 2] {
        [0xDC00_0000u32 | 0x00c << 18, vdst << 24]
    }

    /// `scratch_load_dword v<vdst>, off, s0` (a SCRATCH-encoded private load).
    fn scratch_load_dword(vdst: u32) -> [u32; 2] {
        [0xDC00_0000u32 | 1 << 14 | 0x00c << 18, vdst << 24]
    }

    /// `s_load_dword s<sdst>, s[0:1], 0` with the null `soffset`.
    fn s_load_dword(sdst: u32) -> [u32; 2] {
        [0xF400_0000 | sdst << 6, 0xFA00_0000]
    }

    /// `v_interp_p1_f32 v0, v0, attr0.x` (VINTRP, opcode 0).
    const VINTRP_P1: u32 = 0xC800_0000;

    /// `image_sample v0, v0, s0, s4` (MIMG, opcode `0x020`).
    const IMAGE_SAMPLE: [u32; 2] = [0xF080_0000, 0x0000_0000];

    /// `tbuffer_load_format_x v0, v0, s0, 0` (MTBUF, opcode 0).
    const TBUFFER_LOAD: [u32; 2] = [0xE800_0000, 0x0000_0000];

    /// `s_load_dword s0, s[0:1], 0`.
    const S_LOAD_DWORD_0: [u32; 2] = [0xF400_0000, 0xFA00_0000];

    /// A full-screen-triangle vertex program from the vertex id alone: a
    /// three-channel `exp pos0`, so the fourth channel is the assembler's 1.0
    /// fill. The position for vid = 0, 1, 2 is (-1,-1), (3,-1), (-1,3).
    fn fullscreen_vs() -> Vec<u32> {
        let mut w = vec![
            vop2(0x01b, 1, K1, 0), // v_and_b32 v1, 1, v0
            vop2(0x01a, 1, K2, 1), // v_lshlrev_b32 v1, 2, v1
            vop1(0x005, 1, V + 1), // v_cvt_f32_i32 v1, v1
            vop2(0x005, 1, F1, 1), // v_subrev_f32 v1, 1.0, v1
            vop2(0x016, 2, K1, 0), // v_lshrrev_b32 v2, 1, v0
            vop2(0x01a, 2, K2, 2), // v_lshlrev_b32 v2, 2, v2
            vop1(0x005, 2, V + 2), // v_cvt_f32_i32 v2, v2
            vop2(0x005, 2, F1, 2), // v_subrev_f32 v2, 1.0, v2
            vop1(0x001, 3, 128),   // v_mov_b32 v3, 0
        ];
        // exp pos0 v1, v2, v3, (w disabled) — three channels enabled, so the
        // fourth is the assembler's 1.0 fill.
        w.extend(exp(12, 0b0111, false, true, [1, 2, 3, 4]));
        w.push(S_ENDPGM);
        w
    }

    /// A word no encoding accepts: a payload beginning with it decodes to no
    /// instruction, the shape a stage envelope's leading length/tag/hash has
    /// when it is not code.
    const FILLER_WORD: u32 = 0xFFFF_FFFF;

    /// [`fullscreen_vs`] behind `leading` envelope words, little-endian, as the
    /// guest hands it over on the live path.
    fn envelope(leading: usize) -> Vec<u8> {
        let mut words = vec![FILLER_WORD; leading];
        words.extend(fullscreen_vs());
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    /// A `DXBC` container whose `DXIL` part is a console native blob (an
    /// `XBCH`-packed `FSSM`) carrying one program in `slot` (`0x28` vertex,
    /// `0x30` pixel) with `code`. Structurally what a title's console
    /// container is before translation; synthetic words only.
    fn console_container(kind: u16, slot: usize, code: &[u32]) -> Vec<u8> {
        console_container_with_layout(kind, slot, code, &[])
    }

    /// [`console_container`] with a root-signature layout in the program's
    /// record (`RootParam`'s `root`, `table_offset_dwords`, `sgprs`,
    /// `base_register`, `user_data`, `slot`). The table the layout entries
    /// name is empty: a synthetic program reads no used resources, and the
    /// lowering traces the loads the words themselves make.
    fn console_container_with_layout(
        kind: u16,
        slot: usize,
        code: &[u32],
        layout: &[RootParam],
    ) -> Vec<u8> {
        const SLOT_COUNT: u64 = 6;
        const ABSENT: u64 = 0xDEAD_BEEF_DEAD_BEEF;
        const RECORD_SIZE: u64 = 0x54;
        const RECORD_REGS: usize = 0x50;
        // The pixel stage data is the larger one (its export patch table ends
        // at 0x14c + 8 * 404); a vertex program reads only its first 0x18c.
        const STAGE_DATA: usize = 0x14c + 8 * (4 + 10 * 10 * 4);
        const XDAT_OFFSET: usize = 0x18;
        const NATIVE_KIND: u32 = 0x0d;
        const FSSM_VERSION: u32 = 0x101;
        const XBCH_VERSION: u32 = 3;

        let code: Vec<u8> = code.iter().flat_map(|w| w.to_le_bytes()).collect();
        let mut payload = SLOT_COUNT.to_le_bytes().to_vec();
        payload.resize(0x68, 0);
        for at in [0x08, 0x10, 0x18, 0x20, 0x28, 0x30, 0x48, 0x60] {
            payload[at..at + 8].copy_from_slice(&ABSENT.to_le_bytes());
        }
        let record = payload.len() as u64;
        payload[slot..slot + 8].copy_from_slice(&record.to_le_bytes());
        let code_at = record + RECORD_SIZE + STAGE_DATA as u64;
        payload.extend_from_slice(&code_at.to_le_bytes());
        payload.extend_from_slice(&(code.len() as u64).to_le_bytes());
        payload.extend_from_slice(&[0; 4]);
        payload.extend_from_slice(&0u32.to_le_bytes()); // wave64
        payload.resize(record as usize + RECORD_REGS, 0);
        payload.extend_from_slice(&(8u32 | 31 << 20).to_le_bytes());
        payload.extend_from_slice(&[0; STAGE_DATA]);
        payload.extend_from_slice(&code);
        if !layout.is_empty() {
            // The record's root table (native.rs `RootParam`): root type,
            // table offset, SGPR count, first register, first user-data
            // dword, root slot; 20 bytes an entry.
            const RECORD_LAYOUT: usize = 0x28;
            const RECORD_COUNTS: usize = 0x38;
            let table_at = payload.len();
            for p in layout {
                let root = match p.root {
                    RootType::Constants => 0,
                    RootType::Descriptor => 1,
                    RootType::Table => 3,
                    RootType::ImmediateSampler => 4,
                    RootType::ResourceHeap => 5,
                    RootType::SamplerHeap => 6,
                    RootType::Other(x) => x,
                };
                for value in [root, p.table_offset_dwords, p.sgprs, p.base_register] {
                    payload.extend_from_slice(&value.to_le_bytes());
                }
                payload.extend_from_slice(&[p.user_data, p.slot, 0, 0]);
            }
            let record = record as usize;
            payload[record + RECORD_LAYOUT..][..8]
                .copy_from_slice(&(table_at as u64).to_le_bytes());
            payload[record + RECORD_COUNTS..][..4]
                .copy_from_slice(&(layout.len() as u32).to_le_bytes());
        }

        let mut fssm = b"FSSM".to_vec();
        fssm.extend_from_slice(&FSSM_VERSION.to_le_bytes());
        fssm.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        fssm.extend_from_slice(&payload);
        let stream = miniz_oxide::deflate::compress_to_vec_zlib(&fssm, 6);
        let mut blob = b"XBCH".to_vec();
        blob.extend_from_slice(&XBCH_VERSION.to_le_bytes());
        blob.extend_from_slice(&(stream.len() as u64).to_le_bytes());
        blob.extend_from_slice(&(fssm.len() as u64).to_le_bytes());
        blob.extend_from_slice(&stream);
        container_with_native_blob(kind, &blob)
    }

    /// A `DXBC` container whose `DXIL` part carries a real DXIL module (a PC
    /// container: the `DXIL` part holds no console program).
    fn pc_container() -> Vec<u8> {
        const XDAT_OFFSET: usize = 0x18;
        let mut part = vec![0u8; XDAT_OFFSET];
        let version = (1u32 << 16) | (6 << 4);
        part[..4].copy_from_slice(&version.to_le_bytes());
        part[8..12].copy_from_slice(b"DXIL");
        let bitcode_at = part.len();
        part.extend_from_slice(&[0x42; 1024]);
        part[16..20].copy_from_slice(&((bitcode_at - 8) as u32).to_le_bytes());
        part[20..24].copy_from_slice(&1024u32.to_le_bytes());
        while part.len() % 4 != 0 {
            part.push(0);
        }
        let dwords = (part.len() / 4) as u32;
        part[4..8].copy_from_slice(&dwords.to_le_bytes());
        dxbc::build(&[(FourCC::DXIL, &part)])
    }

    /// The `DXIL` part of a console container: a program header, an `XDAT`
    /// index naming one packed native blob, and a four-byte bitcode tail.
    fn container_with_native_blob(kind: u16, blob: &[u8]) -> Vec<u8> {
        const XDAT_OFFSET: usize = 0x18;
        const NATIVE_KIND: u32 = 0x0d;
        let mut part = vec![0u8; XDAT_OFFSET];
        let version = (u32::from(kind) << 16) | (6 << 4);
        part[..4].copy_from_slice(&version.to_le_bytes());
        part[8..12].copy_from_slice(b"DXIL");
        part.extend_from_slice(b"XDAT");
        part.extend_from_slice(&1u32.to_le_bytes());
        part.extend_from_slice(&0x24u32.to_le_bytes());
        let blob_at = part.len() + 12;
        for value in [NATIVE_KIND, blob_at as u32, blob.len() as u32] {
            part.extend_from_slice(&value.to_le_bytes());
        }
        part.extend_from_slice(blob);
        let bitcode_at = part.len();
        part.extend_from_slice(&[0; 4]);
        part[16..20].copy_from_slice(&((bitcode_at - 8) as u32).to_le_bytes());
        part[20..24].copy_from_slice(&4u32.to_le_bytes());
        while part.len() % 4 != 0 {
            part.push(0);
        }
        let dwords = (part.len() / 4) as u32;
        part[4..8].copy_from_slice(&dwords.to_le_bytes());
        dxbc::build(&[(FourCC::DXIL, &part)])
    }

    /// `s_branch` with a dword offset far past the end of the code: the
    /// decode reads it and the IR build refuses it.
    fn far_branch() -> u32 {
        0xBF82_0000 | 0x7FFF
    }

    /// A vertex program whose `exp` names target 21: an export `io::raise`
    /// refuses for a vertex stage, so the container path cannot summarise it
    /// while its words still decode and count.
    fn export_io_raise_refuses() -> Vec<u32> {
        let mut words = vec![vop1(0x001, 1, 128)]; // v_mov_b32 v1, 0
        words.extend(exp(21, 0b0001, false, true, [1, 2, 3, 4]));
        words.push(S_ENDPGM);
        words
    }

    #[test]
    fn a_compressed_three_channel_pos0_export_reports_compr_and_en() {
        let mut words = vec![vop1(0x001, 1, 128), vop1(0x001, 2, 128)];
        words.extend(exp(12, 0b0111, true, true, [1, 1, 2, 0]));
        words.push(S_ENDPGM);
        let stats = program_translation_stats(&words, "vs");
        assert_eq!(stats.stage, Some("vs"));
        assert_eq!(stats.exp_pos0_count, 1);
        assert!(stats.exp_pos0_compr, "compr=1 is an fp16-packed export");
        assert_eq!(stats.exp_pos0_en_mask, 0b0111, "three channels enabled");
        assert!(stats.exp_pos0_done);
        // The fp16 pair packing is not unpacked, so no clip position is
        // claimed from it.
        assert_eq!(stats.clip_eval, None);
        assert_eq!(stats.clip_eval_blocker.as_deref(), Some("compr"));
    }

    #[test]
    fn an_unimplemented_class_is_counted_by_mnemonic() {
        let mut words = vec![vop1(0x001, 1, 128)];
        words.extend(flat_load_dword(2));
        words.extend(scratch_load_dword(3));
        words.extend(flat_load_dword(4));
        words.push(S_ENDPGM);
        let stats = program_translation_stats(&words, "vs");
        assert_eq!(stats.unimplemented_op_count, 3);
        assert_eq!(
            stats.unimplemented_mnemonics,
            vec![("flat_load_dword", 2), ("scratch_load_dword", 1)]
        );
    }

    #[test]
    fn an_unbound_scalar_load_is_a_zero_stub_and_the_code_pc_is_not() {
        let mut words = vec![sop1(0x01f, 0, 0)]; // s_getpc_b64 s[0:1]
        words.extend(s_load_dword(2)); // s_load_dword s2, s[0:1], 0
        words.push(S_ENDPGM);
        let stats = program_translation_stats(&words, "vs");
        assert_eq!(
            stats.zero_stub_reads, 1,
            "only the unbound root-signature read is missing data; the pc's \
             low and high dwords are the emission's own defined code address"
        );
        assert_eq!(
            stats.zero_stub_classes,
            ZeroStubCounts {
                user_data: 1,
                ..ZeroStubCounts::default()
            },
            "the one site is named by class, not lumped into one count"
        );
        assert_eq!(
            stats.zero_stub_reasons,
            [(ZeroStubClass::UserData, "no_layout", 1)]
        );
        let line = stats.summary_line();
        assert!(line.contains("zero=1"), "{line}");
        assert!(line.contains("zud=1:no_layout"), "{line}");
        assert!(!line.contains("pchigh"), "{line}");
        assert!(line.len() <= MAX_SUMMARY, "{line}");
    }

    #[test]
    fn a_code_address_read_is_defined_data_not_a_zero_stub() {
        // `s_getpc_b64 s[2:3]` alone: the emission stores the program counter
        // in the low dword and the constant 0 above it (`Lower::sop`), both
        // defined values of the translation's own 32-bit code address. The
        // census must not call the high dword a missing read, or a pipeline
        // that uses inline literals is reported with a zero stub it does not
        // have.
        let words = vec![sop1(0x01f, 2, 0), S_ENDPGM];
        let stats = program_translation_stats(&words, "vs");
        assert_eq!(
            stats.zero_stub_reads, 0,
            "the code address is defined data: {stats:?}"
        );
        assert_eq!(stats.zero_stub_classes, ZeroStubCounts::default());
        assert!(stats.zero_stub_summary().is_empty());
    }

    #[test]
    fn an_untracked_buffer_is_a_descriptor_zero_stub() {
        // `tbuffer_load_format_x v0, v0, s0, 0`: a formatted buffer read whose
        // descriptor no table or root parameter tracked.
        let mut words = TBUFFER_LOAD.to_vec();
        words.push(S_ENDPGM);
        let stats =
            emitted(&passes_with(&words, HwStage::Ps, &[])).expect("the words decode");
        assert_eq!(stats.zero_stub_reads, 1);
        assert_eq!(
            stats.zero_stub_classes,
            ZeroStubCounts {
                descriptor: 1,
                ..ZeroStubCounts::default()
            }
        );
        assert_eq!(
            stats.zero_stub_reasons,
            [(ZeroStubClass::Descriptor, "untracked", 1)]
        );
        assert!(stats.summary_line().contains("zds=1:untracked"));
    }

    /// A descriptor heap's dword read as a number is the literal 0
    /// (`Lower::user`), so it is a constant-table zero, not a user-data one.
    #[test]
    fn a_tracked_scalar_buffer_load_is_not_a_zero_stub() {
        // A table at s0; load its descriptor, then read through it with
        // `s_buffer_load_dword` (the compiler's scalar constant load).
        let layout = [RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }];
        let mut words = vec![
            0xBE86_0300, // s_mov_b32 s6, s0
            0xBE87_0380, // s_mov_b32 s7, 0
            0xF408_0203,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[6:7], 0x0
            0xF420_0504,
            0xFA00_0008, // s_buffer_load_dword s20, s[8:11], 0x8
        ];
        words.push(S_ENDPGM);
        let stats =
            emitted(&passes_with(&words, HwStage::Cs, &layout)).expect("the words decode");
        assert!(
            stats.reads_smem_count >= 2,
            "both scalar loads are in the census"
        );
        assert_eq!(
            stats.zero_stub_reads, 0,
            "the descriptor is tracked, so the buffer load reads data"
        );
    }

    #[test]
    fn a_buffer_cache_invalidation_is_not_a_read() {
        // `buffer_gl0_inv`: a no-op on the host, not a load with no descriptor.
        let words = [0xE1C4_0000, 0, S_ENDPGM];
        let stats = emitted(&passes_with(&words, HwStage::Cs, &[])).expect("the words decode");
        assert_eq!(stats.zero_stub_reads, 0);
    }


    /// A scalar read whose address is a resource-heap descriptor load is
    /// real data: `Lower::descriptor_data`/`view_addresses` resolves the
    /// descriptor (a buffer's host address, a texture's size fields) at the
    /// computed heap index. It is not a zero stub, and counting it as one
    /// made a live texture pipeline report a read the host had supplied.
    #[test]
    fn a_resource_heap_descriptor_load_is_defined_data() {
        // `s_load_dword s1, s[0:1], 0` with root parameter 0 a resource-heap
        // index in s0.
        let layout = [RootParam {
            root: RootType::ResourceHeap,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }];
        let mut words = vec![0xBE81_0380, 0xF400_0040, 0xFA00_0000];
        words.push(S_ENDPGM);
        let stats =
            emitted(&passes_with(&words, HwStage::Cs, &layout)).expect("the words decode");
        assert_eq!(
            stats.zero_stub_reads, 0,
            "a resource-heap descriptor load is host view data"
        );
        assert_eq!(stats.zero_stub_classes, ZeroStubCounts::default());
    }

    /// A sampler heap's dword has no host data path: `Lower::view_addresses`
    /// handles only a table or a resource heap, so the read really is a zero
    /// stub and keeps its class.
    #[test]
    fn a_sampler_heap_dword_read_is_a_constant_table_zero() {
        let layout = [RootParam {
            root: RootType::SamplerHeap,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }];
        let mut words = vec![0xBE81_0380, 0xF400_0040, 0xFA00_0000];
        words.push(S_ENDPGM);
        let stats =
            emitted(&passes_with(&words, HwStage::Cs, &layout)).expect("the words decode");
        assert_eq!(
            stats.zero_stub_classes,
            ZeroStubCounts {
                constant_table: 1,
                ..ZeroStubCounts::default()
            },
            "a sampler heap's dword is the host's supplied 0"
        );
        assert_eq!(
            stats.zero_stub_reasons,
            [(ZeroStubClass::ConstantTable, "heap_dword", 1)]
        );
    }

    /// Every zero-stub class a fresh translation states must be named: the
    /// census row prints `zclass=unknown` only for an entry restored without
    /// its class breakdown (the shader/pipeline cache's reduced stats), never
    /// for a translation this pass computed. A regression that stops filling
    /// `zero_stub_classes` would make a fresh pipeline report `unknown`
    /// again.
    #[test]
    fn a_fresh_translation_names_every_zero_stub_class() {
        let heap_layout = [RootParam {
            root: RootType::SamplerHeap,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }];
        let mut heap = vec![0xBE81_0380, 0xF400_0040, 0xFA00_0000];
        heap.push(S_ENDPGM);
        let mut untracked = TBUFFER_LOAD.to_vec();
        untracked.push(S_ENDPGM);
        let mut unbound = spilled_user_data();
        if unbound.last() != Some(&S_ENDPGM) {
            unbound.push(S_ENDPGM);
        }
        let user_layout = [RootParam {
            root: RootType::Constants,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 17,
            slot: 0,
        }];
        let cases = [
            (
                emitted(&passes_with(&unbound, HwStage::Cs, &user_layout))
                    .expect("the spilled user-data load decodes"),
                ZeroStubClass::UserData,
            ),
            (
                emitted(&passes_with(&untracked, HwStage::Ps, &[]))
                    .expect("the untracked buffer decodes"),
                ZeroStubClass::Descriptor,
            ),
            (
                emitted(&passes_with(&heap, HwStage::Ps, &heap_layout))
                    .expect("the heap dword decodes"),
                ZeroStubClass::ConstantTable,
            ),
        ];
        for (stats, class) in cases {
            assert!(
                stats.zero_stub_reads > 0,
                "the case must exercise a zero stub: {stats:?}"
            );
            assert!(
                stats.zero_stub_classes.of(class) > 0,
                "the stub is named {class:?}: {stats:?}"
            );
            let classified: usize = ZeroStubClass::ALL
                .into_iter()
                .map(|c| stats.zero_stub_classes.of(c))
                .sum();
            assert_eq!(
                classified, stats.zero_stub_reads,
                "every counted stub has a class: {stats:?}"
            );
            let summary = stats.zero_stub_summary();
            assert!(
                !summary.contains("zclass=unknown"),
                "a fresh translation never prints an unknown class: {summary}"
            );
            assert!(
                stats.zero_stub_reasons.iter().any(|(c, ..)| *c == class),
                "the named class carries its bounded reason: {stats:?}"
            );
        }
    }

    /// The ordering defect: a user-data dword a constants block carries is a
    /// read through the translated block (`Lower::user`), not a zero stub.
    /// The dword's address is `USER_DATA` because the program spills user data
    /// through the pointer in user data 0-1; the layout then says which
    /// parameter holds it.
    #[test]
    fn a_user_data_dword_a_constants_block_holds_is_read_not_stubbed() {
        let stats = emitted(&passes_with(&spilled_user_data(), HwStage::Cs, &spill_layout()))
            .expect("the words decode");
        assert_eq!(
            stats.zero_stub_reads, 0,
            "the constants block holds the dword, so it is read"
        );
        assert_eq!(stats.zero_stub_classes, ZeroStubCounts::default());
        assert!(
            stats.summary_line().contains("zero=0"),
            "{}",
            stats.summary_line()
        );
    }

    /// The same site with no parameter holding its dword stays a named zero:
    /// the declaration is consulted, and a genuinely unavailable read keeps
    /// its class and count.
    #[test]
    fn a_user_data_dword_no_parameter_holds_is_a_named_zero() {
        let layout = [RootParam {
            root: RootType::Constants,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 17,
            slot: 0,
        }];
        let stats = emitted(&passes_with(&spilled_user_data(), HwStage::Cs, &layout))
            .expect("the words decode");
        assert_eq!(stats.zero_stub_reads, 1);
        assert_eq!(
            stats.zero_stub_classes,
            ZeroStubCounts {
                user_data: 1,
                ..ZeroStubCounts::default()
            }
        );
        assert_eq!(
            stats.zero_stub_reasons,
            [(ZeroStubClass::UserData, "uncovered_dword", 1)]
        );
    }

    /// The layout the spill fixtures track against: a table at user data 6 and
    /// a constants block at 16 (`resource::Tracer::spill_loads`'s shape).
    fn spill_layout() -> [RootParam; 2] {
        [
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 6,
                slot: 0,
            },
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 2,
                base_register: 0,
                user_data: 16,
                slot: 1,
            },
        ]
    }

    /// A compute program that spills user-data dword 16 to s4, then uses it as
    /// a table offset. Synthetic words only.
    fn spilled_user_data() -> Vec<u32> {
        let mut words = vec![
            0xBE82_0300, // s_mov_b32 s2, s0
            0x8703_FF01, // s_and_b32 s3, s1, 0xff
            0x0000_00FF,
            0xF400_0101, // s_load_dword s4, s[2:3], 0 (user data 16)
            0xFA00_0000,
            0xBE87_0380, // s_mov_b32 s7, 0
            0xF408_0203, // s_load_dwordx4 s[8:11], s[6:7], s4
            0x0800_0000,
        ];
        words.push(S_ENDPGM);
        words
    }

    #[test]
    fn a_pure_vertex_id_program_evaluates_to_the_three_corners() {
        let stats = program_translation_stats(&fullscreen_vs(), "vs");
        assert_eq!(stats.vertex_id_vgpr, Some(0));
        assert_eq!(stats.reads_sgpr_mask, 0, "the vertex id alone");
        assert_eq!(stats.zero_stub_reads, 0);
        assert_eq!(stats.clip_eval_blocker, None);
        assert_eq!(
            stats.clip_eval,
            Some([
                [-1.0, -1.0, 0.0, 1.0],
                [3.0, -1.0, 0.0, 1.0],
                [-1.0, 3.0, 0.0, 1.0]
            ]),
            "three-channel SV_Position: w is the assembler's 1.0 fill"
        );
    }

    #[test]
    fn a_program_that_reads_a_descriptor_blocks_with_its_class() {
        let mut words = fullscreen_vs();
        let at = words.len() - 3; // before the export
        words.splice(at..at, flat_load_dword(1)); // overwrites the exported x
        let stats = program_translation_stats(&words, "vs");
        assert_eq!(stats.clip_eval, None);
        assert_eq!(stats.clip_eval_blocker.as_deref(), Some("memory"));
    }

    #[test]
    fn a_pixel_program_evaluates_no_clip_position() {
        let stats = program_translation_stats(&fullscreen_vs(), "ps");
        assert_eq!(stats.clip_eval, None);
        assert_eq!(stats.vertex_id_vgpr, None);
        assert_eq!(stats.exp_pos0_count, 1);
    }

    #[test]
    fn a_row_without_its_class_breakdown_says_unknown_not_zero() {
        // What a cache entry written before the breakdown reconstructs: the
        // total is stored, the classes are not.
        let stats = TranslationStats {
            stage: Some("vs"),
            zero_stub_reads: 5,
            ..TranslationStats::default()
        };
        let line = stats.summary_line();
        assert!(line.contains("zero=5"), "{line}");
        assert!(line.contains("zclass=unknown"), "{line}");
        assert!(!line.contains("zud=0"), "no fabricated zero class: {line}");
    }

    #[test]
    fn summary_line_is_bounded_asset_free_and_stable() {
        let stats = program_translation_stats(&fullscreen_vs(), "vs");
        let line = stats.summary_line();
        assert_eq!(line, stats.summary_line(), "stable");
        assert!(line.len() <= MAX_SUMMARY, "{line}");
        assert!(!line.contains('\n'));
        assert!(!line.contains('/'), "no path separator");
        // The SGPR mask is the only hex number: eight digits, not a word dump.
        for (at, _) in line.match_indices("0x") {
            let digits = line[at + 2..]
                .chars()
                .take_while(char::is_ascii_hexdigit)
                .count();
            assert!(digits <= 8, "{line}");
        }
        assert!(line.contains("vid=v0"), "{line}");
        assert!(line.contains("mask=7"), "{line}");
        assert!(line.contains("clip=eval"), "{line}");
    }

    #[test]
    fn a_container_that_is_not_a_shader_is_an_error() {
        assert_eq!(
            translation_stats(b"not a container").unwrap_err(),
            ShaderError::NotDxbc
        );
    }

    /// The four seams are named, so a census never publishes a bare `null`.
    #[test]
    fn a_container_that_is_not_a_shader_is_the_not_a_container_class() {
        assert_eq!(
            translation_stats_or_reason(b"not a container"),
            Err(StatsUnavailable::NotAContainer)
        );
        assert_eq!(
            program_words(b"not a container"),
            Err(StatsUnavailable::NotAContainer)
        );
        assert_eq!(StatsUnavailable::NotAContainer.name(), "not_a_container");
    }

    #[test]
    fn a_pixel_container_is_the_not_a_vertex_program_class() {
        let pixel = console_container(2, 0x30, &[S_ENDPGM]);
        assert_eq!(
            translation_stats_or_reason(&pixel),
            Ok(None),
            "a pixel container is parsed, just not a vertex program"
        );
        assert_eq!(
            program_words(&pixel),
            Err(StatsUnavailable::NotAVertexProgram)
        );
        assert_eq!(
            vertex_translation_summary(&pixel).unwrap_err().name(),
            "not_a_vertex_program"
        );
    }

    #[test]
    fn a_pc_container_with_no_console_program_is_the_no_program_class() {
        let pc = pc_container();
        assert_eq!(
            translation_stats_or_reason(&pc),
            Err(StatsUnavailable::NoProgram)
        );
        assert_eq!(program_words(&pc), Err(StatsUnavailable::NoProgram));
        assert_eq!(
            vertex_translation_summary(&pc).unwrap_err().name(),
            "no_program"
        );
    }

    #[test]
    fn a_refused_translation_is_the_translation_failed_class() {
        // The words decode, but the export names a target the vertex stage's
        // I/O raising refuses.
        let container = console_container(1, 0x28, &export_io_raise_refuses());
        assert_eq!(
            translation_stats_or_reason(&container),
            Err(StatsUnavailable::TranslationFailed)
        );
        assert!(translation_stats(&container).is_err());
        // A branch outside the code is the same class from the IR build.
        let branched = console_container(1, 0x28, &[far_branch(), S_ENDPGM]);
        assert_eq!(
            translation_stats_or_reason(&branched),
            Err(StatsUnavailable::TranslationFailed)
        );
    }

    /// The reach fallback: the container path refuses the program, the decoded
    /// words still count it, and the line says which path produced it.
    #[test]
    fn a_refused_container_still_summarises_from_its_program_words() {
        let container = console_container(1, 0x28, &export_io_raise_refuses());
        let words = program_words(&container).expect("the program's words are readable");
        assert_eq!(words, export_io_raise_refuses());
        let summary = vertex_translation_summary(&container)
            .expect("the program path states the census the container path could not");
        assert!(summary.starts_with("src=program "), "{summary}");
        assert!(summary.contains("inst=3"), "{summary}");
        assert!(summary.contains("clip=none"), "{summary}");
        // Without the container's stage data the vertex id is not a named
        // input here: the source tag is what tells a reader which path it was.
        assert!(summary.contains("vid=-"), "{summary}");
    }

    #[test]
    fn a_real_vertex_container_summarises_from_the_container_path() {
        let container = console_container(1, 0x28, &fullscreen_vs());
        let stats = translation_stats_or_reason(&container)
            .expect("the container parses")
            .expect("it is a vertex program");
        // The two-word `exp` is one instruction; the terminator is the last.
        assert_eq!(stats.instruction_count, fullscreen_vs().len() - 1);
        assert_eq!(
            stats.clip_eval,
            Some([
                [-1.0, -1.0, 0.0, 1.0],
                [3.0, -1.0, 0.0, 1.0],
                [-1.0, 3.0, 0.0, 1.0]
            ]),
            "the container's own layout and stage data evaluate the position"
        );
        let summary = vertex_translation_summary(&container).expect("a summary");
        assert!(summary.starts_with("src=container "), "{summary}");
        assert!(summary.contains("clip=eval"), "{summary}");
        // A container is never read as words, so the offset probe never runs on
        // it: the intake is the container path, tag and all.
        let (_, source) = stage_translation_summary(&container, "vs").expect("a summary");
        assert_eq!(source, StatsSource::Container);
        assert_eq!(source.name(), "container");
        // The same code through the word-only path: no layout, no stage data.
        assert_eq!(program_words(&container).unwrap(), fullscreen_vs());
    }

    /// The payload the guest hands the translator on the live path is the
    /// stage envelope, not a container this crate parses (Boot #61:
    /// `reason=not_a_container` for every pipeline). Read as little-endian
    /// program words, the same bytes are the program.
    #[test]
    fn a_raw_program_word_payload_summarises_from_the_program_path() {
        let words = fullscreen_vs();
        let payload: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        assert_eq!(
            translation_stats_or_reason(&payload),
            Err(StatsUnavailable::NotAContainer),
            "the payload really is not a container"
        );
        let (stats, source) = stage_translation_summary(&payload, "vs")
            .expect("the words are a vertex program");
        assert_eq!(source, StatsSource::Program);
        assert_eq!(source.name(), "program");
        assert_eq!(stats.instruction_count, words.len() - 1);
        assert_eq!(
            stats.clip_eval,
            Some([
                [-1.0, -1.0, 0.0, 1.0],
                [3.0, -1.0, 0.0, 1.0],
                [-1.0, 3.0, 0.0, 1.0]
            ]),
            "the live words evaluate the same corners as the fixture"
        );
        let summary = vertex_translation_summary(&payload).expect("a summary");
        assert!(summary.starts_with("src=program "), "{summary}");
        assert!(summary.contains("clip=eval"), "{summary}");
    }

    /// Boot #62's live shape: the stage envelope carries leading words before
    /// the code, so the decode at offset 0 states no instruction. The bounded
    /// probe finds the program at 1, 3 and 8 words (and leaves offset 0 alone),
    /// publishes the offset in the source tag, and evaluates the same live
    /// clip-space corners from the words it found.
    #[test]
    fn a_stage_envelope_with_a_leading_prefix_decodes_at_the_first_program_word() {
        let corners = Some([
            [-1.0, -1.0, 0.0, 1.0],
            [3.0, -1.0, 0.0, 1.0],
            [-1.0, 3.0, 0.0, 1.0],
        ]);
        for skipped in [0usize, 1, 3, 8] {
            let payload = envelope(skipped);
            assert_eq!(
                translation_stats_or_reason(&payload),
                Err(StatsUnavailable::NotAContainer),
                "{skipped}: the envelope really is not a container"
            );
            let (stats, source) = stage_translation_summary(&payload, "vs")
                .unwrap_or_else(|why| panic!("{skipped} leading words: {why}"));
            let expected_source = match skipped {
                0 => StatsSource::Program,
                skipped => StatsSource::ProgramAt(skipped),
            };
            assert_eq!(source, expected_source, "{skipped} leading words");
            let expected_tag = match skipped {
                0 => "program".to_string(),
                skipped => format!("program+{skipped}"),
            };
            assert_eq!(source.name(), expected_tag, "{skipped} leading words");
            assert_eq!(
                stats.instruction_count,
                fullscreen_vs().len() - 1,
                "{skipped}: the program is found whole, nothing is counted twice"
            );
            assert_eq!(
                stats.clip_eval, corners,
                "{skipped}: the live words evaluate"
            );
            let summary = vertex_translation_summary(&payload).expect("a summary");
            assert!(
                summary.starts_with(&format!("src={expected_tag} ")),
                "{skipped}: {summary}"
            );
            assert!(summary.contains("clip=eval"), "{skipped}: {summary}");
        }
    }

    /// The probe is capped at eight words: nine leading words decode nowhere in
    /// `0..=8`, so the class stays `not_a_container` and no row is invented.
    #[test]
    fn nine_leading_words_stay_not_a_container() {
        let payload = envelope(MAX_PROGRAM_WORD_OFFSET + 1);
        assert_eq!(
            translation_stats_or_reason(&payload),
            Err(StatsUnavailable::NotAContainer)
        );
        assert_eq!(
            stage_translation_summary(&payload, "vs").unwrap_err(),
            StatsUnavailable::NotAContainer
        );
        assert_eq!(
            vertex_translation_summary(&payload).unwrap_err(),
            StatsUnavailable::NotAContainer
        );
    }

    /// A payload that is neither a container nor a whole number of program
    /// words stays the named `not_a_container` refusal: no row is fabricated.
    #[test]
    fn a_payload_that_is_neither_a_container_nor_words_stays_not_a_container() {
        for payload in [b"not a container".as_slice(), &[0u8; 4][..0]] {
            for stage in ["vs", "ps"] {
                assert_eq!(
                    stage_translation_summary(payload, stage).unwrap_err(),
                    StatsUnavailable::NotAContainer,
                    "{stage}: {payload:?}"
                );
            }
        }
    }

    /// A pixel program with one of each read class a fragment row explains: an
    /// interpolated input, an image and a formatted tbuffer read, an unbound
    /// scalar read, and a compressed `mrt0` export.
    fn pixel_program() -> Vec<u32> {
        let mut words = vec![VINTRP_P1]; // v_interp_p1_f32 v0, v0, attr0.x
        words.extend(IMAGE_SAMPLE); // image_sample v0, v0, s0, s4
        words.extend(TBUFFER_LOAD); // tbuffer_load_format_x v0, v0, s0, 0
        words.extend(S_LOAD_DWORD_0); // s_load_dword s0, s[0:1], 0
        words.extend(exp(0, 0b1111, true, true, [0, 0, 0, 0])); // exp mrt0, compr
        words.push(S_ENDPGM);
        words
    }

    /// The passes the emitter runs before it lowers, over `words`: the program
    /// record, its IR, the raised I/O and the tracked resources (task C32's
    /// seam holds exactly these).
    struct Pages {
        native: NativeProgram,
        p: Program,
        io: io::Io,
        res: Resources,
    }

    fn passes(words: &[u32], stage: HwStage) -> Pages {
        passes_with(words, stage, &[])
    }

    fn passes_with(words: &[u32], stage: HwStage, layout: &[RootParam]) -> Pages {
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let stage_io = match stage {
            HwStage::Vs => StageIo::Vs {
                inputs: Vec::new(),
                outputs: Vec::new(),
            },
            HwStage::Ps => StageIo::Ps {
                // Attribute 0 in x, as a title's stage data lists it: the
                // fixture's `v_interp_p1_f32` reads it.
                inputs: vec![crate::native::PsInput {
                    usage: Usage::Generic,
                    row: 0,
                    mask: 0b0001,
                    attr: 0,
                    flat: false,
                    fp16: false,
                    pack2: false,
                    row2: 0,
                }],
                input_addr: 0,
                db_shader_control: 0,
                patches: Vec::new(),
            },
            _ => StageIo::Cs(crate::native::ComputeIo {
                rsrc2: 0,
                threads: [1, 1, 1],
            }),
        };
        let native = NativeProgram {
            stage,
            wave64: false,
            vgprs: 256,
            layout: layout.to_vec(),
            used: Vec::new(),
            io: stage_io,
            code,
        };
        let (p, st) = crate::range::build(&native.patched_code(), native.wave64, native.vgprs)
            .expect("the words build");
        // A fixture's bare descriptor is one the tracker refuses to trace (no
        // table, no root parameter holds it). The empty tracking is the honest
        // answer there: nothing is bound, so every read of it is a zero stub.
        let res =
            resource::track(&p, &native.layout, native.stage, st.as_ref().ok()).unwrap_or_default();
        let io = io::raise(&p, &native).expect("the stage data is raised");
        Pages { native, p, io, res }
    }

    fn emitted(pages: &Pages) -> Result<TranslationStats, StatsUnavailable> {
        emitted_translation_stats(&pages.native, &pages.p, &pages.io, &pages.res)
    }

    /// Task C32: the numbers are computed where the decoded program is in
    /// memory, on the emit path, for both stages the graphics pipelines carry.
    #[test]
    fn the_emit_path_states_both_stages_from_its_own_decoded_program() {
        let corners = [
            [-1.0, -1.0, 0.0, 1.0],
            [3.0, -1.0, 0.0, 1.0],
            [-1.0, 3.0, 0.0, 1.0],
        ];
        let vs = emitted(&passes(&fullscreen_vs(), HwStage::Vs)).expect("the words decode");
        assert_eq!(vs.stage, Some("vs"));
        assert_eq!(vs.instruction_count, fullscreen_vs().len() - 1);
        assert_eq!(vs.unimplemented_op_count, 0);
        assert_eq!(
            vs.zero_stub_reads, 0,
            "nothing the vertex program reads is unbound"
        );
        assert_eq!(vs.exp_pos0_count, 1);
        assert!(!vs.exp_pos0_compr);
        assert_eq!(vs.exp_pos0_en_mask, 0b0111);
        assert_eq!(vs.vertex_id_vgpr, Some(0));
        assert_eq!(vs.clip_eval_blocker, None);
        assert_eq!(vs.clip_eval, Some(corners));
        assert_eq!(
            vs.stage_line(StatsSource::Emit),
            format!("stage=vs src=emit {}", vs.summary_line())
        );

        let words = pixel_program();
        let ps = emitted(&passes(&words, HwStage::Ps)).expect("the words decode");
        assert_eq!(ps.stage, Some("ps"));
        assert_eq!(
            ps.instruction_count, 6,
            "four two-word instructions, two one-word"
        );
        assert_eq!(
            ps.exp_pos0_count, 0,
            "a fragment program exports no clip position"
        );
        assert_eq!(ps.clip_eval, None);
        assert_eq!(ps.exp_mrt0_count, 1);
        assert!(ps.exp_mrt0_compr);
        assert_eq!(ps.exp_mrt0_en_mask, 0b1111);
        assert_eq!(ps.reads_texture_count, 2, "one image, one tbuffer");
        assert_eq!(ps.reads_interp_count, 1);
        assert_eq!(ps.reads_smem_count, 1);
        assert!(
            ps.zero_stub_reads >= 1,
            "the scalar read no root parameter holds"
        );
        assert_eq!(
            ps.stage_line(StatsSource::Emit),
            format!("stage=ps src=emit {}", ps.summary_line())
        );
    }

    /// Task C32: the emit path's `unavailable` is reachable for words the
    /// decoder states no instruction for, and for nothing else.
    #[test]
    fn words_no_encoding_states_are_the_named_undecodable_refusal() {
        let decodable = passes(&fullscreen_vs(), HwStage::Vs);
        let mut native = NativeProgram {
            stage: HwStage::Vs,
            wave64: false,
            vgprs: 256,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::None,
            code: [FILLER_WORD; 4]
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect(),
        };
        assert_eq!(
            emitted_translation_stats(&native, &decodable.p, &decodable.io, &decodable.res),
            Err(StatsUnavailable::Undecodable),
            "the class names the seam rather than stating a zero census"
        );
        assert_eq!(StatsUnavailable::Undecodable.name(), "undecodable");
        // An empty program is the same class: no instruction, no row.
        native.code.clear();
        assert_eq!(
            emitted_translation_stats(&native, &decodable.p, &decodable.io, &decodable.res),
            Err(StatsUnavailable::Undecodable)
        );
    }

    /// A pixel program's row: its `mrt0` export facts and its read classes, so
    /// a colour that never appears can name the export or the resource.
    #[test]
    fn a_pixel_program_reports_its_mrt0_export_and_its_reads() {
        let words = pixel_program();
        let stats = program_translation_stats(&words, "ps");
        assert_eq!(stats.exp_mrt0_count, 1);
        assert!(stats.exp_mrt0_compr, "compr=1 is an fp16-packed colour");
        assert_eq!(stats.exp_mrt0_en_mask, 0b1111, "four channels enabled");
        assert_eq!(stats.exp_pos0_count, 0, "a fragment program exports no pos0");
        assert_eq!(stats.reads_texture_count, 2, "one image, one tbuffer");
        assert_eq!(stats.reads_interp_count, 1);
        assert_eq!(stats.reads_smem_count, 1);
        assert_eq!(stats.unimplemented_op_count, 0);

        // The same facts through the payload intake, with the source tag. The
        // pixel row is byte-identical to the offset-0 decode: the probe only
        // runs when offset 0 states no instruction, and a fragment payload's
        // row is unchanged by it.
        let payload: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let (stats, source) =
            stage_translation_summary(&payload, "ps").expect("the words are a pixel program");
        assert_eq!(source, StatsSource::Program);
        assert_eq!(source.name(), "program");
        assert_eq!(stats, program_translation_stats(&words, "ps"));
        assert_eq!(stats.exp_mrt0_en_mask, 0b1111);
        assert_eq!(stats.reads_texture_count, 2);
    }

    /// A two-parameter layout with the shape the live pipeline's pixel program
    /// has: a sampler heap and a descriptor table.
    fn sampler_heap_layout() -> [RootParam; 2] {
        [
            RootParam {
                root: RootType::SamplerHeap,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 8,
                slot: 1,
            },
        ]
    }

    /// A pixel program with the live `heap_dword` instruction shape, synthesised
    /// (no title bytes): `s_load_dwordx4` of a sampler descriptor from the
    /// sampler heap at byte offset 16, sampled with `image_sample`; a buffer
    /// descriptor from the table is the resource operand. The only zero-stub
    /// candidate is the sampler-heap load.
    fn sampler_heap_pixel() -> Vec<u32> {
        let mut words = vec![
            0xBE81_0380, // s_mov_b32 s1, 0 (the heap address's high half)
            0xBE82_0308, // s_mov_b32 s2, s8 (table offset, before s8 is reused)
            0xBE83_0380, // s_mov_b32 s3, 0
            0xF408_0200,
            0xFA00_0010, // s_load_dwordx4 s[8:11], s[0:1], 16
            0xF40C_0001,
            0xFA00_0000, // s_load_dwordx8 s[0:7], s[2:3], null
            0xF080_0F08,
            0x0040_0002, // image_sample v[0:3], v[2:3], s[0:7], s[8:11]
        ];
        words.extend(exp(0, 0b1111, false, true, [0, 1, 2, 3]));
        words.push(S_ENDPGM);
        words
    }

    /// The synthetic console container for [`sampler_heap_pixel`].
    fn sampler_heap_container() -> Vec<u8> {
        console_container_with_layout(2, 0x30, &sampler_heap_pixel(), &sampler_heap_layout())
    }

    /// The live class, uniquely: a sampler descriptor whose dwords only the
    /// sampler handle resolution reads. The load's address is the sampler heap
    /// at byte offset 16; the sampling instruction's `Source` is that same
    /// load, so `Lower::heap_index` computes the handle index
    /// `(0 + 16) >> 4 = 1` from the heap's defined-zero base. It is not a zero
    /// stub.
    #[test]
    fn a_sampler_heap_descriptor_used_as_a_sampler_is_not_a_zero_stub() {
        let layout = sampler_heap_layout();
        let pages = passes_with(&sampler_heap_pixel(), HwStage::Ps, &layout);
        let sampler_site = (0, 3);
        assert!(
            pages.res.scalar.iter().any(|&(site, address)| {
                site == sampler_site && address.param == 0 && address.offset == 16
            }),
            "the sampler load addresses the sampler heap at byte 16: {:?}",
            pages.res.scalar
        );
        assert!(
            pages.res.descriptors.iter().any(|d| {
                d.role == resource::Role::Sampler
                    && d.source.leaves().iter().any(|leaf| {
                        matches!(leaf, resource::Source::Loaded { load, first }
                            if *load == sampler_site && *first == 0)
                    })
            }),
            "the sampling instruction resolves its sampler from that load: {:?}",
            pages.res.descriptors
        );
        let stats = emitted(&pages).expect("the synthetic program translates");
        assert_eq!(
            stats.zero_stub_reads, 0,
            "the sampler heap's defined-zero base is intended, not missing: {stats:?}"
        );
        assert_eq!(stats.zero_stub_classes, ZeroStubCounts::default());
        assert!(stats.summary_line().contains("zero=0"));
    }

    /// The same shape through a real container, then Apple's converter: the
    /// translation must state no zero stub and no unimplemented class, keep a
    /// stable instruction count, and produce a metallib. The live container is
    /// proprietary, so the test carries the instruction shape only.
    #[test]
    #[cfg(target_os = "macos")]
    fn the_sampler_heap_descriptor_shape_translates_and_converts() {
        let shader = crate::emit::translate_shader(&sampler_heap_container(), Default::default())
            .expect("the synthetic sampler-heap pixel translates");
        let stats = shader.stats.as_ref().expect("the translation states stats");
        assert_eq!(stats.stage, Some("ps"));
        assert_eq!(stats.instruction_count, 8, "the shape's stable count");
        assert_eq!(stats.unimplemented_op_count, 0, "{stats:?}");
        assert_eq!(
            stats.zero_stub_reads, 0,
            "the translation gives the sampler heap's base its defined zero: {stats:?}"
        );
        assert_eq!(stats.zero_stub_classes, ZeroStubCounts::default());
        assert!(stats.zero_stub_reasons.is_empty());
        // The table's offset is the only user-data read; the heap base is not
        // listed because its defined value is 0.
        assert_eq!(
            shader.host.user_data,
            [crate::emit::UserData {
                index: 8,
                slot: 1,
                root: RootType::Table,
                dword: 0,
            }]
        );
        assert!(!shader.host.view_addresses && !shader.host.heap);

        let verdict = |converter: &str, bytes: u64| {
            eprintln!(
                "verdict: ps_inst_count={} ps_zero_stub_reads={} \
                 ps_unimplemented_op_count={} converter={converter} metallib_bytes={bytes}",
                stats.instruction_count, stats.zero_stub_reads, stats.unimplemented_op_count
            );
        };
        let (Some(worker), Some(library)) = (converter_worker(), converter_library()) else {
            verdict(
                "skipped: no x86_64 victory-irconverter or libmetalirconverter",
                0,
            );
            return;
        };
        let dir =
            std::env::temp_dir().join(format!("victory-shader-heap-dword-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("temp directory");
        let input = dir.join("ps.dxil");
        let output = dir.join("ps.metallib");
        std::fs::write(&input, &shader.host.dxil).expect("write the host DXIL");
        let status = std::process::Command::new(&worker)
            .arg("--converter")
            .arg(&library)
            .arg("--entry")
            .arg("main")
            .arg(&input)
            .arg(&output)
            .status()
            .expect("run victory-irconverter");
        let bytes = std::fs::metadata(&output).map(|m| m.len()).unwrap_or(0);
        let _ = std::fs::remove_dir_all(&dir);
        assert!(status.success(), "the converter refused the host DXIL");
        assert!(bytes > 0, "the converter wrote no metallib");
        verdict("ok", bytes);
    }

    /// The x86_64 Rosetta worker the validation command builds.
    fn converter_worker() -> Option<std::path::PathBuf> {
        if let Some(path) = std::env::var_os("VICTORY_IRCONVERTER_WORKER") {
            let path = std::path::PathBuf::from(path);
            return path.is_file().then_some(path);
        }
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()?
            .parent()?;
        let target = std::env::var_os("CARGO_TARGET_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| root.join("target"));
        let path = target.join("x86_64-apple-darwin/debug/victory-irconverter");
        path.is_file().then_some(path)
    }

    /// Apple's x86_64 IRConverter library.
    fn converter_library() -> Option<std::path::PathBuf> {
        if let Some(path) = std::env::var_os("VICTORY_METAL_IRCONVERTER") {
            let path = std::path::PathBuf::from(path);
            return path.is_file().then_some(path);
        }
        if let Some(root) = std::env::var_os("D3DMETAL_RES") {
            let path = std::path::PathBuf::from(root).join("libmetalirconverter.dylib");
            if path.is_file() {
                return Some(path);
            }
        }
        let path = std::path::PathBuf::from(std::env::var_os("HOME")?).join(
            "Library/Caches/victory-macos/target/wine-cx/lib/external/\
             D3DMetal.framework/Versions/A/Resources/libmetalirconverter.dylib",
        );
        path.is_file().then_some(path)
    }

    /// A computed program's spilling pointer also covers a heap root parameter
    /// at dword 16. That dword is the 32-bit heap base, which the host defines
    /// as 0 and indexes by descriptor, so it is a read too: the class cannot be
    /// `heap_dword` there either.
    #[test]
    fn a_spilled_heap_base_dword_is_the_defined_zero_not_a_stub() {
        let layout = [RootParam {
            root: RootType::ResourceHeap,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 16,
            slot: 0,
        }];
        let mut words = vec![
            0xBE82_0300, // s_mov_b32 s2, s0
            0x8703_FF01, // s_and_b32 s3, s1, 0xff
            0x0000_00FF,
            0xF400_0101,
            0xFA00_0000, // s_load_dword s4, s[2:3], 0 (user data 16)
        ];
        words.push(S_ENDPGM);
        let stats = emitted(&passes_with(&words, HwStage::Cs, &layout))
            .expect("the spilled heap base decodes");
        assert_eq!(
            stats.zero_stub_reads, 0,
            "the spilled heap base is the defined zero: {stats:?}"
        );
        assert_eq!(stats.zero_stub_classes, ZeroStubCounts::default());
    }
}
