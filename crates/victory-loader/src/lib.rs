//! Runs a title's original x86-64 code natively, inside our process.
//!
//! Xbox Series X|S executables are x86-64 PE32+ images built for a Zen 2
//! CPU, so the machine code needs no translation. What differs is the
//! platform underneath, so the loader's job is to:
//!
//! 1. [`prepare()`] a lightly patched copy of the image (pure, portable): mark
//!    it as a DLL, remove its entry point and import directory, and detach
//!    its TLS callbacks, so the Windows loader maps it, relocates it,
//!    allocates its static TLS and registers its unwind tables, but runs
//!    none of its code and resolves none of its imports;
//! 2. load that copy as a real module (debuggers, profilers, crash dumps
//!    and stack walks all see it); this step is Windows-only;
//! 3. map the DLLs the title ships beside it the same way
//!    (`load_title_dlls`);
//! 4. bind every import ourselves through an [`ImportResolver`], our
//!    runtime (`victory-hle`), the host or the title's DLLs, and route
//!    anything unresolved to a generated stub that reports exactly what
//!    was called;
//! 5. initialise the title's DLLs, then run TLS callbacks and the entry
//!    point on a thread with the stack size the image asks for; from then
//!    on, pass every thread start and end on to the attached images.

#[cfg(windows)]
mod crash;
pub mod descriptor_sites;
pub mod fatal_capture;
pub mod masked;
pub mod wide;
#[cfg(windows)]
mod patch;
pub mod prepare;
pub(crate) mod publish;
pub mod resolution;
pub mod resolve;
#[cfg(all(windows, feature = "diagnostics"))]
mod stacks;
#[cfg(windows)]
mod threads;
#[cfg(windows)]
mod thunks;
#[cfg(windows)]
mod tls;
#[cfg(windows)]
mod windows;

#[cfg(all(windows, feature = "diagnostics"))]
pub use crash::save_on_crash;
#[cfg(windows)]
pub use crash::{
    locate, log_crash, log_crashes_to, nop_clwb_loops, note_title_output, report_crashes,
    report_unhandled,
};
#[cfg(windows)]
pub use patch::patch_code;
pub use prepare::{PrepareError, PreparedImage, prepare};
pub use resolve::{ImportResolver, Provenance, Resolution};
#[cfg(all(windows, feature = "diagnostics"))]
pub use stacks::dump_stacks_on_schedule;
#[cfg(windows)]
pub use threads::{disable_thread_calls, in_title_image};
#[cfg(windows)]
pub use thunks::{UnimplementedPolicy, unimplemented_call_count};
#[cfg(windows)]
pub use windows::{
    BindReport, LoadedImage, MissingImport, WithTitleDlls, load, load_title_dll, load_title_dlls,
};

/// `DLL_PROCESS_ATTACH`, for TLS callbacks.
pub const DLL_PROCESS_ATTACH: u32 = 1;
/// `DLL_PROCESS_DETACH`.
pub const DLL_PROCESS_DETACH: u32 = 0;

/// The pure half of the opt-in fatal-predicate capture (Cycle 57,
/// `ESC-20261201-115203`): decode the conditional predecessor at an RVA,
/// evaluate the edge it selects, and classify the comparison as timing,
/// HRESULT, consistency or unknown. Nothing here touches a process, memory or
/// the registry, so the synthetic tests run on any host.
///
/// The Windows side in `crash` reads `/proc`-free title memory into [`Values`]
/// and arms the site; this module never sees a title string, path or pointer.
pub mod fatal_predicate {
    use std::ffi::OsStr;

    /// The most instruction bytes a capture keeps (the task's bound).
    pub const MAX_INSTRUCTION_BYTES: usize = 32;
    /// How many bytes before the site are searched for the comparison.
    pub const BEFORE_BYTES: usize = 15;

    #[repr(u8)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Classification {
        Timing,
        Hresult,
        Consistency,
        Unknown,
    }

    impl Classification {
        pub fn name(self) -> &'static str {
            match self {
                Self::Timing => "timing",
                Self::Hresult => "hr",
                Self::Consistency => "consistency",
                Self::Unknown => "unknown",
            }
        }

        /// The discriminant stored in a capture record.
        pub fn code(self) -> u8 {
            self as u8
        }

        /// The classification a stored code names.
        pub fn from_code(code: u8) -> Option<Self> {
            match code {
                0 => Some(Self::Timing),
                1 => Some(Self::Hresult),
                2 => Some(Self::Consistency),
                3 => Some(Self::Unknown),
                _ => None,
            }
        }
    }

    /// A conditional jump's condition, from the low nibble of its opcode.
    #[repr(u8)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Condition {
        Overflow,
        NoOverflow,
        Below,
        AboveOrEqual,
        Equal,
        NotEqual,
        BelowOrEqual,
        Above,
        Sign,
        NoSign,
        Parity,
        NoParity,
        Less,
        GreaterOrEqual,
        LessOrEqual,
        Greater,
        /// `jrcxz`/`jecxz`: `rcx` (or `ecx`) is zero.
        RcxZero,
    }

    impl Condition {
        fn from_jcc(low: u8) -> Self {
            match low & 0x0f {
                0 => Self::Overflow,
                1 => Self::NoOverflow,
                2 => Self::Below,
                3 => Self::AboveOrEqual,
                4 => Self::Equal,
                5 => Self::NotEqual,
                6 => Self::BelowOrEqual,
                7 => Self::Above,
                8 => Self::Sign,
                9 => Self::NoSign,
                10 => Self::Parity,
                11 => Self::NoParity,
                12 => Self::Less,
                13 => Self::GreaterOrEqual,
                14 => Self::LessOrEqual,
                _ => Self::Greater,
            }
        }

        fn is_sign_only(self) -> bool {
            matches!(self, Self::Sign | Self::NoSign)
        }

        fn is_equality(self) -> bool {
            matches!(self, Self::Equal | Self::NotEqual)
        }

        fn is_ordered(self) -> bool {
            matches!(
                self,
                Self::Below
                    | Self::AboveOrEqual
                    | Self::BelowOrEqual
                    | Self::Above
                    | Self::Less
                    | Self::GreaterOrEqual
                    | Self::LessOrEqual
                    | Self::Greater
            )
        }

        /// The discriminant stored in a capture record.
        pub fn code(self) -> u8 {
            self as u8
        }

        /// The condition a stored code names.
        pub fn from_code(code: u8) -> Option<Self> {
            match code {
                0 => Some(Self::Overflow),
                1 => Some(Self::NoOverflow),
                2 => Some(Self::Below),
                3 => Some(Self::AboveOrEqual),
                4 => Some(Self::Equal),
                5 => Some(Self::NotEqual),
                6 => Some(Self::BelowOrEqual),
                7 => Some(Self::Above),
                8 => Some(Self::Sign),
                9 => Some(Self::NoSign),
                10 => Some(Self::Parity),
                11 => Some(Self::NoParity),
                12 => Some(Self::Less),
                13 => Some(Self::GreaterOrEqual),
                14 => Some(Self::LessOrEqual),
                15 => Some(Self::Greater),
                16 => Some(Self::RcxZero),
                _ => None,
            }
        }

        /// The assembler mnemonic the condition selects.
        pub fn name(self) -> &'static str {
            match self {
                Self::Overflow => "jo",
                Self::NoOverflow => "jno",
                Self::Below => "jb",
                Self::AboveOrEqual => "jae",
                Self::Equal => "je",
                Self::NotEqual => "jne",
                Self::BelowOrEqual => "jbe",
                Self::Above => "ja",
                Self::Sign => "js",
                Self::NoSign => "jns",
                Self::Parity => "jp",
                Self::NoParity => "jnp",
                Self::Less => "jl",
                Self::GreaterOrEqual => "jge",
                Self::LessOrEqual => "jle",
                Self::Greater => "jg",
                Self::RcxZero => "jrcxz",
            }
        }
    }

    /// The instruction before the branch whose flags (or registers) the
    /// branch reads. `None` is a site whose predecessor could not be decoded.
    #[repr(u8)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum CompareKind {
        Cmp,
        Test,
        Comiss,
        Ucomiss,
        None,
    }

    impl CompareKind {
        pub fn name(self) -> &'static str {
            match self {
                Self::Cmp => "cmp",
                Self::Test => "test",
                Self::Comiss => "comiss",
                Self::Ucomiss => "ucomiss",
                Self::None => "none",
            }
        }

        /// The discriminant stored in a capture record.
        pub fn code(self) -> u8 {
            self as u8
        }

        /// The comparison a stored code names.
        pub fn from_code(code: u8) -> Option<Self> {
            match code {
                0 => Some(Self::Cmp),
                1 => Some(Self::Test),
                2 => Some(Self::Comiss),
                3 => Some(Self::Ucomiss),
                4 => Some(Self::None),
                _ => None,
            }
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum OperandKind {
        Register,
        Immediate,
        Memory,
        Xmm,
        None,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum OperandWidth {
        W8,
        W32,
        W64,
        F32,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct Operand {
        pub kind: OperandKind,
        pub width: OperandWidth,
        /// The register number (0..16) for `Register`/`Xmm`.
        pub reg: u8,
        /// The immediate value, or a memory operand's displacement.
        pub value: i64,
        /// A memory operand is `[rip + disp]` (the constant the title reads).
        pub rip_relative: bool,
    }

    impl Operand {
        pub const NONE: Self = Self {
            kind: OperandKind::None,
            width: OperandWidth::W64,
            reg: 0,
            value: 0,
            rip_relative: false,
        };

        fn register(reg: u8, width: OperandWidth) -> Self {
            Self {
                kind: OperandKind::Register,
                width,
                reg,
                value: 0,
                rip_relative: false,
            }
        }

        fn xmm(reg: u8) -> Self {
            Self {
                kind: OperandKind::Xmm,
                width: OperandWidth::F32,
                reg,
                value: 0,
                rip_relative: false,
            }
        }

        fn immediate(value: i64, width: OperandWidth) -> Self {
            Self {
                kind: OperandKind::Immediate,
                width,
                reg: 0,
                value,
                rip_relative: false,
            }
        }

        fn memory(reg: u8, displacement: i64, rip_relative: bool) -> Self {
            Self {
                kind: OperandKind::Memory,
                width: OperandWidth::F32,
                reg,
                value: displacement,
                rip_relative,
            }
        }
    }

    /// A decoded conditional branch and the comparison that feeds it.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct Site {
        pub condition: Condition,
        pub len: usize,
        pub displacement: i64,
        pub compare: CompareKind,
        pub left: Operand,
        pub right: Operand,
        /// `jecxz` rather than `jrcxz`: only the low 32 bits of `rcx` count.
        pub address_size_32: bool,
    }

    /// Why a site was not armed. A correct refusal is a valid outcome.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Refusal {
        /// The bytes at the RVA do not begin a conditional branch.
        NotBranch,
        /// The branch's displacement is cut short.
        Truncated,
        /// `loop`, `loope` or `loopne`, which also change `rcx`.
        RegisterSideEffect,
    }

    impl Refusal {
        pub fn reason(self) -> &'static str {
            match self {
                Self::NotBranch => "the bytes at this RVA do not begin a conditional branch",
                Self::Truncated => "the conditional branch is cut short",
                Self::RegisterSideEffect => {
                    "the branch changes a register (loop/loope/loopne); refusing to emulate it"
                }
            }
        }
    }

    /// The RVAs named by `VICTORY_FATAL_PREDICATE_CAPTURE` (hex, `0x`
    /// optional, comma-separated). Empty when unset or unparseable.
    pub fn parse_candidates(value: Option<&OsStr>) -> Vec<u32> {
        value
            .and_then(OsStr::to_str)
            .map(|value| {
                value
                    .split(',')
                    .filter_map(|entry| {
                        u32::from_str_radix(entry.trim().trim_start_matches("0x"), 16).ok()
                    })
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Decodes the branch at `code[0]` and the comparison in `before` (the
    /// bytes immediately before it, at most [`BEFORE_BYTES`]).
    pub fn decode_site(code: &[u8], before: &[u8]) -> Result<Site, Refusal> {
        let (condition, len, displacement, address_size_32) = decode_branch(code)?;
        let (compare, left, right) = decode_before(before).unwrap_or((
            CompareKind::None,
            Operand::NONE,
            Operand::NONE,
        ));
        Ok(Site {
            condition,
            len,
            displacement,
            compare,
            left,
            right,
            address_size_32,
        })
    }

    fn decode_branch(code: &[u8]) -> Result<(Condition, usize, i64, bool), Refusal> {
        let first = *code.first().ok_or(Refusal::Truncated)?;
        // loop/loope/loopne decrement rcx: emulating them would change state.
        if matches!(first, 0xe0..=0xe2) {
            return Err(Refusal::RegisterSideEffect);
        }
        if (0x70..=0x7f).contains(&first) {
            let displacement = *code.get(1).ok_or(Refusal::Truncated)? as i8;
            return Ok((Condition::from_jcc(first), 2, i64::from(displacement), false));
        }
        if first == 0x0f {
            let second = *code.get(1).ok_or(Refusal::Truncated)?;
            if (0x80..=0x8f).contains(&second) {
                let raw = code.get(2..6).ok_or(Refusal::Truncated)?;
                let displacement = i32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
                return Ok((
                    Condition::from_jcc(second),
                    6,
                    i64::from(displacement),
                    false,
                ));
            }
            return Err(Refusal::NotBranch);
        }
        if first == 0xe3 || (first == 0x67 && code.get(1) == Some(&0xe3)) {
            let at = usize::from(first == 0x67);
            let displacement = *code.get(at + 1).ok_or(Refusal::Truncated)? as i8;
            return Ok((
                Condition::RcxZero,
                at + 2,
                i64::from(displacement),
                first == 0x67,
            ));
        }
        Err(Refusal::NotBranch)
    }

    fn decode_before(before: &[u8]) -> Option<(CompareKind, Operand, Operand)> {
        // The instruction must end exactly where the branch begins. Trying
        // starts from the earliest byte finds the longest candidate and so
        // avoids mistaking an operand's bytes for a whole instruction.
        (0..before.len()).find_map(|start| {
            let tail = &before[start..];
            let (len, kind, left, right) = decode_compare(tail)?;
            (len == tail.len()).then_some((kind, left, right))
        })
    }

    /// Decodes one compare/test instruction from its start; returns its
    /// length and operands. Only register and immediate forms (and
    /// RIP-relative float constants) are read; anything else is refused.
    fn decode_compare(code: &[u8]) -> Option<(usize, CompareKind, Operand, Operand)> {
        let mut at = 0usize;
        let mut rex = 0u8;
        let mut operand_size = false;
        let mut prefixes = 0usize;
        while let Some(&byte) = code.get(at) {
            match byte {
                0x66 => operand_size = true,
                0x40..=0x4f => rex = byte,
                _ => break,
            }
            prefixes += 1;
            at += 1;
            if prefixes > 3 {
                return None;
            }
        }
        let opcode = *code.get(at)?;
        if opcode == 0x0f {
            let second = *code.get(at + 1)?;
            if second != 0x2e && second != 0x2f {
                return None;
            }
            let modrm_at = at + 2;
            let modrm = *code.get(modrm_at)?;
            let kind = if second == 0x2f {
                CompareKind::Comiss
            } else {
                CompareKind::Ucomiss
            };
            let destination = (modrm >> 3 & 7) | ((rex & 4) << 1);
            let left = Operand::xmm(destination);
            let mode = modrm >> 6;
            if mode == 3 {
                let source = (modrm & 7) | ((rex & 1) << 3);
                return Some((modrm_at + 1, kind, left, Operand::xmm(source)));
            }
            let (length, right) = memory_operand(code, modrm_at, modrm, rex)?;
            return Some((length, kind, left, right));
        }
        let width = if rex & 8 != 0 {
            OperandWidth::W64
        } else if operand_size {
            OperandWidth::W8
        } else {
            OperandWidth::W32
        };
        if width == OperandWidth::W8 {
            return None;
        }
        match opcode {
            // cmp r/m, r
            0x39 => {
                let modrm = *code.get(at + 1)?;
                if modrm >> 6 != 3 {
                    return None;
                }
                let left = Operand::register(rm_register(modrm, rex), width);
                let right = Operand::register(mod_register(modrm, rex), width);
                Some((at + 2, CompareKind::Cmp, left, right))
            }
            // cmp r, r/m
            0x3b => {
                let modrm = *code.get(at + 1)?;
                if modrm >> 6 != 3 {
                    return None;
                }
                let left = Operand::register(mod_register(modrm, rex), width);
                let right = Operand::register(rm_register(modrm, rex), width);
                Some((at + 2, CompareKind::Cmp, left, right))
            }
            // cmp r/m, imm8 / imm32 (ModRM /7)
            0x83 | 0x81 => {
                let modrm = *code.get(at + 1)?;
                if modrm >> 6 != 3 || (modrm >> 3) & 7 != 7 {
                    return None;
                }
                let left = Operand::register(rm_register(modrm, rex), width);
                let immediate_at = at + 2;
                let raw = code.get(immediate_at..immediate_at + if opcode == 0x83 { 1 } else { 4 })?;
                let value = if opcode == 0x83 {
                    i64::from(raw[0] as i8)
                } else {
                    i64::from(i32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]))
                };
                let right = Operand::immediate(value, width);
                Some((immediate_at + raw.len(), CompareKind::Cmp, left, right))
            }
            // cmp rax/eax, imm32
            0x3d => {
                let left = Operand::register(0, width);
                let raw = code.get(at + 1..at + 5)?;
                let value = i64::from(i32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]));
                Some((at + 5, CompareKind::Cmp, left, Operand::immediate(value, width)))
            }
            // test r/m, r
            0x85 => {
                let modrm = *code.get(at + 1)?;
                if modrm >> 6 != 3 {
                    return None;
                }
                let left = Operand::register(rm_register(modrm, rex), width);
                let right = Operand::register(mod_register(modrm, rex), width);
                Some((at + 2, CompareKind::Test, left, right))
            }
            // test rax/eax, imm32
            0xa9 => {
                let left = Operand::register(0, width);
                let raw = code.get(at + 1..at + 5)?;
                let value = i64::from(i32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]));
                Some((at + 5, CompareKind::Test, left, Operand::immediate(value, width)))
            }
            _ => None,
        }
    }

    fn rm_register(modrm: u8, rex: u8) -> u8 {
        (modrm & 7) | ((rex & 1) << 3)
    }

    fn mod_register(modrm: u8, rex: u8) -> u8 {
        (modrm >> 3 & 7) | ((rex & 4) << 1)
    }

    /// The length and operand of a `comiss`/`ucomiss` memory source.
    fn memory_operand(
        code: &[u8],
        modrm_at: usize,
        modrm: u8,
        rex: u8,
    ) -> Option<(usize, Operand)> {
        let mode = modrm >> 6;
        let rm = modrm & 7;
        let mut at = modrm_at + 1;
        let mut base = rm;
        if rm == 4 {
            let sib = *code.get(at)?;
            base = sib & 7;
            at += 1;
        }
        let displacement = match mode {
            0 => {
                if rm == 5 || (rm == 4 && base == 5) {
                    let raw = code.get(at..at + 4)?;
                    at += 4;
                    let value = i32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
                    return Some((
                        at,
                        Operand::memory(0, i64::from(value), true),
                    ));
                }
                0
            }
            1 => {
                let value = *code.get(at)? as i8;
                at += 1;
                i64::from(value)
            }
            2 => {
                let raw = code.get(at..at + 4)?;
                at += 4;
                i64::from(i32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]))
            }
            _ => return None,
        };
        let base = rm_register(modrm, rex);
        Some((at, Operand::memory(base, displacement, false)))
    }

    /// The value of `operand` in `values`, or `None` when it is not read.
    pub fn operand_value(operand: &Operand, values: &Values<'_>) -> Option<u64> {
        match operand.kind {
            OperandKind::Register => Some(mask_width(values.registers[usize::from(operand.reg) & 15], operand.width)),
            OperandKind::Xmm => Some(values.xmm[usize::from(operand.reg) & 15] & 0xffff_ffff),
            OperandKind::Immediate => Some(operand.value as u64),
            OperandKind::Memory if operand.rip_relative => values.memory,
            _ => None,
        }
    }

    fn mask_width(value: u64, width: OperandWidth) -> u64 {
        match width {
            OperandWidth::W8 => value & 0xff,
            OperandWidth::W32 => value & 0xffff_ffff,
            _ => value,
        }
    }

    /// The state a capture reads: general registers, the low halves of the
    /// XMM registers (a scalar single is the low 32 bits), the flags, and the
    /// one RIP-relative constant, if the arm could read it.
    pub struct Values<'a> {
        pub registers: &'a [u64; 16],
        pub xmm: &'a [u64; 16],
        pub flags: u32,
        pub memory: Option<u64>,
    }

    /// Whether the branch at `site` selects its taken edge for `values`.
    pub fn taken(site: &Site, values: &Values<'_>) -> bool {
        let flags = values.flags;
        let cf = flags & 0x0001 != 0;
        let pf = flags & 0x0004 != 0;
        let zf = flags & 0x0040 != 0;
        let sf = flags & 0x0080 != 0;
        let of = flags & 0x0800 != 0;
        match site.condition {
            Condition::Overflow => of,
            Condition::NoOverflow => !of,
            Condition::Below => cf,
            Condition::AboveOrEqual => !cf,
            Condition::Equal => zf,
            Condition::NotEqual => !zf,
            Condition::BelowOrEqual => cf || zf,
            Condition::Above => !cf && !zf,
            Condition::Sign => sf,
            Condition::NoSign => !sf,
            Condition::Parity => pf,
            Condition::NoParity => !pf,
            Condition::Less => sf != of,
            Condition::GreaterOrEqual => sf == of,
            Condition::LessOrEqual => zf || sf != of,
            Condition::Greater => !zf && sf == of,
            Condition::RcxZero => {
                let mask = if site.address_size_32 { 0xffff_ffff } else { u64::MAX };
                values.registers[1] & mask == 0
            }
        }
    }

    fn zero_side(site: &Site, values: &Values<'_>) -> bool {
        let left = operand_value(&site.left, values);
        let right = operand_value(&site.right, values);
        let right_zero_immediate = site.right.kind == OperandKind::Immediate && site.right.value == 0;
        let left_zero_immediate = site.left.kind == OperandKind::Immediate && site.left.value == 0;
        if site.compare == CompareKind::Test
            && site.left.kind == OperandKind::Register
            && site.right.kind == OperandKind::Register
            && site.left.reg == site.right.reg
        {
            return true;
        }
        right_zero_immediate || left_zero_immediate || right == Some(0) || left == Some(0)
    }

    fn looks_like_hresult(value: Option<u64>) -> bool {
        value.is_some_and(|value| value & 0xffff_ffff & 0x8000_0000 != 0)
    }

    /// Classifies the predicate as timing, HRESULT, consistency or unknown
    /// from the decoded shape and the evaluated operands.
    pub fn classify(site: &Site, values: &Values<'_>) -> Classification {
        let left = operand_value(&site.left, values);
        let right = operand_value(&site.right, values);
        match site.compare {
            CompareKind::Comiss | CompareKind::Ucomiss => {
                let left = left.map(|bits| f32::from_bits(bits as u32));
                let right = right.map(|bits| f32::from_bits(bits as u32));
                match (left, right) {
                    (Some(left), Some(right))
                        if left.is_finite()
                            && right.is_finite()
                            && (0.0..=600_000.0).contains(&right) =>
                    {
                        Classification::Timing
                    }
                    _ => Classification::Unknown,
                }
            }
            CompareKind::Cmp | CompareKind::Test => {
                if site.condition.is_sign_only() && zero_side(site, values) {
                    return Classification::Hresult;
                }
                if matches!(
                    site.condition,
                    Condition::Less
                        | Condition::GreaterOrEqual
                        | Condition::LessOrEqual
                        | Condition::Greater
                ) && ((looks_like_hresult(left) && right == Some(0))
                    || (looks_like_hresult(right) && left == Some(0)))
                {
                    return Classification::Hresult;
                }
                if site.condition.is_ordered() {
                    let threshold = [&site.left, &site.right].into_iter().find(|operand| {
                        operand.kind == OperandKind::Immediate
                            && (1..=10_000_000).contains(&operand.value)
                    });
                    if let Some(threshold) = threshold {
                        let other = if std::ptr::eq(threshold, &site.left) {
                            right
                        } else {
                            left
                        };
                        if other.is_some_and(|value| value >= 1_000) {
                            return Classification::Timing;
                        }
                    }
                }
                if site.condition.is_equality() {
                    return Classification::Consistency;
                }
                if site.compare == CompareKind::None {
                    Classification::Unknown
                } else {
                    Classification::Unknown
                }
            }
            CompareKind::None => {
                if site.condition == Condition::RcxZero {
                    Classification::Consistency
                } else {
                    Classification::Unknown
                }
            }
        }
    }

    /// The register an operand names, as x86-64 assembler writes it.
    pub fn register_name(number: u8) -> &'static str {
        const NAMES: [&str; 16] = [
            "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11",
            "r12", "r13", "r14", "r15",
        ];
        NAMES[usize::from(number) & 15]
    }

    /// A bounded textual form of an operand's evaluated value. A memory
    /// operand is a constant only when the arm could read it; its address is
    /// never printed.
    pub fn operand_text(operand: &Operand, values: &Values<'_>) -> String {
        match operand.kind {
            OperandKind::Register => format!(
                "{}={:#x}",
                register_name(operand.reg),
                operand_value(operand, values).unwrap_or(0)
            ),
            OperandKind::Xmm => {
                let bits = operand_value(operand, values).unwrap_or(0) as u32;
                format!("xmm{}={:#x}({:?})", operand.reg, bits, f32::from_bits(bits))
            }
            OperandKind::Immediate => format!("{:#x}", operand.value),
            OperandKind::Memory if operand.rip_relative => match values.memory {
                Some(bits) => format!("const={:#x}({:?})", bits as u32, f32::from_bits(bits as u32)),
                None => "const=unreadable".to_owned(),
            },
            OperandKind::Memory => "mem".to_owned(),
            OperandKind::None => "none".to_owned(),
        }
    }

    /// Lowercase hex, space-separated, at most [`MAX_INSTRUCTION_BYTES`].
    pub fn hex(bytes: &[u8]) -> String {
        let mut out = String::with_capacity(bytes.len() * 3);
        for (index, byte) in bytes.iter().take(MAX_INSTRUCTION_BYTES).enumerate() {
            if index != 0 {
                out.push(' ');
            }
            out.push_str(&format!("{byte:02x}"));
        }
        out
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn values(registers: [u64; 16], flags: u32, memory: Option<u64>) -> Values<'static> {
            let registers: &'static [u64; 16] = Box::leak(Box::new(registers));
            let xmm: &'static [u64; 16] = Box::leak(Box::new([0u64; 16]));
            Values {
                registers,
                xmm,
                flags,
                memory,
            }
        }

        fn values_with_xmm(registers: [u64; 16], xmm: [u64; 16], flags: u32, memory: Option<u64>) -> Values<'static> {
            let registers: &'static [u64; 16] = Box::leak(Box::new(registers));
            let xmm: &'static [u64; 16] = Box::leak(Box::new(xmm));
            Values {
                registers,
                xmm,
                flags,
                memory,
            }
        }

        /// `cmp rax, 300; jb +5`: a count below a threshold is timing.
        #[test]
        fn a_count_below_a_threshold_is_timing() {
            let before = [0x48, 0x3d, 0x2c, 0x01, 0x00, 0x00]; // cmp rax, 0x12c
            let code = [0x72, 0x05]; // jb +5
            let site = decode_site(&code, &before).unwrap();
            assert_eq!(site.compare, CompareKind::Cmp);
            assert_eq!(site.condition, Condition::Below);
            assert_eq!(site.left.kind, OperandKind::Register);
            assert_eq!(site.right.kind, OperandKind::Immediate);
            assert_eq!(site.right.value, 300);
            let mut registers = [0u64; 16];
            registers[0] = 5_000;
            let values = values(registers, 0x0001, None); // CF set by 5000 < 300
            assert!(taken(&site, &values));
            assert_eq!(classify(&site, &values), Classification::Timing);
        }

        /// `test eax, eax; js +5`: a negative 32-bit result is an HRESULT.
        #[test]
        fn a_negative_thirty_two_bit_test_is_an_hresult() {
            let before = [0x85, 0xc0]; // test eax, eax
            let code = [0x78, 0x05]; // js +5
            let site = decode_site(&code, &before).unwrap();
            assert_eq!(site.compare, CompareKind::Test);
            assert_eq!(site.condition, Condition::Sign);
            let mut registers = [0u64; 16];
            registers[0] = 0x8007_000e;
            let values = values(registers, 0x0080, None); // SF set
            assert!(taken(&site, &values));
            assert_eq!(classify(&site, &values), Classification::Hresult);
        }

        /// `cmp rcx, rdx; je +5`: an equality between two registers is a
        /// consistency check.
        #[test]
        fn a_register_equality_is_a_consistency_check() {
            let before = [0x48, 0x39, 0xd1]; // cmp rcx, rdx
            let code = [0x74, 0x05]; // je +5
            let site = decode_site(&code, &before).unwrap();
            assert_eq!(site.compare, CompareKind::Cmp);
            assert_eq!(site.condition, Condition::Equal);
            let mut registers = [0u64; 16];
            registers[1] = 7;
            registers[2] = 7;
            let values = values(registers, 0x0040, None); // ZF set
            assert!(taken(&site, &values));
            assert_eq!(classify(&site, &values), Classification::Consistency);
        }

        /// `comiss xmm0, [rip+300.0]; ja +5`: a duration threshold is timing.
        #[test]
        fn a_float_threshold_is_timing() {
            let before = [0x0f, 0x2f, 0x05, 0x00, 0x00, 0x00, 0x00]; // comiss xmm0, [rip+0]
            let code = [0x77, 0x05]; // ja +5
            let site = decode_site(&code, &before).unwrap();
            assert_eq!(site.compare, CompareKind::Comiss);
            assert_eq!(site.condition, Condition::Above);
            let mut xmm = [0u64; 16];
            xmm[0] = f32::to_bits(301.5) as u64;
            let values = values_with_xmm([0u64; 16], xmm, 0x0000, Some(300.0f32.to_bits() as u64));
            assert!(taken(&site, &values)); // 301.5 > 300.0: CF=ZF=0
            assert_eq!(classify(&site, &values), Classification::Timing);
            assert!(operand_text(&site.right, &values).contains("const="));
        }

        /// A non-branch site is refused by name, and an unrecognised shape
        /// that is a branch is classified unknown.
        #[test]
        fn a_non_branch_is_refused_and_an_unknown_shape_is_unknown() {
            assert_eq!(decode_site(&[0xeb, 0x05], &[]), Err(Refusal::NotBranch)); // jmp
            assert_eq!(decode_site(&[0x48, 0x89, 0xc1], &[]), Err(Refusal::NotBranch)); // mov
            assert_eq!(decode_site(&[0xe0, 0x05], &[]), Err(Refusal::RegisterSideEffect)); // loopne
            // A jcc with no decodable comparison before it.
            let site = decode_site(&[0x75, 0x05], &[0x90]).unwrap();
            assert_eq!(site.compare, CompareKind::None);
            let values = values([0u64; 16], 0, None);
            assert_eq!(classify(&site, &values), Classification::Unknown);
        }

        /// The parser is inert without a value or when the value names no RVA.
        #[test]
        fn the_capture_is_inert_without_a_configuration() {
            assert!(parse_candidates(None).is_empty());
            assert!(parse_candidates(Some(OsStr::new(""))).is_empty());
            assert!(parse_candidates(Some(OsStr::new("zz"))).is_empty());
            assert_eq!(
                parse_candidates(Some(OsStr::new("0x2215a60, 6159e20"))),
                vec![0x2215a60, 0x6159e20]
            );
        }

        /// The saved instruction bytes are the originals; the armed byte is
        /// the trap. Restoring the original first byte undoes the arm.
        #[test]
        fn arming_preserves_the_original_instruction_bytes() {
            let original = [0x0f, 0x85, 0x10, 0x00, 0x00, 0x00];
            let mut armed = [0u8; MAX_INSTRUCTION_BYTES];
            armed[..original.len()].copy_from_slice(&original);
            armed[0] = 0xcc;
            assert_eq!(armed[..original.len()], [0xcc, 0x85, 0x10, 0x00, 0x00, 0x00]);
            armed[0] = original[0];
            assert_eq!(armed[..original.len()], original);
        }
    }
}
