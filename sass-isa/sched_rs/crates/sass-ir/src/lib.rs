//! Core strongly typed NVIDIA SASS instruction and scheduling IR.

use bitflags::bitflags;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::fmt;
use thiserror::Error;

/// Dense ID layout constants across all concrete and virtual cells (`CellId::dense_id()`).
///
/// Layout:
/// - `0..=254`: `R0..=R254` (255 cells)
/// - `255..=509`: `UR0..=UR254` (255 cells; Turing..Hopper use 6-bit URZ=63, Blackwell uses 8-bit URZ=255)
/// - `510..=516`: `P0..=P6` (7 cells)
/// - `517..=523`: `UP0..=UP6` (7 cells)
/// - `524..=539`: `B0..=B15` (16 cells)
/// - `540..=548`: `Virtual` tokens (9 cells)
pub const DENSE_REG_START: usize = 0;
pub const DENSE_UREG_START: usize = 255;
pub const DENSE_PRED_START: usize = 510;
pub const DENSE_UPRED_START: usize = 517;
pub const DENSE_BAR_START: usize = 524;
pub const DENSE_VIRTUAL_START: usize = 540;
/// Maximum dense ID space across all concrete and virtual cells (`CellId::dense_id()`).
pub const MAX_DENSE_CELLS: usize = 560;

/// Supported GPU SM architectures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Ord, PartialOrd, Serialize, Deserialize)]
pub enum Arch {
    Sm75,
    Sm80,
    Sm89,
    Sm90a,
    Sm100a,
    Sm103a,
    Sm120a = 7,
}

impl Arch {
    /// Canonical lowercase architecture string (e.g. `"sm_100a"`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Sm75 => "sm_75",
            Self::Sm80 => "sm_80",
            Self::Sm89 => "sm_89",
            Self::Sm90a => "sm_90a",
            Self::Sm100a => "sm_100a",
            Self::Sm103a => "sm_103a",
            Self::Sm120a => "sm_120a",
        }
    }

    /// All supported architectures in canonical order.
    pub const fn all() -> [Arch; 7] {
        [
            Self::Sm75,
            Self::Sm80,
            Self::Sm89,
            Self::Sm90a,
            Self::Sm100a,
            Self::Sm103a,
            Self::Sm120a,
        ]
    }

    /// Parse architecture name, accepting canonical and short aliases.
    pub fn parse(s: &str) -> Result<Self, IrError> {
        if is_cuda_only(s) {
            return Err(IrError::CudaOnly(CUDA_ONLY_REASON));
        }
        match s.trim().to_ascii_lowercase().as_str() {
            "sm_75" | "sm75" => Ok(Self::Sm75),
            "sm_80" | "sm80" | "sm_86" => Ok(Self::Sm80),
            "sm_89" | "sm89" => Ok(Self::Sm89),
            "sm_90a" | "sm_90" | "sm90a" | "sm90" => Ok(Self::Sm90a),
            "sm_100a" | "sm_100" | "sm100a" | "sm100" => Ok(Self::Sm100a),
            "sm_103a" | "sm_103" | "sm103a" | "sm103" => Ok(Self::Sm103a),
            "sm_120a" | "sm_120" | "sm120a" | "sm120" | "sm_121a" => Ok(Self::Sm120a),
            other => Err(IrError::UnsupportedArch(other.to_string())),
        }
    }

    /// True when the architecture has the sm_120a STS/LDS/LDGSTS filler erratum.
    pub const fn has_ldgsts_erratum(self) -> bool {
        matches!(self, Self::Sm120a)
    }

    /// True on Blackwell SM100+ targets.
    pub const fn is_blackwell(self) -> bool {
        matches!(self, Self::Sm100a | Self::Sm103a | Self::Sm120a)
    }

    /// True when uniform registers and uniform predicates exist cleanly (Turing+ always).
    pub const fn has_uniform_regs(self) -> bool {
        true
    }

    /// True when SM edit suspension prohibits modifying scheduled control words (`sm_75`).
    pub const fn is_edit_suspended(self) -> bool {
        matches!(self, Self::Sm75)
    }
}

impl fmt::Display for Arch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Virtual resource tokens tracked alongside architectural register cells.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Ord, PartialOrd, Serialize, Deserialize)]
#[repr(u8)]
pub enum VToken {
    BarSet = 0,
    MemBar = 1,
    Tmem = 2,
    WgmmaAcc = 3,
    DepbarState = 4,
    WarpMask = 5,
    ExecMask = 6,
    RegAlloc = 7,
    SpecialReg = 8,
}

/// Hardware register bank / cell category.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Ord, PartialOrd, Serialize, Deserialize)]
pub enum RegKind {
    R,
    UR,
    P,
    UP,
    B,
    Virtual,
}

impl RegKind {
    /// Textual prefix used in SASS assembly and timing tables.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::R => "R",
            Self::UR => "UR",
            Self::P => "P",
            Self::UP => "UP",
            Self::B => "B",
            Self::Virtual => "V",
        }
    }
}

/// Atomic 32-bit hardware state cell. `RZ` / `URZ` / `PT` / `UPT` zero-sink
/// sentinels are never constructed as `CellId`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Ord, PartialOrd, Serialize, Deserialize)]
pub enum CellId {
    Reg(u8),
    UReg(u8),
    Pred(u8),
    UPred(u8),
    Bar(u8),
    Virtual(VToken),
}

impl CellId {
    /// Construct a vector register cell (`0..=254`, rejecting `RZ=255`).
    #[inline]
    pub const fn reg(idx: u8) -> Option<Self> {
        if idx < 255 {
            Some(Self::Reg(idx))
        } else {
            None
        }
    }

    /// Construct a uniform register cell (`0..=254`, rejecting `URZ=255`; 6-bit encoders reject `63` in the decoder).
    #[inline]
    pub const fn ureg(idx: u8) -> Option<Self> {
        if idx < 255 {
            Some(Self::UReg(idx))
        } else {
            None
        }
    }

    /// Construct a predicate cell (`0..=6`, rejecting `PT=7`).
    #[inline]
    pub const fn pred(idx: u8) -> Option<Self> {
        if idx < 7 {
            Some(Self::Pred(idx))
        } else {
            None
        }
    }

    /// Construct a uniform predicate cell (`0..=6`, rejecting `UPT=7`).
    #[inline]
    pub const fn upred(idx: u8) -> Option<Self> {
        if idx < 7 {
            Some(Self::UPred(idx))
        } else {
            None
        }
    }

    /// Construct a convergence barrier cell (`0..=15`).
    #[inline]
    pub const fn bar(idx: u8) -> Option<Self> {
        if idx < 16 {
            Some(Self::Bar(idx))
        } else {
            None
        }
    }

    /// Register bank kind.
    #[inline]
    pub const fn kind(self) -> RegKind {
        match self {
            Self::Reg(_) => RegKind::R,
            Self::UReg(_) => RegKind::UR,
            Self::Pred(_) => RegKind::P,
            Self::UPred(_) => RegKind::UP,
            Self::Bar(_) => RegKind::B,
            Self::Virtual(_) => RegKind::Virtual,
        }
    }

    /// Register index within its bank (`0..=254` etc.).
    #[inline]
    pub const fn index(self) -> u8 {
        match self {
            Self::Reg(i) | Self::UReg(i) | Self::Pred(i) | Self::UPred(i) | Self::Bar(i) => i,
            Self::Virtual(v) => v as u8,
        }
    }

    /// Bank parity (`index & 1`).
    #[inline]
    pub const fn parity(self) -> u8 {
        self.index() & 1
    }

    /// Dense O(1) array index in `0..MAX_DENSE_CELLS`.
    #[inline]
    pub const fn dense_id(self) -> usize {
        match self {
            Self::Reg(i) => DENSE_REG_START + (i as usize),
            Self::UReg(i) => DENSE_UREG_START + (i as usize),
            Self::Pred(i) => DENSE_PRED_START + (i as usize),
            Self::UPred(i) => DENSE_UPRED_START + (i as usize),
            Self::Bar(i) => DENSE_BAR_START + (i as usize),
            Self::Virtual(v) => DENSE_VIRTUAL_START + (v as usize),
        }
    }
}

impl fmt::Display for CellId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Reg(i) => write!(f, "R{}", i),
            Self::UReg(i) => write!(f, "UR{}", i),
            Self::Pred(i) => write!(f, "P{}", i),
            Self::UPred(i) => write!(f, "UP{}", i),
            Self::Bar(i) => write!(f, "B{}", i),
            Self::Virtual(v) => write!(f, "{:?}", v),
        }
    }
}

/// Specific operand port through which an instruction reads or writes a cell.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Ord, PartialOrd, Serialize, Deserialize)]
pub enum PortId {
    /// Execution guard (`@P` / `@!P` / `@UP` / `@!UP`).
    Guard,
    /// Destination operand `op`, 32-bit word offset `word` (`0`=low, `1`=high, ...).
    Dst { op: u8, word: u8 },
    /// Datapath source operand `op`, 32-bit word offset `word`.
    Src { op: u8, word: u8 },
    /// Memory/address operand `[R...]` or `[UR...]` (`op`, 32-bit word offset `word`).
    Addr { op: u8, word: u8 },
    /// Constant/tensor descriptor `desc[URn]` (`op`, word offset).
    Desc { op: u8, word: u8 },
    /// Explicit predicate mask bit in `P2R`/`R2P`/`UP2UR`/`UR2UP`.
    PredMask { bit: u8 },
    /// Implicit port (e.g. whole-bank read, condition code).
    Implicit(u8),
}

impl PortId {
    /// Short human-readable position label compatible with timing role strings.
    pub fn role_tag(self) -> String {
        self.role_tag_for_kind(RegKind::R)
    }

    /// Short destination label matching `analyze_deps` (`d-1h0` for `PredMask` defs).
    pub fn dst_role_tag(self) -> String {
        match self {
            Self::PredMask { .. } => "d-1h0".to_string(),
            other => other.role_tag(),
        }
    }

    /// Position label matching `analyze_deps.roles_of` (`P<op>h<w>` for predicate data inputs).
    pub fn role_tag_for_kind(self, rk: RegKind) -> String {
        match self {
            Self::Guard => "G-1h0".to_string(),
            Self::Dst { op, word } => format!("d{}h{}", op, word),
            Self::Src { op, word } => {
                let pfx = if matches!(rk, RegKind::P | RegKind::UP) {
                    'P'
                } else {
                    'D'
                };
                format!("{pfx}{}h{}", op, word)
            }
            Self::Addr { op, word } => format!("A{}h{}", op, word),
            Self::Desc { op, word } => format!("X{}h{}", op, word),
            Self::PredMask { bit } => format!("M0h{}", bit),
            Self::Implicit(id) => format!("I{}h0", id),
        }
    }

    /// True if this port is the instruction guard (`@P`/`@UP`).
    #[inline]
    pub const fn is_guard(self) -> bool {
        matches!(self, Self::Guard)
    }

    /// True if this is a memory address or descriptor read port.
    #[inline]
    pub const fn is_addr_or_desc(self) -> bool {
        matches!(self, Self::Addr { .. } | Self::Desc { .. })
    }
}

/// Read vs write access direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Ord, PartialOrd, Serialize, Deserialize)]
pub enum AccessKind {
    Def,
    Use,
}

bitflags! {
    /// Fine-grained access attributes attached per cell-port edge.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
    pub struct AccessFlags: u16 {
        const ASYNC_READ           = 1 << 0;
        const ASYNC_WRITE          = 1 << 1;
        const WIDE_LO              = 1 << 2;
        const WIDE_HI              = 1 << 3;
        const GUARD_READ           = 1 << 4;
        const WHOLE_BANK_READ      = 1 << 5;
        const SCOREBOARD_COVERABLE = 1 << 6;
        const ADDRESS              = 1 << 7;
        const DESCRIPTOR           = 1 << 8;
        const PRED_DATA            = 1 << 9;
        const WGMMA_ASYNC_READ     = 1 << 10;
        const PRED_NEGATED         = 1 << 11;
    }
}

impl Serialize for AccessFlags {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        self.bits().serialize(s)
    }
}

impl<'de> Deserialize<'de> for AccessFlags {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        Ok(Self::from_bits_retain(u16::deserialize(d)?))
    }
}

/// One typed register/resource access on a single port.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Access {
    pub cell: CellId,
    pub port: PortId,
    pub kind: AccessKind,
    pub flags: AccessFlags,
    /// Operand-cache reuse slot (`0..=3`, corresponding to control bits `122..=125`).
    pub reuse_slot: Option<u8>,
    /// True when the instruction's control word actually enables `.reuse` for this slot.
    pub reuse_flagged: bool,
}

impl Access {
    /// Short position label matching `analyze_deps.roles_of` (`d-1h0` for `PredMask` defs, `P<op>h<w>` for predicate data inputs).
    #[inline]
    pub fn role_tag(&self) -> String {
        if self.kind == AccessKind::Def && matches!(self.port, PortId::PredMask { .. }) {
            "d-1h0".to_string()
        } else {
            self.port.role_tag_for_kind(self.cell.kind())
        }
    }
}

/// Instruction execution predicate guard.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Guard {
    Always,
    Never,
    Pred {
        cell: CellId,
        negated: bool,
        uniform: bool,
    },
}

impl Guard {
    /// Guard register cell if this guard depends on a non-constant predicate.
    #[inline]
    pub const fn cell(self) -> Option<CellId> {
        match self {
            Self::Pred { cell, .. } => Some(cell),
            Self::Always | Self::Never => None,
        }
    }

    /// True if execution can be predicated off at runtime (`@P`, `@!P`, `@!PT`, etc.).
    #[inline]
    pub const fn may_skip(self) -> bool {
        !matches!(self, Self::Always)
    }

    /// True if guaranteed never to execute scalar/vector side effects (`@!PT` / `@!UPT`).
    #[inline]
    pub const fn is_never(self) -> bool {
        matches!(self, Self::Never)
    }
}

/// Decoded 23-bit NVIDIA SASS control code word (SM75–SM120a, bits `105..=127`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct CtrlWord {
    /// Issue-to-next-issue stall count (`0..=15`, bits `[105, 4)`).
    pub stall: u8,
    /// Yield bit (`bit 109`): `true` = no-yield / stay-in-warp hint, `false` = yield allowed.
    pub yield_bit: bool,
    /// Write scoreboard (`0..=5`, `7` = none, bits `[110, 3)`).
    pub write_bar: u8,
    /// Read scoreboard (`0..=5`, `7` = none, bits `[113, 3)`).
    pub read_bar: u8,
    /// Barrier wait bitmask (`0..=63`, bits `[116, 6)`).
    pub wait_mask: u8,
    /// Register operand reuse flags (`0..=15`, bits `[122, 4)`). Meaningful only when non-`DEPBAR`.
    pub reuse_mask: u8,
}

impl CtrlWord {
    /// Extract control fields directly from a 128-bit instruction encoding word.
    #[inline]
    pub const fn from_u128(ic: u128) -> Self {
        Self {
            stall: ((ic >> 105) & 0xF) as u8,
            yield_bit: ((ic >> 109) & 1) != 0,
            write_bar: ((ic >> 110) & 0x7) as u8,
            read_bar: ((ic >> 113) & 0x7) as u8,
            wait_mask: ((ic >> 116) & 0x3F) as u8,
            reuse_mask: ((ic >> 122) & 0xF) as u8,
        }
    }

    /// Pack these control fields back into `ic` while preserving all opcode/operand bits.
    /// When `is_depbar` is true, bits `[122..=125]` belong to DEPBAR payload/control and are preserved.
    #[inline]
    pub const fn pack_into_u128(self, ic: u128, is_depbar: bool) -> u128 {
        let mask: u128 = if is_depbar {
            // Preserve bits 122..=127; clear 105..=121 (17 bits).
            ((1u128 << 17) - 1) << 105
        } else {
            // Clear bits 105..=125 (21 bits).
            ((1u128 << 21) - 1) << 105
        };
        let mut v: u128 = ((self.stall & 0xF) as u128) << 105
            | ((self.yield_bit as u128) << 109)
            | (((self.write_bar & 0x7) as u128) << 110)
            | (((self.read_bar & 0x7) as u128) << 113)
            | (((self.wait_mask & 0x3F) as u128) << 116);
        if !is_depbar {
            v |= ((self.reuse_mask & 0xF) as u128) << 122;
        }
        (ic & !mask) | (v & mask)
    }

    /// Default empty control word (stall 1, no yield, no barriers, no wait, no reuse).
    #[inline]
    pub const fn empty() -> Self {
        Self {
            stall: 1,
            yield_bit: false,
            write_bar: 7,
            read_bar: 7,
            wait_mask: 0,
            reuse_mask: 0,
        }
    }
}

/// Control-flow behavior of an instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FlowKind {
    Fallthrough,
    Branch { conditional: bool },
    IndirectBranch,
    Call,
    Ret,
    Exit,
    SetSync,
    Sync,
    CollectiveStart,
    CollectiveEnd,
    Barrier,
    Trap,
}

impl FlowKind {
    /// True if control can fall through to `pc + 1`.
    #[inline]
    pub const fn may_fallthrough(self, guarded: bool) -> bool {
        match self {
            Self::Branch { conditional } => conditional || guarded,
            Self::IndirectBranch | Self::Ret | Self::Exit | Self::Trap => guarded,
            _ => true,
        }
    }
}

/// Canonical hardware pipe classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Ord, PartialOrd, Serialize, Deserialize)]
pub enum PipeClass {
    Fma,
    FmaHeavy,
    Alu,
    Int,
    Fp64,
    Fp16,
    Xu,
    Udp,
    Lsu,
    Adu,
    Tex,
    Tensor,
    Cbu,
    Fe,
    Unknown,
}

impl PipeClass {
    /// Parse string name from `pipes.json` / `pipe_class_floors`.
    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "fma" | "pipe_fma" => Self::Fma,
            "fmaheavy" | "pipe_fmaheavy" | "fma_heavy" => Self::FmaHeavy,
            "alu" | "pipe_alu" => Self::Alu,
            "int" | "pipe_int" => Self::Int,
            "fp64" | "pipe_fp64" | "dops" => Self::Fp64,
            "fp16" | "pipe_fp16" => Self::Fp16,
            "xu" | "pipe_xu" | "mufu" => Self::Xu,
            "udp" | "uniform" | "pipe_uniform" | "pipe_udp" => Self::Udp,
            "lsu" | "mio" | "pipe_lsu" | "pipe_mio" => Self::Lsu,
            "adu" | "pipe_adu" => Self::Adu,
            "tex" | "pipe_tex" => Self::Tex,
            "tensor" | "mma" | "pipe_tensor" => Self::Tensor,
            "cbu" | "pipe_cbu" => Self::Cbu,
            "fe" | "pipe_fe" => Self::Fe,
            _ => Self::Unknown,
        }
    }

    /// Canonical pipe key string.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fma => "pipe_fma",
            Self::FmaHeavy => "pipe_fmaheavy",
            Self::Alu => "pipe_alu",
            Self::Int => "pipe_int",
            Self::Fp64 => "pipe_fp64",
            Self::Fp16 => "pipe_fp16",
            Self::Xu => "pipe_xu",
            Self::Udp => "pipe_uniform",
            Self::Lsu => "pipe_lsu",
            Self::Adu => "pipe_adu",
            Self::Tex => "pipe_tex",
            Self::Tensor => "pipe_tensor",
            Self::Cbu => "pipe_cbu",
            Self::Fe => "pipe_fe",
            Self::Unknown => "pipe_unknown",
        }
    }
}

/// Delivery latency class of an instruction's writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LatencyClass {
    Fixed,
    Scoreboard,
    AsyncScoreboard,
    BarrierOnly,
}

/// In-order hardware pipe queue eligible for same-pipe write-cover elision (`COVER_PIPE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum CoverPipe {
    #[default]
    None,
    Lds,
    Ldsm,
    Shfl,
    Ldtm,
    Xu {
        dst64: bool,
        src64: bool,
    },
    Fp64,
    Hmma,
    S2ur,
}

impl CoverPipe {
    /// A 64-bit source or destination selects a wide conversion queue.
    pub fn is_wide_xu(self) -> bool {
        matches!(self, Self::Xu { dst64, src64 } if dst64 || src64)
    }

    /// True when a row of opcode root `root` on this queue and a row of `other_root` on `other` share one in-order
    /// completion queue. A wide XU form covers only its own root and widths, as `cover_pipe_of`'s
    /// `XU64:<root>:<widths>` token in `sass_sched/barrier_rules.py` keys it.
    pub fn same_queue(self, root: &str, other: CoverPipe, other_root: &str) -> bool {
        self == other && (!self.is_wide_xu() || root == other_root)
    }
}

/// Collection/read-cover queue (`RQ` / `COVER_R_OK` / `FP64_RCOVER_ARCHES` in `barrier_rules.py`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum ReadCoverQueue {
    #[default]
    None,
    Mioq,
    Tmemq,
    Fp64,
    NarrowXu,
}

bitflags! {
    /// Architectural instruction-level structural flags used by verifier and scheduler.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
    pub struct InstFlags: u32 {
        const IS_DEPBAR              = 1 << 0;
        const IS_TRY_ALLOC           = 1 << 1;
        const IS_LDGSTS              = 1 << 2;
        const IS_STS                 = 1 << 3;
        const IS_LDS                 = 1 << 4;
        const IS_LDS_RZ_RZ           = 1 << 5;
        const IS_SYNCS               = 1 << 6;
        const IS_NOP                 = 1 << 7;
        const IS_WARPGROUP_WAIT      = 1 << 8;
        const SB_RAW_LAW             = 1 << 9;
        const SB_WAW_LAW             = 1 << 10;
        const INTERLOCKED_SAT        = 1 << 11;
        const FLOW_BREAK             = 1 << 12;
        const WRITES_UNIFORM_PRED    = 1 << 13;
        const HAS_EXPLICIT_REUSE     = 1 << 14;
        const CONVERGENCE_BAR_TARGET = 1 << 15;
        const BRANCH_CONDITIONAL     = 1 << 16;
        const CALL_HAS_REG_TARGET    = 1 << 17;
        const S6_TOKEN_PRODUCER      = 1 << 18;
        const S5_READB_REQUIRED      = 1 << 19;
        const DESTLESS_SYNCS_TOKEN   = 1 << 20;
        const XU_RCOVER_READER       = 1 << 21;
        const XU_RCOVER_COVERER      = 1 << 22;
        const COND_OP_ALWAYS_FALSE   = 1 << 23;
        const TEXT_HAS_X2_X4         = 1 << 24;
        const WGMMA_COMMITS_GROUP    = 1 << 25;
        /// No evidence attests this form's register read-write set (`CompiledRwVariant::operands_unattested` and
        /// no `states` entry): the reference calls such a set a guess and refuses it (`sass_rw.GuessedRWError`).
        const RW_UNATTESTED          = 1 << 26;
        /// An unattested form of an analytic rule root (`USYNCS`, `BSYNC`, `BMOV`, `WARPGROUP`, etc.) whose
        /// modifiers or rendered operand shapes miss the rule's attested forms and fall into `_unknown_default`.
        const RW_RULE_GUESSED        = 1 << 27;
        /// A `BMOV` that re-arms every convergence barrier in the BSYNC pairing, as the reference's text rule does
        /// for a row it cannot parse (`BMOV.32 R0, ???63`), or one naming two different barriers (`conv_bar` is None).
        const BMOV_REARMS_EVERY_BAR  = 1 << 28;
        /// A `BSSY` that prints its predicate (`BSSY !P1, B0, 0x60`) or anything else before its barrier, whose
        /// label the reference never reads (barrier_flow.py `BSSY_RE`), so the BSYNC pairing gives it no definition and its BSYNC stays
        /// unresolved.
        const BSSY_LABEL_UNREAD      = 1 << 29;
        /// `IMAD.MOV.U32 Rd, RZ, RZ, 0x0` printed exactly (barrier_flow `_ZERO_RE`): the zero of a return pc's high
        /// half in a helper that only traps, which sass-cfg's trap-helper rule reads.
        const IMAD_MOV_ZERO          = 1 << 30;
    }
}

impl Serialize for InstFlags {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        self.bits().serialize(s)
    }
}

impl<'de> Deserialize<'de> for InstFlags {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        Ok(Self::from_bits_retain(u32::deserialize(d)?))
    }
}

/// How a row moves a value from one carrier to another, as the reference's `ReturnProof` follows a return address
/// (`barrier_flow._COPY_RE` and `local_access`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CarrierMove {
    /// `MOV Rd, Rs`, printing exactly those two operands: Rd now holds what Rs held.
    Copy { dst: u8, src: u8 },
    /// An `STL` or `LDL` of `width` bytes at `R1 + off` (`off` None: an address that is not `R1` plus a non-negative
    /// literal, or a form the reference's pattern does not read, which may touch any offset), storing or loading
    /// `reg` (None: `RZ`, or a form the reference reads no register of).
    Local { store: bool, off: Option<u32>, width: u8, reg: Option<u8> },
}

/// Decoded memory barrier location (`UTCBAR [URn]` or `SYNCS/USYNCS .PHASECHK [Rn + URm + imm]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct MbarAddr {
    pub r: Option<u8>,
    pub ur: Option<u8>,
    pub imm: i32,
}

/// Complete typed representation of one decoded 128-bit SASS instruction.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TypedInst {
    pub idx: u32,
    pub addr: u64,
    pub raw: u128,
    pub variant_id: u32,
    pub variant_key: String,
    pub mnemonic: String,
    pub full_sig: String,
    pub sig_key: String,
    pub pipe: PipeClass,
    pub latency_class: LatencyClass,
    pub cover_pipe: CoverPipe,
    pub read_cover_queue: ReadCoverQueue,
    pub guard: Guard,
    pub ctrl: CtrlWord,
    pub flow: FlowKind,
    /// Resolved byte offset or target PC delta for relative branches/calls/BSSY/WARPSYNC.COLLECTIVE.
    pub branch_target: Option<i64>,
    /// Absolute target byte address for direct `JMP` immediates (`imm * imm_scale`).
    #[serde(default)]
    pub jump_abs_target: Option<u64>,
    /// Extracted convergence barrier register `0..=15` (`BSSY Bn` / `BSYNC Bn` / `BREAK Bn`), and the barrier a
    /// `BMOV` re-arms (`BMOV Bn, Rs` / `BMOV.CLEAR Rd, Bn`), which only the BSYNC pairing reads. A BMOV that re-arms
    /// every barrier carries `InstFlags::BMOV_REARMS_EVERY_BAR` instead.
    pub conv_bar: Option<u8>,
    /// For `DEPBAR.LE SBk, N`: tracked scoreboard `0..=5` and immediate threshold `N` (None for UR count).
    pub depbar_sb: Option<u8>,
    pub depbar_threshold: Option<u8>,
    /// For bare `DEPBAR {mask}` or `DEPBAR.LE SBk, N, {mask}`: 6-bit mask of listed scoreboards (`0..63`).
    #[serde(default)]
    pub depbar_set_mask: u8,
    /// For `WARPGROUP.DEPBAR.LE gsb, th` / `WARPGROUP.WAIT`: threshold (`Some(0)` for full drain).
    #[serde(default)]
    pub warpgroup_depbar_threshold: Option<u8>,
    /// For dest-less `SYNCS`/`USYNCS` `.EXCH URZ, [URn + imm]`: canonical `(ur_reg_opt, signed_imm)`.
    #[serde(default)]
    pub syncs_init_addr: Option<(Option<u8>, i32)>,
    /// Decoded mbarrier location (`UTCBAR` / `SYNCS.PHASECHK`).
    #[serde(default)]
    pub mbar_addr: Option<MbarAddr>,
    /// Unnegated uniform register affine relation `(dst_ur, base_ur, imm)` from `UMOV` or `UIADD3`.
    #[serde(default)]
    pub ur_affine: Option<(u8, u8, i32)>,
    /// `(dst_r, literal)` of a `MOV Rd, imm` that prints exactly those two operands, the form in which a caller bakes
    /// its return address above a `CALL` (`barrier_flow._MOVLIT_RE`, read by the reference's `ReturnProof`).
    #[serde(default)]
    pub mov_literal: Option<(u8, u32)>,
    /// A register copy or a local-stack access, the two ways the reference's `ReturnProof` lets a return address
    /// move between carriers.
    #[serde(default)]
    pub carrier_move: Option<CarrierMove>,
    pub flags: InstFlags,
    pub rendered_ops_mask: u32,
    pub accesses: Vec<Access>,
}

impl TypedInst {
    /// Iterator over all `AccessKind::Def` accesses on this instruction.
    pub fn defs(&self) -> impl Iterator<Item = &Access> {
        self.accesses.iter().filter(|a| a.kind == AccessKind::Def)
    }

    /// Iterator over all `AccessKind::Use` accesses on this instruction.
    pub fn uses(&self) -> impl Iterator<Item = &Access> {
        self.accesses.iter().filter(|a| a.kind == AccessKind::Use)
    }

    /// Return the reuse-slot mask (bits 0..3) actually declared/used by operands of this instruction.
    pub fn declared_reuse_slots_mask(&self) -> u8 {
        let mut m = 0u8;
        for a in &self.accesses {
            if let Some(s) = a.reuse_slot {
                if s < 4 {
                    m |= 1u8 << s;
                }
            }
        }
        m
    }
}

/// IR construction errors.
#[derive(Debug, Error)]
pub enum IrError {
    #[error("unsupported CUDA architecture: {0}")]
    UnsupportedArch(String),
    #[error("{0}")]
    CudaOnly(&'static str),
}

/// Every spelling of the CUDA-only target (`sm_107a`, `SM107`, `compute_107f`, `0107`, ...), as
/// rsi_core.distribution.cuda_only reads them.
fn is_cuda_only(arch: &str) -> bool {
    let name = arch.trim().to_ascii_lowercase();
    let digits = match name.strip_prefix("compute").or_else(|| name.strip_prefix("sm")) {
        Some(rest) => rest.strip_prefix('_').unwrap_or(rest),
        None => &name,
    };
    let digits = digits.trim_start_matches('0');
    digits.strip_suffix(['a', 'f']).unwrap_or(digits) == "107"
}

/// The refusal for a CUDA-only target, the same sentence as rsi_core.distribution.CUDA_ONLY_REASON.
pub const CUDA_ONLY_REASON: &str = "Vera Rubin (sm_107a) supports CUDA compilation and disassembly \
only, because it has not had enough hardware validation and is kept as an independent test of whether \
the inference and measurement approach developed on earlier architectures generalises.";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_spelling_of_the_cuda_only_target_is_refused() {
        for arch in ["sm_107a", "SM107", "sm_107f", "compute_107a", "107", "sm_0107a", " sm_107 "] {
            assert!(matches!(Arch::parse(arch), Err(IrError::CudaOnly(_))), "{arch}");
        }
        for arch in ["sm_100a", "sm_120a", "sm_121a", "sm_75"] {
            assert!(Arch::parse(arch).is_ok(), "{arch}");
        }
        for arch in ["sm_1070", "_107a", "sm__107"] {
            assert!(matches!(Arch::parse(arch), Err(IrError::UnsupportedArch(_))), "{arch}");
        }
    }

    #[test]
    fn ureg_range_and_dense_id_disjoint() {
        assert_eq!(CellId::ureg(76), Some(CellId::UReg(76)));
        assert_eq!(CellId::ureg(254), Some(CellId::UReg(254)));
        assert_eq!(CellId::ureg(255), None);

        let mut seen = std::collections::HashSet::new();
        for idx in 0..=254u8 {
            let r = CellId::reg(idx).unwrap().dense_id();
            assert!(r < MAX_DENSE_CELLS);
            assert!(seen.insert(r), "duplicate dense_id for R{idx}: {r}");
            let u = CellId::ureg(idx).unwrap().dense_id();
            assert!(u < MAX_DENSE_CELLS);
            assert!(seen.insert(u), "duplicate dense_id for UR{idx}: {u}");
        }
        for idx in 0..=6u8 {
            let p = CellId::pred(idx).unwrap().dense_id();
            assert!(p < MAX_DENSE_CELLS);
            assert!(seen.insert(p), "duplicate dense_id for P{idx}: {p}");
            let up = CellId::upred(idx).unwrap().dense_id();
            assert!(up < MAX_DENSE_CELLS);
            assert!(seen.insert(up), "duplicate dense_id for UP{idx}: {up}");
        }
        for idx in 0..=15u8 {
            let b = CellId::bar(idx).unwrap().dense_id();
            assert!(b < MAX_DENSE_CELLS);
            assert!(seen.insert(b), "duplicate dense_id for B{idx}: {b}");
        }
    }
}
