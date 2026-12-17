// Copyright (c) 2026 Aroun Demeure. Portions: Copyright (c) 2024 Kuter Dinel and Copyright (c) 2019-2022 cloudcores (MIT), see the end of parser/mod.rs.
//! AST types for parsed SM75–SM120a SASS instructions and operands.

/// Canonical kind tag for an AST operand node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NodeKind {
    Reg,
    IntImm,
    FloatImm,
    Addr,
    ConstMem,
    IDesc,
    Desc,
    Tmem,
    Attr,
}

impl NodeKind {
    pub fn as_str(self) -> &'static str {
        match self {
            NodeKind::Reg => "Reg",
            NodeKind::IntImm => "IntImm",
            NodeKind::FloatImm => "FloatImm",
            NodeKind::Addr => "Addr",
            NodeKind::ConstMem => "ConstMem",
            NodeKind::IDesc => "IDesc",
            NodeKind::Desc => "Desc",
            NodeKind::Tmem => "Tmem",
            NodeKind::Attr => "Attr",
        }
    }
}

/// Position-dependent dtype vocabularies (CuAssembler's `c_ModiDTypes`, `c_ModiDTypesExt`, `c_ModiLOP`, `c_ModiRGBA` and
/// `c_PosDepModis`, plus our `FP_EXT_DTYPES`): token order is part of the meaning (`F2F.BF16.F32` is not `F2F.F32.BF16`).
const BASE_DTYPES: &[&str] = &[
    "S4", "S8", "S16", "S32", "S64", "U4", "U8", "U16", "U32", "U64", "F16", "F32", "F64",
];
const EXT_INT_DTYPES: &[&str] = &["S24", "U24", "S16H0", "S16H1", "U16H0", "U16H1"];
const FP_EXT_DTYPES: &[&str] = &["BF16", "TF32", "E4M3", "E5M2", "E2M3", "S2_6"];
const LOP_TOKENS: &[&str] = &["AND", "OR", "XOR", "NOT"];
const RGBA_TOKENS: &[&str] = &["R", "G", "B", "A"];

/// Is `tok` a positional dtype of mnemonic `base`? Each family has its own token set.
fn is_pos_dtype(base: &str, tok: &str) -> bool {
    match base {
        "I2I" | "I2IP" | "IDP" | "VADD" | "VMAD" | "VSHL" | "VSHR" | "VSET" | "VSETP"
        | "VMNMX" | "VABSDIFF" | "VABSDIFF4" => BASE_DTYPES.contains(&tok),
        "XMAD" | "IMAD" | "IMAD32I" | "IMADSP" | "IMUL" | "IMUL32I" => {
            BASE_DTYPES.contains(&tok) || EXT_INT_DTYPES.contains(&tok)
        }
        "F2F" | "F2FP" | "HMMA" | "IMMA" => {
            BASE_DTYPES.contains(&tok) || FP_EXT_DTYPES.contains(&tok)
        }
        "PSET" | "PSETP" => LOP_TOKENS.contains(&tok),
        "TLD4" => RGBA_TOKENS.contains(&tok),
        _ => false,
    }
}

/// One parsed SASS operand node.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LNode {
    Reg {
        reg_type: String,
        ident: String,
        mods: Vec<String>,
        /// True only for fail-closed `<kind>:0x<raw>` decoder fallback tokens.
        opaque_raw: bool,
    },
    IntImm {
        value: i64,
        mods: Vec<String>,
    },
    /// Floating-point literal kept verbatim (sign and trailing modifiers included).
    FloatImm { text: String },
    Addr {
        subs: Vec<LNode>,
        mods: Vec<String>,
    },
    ConstMem {
        cx: bool,
        bank: Box<LNode>,
        addr: Box<LNode>,
        mods: Vec<String>,
    },
    /// `desc`/`gdesc`/`idesc` (`idesc` takes precedence over `g`).
    Desc {
        g: bool,
        idesc: bool,
        bank: Box<LNode>,
        addr: Option<Box<LNode>>,
        mods: Vec<String>,
    },
    Tmem { addr: Box<LNode> },
    Attr { addr: Box<LNode> },
}

impl LNode {
    /// Canonical node kind tag.
    pub fn kind(&self) -> NodeKind {
        match self {
            LNode::Reg { .. } => NodeKind::Reg,
            LNode::IntImm { .. } => NodeKind::IntImm,
            LNode::FloatImm { .. } => NodeKind::FloatImm,
            LNode::Addr { .. } => NodeKind::Addr,
            LNode::ConstMem { .. } => NodeKind::ConstMem,
            LNode::Desc { idesc: true, .. } => NodeKind::IDesc,
            LNode::Desc { .. } => NodeKind::Desc,
            LNode::Tmem { .. } => NodeKind::Tmem,
            LNode::Attr { .. } => NodeKind::Attr,
        }
    }

    /// Canonical kind string (used in diagnostic reasons).
    pub fn kind_name(&self) -> &'static str {
        self.kind().as_str()
    }

    /// Structural operand-kind key (`R`, `I`, `FI`, `desc[UR][RI]`, etc.).
    pub fn key_short(&self) -> String {
        match self {
            LNode::Reg { reg_type, .. } => reg_type.clone(),
            LNode::IntImm { .. } => "I".to_string(),
            LNode::FloatImm { .. } => "FI".to_string(),
            LNode::Addr { subs, .. } => subs.iter().map(Self::key_short).collect(),
            LNode::ConstMem { cx, bank, addr, .. } => {
                format!(
                    "{}[{}][{}]",
                    if *cx { "cx" } else { "c" },
                    bank.key_short(),
                    addr.key_short()
                )
            }
            LNode::Desc {
                g,
                idesc,
                bank,
                addr,
                ..
            } => {
                let prefix = if *idesc {
                    "idesc["
                } else if *g {
                    "gdesc["
                } else {
                    "desc["
                };
                let mut s = format!("{}{}]", prefix, bank.key_short());
                if let Some(a) = addr {
                    s.push('[');
                    s.push_str(&a.key_short());
                    s.push(']');
                }
                s
            }
            LNode::Tmem { addr } => format!("tmem[{}]", addr.key_short()),
            LNode::Attr { addr } => format!("a[{}]", addr.key_short()),
        }
    }

    /// Alias for `key_short`.
    pub fn key_long(&self) -> String {
        self.key_short()
    }

    /// Flatten leaf atoms (`Reg`, `IntImm`, `FloatImm`) in textual order.
    pub fn leaves<'a>(&'a self, out: &mut Vec<&'a LNode>) {
        match self {
            LNode::Reg { .. } | LNode::IntImm { .. } | LNode::FloatImm { .. } => out.push(self),
            LNode::Addr { subs, .. } => subs.iter().for_each(|s| s.leaves(out)),
            LNode::ConstMem { bank, addr, .. } => {
                bank.leaves(out);
                addr.leaves(out);
            }
            LNode::Desc { bank, addr, .. } => {
                bank.leaves(out);
                if let Some(a) = addr {
                    a.leaves(out);
                }
            }
            LNode::Tmem { addr } | LNode::Attr { addr } => addr.leaves(out),
        }
    }

    /// Leaf payload equality: ident and constant only, ignoring modifiers.
    pub fn leaf_eq(&self, other: &LNode) -> bool {
        match (self, other) {
            (
                LNode::Reg {
                    ident: a,
                    opaque_raw: raw_a,
                    ..
                },
                LNode::Reg {
                    ident: b,
                    opaque_raw: raw_b,
                    ..
                },
            ) => a == b && raw_a == raw_b,
            (LNode::IntImm { value: a, .. }, LNode::IntImm { value: b, .. }) => a == b,
            (LNode::FloatImm { text: a }, LNode::FloatImm { text: b }) => a == b,
            _ => false,
        }
    }

    /// Leaf modifier list (prefix sigils and trailing dot-modifiers).
    pub fn leaf_mods(&self) -> &[String] {
        static EMPTY: Vec<String> = Vec::new();
        match self {
            LNode::Reg { mods, .. } | LNode::IntImm { mods, .. } => mods,
            _ => &EMPTY,
        }
    }
}

/// A parsed SASS instruction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LInst {
    pub base_name: String,
    pub mods: Vec<String>,
    pub predicate: Option<String>,
    pub ops: Vec<LNode>,
}

impl LInst {
    /// Ordered positional-dtype subset of `mods` for conversion and MMA mnemonics.
    pub fn dtype_modifiers(&self) -> Vec<String> {
        self.mods
            .iter()
            .filter(|t| is_pos_dtype(&self.base_name, t))
            .cloned()
            .collect()
    }

    /// Number of positional-dtype head tokens.
    pub fn dtype_arity(&self) -> usize {
        self.mods
            .iter()
            .filter(|t| is_pos_dtype(&self.base_name, t))
            .count()
    }

    /// Variant-style key with `:tN` positional-dtype arity suffix when non-zero.
    pub fn get_key(&self) -> String {
        let mut key = self.ins_key();
        let arity = self.dtype_arity();
        if arity > 0 {
            key.push_str(&format!(":t{arity}"));
        }
        key
    }

    /// Short structural instruction key (`BASE_OP0_OP1...`): CuAssembler's `InsKey` scheme as nv_isa_solver's `get_key` extends it.
    pub fn ins_key(&self) -> String {
        let mut parts: Vec<String> = Vec::with_capacity(1 + self.ops.len());
        parts.push(self.base_name.clone());
        for op in &self.ops {
            parts.push(op.key_short());
        }
        parts.join("_")
    }

    pub fn flat(&self) -> Vec<&LNode> {
        let mut out = Vec::new();
        for op in &self.ops {
            op.leaves(&mut out);
        }
        out
    }
}
