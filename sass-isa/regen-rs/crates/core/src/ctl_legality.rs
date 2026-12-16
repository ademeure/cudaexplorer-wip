//! Control-code legality: refuse a word whose control code (bits 105-127) names
//! something its operation cannot have, as nvdisasm does: yield with stall 0 or
//! 12-15, a write barrier without a register result, a read barrier on a control
//! op, reuse bits it cannot honour. Per-variant `route_when` missed most of these
//! (KI-SW2-sm_120a, KI-SW2-the target, FID-A on sm_90a/sm_103a).
//!
//! The data is the schema's `control_legality` table, produced from
//! nvdisasm-labelled grids by `tools/migrate/replay/decoder/`; without it the
//! rule is inert.
//!
//! ```json
//! "control_legality": {
//!   "format": "control-legality@1",
//!   "joint_classes": ["<128 hex digits>", ...],
//!   "joint_class": {"<vk>": 0, ...},
//!   "joint_default": 3,
//!   "split": {"<vk>": [{"field": [[78, 1]], "joint": {"1": 4}}],
//!             "<vk>": [{"printed": true, "joint": {"0": 5}}],
//!             "<vk>": [{"renders": 0, "no_write_barrier": [0]},
//!                      {"renders": 1, "no_read_barrier": [0]}]},
//!   "reuse_slots": 7,
//!   "absent_slot_needs_no_yield": true,
//!   "no_write_barrier": ["AST_0322", ...],
//!   "no_read_barrier": ["BMOV_1D56", ...],
//!   "no_wait": ["WARPGROUP_09C5", ...],
//!   "exempt": {"<vk>": ["ABS"]},
//!   "source": {...}
//! }
//! ```
//!
//! Fields: stall `[105,4]`, yield `[109,1]`, write barrier `[110,3]`, read
//! barrier `[113,3]`, reuse `[122,4]` (122 = slot A ... 125 = slot D). Rules, by
//! the tag a verdict names:
//! - `JOINT`: `j = [105,5] | [122,4] << 5` is refused when bit `j` of the
//!   variant's class (`joint_classes[joint_class or joint_default]`, 512 bits in
//!   hex) is set. Classes are the yield-reusable slot sets plus the universal
//!   refusals.
//! - `split` refines a variant by a key its witnesses disagree on: a payload
//!   `field` (LSB-first windows), the `printed` reuse-slot mask, or which of the
//!   `renders` operand positions render (bit i for the i-th; sm_90a F2FP_083E has
//!   no `reuse_bit`, so `"renders": [1, 4]`). The first entry whose `joint` lists
//!   the key value gives the class; `no_write_barrier`/`no_read_barrier`/`no_wait`
//!   entries refuse like the variant-wide lists, each rule on its own key (CCTL's
//!   write barrier follows its predicate destination, its read barrier its
//!   address). A missing `renders` position refuses (MALFORMED).
//! - `WBAR` / `RBAR`: listed variant and barrier field not 7.
//! - `WAIT`: listed variant and wait mask `[116,6]` not 0.
//! - `ABS`: yield 1 and a `reuse_slots` bit set whose operand the routed form does
//!   not print, on a variant declaring some `reuse_bit` (the target F2FP_1E3E Ra).
//! - `exempt` switches a rule off for one variant.
//!
//! A veto on the routed winner, not a candidacy filter: nvdisasm refuses the
//! word, so no sibling may catch it. `Resolver::find` and `decoder::find_variant`
//! both apply it. An unreadable table refuses every word (MALFORMED).
use crate::decoder::{bit_field, operand_renders};
use ahash::{AHashMap, AHashSet};
use serde_json::Value;

/// The schema's top-level key.
pub const KEY: &str = "control_legality";
/// The one format this engine reads.
pub const FORMAT: &str = "control-legality@1";

/// Rule tags, in evaluation order (cheapest first).
pub const RULES: [&str; 5] = ["JOINT", "WBAR", "RBAR", "WAIT", "ABS"];

/// Keys every table carries (`joint_class`, `split`, `exempt`, `source` are optional).
pub const REQUIRED: [&str; 8] = [
    "format",
    "joint_classes",
    "joint_default",
    "reuse_slots",
    "absent_slot_needs_no_yield",
    "no_write_barrier",
    "no_read_barrier",
    "no_wait",
];

/// A 512-bit refused set over the joint field.
type Bits512 = [u64; 8];

#[derive(Debug, Clone, Default)]
pub struct ControlLegality {
    classes: Vec<Bits512>,
    class_of: AHashMap<String, usize>,
    default: Option<usize>,
    split: AHashMap<String, Vec<Split>>,
    slots: u8,
    absent: bool,
    no_wbar: AHashSet<String>,
    no_rbar: AHashSet<String>,
    no_wait: AHashSet<String>,
    exempt: AHashMap<String, u8>,
    malformed: Option<String>,
}

/// What a split is keyed by.
#[derive(Debug, Clone)]
enum SplitKey {
    /// Payload windows, LSB first.
    Field(Vec<(u32, u32)>),
    /// The printed reuse-slot mask (`slots_of`).
    Printed,
    /// Bit i set when the operand at the i-th listed position renders.
    Renders(Vec<usize>),
}

/// One keyed refinement of a variant's rules (an entry of `split`).
#[derive(Debug, Clone)]
struct Split {
    key: SplitKey,
    joint: AHashMap<u64, usize>,
    no_wbar: AHashSet<u64>,
    no_rbar: AHashSet<u64>,
    no_wait: AHashSet<u64>,
}

fn rule_bit(tag: &str) -> Option<u8> {
    RULES.iter().position(|r| *r == tag).map(|i| 1u8 << i)
}

/// Parse a 512-bit number written as exactly 128 hex digits.
fn parse_bits512(s: &str) -> Result<Bits512, String> {
    if s.len() != 128 || !s.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!("joint class {:?} is not 128 hex digits", s));
    }
    let mut out = [0u64; 8];
    for (i, w) in out.iter_mut().enumerate() {
        // Word i holds bits 64*i..64*i+63; the text is most significant first.
        let hi = 128 - 16 * i;
        *w = u64::from_str_radix(&s[hi - 16..hi], 16).map_err(|e| e.to_string())?;
    }
    Ok(out)
}

/// The joint field value of `ic`: `[105,5] | [122,4] << 5`.
pub fn joint(ic: u128) -> usize {
    (bit_field(ic, 105, 5) | (bit_field(ic, 122, 4) << 5)) as usize
}

impl ControlLegality {
    /// `None` without a table (inert); an unreadable table is `Some` and refuses all.
    pub fn from_schema(schema: &Value) -> Option<Self> {
        let t = schema.get(KEY)?;
        Some(Self::parse(t).unwrap_or_else(|e| ControlLegality {
            malformed: Some(e),
            ..Default::default()
        }))
    }

    /// Why the table is refused, when it is.
    pub fn malformed(&self) -> Option<&str> {
        self.malformed.as_deref()
    }

    fn parse(t: &Value) -> Result<Self, String> {
        let o = t.as_object().ok_or("not an object")?;
        match o.get("format").and_then(|x| x.as_str()) {
            Some(FORMAT) => {}
            other => return Err(format!("format {:?}, this engine reads {}", other, FORMAT)),
        }
        let known = [
            "format",
            "joint_classes",
            "joint_class",
            "joint_default",
            "split",
            "reuse_slots",
            "absent_slot_needs_no_yield",
            "no_write_barrier",
            "no_read_barrier",
            "no_wait",
            "exempt",
            "source",
        ];
        if let Some(k) = o.keys().find(|k| !known.contains(&k.as_str())) {
            return Err(format!("unknown key {:?}", k));
        }
        // A missing rule's data would silently switch the rule off.
        for k in REQUIRED {
            if !o.contains_key(k) {
                return Err(format!("missing key {:?}", k));
            }
        }
        let mut c = ControlLegality::default();
        if let Some(a) = o.get("joint_classes") {
            for x in a.as_array().ok_or("joint_classes: not a list")? {
                c.classes.push(parse_bits512(x.as_str().ok_or("joint_classes: an entry is not a string")?)?);
            }
        }
        if c.classes.is_empty() {
            return Err("joint_classes: empty".into());
        }
        let index = |x: &Value, what: &str| -> Result<usize, String> {
            x.as_u64()
                .map(|v| v as usize)
                .filter(|v| *v < c.classes.len())
                .ok_or_else(|| format!("{}: {} names no joint class", what, x))
        };
        if let Some(m) = o.get("joint_class") {
            let mut class_of = AHashMap::new();
            for (vk, i) in m.as_object().ok_or("joint_class: not an object")? {
                class_of.insert(vk.clone(), index(i, "joint_class")?);
            }
            c.class_of = class_of;
        }
        if let Some(x) = o.get("joint_default") {
            c.default = Some(index(x, "joint_default")?);
        }
        if let Some(m) = o.get("split") {
            for (vk, list) in m.as_object().ok_or("split: not an object")? {
                let list = list
                    .as_array()
                    .filter(|a| !a.is_empty())
                    .ok_or_else(|| format!("split {}: not a non-empty list", vk))?;
                let mut out = Vec::new();
                for sp in list {
                    out.push(Self::parse_split(sp, c.classes.len()).map_err(|e| format!("split {}: {}", vk, e))?);
                }
                c.split.insert(vk.clone(), out);
            }
        }
        if let Some(x) = o.get("reuse_slots") {
            c.slots = x
                .as_u64()
                .filter(|v| *v < 16)
                .ok_or("reuse_slots: not an integer below 16")? as u8;
        }
        c.absent = o
            .get("absent_slot_needs_no_yield")
            .and_then(|x| x.as_bool())
            .ok_or("absent_slot_needs_no_yield: not a bool")?;
        let names = |k: &str| -> Result<AHashSet<String>, String> {
            let mut s = AHashSet::new();
            if let Some(a) = o.get(k) {
                for x in a.as_array().ok_or_else(|| format!("{}: not a list", k))? {
                    s.insert(x.as_str().ok_or_else(|| format!("{}: {} is not a name", k, x))?.to_string());
                }
            }
            Ok(s)
        };
        c.no_wbar = names("no_write_barrier")?;
        c.no_rbar = names("no_read_barrier")?;
        c.no_wait = names("no_wait")?;
        if let Some(e) = o.get("exempt") {
            for (vk, tags) in e.as_object().ok_or("exempt: not an object")? {
                let mut m = 0u8;
                for tg in tags.as_array().ok_or("exempt: a value is not a list")? {
                    let s = tg.as_str().ok_or("exempt: a tag is not a string")?;
                    m |= rule_bit(s).ok_or_else(|| format!("exempt: unknown rule {:?}", s))?;
                }
                c.exempt.insert(vk.clone(), m);
            }
        }
        Ok(c)
    }

    fn parse_split(sp: &Value, nclasses: usize) -> Result<Split, String> {
        let o = sp.as_object().ok_or("not an object")?;
        let known = ["field", "printed", "renders", "joint", "no_write_barrier", "no_read_barrier", "no_wait"];
        if let Some(k) = o.keys().find(|k| !known.contains(&k.as_str())) {
            return Err(format!("unknown key {:?}", k));
        }
        let key = match (o.get("field"), o.get("printed"), o.get("renders")) {
            (Some(f), None, None) => {
                let mut w = Vec::new();
                let mut width = 0u32;
                for x in f.as_array().ok_or("field: not a list")? {
                    let p = x.as_array().filter(|p| p.len() == 2).ok_or("field: a window is not [start, width]")?;
                    let (s, n) = (p[0].as_u64().unwrap_or(u64::MAX), p[1].as_u64().unwrap_or(0));
                    if n == 0 || s.checked_add(n).map_or(true, |e| e > 128) {
                        return Err(format!("field: window {} is outside the word", x));
                    }
                    width += n as u32;
                    w.push((s as u32, n as u32));
                }
                if w.is_empty() || width > 32 {
                    return Err("field: no window, or wider than 32 bits".into());
                }
                SplitKey::Field(w)
            }
            (None, Some(Value::Bool(true)), None) => SplitKey::Printed,
            (None, None, Some(r)) => {
                let pos: Option<Vec<usize>> = match r {
                    Value::Array(a) if !a.is_empty() && a.len() <= 8 => {
                        a.iter().map(|x| x.as_u64().map(|v| v as usize)).collect()
                    }
                    Value::Array(_) => None,
                    x => x.as_u64().map(|v| vec![v as usize]),
                };
                SplitKey::Renders(pos.ok_or("renders: not an operand position or a list of 1-8 of them")?)
            }
            _ => return Err("exactly one of field, printed: true or renders".into()),
        };
        if !["joint", "no_write_barrier", "no_read_barrier", "no_wait"].iter().any(|k| o.contains_key(*k)) {
            return Err("an entry refines nothing".into());
        }
        let mut joint = AHashMap::new();
        if let Some(j) = o.get("joint") {
            for (k, i) in j.as_object().ok_or("joint: not an object")? {
                let key: u64 = k.parse().map_err(|_| format!("joint: key {:?} is not a number", k))?;
                let i = i.as_u64().map(|v| v as usize).filter(|v| *v < nclasses);
                joint.insert(key, i.ok_or_else(|| format!("joint: {} names no joint class", k))?);
            }
        }
        let values = |k: &str| -> Result<AHashSet<u64>, String> {
            let mut out = AHashSet::new();
            if let Some(a) = o.get(k) {
                for x in a.as_array().ok_or_else(|| format!("{}: not a list", k))? {
                    out.insert(x.as_u64().ok_or_else(|| format!("{}: {} is not a key value", k, x))?);
                }
            }
            Ok(out)
        };
        Ok(Split {
            key,
            joint,
            no_wbar: values("no_write_barrier")?,
            no_rbar: values("no_read_barrier")?,
            no_wait: values("no_wait")?,
        })
    }

    /// A split's key value on `ic`; `None` when it names an operand `v` lacks.
    fn split_key(sp: &Split, v: &Value, ic: u128) -> Option<u64> {
        match &sp.key {
            SplitKey::Field(w) => {
                let (mut val, mut sh) = (0u64, 0u32);
                for &(s, n) in w {
                    val |= (bit_field(ic, s, n) as u64) << sh;
                    sh += n;
                }
                Some(val)
            }
            SplitKey::Printed => Some(Self::slots_of(v, ic).1 as u64),
            SplitKey::Renders(pos) => {
                let ops = v.get("operands").and_then(|x| x.as_array())?;
                let mut val = 0u64;
                for (i, p) in pos.iter().enumerate() {
                    val |= (operand_renders(v, ic, ops.get(*p)?) as u64) << i;
                }
                Some(val)
            }
        }
    }

    /// `(declared, printed)` reuse slots of `v` on `ic`: bit k when an operand
    /// carries reuse bit 122 + k, and when it also renders (`operand_renders`). The
    /// bit comes from `reuse_bit` or a `flags` entry named `reuse` (sm_103a
    /// `SHF_0219` Rb).
    pub fn slots_of(v: &Value, ic: u128) -> (u8, u8) {
        let (mut declared, mut printed) = (0u8, 0u8);
        let ops = match v.get("operands").and_then(|x| x.as_array()) {
            Some(a) => a,
            None => return (0, 0),
        };
        for o in ops {
            let mut bit = 0u8;
            if let Some(b) = o.get("reuse_bit").and_then(|x| x.as_u64()).filter(|b| (122..126).contains(b)) {
                bit |= 1 << (b - 122);
            }
            for f in o.get("flags").and_then(|x| x.as_array()).map(|a| a.as_slice()).unwrap_or(&[]) {
                if f.get("name").and_then(|x| x.as_str()) == Some("reuse") {
                    if let Some(b) = f.get("bit").and_then(|x| x.as_u64()).filter(|b| (122..126).contains(b)) {
                        bit |= 1 << (b - 122);
                    }
                }
            }
            if bit == 0 {
                continue;
            }
            declared |= bit;
            if o.get("constant_text").is_some() || o.get("bundle").and_then(|x| x.as_bool()) == Some(true) {
                continue;
            }
            if operand_renders(v, ic, o) {
                printed |= bit;
            }
        }
        (declared, printed)
    }

    /// `None` when legal for `vk`, else the first refusing rule's tag.
    pub fn check(&self, vk: &str, v: &Value, ic: u128) -> Option<&'static str> {
        if self.malformed.is_some() {
            return Some("MALFORMED");
        }
        let ex = self.exempt.get(vk).copied().unwrap_or(0);
        let on = |tag: &str| rule_bit(tag).map_or(false, |b| ex & b == 0);
        // Each entry's key value, computed once.
        let mut keyed: Vec<(&Split, u64)> = Vec::new();
        if let Some(list) = self.split.get(vk) {
            for sp in list {
                match Self::split_key(sp, v, ic) {
                    Some(k) => keyed.push((sp, k)),
                    None => return Some("MALFORMED"),
                }
            }
        }
        let class = keyed
            .iter()
            .find_map(|(sp, k)| sp.joint.get(k).copied())
            .or_else(|| self.class_of.get(vk).copied())
            .or(self.default);
        if let Some(i) = class {
            let j = joint(ic);
            if self.classes[i][j >> 6] >> (j & 63) & 1 != 0 && on("JOINT") {
                return Some("JOINT");
            }
        }
        let no_wbar = self.no_wbar.contains(vk) || keyed.iter().any(|(sp, k)| sp.no_wbar.contains(k));
        if bit_field(ic, 110, 3) != 7 && no_wbar && on("WBAR") {
            return Some("WBAR");
        }
        let no_rbar = self.no_rbar.contains(vk) || keyed.iter().any(|(sp, k)| sp.no_rbar.contains(k));
        if bit_field(ic, 113, 3) != 7 && no_rbar && on("RBAR") {
            return Some("RBAR");
        }
        let no_wait = self.no_wait.contains(vk) || keyed.iter().any(|(sp, k)| sp.no_wait.contains(k));
        if bit_field(ic, 116, 6) != 0 && no_wait && on("WAIT") {
            return Some("WAIT");
        }
        let reuse = bit_field(ic, 122, 4) as u8;
        if self.absent && bit_field(ic, 109, 1) != 0 && reuse & self.slots != 0 && on("ABS") {
            let (declared, printed) = Self::slots_of(v, ic);
            if declared != 0 && reuse & self.slots & !printed != 0 {
                return Some("ABS");
            }
        }
        None
    }
}

/// `check` that parses the table per call: diagnostics and single decodes only.
pub fn check_in_schema(schema: &Value, vk: &str, v: &Value, ic: u128) -> Option<&'static str> {
    ControlLegality::from_schema(schema).and_then(|c| c.check(vk, v, ic))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn word(sy: u128, reuse: u128, wbar: u128, rbar: u128) -> u128 {
        (sy << 105) | (wbar << 110) | (rbar << 113) | (reuse << 122)
    }

    /// The refused set of a class as the hex a table carries.
    fn hex(refused: impl Fn(usize) -> bool) -> String {
        let mut n = [0u64; 8];
        for j in 0..512 {
            if refused(j) {
                n[j >> 6] |= 1 << (j & 63);
            }
        }
        n.iter().rev().map(|w| format!("{:016x}", w)).collect()
    }

    /// the target's three-source ALU class: every slot reuses with yield, B+C needs yield.
    fn fma_class(j: usize) -> bool {
        let (sy, r) = (j & 31, j >> 5);
        let (y, s, slots) = (sy >> 4, sy & 15, r & 7);
        (y == 1 && (s == 0 || s >= 12)) || (y == 0 && s == 0 && slots != 0) || (y == 0 && slots & 6 == 6)
    }

    fn table() -> Value {
        json!({"control_legality": {
            "format": FORMAT,
            "joint_classes": [hex(fma_class), hex(|j| j & 31 == 16)],
            "joint_class": {"FMA": 0},
            "joint_default": 1,
            "reuse_slots": 7,
            "absent_slot_needs_no_yield": true,
            "no_write_barrier": ["ST"],
            "no_read_barrier": ["BRA"],
            "no_wait": ["DEPBAR"],
            "exempt": {"ODD": ["JOINT"]}
        }})
    }

    // Slot A (122) always printed, C (124) only with payload bit 0.
    fn variant() -> Value {
        json!({"operands": [
            {"kind": "R", "bits": [[16, 8]]},
            {"kind": "R", "bits": [[24, 8]], "reuse_bit": 122},
            {"kind": "R", "bits": [[32, 8]], "reuse_bit": 124,
             "emit_when": [{"field": [[0, 1]], "equals": 1}]}
        ]})
    }

    #[test]
    fn no_table_is_inert() {
        assert!(ControlLegality::from_schema(&json!({"variants": {}})).is_none());
    }

    #[test]
    fn the_hex_is_the_joint_bitmap() {
        let b = parse_bits512(&hex(|j| j == 0 || j == 17 || j == 511)).unwrap();
        assert_eq!(b[0], 1 | (1 << 17));
        assert_eq!(b[7], 1 << 63);
        assert_eq!(joint(word(17, 3, 7, 7)), 17 | (3 << 5));
    }

    #[test]
    fn each_rule_fires_and_its_legal_neighbour_passes() {
        let c = ControlLegality::from_schema(&table()).unwrap();
        let v = variant();
        let fma = json!({"operands": []});
        // JOINT: yield with stall 0/12, stall 0 with a slot, B+C without yield refused.
        assert_eq!(c.check("FMA", &fma, word(1, 0, 7, 7)), None);
        assert_eq!(c.check("FMA", &fma, word(16, 0, 7, 7)), Some("JOINT"));
        assert_eq!(c.check("FMA", &fma, word(28, 0, 7, 7)), Some("JOINT"));
        assert_eq!(c.check("FMA", &fma, word(0, 1, 7, 7)), Some("JOINT"));
        assert_eq!(c.check("FMA", &fma, word(0, 8, 7, 7)), None, "slot D alone is not a slot");
        assert_eq!(c.check("FMA", &fma, word(1, 6, 7, 7)), Some("JOINT"));
        assert_eq!(c.check("FMA", &fma, word(17, 6, 7, 7)), None);
        // No class entry: the default class.
        assert_eq!(c.check("X", &v, word(16, 0, 7, 7)), Some("JOINT"));
        assert_eq!(c.check("X", &v, word(28, 0, 7, 7)), None);
        // ABS: C printed only with payload bit 0; B never.
        assert_eq!(c.check("X", &v, word(17, 4, 7, 7)), Some("ABS"));
        assert_eq!(c.check("X", &v, word(17, 4, 7, 7) | 1), None);
        assert_eq!(c.check("X", &v, word(1, 4, 7, 7)), None, "yield 0: an absent slot is legal");
        assert_eq!(c.check("X", &v, word(17, 2, 7, 7)), Some("ABS"));
        assert_eq!(c.check("X", &v, word(17, 1, 7, 7)), None);
        // No declared reuse slot: ABS ignores reuse bits.
        assert_eq!(c.check("X", &json!({"operands": []}), word(17, 7, 7, 7)), None);
        // Barriers only on listed variants.
        assert_eq!(c.check("ST", &v, word(1, 0, 0, 7)), Some("WBAR"));
        assert_eq!(c.check("ST", &v, word(1, 0, 7, 0)), None);
        assert_eq!(c.check("BRA", &v, word(1, 0, 7, 3)), Some("RBAR"));
        assert_eq!(c.check("X", &v, word(1, 0, 0, 0)), None);
        // Wait mask only on listed variants.
        assert_eq!(c.check("DEPBAR", &v, word(1, 0, 7, 7) | (1 << 118)), Some("WAIT"));
        assert_eq!(c.check("DEPBAR", &v, word(1, 0, 7, 7)), None);
        assert_eq!(c.check("X", &v, word(1, 0, 7, 7) | (63 << 116)), None);
        // exempt: ODD keeps its JOINT words; other rules apply.
        assert_eq!(c.check("ODD", &v, word(16, 0, 7, 7)), None);
        assert_eq!(c.check("ODD", &v, word(17, 2, 7, 7)), Some("ABS"));
    }

    #[test]
    fn a_table_missing_a_rule_is_malformed() {
        for k in REQUIRED {
            let mut t = table();
            t[KEY].as_object_mut().unwrap().remove(k);
            let c = ControlLegality::from_schema(&t).unwrap();
            assert!(c.malformed().is_some(), "{k}");
            assert_eq!(c.check("FMA", &json!({}), word(1, 0, 7, 7)), Some("MALFORMED"), "{k}");
        }
        // Optional keys may go.
        let mut t = table();
        for k in ["joint_class", "exempt"] {
            t[KEY].as_object_mut().unwrap().remove(k);
        }
        assert!(ControlLegality::from_schema(&t).unwrap().malformed().is_none());
    }

    #[test]
    fn a_malformed_table_refuses_every_word() {
        // Each case changes one key, and the error names it.
        for (key, val, why) in [
            ("format", json!("control-legality@2"), "format"),
            ("joint_classes", json!(["00"]), "128 hex"),
            ("joint_classes", json!([]), "joint_classes"),
            ("joint_class", json!({"X": 2}), "joint_class"),
            ("joint_default", json!(9), "joint_default"),
            ("reuse_slots", json!(16), "reuse_slots"),
            ("absent_slot_needs_no_yield", json!(1), "absent_slot_needs_no_yield"),
            ("no_write_barrier", json!([1]), "no_write_barrier"),
            ("no_wait", json!("X"), "no_wait"),
            ("exempt", json!({"X": ["NOPE"]}), "exempt"),
            ("surprise", json!(true), "surprise"),
            ("split", json!({"X": [{"field": [[78, 1]], "joint": {"1": 2}}]}), "split X: joint"),
            ("split", json!({"X": [{"field": [[78, 1]], "printed": true, "joint": {}}]}), "exactly one"),
            ("split", json!({"X": [{"printed": true, "renders": 0, "joint": {}}]}), "exactly one"),
            ("split", json!({"X": [{"renders": -1, "joint": {}}]}), "renders: not an operand position"),
            ("split", json!({"X": [{"renders": [], "joint": {}}]}), "renders: not an operand position"),
            ("split", json!({"X": [{"renders": [0, "1"], "joint": {}}]}), "renders: not an operand position"),
            ("split", json!({"X": [{"field": [[127, 2]], "joint": {}}]}), "outside"),
            ("split", json!({"X": [{"field": [[u64::MAX, 2]], "joint": {}}]}), "outside"),
            ("split", json!({"X": [{"field": [], "joint": {}}]}), "no window"),
            ("split", json!({"X": [{"printed": true, "joint": {"one": 0}}]}), "not a number"),
            ("split", json!({"X": [{"printed": true, "joint": {}, "extra": 1}]}), "extra"),
            ("split", json!({"X": [{"printed": false, "joint": {}}]}), "exactly one"),
            ("split", json!({"X": [{"printed": true}]}), "refines nothing"),
            ("split", json!({"X": [{"printed": true, "joint": []}]}), "joint: not an object"),
            ("split", json!({"X": [{"printed": true, "no_write_barrier": ["0"]}]}), "not a key value"),
            ("split", json!({"X": [{"printed": true, "no_read_barrier": 0}]}), "no_read_barrier: not a list"),
            ("split", json!({"X": []}), "not a non-empty list"),
            ("split", json!({"X": {"printed": true, "joint": {}}}), "not a non-empty list"),
        ] {
            let mut t = table();
            t[KEY][key] = val;
            let c = ControlLegality::from_schema(&t).unwrap();
            let m = c.malformed().unwrap_or_else(|| panic!("{key} not refused"));
            assert!(m.contains(why), "{key}: {m}");
            assert_eq!(c.check("X", &variant(), word(1, 0, 7, 7)), Some("MALFORMED"));
        }
        let c = ControlLegality::from_schema(&json!({ KEY: [1, 2] })).unwrap();
        assert_eq!(c.check("X", &variant(), word(1, 0, 7, 7)), Some("MALFORMED"));
    }

    #[test]
    fn a_split_picks_the_class_by_its_key() {
        // Class 1 = class 0 plus yield with reuse A.
        let yield_a = |j: usize| (j >> 4) & 1 == 1 && (j >> 5) & 1 == 1;
        let t = json!({"control_legality": {
            "format": FORMAT,
            "joint_classes": [hex(fma_class), hex(|j| fma_class(j) || yield_a(j)), hex(|_| false)],
            "joint_class": {"HADD": 0, "F2FP": 0},
            "joint_default": 2,
            "reuse_slots": 7,
            "absent_slot_needs_no_yield": false,
            "no_write_barrier": [],
            "no_read_barrier": [],
            "no_wait": [],
            "split": {"HADD": [{"field": [[78, 1], [85, 1]], "joint": {"1": 1}}],
                      "F2FP": [{"printed": true, "joint": {"0": 1}}],
                      "OUT": [{"field": [[78, 2]], "no_write_barrier": [0], "no_read_barrier": [3]}],
                      "CCTL": [{"renders": 1, "no_write_barrier": [0]}, {"renders": 0, "no_read_barrier": [0]}],
                      "WG": [{"field": [[84, 1]], "no_wait": [1]}],
                      "TWO": [{"field": [[84, 1]], "joint": {"1": 1}}, {"field": [[85, 1]], "joint": {"1": 0}}],
                      "PAIR": [{"renders": [0, 1], "no_write_barrier": [2]}],
                      "BAD": [{"renders": 5, "joint": {}}]}
        }});
        let c = ControlLegality::from_schema(&t).unwrap();
        assert!(c.malformed().is_none());
        let none = json!({"operands": []});
        let (f32_, bf16) = (1u128 << 78, 1u128 << 85);
        assert_eq!(c.check("HADD", &none, word(17, 1, 7, 7)), None);
        assert_eq!(c.check("HADD", &none, word(17, 1, 7, 7) | f32_), Some("JOINT"), "key 1 takes class 1");
        assert_eq!(c.check("HADD", &none, word(17, 1, 7, 7) | bf16), None, "key 2 is unlisted: own class");
        assert_eq!(c.check("HADD", &none, word(17, 2, 7, 7) | f32_), None);
        // printed key: Ra printed only with payload bit 0; ABS off.
        let f2fp = json!({"operands": [
            {"kind": "R", "bits": [[16, 8]]},
            {"kind": "R", "bits": [[24, 8]], "reuse_bit": 122,
             "emit_when": [{"field": [[0, 1]], "equals": 1}]}
        ]});
        assert_eq!(c.check("F2FP", &f2fp, word(17, 1, 7, 7)), Some("JOINT"), "nothing printed: class 1");
        assert_eq!(c.check("F2FP", &f2fp, word(17, 1, 7, 7) | 1), None, "Ra printed: key 1 unlisted");
        // No split: the key is never consulted.
        assert_eq!(c.check("OTHER", &f2fp, word(17, 1, 7, 7)), None);
        // Barrier lists by key: FINAL (0) takes no write barrier, EMIT (1) does.
        let (emit, cut) = (1u128 << 78, 3u128 << 78);
        assert_eq!(c.check("OUT", &none, word(1, 0, 0, 7)), Some("WBAR"));
        assert_eq!(c.check("OUT", &none, word(1, 0, 0, 7) | emit), None);
        assert_eq!(c.check("OUT", &none, word(1, 0, 7, 2) | cut), Some("RBAR"));
        assert_eq!(c.check("OUT", &none, word(1, 0, 7, 2)), None);
        // renders: CCTL's predicate destination (operand 1) needs bit 87; the read
        // barrier follows the address, operand 0 (absent with bit 88).
        let cctl = json!({"operands": [
            {"kind": "R", "bits": [[24, 8]], "emit_when": [{"bit": 88, "bit_equals": 0}]},
            {"kind": "P", "bits": [[81, 3]], "emit_when": [{"bit": 87, "bit_equals": 1}]}
        ]});
        assert_eq!(c.check("CCTL", &cctl, word(1, 0, 2, 7)), Some("WBAR"), "no destination: no write barrier");
        assert_eq!(c.check("CCTL", &cctl, word(1, 0, 2, 7) | (1 << 87)), None);
        assert_eq!(c.check("CCTL", &cctl, word(1, 0, 7, 7)), None);
        assert_eq!(c.check("CCTL", &cctl, word(1, 0, 7, 3) | (1 << 88)), Some("RBAR"), "no address: no read barrier");
        assert_eq!(c.check("CCTL", &cctl, word(1, 0, 7, 3)), None);
        // The first entry listing the key value gives the class.
        let tw = word(17, 1, 7, 7);
        assert_eq!(c.check("TWO", &none, tw | (1 << 84) | (1 << 85)), Some("JOINT"), "entry 1: class 1");
        assert_eq!(c.check("TWO", &none, tw | (1 << 85)), None, "entry 2: class 0");
        assert_eq!(c.check("TWO", &none, tw), None, "no entry: the default");
        // no_wait by key value.
        assert_eq!(c.check("WG", &none, word(1, 0, 7, 7) | (1 << 84) | (1 << 116)), Some("WAIT"));
        assert_eq!(c.check("WG", &none, word(1, 0, 7, 7) | (1 << 116)), None);
        // Two operands: bit 0 = operand 0, bit 1 = operand 1.
        assert_eq!(c.check("PAIR", &cctl, word(1, 0, 2, 7) | (1 << 87) | (1 << 88)), Some("WBAR"), "key 0b10");
        assert_eq!(c.check("PAIR", &cctl, word(1, 0, 2, 7) | (1 << 87)), None, "key 0b11");
        assert_eq!(c.check("PAIR", &cctl, word(1, 0, 2, 7)), None, "key 0b01");
        // A missing renders position refuses.
        assert_eq!(c.check("BAD", &cctl, word(1, 0, 7, 7)), Some("MALFORMED"));
    }

    #[test]
    fn slots_follow_operand_presence() {
        let v = variant();
        assert_eq!(ControlLegality::slots_of(&v, 0), (0b101, 0b001));
        assert_eq!(ControlLegality::slots_of(&v, 1), (0b101, 0b101));
        // A `reuse` flag names a slot like reuse_bit; other names or bits outside
        // 122-125 do not.
        let shf = json!({"operands": [
            {"kind": "R", "bits": [[24, 8]], "reuse_bit": 122},
            {"kind": "R", "bits": [[32, 8]], "flags": [{"bit": 123, "name": "reuse"}]},
            {"kind": "R", "bits": [[64, 8]], "flags": [{"bit": 124, "name": "SIGN"}, {"bit": 50, "name": "reuse"}]}
        ]});
        assert_eq!(ControlLegality::slots_of(&shf, 0), (0b011, 0b011));
    }
}
