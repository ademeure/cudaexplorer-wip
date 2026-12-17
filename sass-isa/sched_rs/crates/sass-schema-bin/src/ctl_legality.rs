//! Compiled control-code legality checker (`control-legality@1`).

use crate::when::{bit_field, field_value, parse_windows};
use ahash::{AHashMap, AHashSet};
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub type Bits512 = [u64; 8];

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ControlViolation {
    pub rule: String,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum SplitKey {
    Field(Vec<(u8, u8)>),
    Printed,
    Renders(Vec<u8>),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompiledSplit {
    pub key: SplitKey,
    pub joint: AHashMap<u64, usize>,
    pub no_wbar: AHashSet<u64>,
    pub no_rbar: AHashSet<u64>,
    pub no_wait: AHashSet<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct CompiledControlLegality {
    pub classes: Vec<Bits512>,
    pub class_of: AHashMap<String, usize>,
    pub default_class: Option<usize>,
    pub split: AHashMap<String, Vec<CompiledSplit>>,
    pub reuse_slots_mask: u8,
    pub absent_slot_needs_no_yield: bool,
    pub no_wbar: AHashSet<String>,
    pub no_rbar: AHashSet<String>,
    pub no_wait: AHashSet<String>,
    /// Variant key -> exempt bitmask (`0=JOINT,1=WBAR,2=RBAR,3=WAIT,4=ABS`).
    pub exempt: AHashMap<String, u8>,
}

const RULE_JOINT: u8 = 1 << 0;
const RULE_WBAR: u8 = 1 << 1;
const RULE_RBAR: u8 = 1 << 2;
const RULE_WAIT: u8 = 1 << 3;
const RULE_ABS: u8 = 1 << 4;

fn parse_bits512(s: &str) -> Result<Bits512, String> {
    if s.len() != 128 || !s.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!("invalid 512-bit hex mask {s:?}"));
    }
    let mut out = [0u64; 8];
    for (i, w) in out.iter_mut().enumerate() {
        let hi = 128 - 16 * i;
        *w = u64::from_str_radix(&s[hi - 16..hi], 16).map_err(|e| e.to_string())?;
    }
    Ok(out)
}

#[inline]
fn bit512_set(bits: &Bits512, idx: usize) -> bool {
    idx < 512 && ((bits[idx >> 6] >> (idx & 63)) & 1) != 0
}

#[inline]
pub fn joint_field(ic: u128) -> usize {
    (bit_field(ic, 105, 5) | (bit_field(ic, 122, 4) << 5)) as usize
}

impl CompiledControlLegality {
    /// Compile directly from `schema["control_legality"]` if present.
    pub fn from_schema(schema: &Value) -> Result<Option<Self>, String> {
        let Some(tbl) = schema.get("control_legality") else {
            return Ok(None);
        };
        let obj = tbl.as_object().ok_or("control_legality is not an object")?;
        if obj.get("format").and_then(|x| x.as_str()) != Some("control-legality@1") {
            return Err("unsupported control_legality format".into());
        }
        let mut c = Self::default();
        for x in obj
            .get("joint_classes")
            .and_then(|v| v.as_array())
            .ok_or("missing joint_classes")?
        {
            c.classes
                .push(parse_bits512(x.as_str().ok_or("joint class not string")?)?);
        }
        if c.classes.is_empty() {
            return Err("empty joint_classes".into());
        }
        let jd = obj
            .get("joint_default")
            .and_then(|v| v.as_u64())
            .ok_or("missing joint_default")? as usize;
        if jd >= c.classes.len() {
            return Err("joint_default out of range".into());
        }
        c.default_class = Some(jd);
        if let Some(jc) = obj.get("joint_class").and_then(|v| v.as_object()) {
            for (k, v) in jc {
                let idx = v.as_u64().ok_or("joint_class index not int")? as usize;
                if idx >= c.classes.len() {
                    return Err(format!("joint_class {k} out of range"));
                }
                c.class_of.insert(k.clone(), idx);
            }
        }
        c.reuse_slots_mask = obj
            .get("reuse_slots")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as u8;
        c.absent_slot_needs_no_yield = obj
            .get("absent_slot_needs_no_yield")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        for (dst, key) in [
            (&mut c.no_wbar, "no_write_barrier"),
            (&mut c.no_rbar, "no_read_barrier"),
            (&mut c.no_wait, "no_wait"),
        ] {
            if let Some(arr) = obj.get(key).and_then(|v| v.as_array()) {
                for item in arr {
                    if let Some(s) = item.as_str() {
                        dst.insert(s.to_string());
                    }
                }
            }
        }
        if let Some(ex) = obj.get("exempt").and_then(|v| v.as_object()) {
            for (vk, rules) in ex {
                let mut mask = 0u8;
                if let Some(arr) = rules.as_array() {
                    for r in arr {
                        match r.as_str() {
                            Some("JOINT") => mask |= RULE_JOINT,
                            Some("WBAR") => mask |= RULE_WBAR,
                            Some("RBAR") => mask |= RULE_RBAR,
                            Some("WAIT") => mask |= RULE_WAIT,
                            Some("ABS") => mask |= RULE_ABS,
                            _ => {}
                        }
                    }
                }
                c.exempt.insert(vk.clone(), mask);
            }
        }
        if let Some(sp) = obj.get("split").and_then(|v| v.as_object()) {
            for (vk, entries) in sp {
                let Some(arr) = entries.as_array() else { continue };
                let mut vec = Vec::with_capacity(arr.len());
                for e in arr {
                    let Some(eo) = e.as_object() else { continue };
                    let key = if let Some(f) = eo.get("field") {
                        SplitKey::Field(parse_windows(f))
                    } else if eo.get("printed").and_then(|x| x.as_bool()) == Some(true) {
                        SplitKey::Printed
                    } else if let Some(rs) = eo.get("renders").and_then(|x| x.as_array()) {
                        SplitKey::Renders(
                            rs.iter().filter_map(|x| x.as_u64().map(|u| u as u8)).collect(),
                        )
                    } else {
                        continue;
                    };
                    let mut joint = AHashMap::new();
                    if let Some(jm) = eo.get("joint").and_then(|x| x.as_object()) {
                        for (kv, ci) in jm {
                            if let (Ok(k), Some(idx)) = (kv.parse::<u64>(), ci.as_u64()) {
                                joint.insert(k, idx as usize);
                            }
                        }
                    }
                    let parse_set = |field: &str| -> AHashSet<u64> {
                        let mut s = AHashSet::new();
                        if let Some(a) = eo.get(field).and_then(|x| x.as_array()) {
                            for x in a {
                                if let Some(u) = x.as_u64() {
                                    s.insert(u);
                                }
                            }
                        }
                        s
                    };
                    vec.push(CompiledSplit {
                        key,
                        joint,
                        no_wbar: parse_set("no_write_barrier"),
                        no_rbar: parse_set("no_read_barrier"),
                        no_wait: parse_set("no_wait"),
                    });
                }
                c.split.insert(vk.clone(), vec);
            }
        }
        Ok(Some(c))
    }

    fn split_key_value(
        sk: &SplitKey,
        ic: u128,
        printed_reuse_mask: u8,
        rendered_ops_mask: u32,
    ) -> u64 {
        match sk {
            SplitKey::Field(wins) => field_value(wins, ic).0 as u64,
            SplitKey::Printed => printed_reuse_mask as u64,
            SplitKey::Renders(positions) => {
                let mut m = 0u64;
                for (bit, &pos) in positions.iter().enumerate() {
                    if pos < 32 && ((rendered_ops_mask >> pos) & 1) != 0 {
                        m |= 1u64 << bit;
                    }
                }
                m
            }
        }
    }

    /// Check whether `ic` has a legal control word for `variant_key`.
    pub fn check(
        &self,
        variant_key: &str,
        ic: u128,
        printed_reuse_mask: u8,
        declares_any_reuse: bool,
        rendered_ops_mask: u32,
    ) -> Option<ControlViolation> {
        let ex = self.exempt.get(variant_key).copied().unwrap_or(0);
        let splits = self.split.get(variant_key);

        if (ex & RULE_JOINT) == 0 {
            let mut cls = self.class_of.get(variant_key).copied().or(self.default_class);
            if let Some(sp_list) = splits {
                for sp in sp_list {
                    let kv = Self::split_key_value(&sp.key, ic, printed_reuse_mask, rendered_ops_mask);
                    if let Some(&c) = sp.joint.get(&kv) {
                        cls = Some(c);
                        break;
                    }
                }
            }
            if let Some(cidx) = cls {
                if let Some(bits) = self.classes.get(cidx) {
                    let j = joint_field(ic);
                    if bit512_set(bits, j) {
                        return Some(ControlViolation {
                            rule: "JOINT".into(),
                            detail: format!("joint field 0x{j:03x} refused for {variant_key}"),
                        });
                    }
                }
            }
        }

        let wb = bit_field(ic, 110, 3) as u8;
        if wb == 6 {
            return Some(ControlViolation {
                rule: "WBAR".into(),
                detail: format!("reserved write barrier SB6 refused for {variant_key}"),
            });
        }
        if (ex & RULE_WBAR) == 0 {
            if wb != 7 {
                let forbidden = self.no_wbar.contains(variant_key)
                    || splits.is_some_and(|list| {
                        list.iter().any(|sp| {
                            sp.no_wbar.contains(&Self::split_key_value(
                                &sp.key,
                                ic,
                                printed_reuse_mask,
                                rendered_ops_mask,
                            ))
                        })
                    });
                if forbidden {
                    return Some(ControlViolation {
                        rule: "WBAR".into(),
                        detail: format!("write barrier SB{wb} refused for {variant_key}"),
                    });
                }
            }
        }

        let rb = bit_field(ic, 113, 3) as u8;
        if rb == 6 {
            return Some(ControlViolation {
                rule: "RBAR".into(),
                detail: format!("reserved read barrier SB6 refused for {variant_key}"),
            });
        }
        if (ex & RULE_RBAR) == 0 {
            if rb != 7 {
                let forbidden = self.no_rbar.contains(variant_key)
                    || splits.is_some_and(|list| {
                        list.iter().any(|sp| {
                            sp.no_rbar.contains(&Self::split_key_value(
                                &sp.key,
                                ic,
                                printed_reuse_mask,
                                rendered_ops_mask,
                            ))
                        })
                    });
                if forbidden {
                    return Some(ControlViolation {
                        rule: "RBAR".into(),
                        detail: format!("read barrier SB{rb} refused for {variant_key}"),
                    });
                }
            }
        }

        if (ex & RULE_WAIT) == 0 {
            let wm = bit_field(ic, 116, 6) as u8;
            if wm != 0 {
                let forbidden = self.no_wait.contains(variant_key)
                    || splits.is_some_and(|list| {
                        list.iter().any(|sp| {
                            sp.no_wait.contains(&Self::split_key_value(
                                &sp.key,
                                ic,
                                printed_reuse_mask,
                                rendered_ops_mask,
                            ))
                        })
                    });
                if forbidden {
                    return Some(ControlViolation {
                        rule: "WAIT".into(),
                        detail: format!("wait mask 0x{wm:02x} refused for {variant_key}"),
                    });
                }
            }
        }

        if (ex & RULE_ABS) == 0
            && self.absent_slot_needs_no_yield
            && declares_any_reuse
            && bit_field(ic, 109, 1) != 0
        {
            let rm = (bit_field(ic, 122, 4) as u8) & self.reuse_slots_mask;
            if (rm & !printed_reuse_mask) != 0 {
                return Some(ControlViolation {
                    rule: "ABS".into(),
                    detail: format!(
                        "reuse bits 0x{:x} set on non-printed slot (printed 0x{:x}) for {variant_key}",
                        rm, printed_reuse_mask
                    ),
                });
            }
        }

        None
    }

    /// Return the bitmask of legal `(stall 0..15)` values for a fixed `yield_bit` (`0` or `1`)
    /// and given reuse mask `rm`, keeping non-stall/yield bits unchanged from `base_ic`.
    pub fn legal_stalls(
        &self,
        variant_key: &str,
        base_ic: u128,
        yield_bit: bool,
        reuse_mask: u8,
        printed_reuse_mask: u8,
        declares_any_reuse: bool,
        rendered_ops_mask: u32,
    ) -> u16 {
        let mut ok = 0u16;
        let ctrl_clear = ((1u128 << 5) - 1) << 105 | (0xFu128 << 122);
        let base = (base_ic & !ctrl_clear)
            | ((yield_bit as u128) << 109)
            | (((reuse_mask & 0xF) as u128) << 122);
        for s in 0..16u8 {
            let ic = base | ((s as u128) << 105);
            if self
                .check(
                    variant_key,
                    ic,
                    printed_reuse_mask,
                    declares_any_reuse,
                    rendered_ops_mask,
                )
                .is_none()
            {
                ok |= 1u16 << s;
            }
        }
        ok
    }
}

/// Table-independent encoding invariants enforced when `control_legality` is absent.
pub fn check_basic_invariants(
    variant_key: &str,
    ctrl: sass_ir::CtrlWord,
    is_depbar: bool,
) -> Option<ControlViolation> {
    if ctrl.stall > 15 {
        return Some(ControlViolation {
            rule: "JOINT".into(),
            detail: format!("stall {} > 15 on {variant_key}", ctrl.stall),
        });
    }
    if ctrl.write_bar == 6 {
        return Some(ControlViolation {
            rule: "WBAR".into(),
            detail: format!("invalid write_bar=6 on {variant_key}"),
        });
    }
    if ctrl.read_bar == 6 {
        return Some(ControlViolation {
            rule: "RBAR".into(),
            detail: format!("invalid read_bar=6 on {variant_key}"),
        });
    }
    if ctrl.yield_bit && (ctrl.stall == 0 || ctrl.stall >= 12) {
        return Some(ControlViolation {
            rule: "JOINT".into(),
            detail: format!("illegal yield=1 with stall={} on {variant_key}", ctrl.stall),
        });
    }
    if is_depbar && (ctrl.reuse_mask & 7) != 0 && (ctrl.yield_bit || ctrl.stall == 0) {
        return Some(ControlViolation {
            rule: "JOINT".into(),
            detail: format!(
                "DEPBAR reuse_mask={} illegal with yield={} stall={} on {variant_key}",
                ctrl.reuse_mask, ctrl.yield_bit, ctrl.stall
            ),
        });
    }
    if !is_depbar && !ctrl.yield_bit && ctrl.reuse_mask != 0 {
        return Some(ControlViolation {
            rule: "JOINT".into(),
            detail: format!(
                "reuse_mask={} requires yield=1 on {variant_key}",
                ctrl.reuse_mask
            ),
        });
    }
    None
}
