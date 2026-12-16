// Copyright (c) 2026 Aroun Demeure. Portions: Copyright (c) 2024 Kuter Dinel and Copyright (c) 2019-2022 cloudcores (MIT), see the end of parser/mod.rs.
//! Single-pass recursive-descent parser for SM75–SM120a SASS, a Rust rewrite that follows nv_isa_solver and CuAssembler.

pub mod ast;
pub mod bag;
pub mod lex;

#[cfg(test)]
mod tests;

pub use ast::{LInst, LNode, NodeKind};
pub use bag::TokenBag;
pub use lex::{parse_dec_imm, parse_indexed_token, parse_operand};

use lex::{parse_operand_cursor, Cursor};

/// Mnemonics whose target accepts space-separated `R imm` / `UR imm` operands (CuAssembler's `c_AddrFuncs`).
const ADDR_FUNCS: &[&str] = &[
    "BRA", "BRX", "BRXU", "CALL", "JMP", "JMX", "JMXU", "RET", "BSSY", "SSY", "CAL", "PRET",
    "PBK",
];

fn parse_predicate(cur: &mut Cursor<'_>) -> Option<Option<String>> {
    if !cur.eat(b'@') {
        return Some(None);
    }
    let neg = cur.eat(b'!');
    let up = cur.eat(b'U');
    if !cur.eat(b'P') {
        return None;
    }
    let idx: String = if cur.eat(b'T') {
        "7".to_string()
    } else {
        let mut digits = String::new();
        while let Some(c) = cur.peek() {
            if c.is_ascii_digit() {
                digits.push(c as char);
                cur.advance(1);
            } else {
                break;
            }
        }
        if digits.is_empty() {
            return None;
        }
        digits
    };
    // Predicate guard must be followed by whitespace or comment before the mnemonic.
    if cur.at_end() {
        return None;
    }
    let next = cur.peek()?;
    if !next.is_ascii_whitespace() && next != b'/' && next != b'(' {
        return None;
    }
    cur.skip_ws();
    let mut out = String::from("@");
    if neg {
        out.push('!');
    }
    if up {
        out.push('U');
    }
    out.push('P');
    out.push_str(&idx);
    Some(Some(out))
}

/// Parse one SM75–SM120a SASS instruction line. Returns `None` if malformed.
pub fn parse_instruction(line: &str) -> Option<LInst> {
    let line = lex::squeeze_spaces(line);
    let mut cur = Cursor::new(&line);
    cur.skip_ws();
    if cur.at_end() || cur.peek() == Some(b';') {
        return None;
    }

    let predicate = parse_predicate(&mut cur)?;
    if cur.at_end() {
        return None;
    }

    let base_name = cur.read_word().to_string();
    if base_name.is_empty() {
        return None;
    }
    let mut mods = Vec::new();
    while cur.eat(b'.') {
        let m = cur.read_word();
        mods.push(m.to_string());
    }
    // The head may touch its first operand: `squeeze_spaces` turns `BRA -0x20` into
    // `BRA-0x20` and `STG.E [R2], R0` into `STG.E[R2],R0`. Anything that is not an
    // operand start fails in `parse_operand_cursor`.

    let is_addr_fn = ADDR_FUNCS.contains(&base_name.as_str());
    let mut ops = Vec::with_capacity(4);
    loop {
        cur.skip_ws();
        if cur.at_end() {
            break;
        }
        if cur.eat(b';') {
            cur.skip_ws();
            if !cur.at_end() {
                return None;
            }
            break;
        }
        if cur.eat(b',') {
            continue;
        }
        let op = parse_operand_cursor(&mut cur)?;
        cur.skip_ws();
        let allow_space_imm = is_addr_fn
            && matches!(
                &op,
                LNode::Reg { reg_type, ident, .. }
                    if (reg_type == "R" || reg_type == "UR")
                        && !ident.is_empty()
                        && ident.bytes().all(|b| b.is_ascii_digit())
            )
            && cur.looks_like_hex_imm();
        ops.push(op);

        if cur.at_end() {
            break;
        }
        if cur.eat(b';') {
            cur.skip_ws();
            if !cur.at_end() {
                return None;
            }
            break;
        }
        if cur.eat(b',') {
            continue;
        }
        if allow_space_imm {
            continue;
        }
        return None;
    }

    Some(LInst {
        base_name,
        mods,
        predicate,
        ops,
    })
}

/// Compatibility entry point preserving the historical `parse_legacy` name.
pub fn parse_legacy(line: &str) -> Option<LInst> {
    parse_instruction(line)
}

// Provenance. This parser is a Rust rewrite, but it keeps conventions from two earlier projects:
// the 13 branch and call mnemonics in ADDR_FUNCS, the operand prefix names cNOT, cNEG, cABS and cINV
// (lex.rs), the register types including SBSET and gsb (lex.rs), the data type, LOP and RGBA modifier
// sets with the 25 mnemonics whose modifiers depend on position (ast.rs), and the instruction keys
// built from the base mnemonic and operand kinds (ast.rs ins_key and key_short). They come from
// nv_isa_solver's parser.py (https://github.com/kuterd/nv_isa_solver, MIT, Copyright (c) 2024 Kuter
// Dinel), which is based on CuAssembler's CuInsParser.py (https://github.com/cloudcores/CuAssembler,
// MIT, Copyright (c) 2019-2022 cloudcores). sass-isa/LICENSE keeps Kuter Dinel's notice, and
// licenses/CuAssembler.txt holds CuAssembler's.
