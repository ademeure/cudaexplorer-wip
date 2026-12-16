// Copyright (c) 2026 Aroun Demeure
use super::*;

#[test]
fn parses_sm75_to_sm120a_instruction_forms() {
    let inst = parse_instruction("@!P3 LDG.E.128.STRONG.GPU R4, [R2.64+0x10] ;").unwrap();
    assert_eq!(inst.predicate.as_deref(), Some("@!P3"));
    assert_eq!(inst.base_name, "LDG");
    assert_eq!(inst.mods, vec!["E", "128", "STRONG", "GPU"]);
    assert_eq!(inst.ins_key(), "LDG_R_RI");

    let desc = parse_instruction("LD.???0.EF.U8 R0, desc[UR0][R0.64+-0x4]").unwrap();
    assert_eq!(desc.mods, vec!["???0", "EF", "U8"]);
    assert_eq!(desc.ins_key(), "LD_R_desc[UR][RI]");

    let mma = parse_instruction(
        "UTCHMMA tmem[UR28].A_REUSE.A_KEEP, gdesc[UR10].A_KEEP, tmem[UR5], tmem[UR26], idesc[UR27], UP0;",
    )
    .unwrap();
    assert_eq!(
        mma.ins_key(),
        "UTCHMMA_tmem[UR]_gdesc[UR]_tmem[UR]_tmem[UR]_idesc[UR]_UP"
    );
    assert!(matches!(
        &mma.ops[0],
        LNode::Tmem { addr } if matches!(addr.as_ref(), LNode::Addr { mods, .. } if mods == &["A_REUSE", "A_KEEP"])
    ));
    assert!(matches!(&mma.ops[1], LNode::Desc { g: true, idesc: false, mods, .. } if mods == &["A_KEEP"]));
}

#[test]
fn handles_constant_registers_sigils_and_barriers() {
    let p = parse_instruction("@PT IADD3 R0, -R2, -0x4, RZ").unwrap();
    assert_eq!(p.predicate.as_deref(), Some("@P7"));
    assert!(matches!(&p.ops[1], LNode::Reg { ident, mods, .. } if ident == "2" && mods == &["cNEG"]));
    assert!(matches!(&p.ops[2], LNode::IntImm { value: 4, mods } if mods == &["cNEG"]));
    assert!(matches!(&p.ops[3], LNode::Reg { reg_type, ident, .. } if reg_type == "R" && ident == "4294967295"));

    let abs = parse_instruction("HFMA2 R0, R0.H0_H0, 0, 1, |RZ|.H1_H1").unwrap();
    assert!(matches!(
        &abs.ops[4],
        LNode::Reg { ident, mods, .. } if ident == "4294967295" && mods == &["cABS", "H1_H1"]
    ));

    let isetp = parse_instruction("ISETP.NE.AND P0, PT, R4, URZ, !PT").unwrap();
    assert!(matches!(&isetp.ops[3], LNode::Reg { reg_type, ident, .. } if reg_type == "UR" && ident == "4294967295"));
    assert!(matches!(&isetp.ops[4], LNode::Reg { reg_type, ident, mods, .. } if reg_type == "P" && ident == "7" && mods == &["cNOT"]));

    assert_eq!(parse_instruction("DEPBAR {0,1};").unwrap().ins_key(), "DEPBAR_SBSET");
    assert_eq!(parse_instruction("DEPBAR {5};").unwrap().ops[0], LNode::Reg {
        reg_type: "SBSET".into(),
        ident: "32".into(),
        mods: vec![],
        opaque_raw: false,
    });
    assert_eq!(
        parse_instruction(&format!("DEPBAR {{{}}};", "1".repeat(200))).unwrap().ops[0],
        LNode::Reg {
            reg_type: "SBSET".into(),
            ident: "0".into(),
            mods: vec![],
            opaque_raw: false,
        }
    );
    // A barrier set without commas is refused, not read as its last number.
    assert!(parse_instruction("DEPBAR.LE SB0, 0x0, {1 3} ;").is_none());
}

#[test]
fn handles_branch_space_operands_const_mem_and_specials() {
    assert_eq!(parse_instruction("RET.REL.NODEC R2 0x10").unwrap().ins_key(), "RET_R_I");
    assert_eq!(parse_instruction("CALL.ABS P0, UR0 0x4;").unwrap().ins_key(), "CALL_P_UR_I");
    assert_eq!(parse_instruction("BRA -0x20").unwrap().ins_key(), "BRA_I");

    let cx = parse_instruction("HFMA2 R39, R21, cx[UR0][0x178].H0_H0, R36;").unwrap();
    assert_eq!(cx.ins_key(), "HFMA2_R_R_cx[UR][I]_R");
    assert!(matches!(&cx.ops[2], LNode::ConstMem { cx: true, mods, .. } if mods == &["H0_H0"]));
    assert_eq!(parse_instruction("LDC R0, c[0x0] [0x28]").unwrap().ins_key(), "LDC_R_c[I][I]");
    assert_eq!(parse_instruction("ALD R0, a[UR0+0x4], R0").unwrap().ins_key(), "ALD_R_a[URI]_R");

    assert_eq!(parse_instruction("RPCMOV.32 Rpc.LO, 0x0;").unwrap().ins_key(), "RPCMOV_PC_I");
    assert_eq!(parse_instruction("P2R R0, PR, R0, 0x0;").unwrap().ins_key(), "P2R_R_P_R_I");
    assert_eq!(parse_instruction("FSWZADD R0, R0, R0, PPPPPPPP;").unwrap().ins_key(), "FSWZADD_R_R_R_SWZ");
    assert_eq!(parse_instruction("S2R R0, SRZ").unwrap().ins_key(), "S2R_R_SR");
}

#[test]
fn handles_floats_and_rejects_bare_nan() {
    assert_eq!(parse_instruction("FADD R0, R0, 0f3f800000").unwrap().ins_key(), "FADD_R_R_FI");
    assert_eq!(parse_instruction("FADD R0, R0, -0F3f800000").unwrap().ins_key(), "FADD_R_R_FI");
    assert_eq!(parse_instruction("FSETP.GT.AND P0, PT, R4, +INF, PT").unwrap().ins_key(), "FSETP_P_P_R_FI_P");
    assert_eq!(parse_instruction("FADD R0, R0, +SNAN").unwrap().ins_key(), "FADD_R_R_FI");
    assert_eq!(
        parse_instruction("FADD R0, R0, +QNAN").unwrap().ops[2],
        LNode::FloatImm { text: "+NAN".into() }
    );
    assert_eq!(
        parse_instruction("HADD2 R0, R0, 1.5.H0_H0").unwrap().ops[2],
        LNode::FloatImm { text: "1.5.H0_H0".into() }
    );
    assert_eq!(
        parse_instruction("HADD2 R0, R0, 0.H0").unwrap().ops[2],
        LNode::FloatImm { text: "0.H0".into() }
    );
    // The decoder spells a special float's suffix after a space (core decoder `special_fi`).
    assert_eq!(
        parse_instruction("F2FP.BF16.E5M2.UNPACK_B R1, R2, +INF .H1 ;").unwrap(),
        parse_instruction("F2FP.BF16.E5M2.UNPACK_B R1, R2, +INF.H1;").unwrap()
    );
    assert!(parse_instruction("FADD R0, R0, NAN").is_none());
    assert!(parse_instruction("FADD R0, R0, QNAN").is_none());
    assert!(parse_instruction("FADD R0, R0, SNAN").is_none());
}

#[test]
fn handles_opaque_raw_comments_and_64bit_imms() {
    let ld = parse_instruction("LD.E R5, RURI:0x6.64, P0;").unwrap();
    assert_eq!(ld.ins_key(), "LD_R_RURI_P");
    assert!(matches!(
        &ld.ops[1],
        LNode::Reg { reg_type, ident, mods, opaque_raw: true }
            if reg_type == "RURI" && ident == "6" && mods == &["64"]
    ));
    assert!(parse_instruction("LD.E R5, RURI:0x.64, P0;").is_none());

    let bare = parse_instruction("FADD R0, R0, R0").unwrap();
    for text in [
        "FADD R0, R0, R0 // comment",
        "FADD R0, R0, R0 /* block */",
        "FADD R0, R0, R0 (* paren *)",
    ] {
        assert_eq!(parse_instruction(text).unwrap(), bare, "{text}");
    }
    assert!(parse_instruction("").is_none());
    assert!(parse_instruction("   ;").is_none());
    assert!(parse_instruction("BMOV.32 R20, TWO WORDS;").is_none());

    assert!(matches!(
        &parse_instruction("MOV.64 R4, 0xffffffffffffffff").unwrap().ops[1],
        LNode::IntImm { value: -1, .. }
    ));
    assert!(matches!(
        &parse_instruction("MOV.64 R4, 0x8000000000000000").unwrap().ops[1],
        LNode::IntImm { value: i64::MIN, .. }
    ));
    assert!(parse_instruction("MOV R0, 0x1_0").is_some());
    assert!(parse_instruction("MOV R0, 0x_1_0").is_some());
    assert!(parse_instruction("MOV R0, 0x10_").is_none());
    assert!(parse_instruction("MOV R0, 0x1__0").is_none());
    assert_eq!(lex::parse_hex_i128("7fffffffffffffffffffffffffffffff", false), Some(i128::MAX));
    assert_eq!(lex::parse_hex_i128("80000000000000000000000000000000", false), None);
    assert_eq!(lex::parse_hex_i128(&format!("1{}", "0".repeat(32)), false), None);
}

#[test]
fn sm80_f2f_positional_dtype_key() {
    let a = parse_instruction("F2F.BF16.F32 R2, UR4").unwrap();
    let b = parse_instruction("F2F.F32.BF16 R2, UR4").unwrap();
    assert_eq!(a.get_key(), "F2F_R_UR:t2");
    assert_eq!(a.dtype_modifiers(), vec!["BF16", "F32"]);
    assert_ne!(a.dtype_modifiers(), b.dtype_modifiers());
    assert_eq!(parse_instruction("DADD.U32 R0, R0, R0").unwrap().dtype_arity(), 0);
    // IDP's dtypes are positional too, so `.S8.U16` keeps its order and its `:t2` key.
    let idp = parse_instruction("IDP.2A.LO.S8.U16 R0, R1, R2, R3").unwrap();
    assert_eq!(idp.dtype_modifiers(), vec!["S8", "U16"]);
    assert_eq!(idp.get_key(), "IDP_R_R_R_R:t2");
}

#[test]
fn token_bag_multiset_and_sub_order() {
    let v = |xs: &[&str]| xs.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    let a = TokenBag::from_items(&v(&["x", "y", "x", "z"]));
    let b = TokenBag::from_items(&v(&["y", "y"]));
    assert_eq!(a.sub(&b).into_counts(), vec![("x".into(), 2), ("z".into(), 1)]);
    assert_eq!(
        TokenBag::from_items(&v(&["a", "b"])),
        TokenBag::from_items(&v(&["b", "a"]))
    );
    assert_eq!(
        TokenBag::from_counts(vec![("a".into(), 1), ("b".into(), 0)]),
        TokenBag::from_counts(vec![("a".into(), 1)])
    );
}
