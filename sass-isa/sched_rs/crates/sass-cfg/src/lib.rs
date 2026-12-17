//! Native ELF64 parser, CFG builder, and warp-uniform predicate domain.

pub mod cfg;
pub mod elf;
mod ret_proof;
pub mod token_index;
pub mod uniform_pred;

pub use cfg::{
    build_cfg, build_cfg_with_elf_mode, build_cfg_with_options, terminator_may_fall_through, BasicBlock, Cfg,
    CfgProvenance, EdgeKind,
};
pub use elf::{parse_and_authenticate_cubin, parse_and_authenticate_cubin_masked, ElfError, ElfKernelInfo};
pub use token_index::{
    depbar_drains_mask, is_mbar_root, syncs_init_token_waiter, token_drained_inline,
    token_drained_inline_with_waits, token_index_allowed, token_index_pin, token_inline_exempt,
    token_inline_exempt_with_waits,
};
pub use uniform_pred::{Polarity, UniformPredAnalysis, UpFact, UpState, UpVer};

#[cfg(test)]
mod tests {
    use super::*;
    use sass_ir::{
        Access, AccessFlags, AccessKind, CarrierMove, CellId, CtrlWord, FlowKind, Guard, InstFlags,
        LatencyClass, PipeClass, PortId, TypedInst,
    };

    fn mk(
        idx: u32,
        mnemonic: &str,
        full_sig: &str,
        flow: FlowKind,
        flags: InstFlags,
        guard: Guard,
        branch_target: Option<i64>,
        conv_bar: Option<u8>,
        accesses: Vec<Access>,
    ) -> TypedInst {
        TypedInst {
            idx,
            addr: (idx as u64) * 16,
            raw: idx as u128,
            variant_id: 0,
            variant_key: format!("{mnemonic}_T"),
            mnemonic: mnemonic.to_string(),
            full_sig: full_sig.to_string(),
            sig_key: full_sig.to_string(),
            pipe: PipeClass::Alu,
            latency_class: LatencyClass::Fixed,
            cover_pipe: sass_ir::CoverPipe::None,
            read_cover_queue: sass_ir::ReadCoverQueue::None,
            guard,
            ctrl: CtrlWord::empty(),
            flow,
            branch_target,
            jump_abs_target: None,
            conv_bar,
            depbar_sb: None,
            depbar_threshold: None,
            depbar_set_mask: 0,
            warpgroup_depbar_threshold: None,
            syncs_init_addr: None,
            mbar_addr: None,
            ur_affine: None,
            mov_literal: None,
            carrier_move: None,
            flags,
            rendered_ops_mask: 0,
            accesses,
        }
    }

    fn reg(r: u8, kind: AccessKind, op: u8, word: u8) -> Access {
        let port = if kind == AccessKind::Def { PortId::Dst { op, word } } else { PortId::Src { op, word } };
        Access { cell: CellId::Reg(r), port, kind, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false }
    }

    /// `MOV R<r>, <the address of row ret_row>`: a CALL's return address baked as ptxas bakes it above the CALL.
    fn bake(idx: u32, r: u8, ret_row: u32) -> TypedInst {
        TypedInst {
            mov_literal: Some((r, ret_row * 16)),
            ..mk(idx, "MOV", "MOV", FlowKind::Fallthrough, InstFlags::empty(), Guard::Always, None, None, vec![reg(r, AccessKind::Def, 0, 0)])
        }
    }

    /// `RET.REL.NODEC R20`: a RET that returns through the register pair R20, R21.
    fn ret_r20(idx: u32) -> TypedInst {
        let uses = vec![reg(20, AccessKind::Use, 0, 0), reg(21, AccessKind::Use, 0, 1)];
        mk(idx, "RET", "RET.REL.NODEC", FlowKind::Ret, InstFlags::FLOW_BREAK, Guard::Always, None, None, uses)
    }

    #[test]
    fn bra_div_and_brx_div_preserve_fallthrough_and_rpo_puts_entry_first() {
        // 0: BRA.DIV to 2 (has fallthrough to 1), 1: EXIT, 2: EXIT, 3: unreachable IADD3, 4: EXIT
        let insts = vec![
            mk(
                0,
                "BRA",
                "BRA.DIV",
                FlowKind::Branch { conditional: true },
                InstFlags::BRANCH_CONDITIONAL | InstFlags::FLOW_BREAK,
                Guard::Always,
                Some(32),
                None,
                vec![],
            ),
            mk(1, "EXIT", "EXIT", FlowKind::Exit, InstFlags::FLOW_BREAK, Guard::Always, None, None, vec![]),
            mk(2, "EXIT", "EXIT", FlowKind::Exit, InstFlags::FLOW_BREAK, Guard::Always, None, None, vec![]),
            mk(3, "IADD3", "IADD3", FlowKind::Fallthrough, InstFlags::empty(), Guard::Always, None, None, vec![]),
            mk(4, "EXIT", "EXIT", FlowKind::Exit, InstFlags::FLOW_BREAK, Guard::Always, None, None, vec![]),
        ];
        let cfg = build_cfg(&insts, None);
        // S1: BRA.DIV falls through to block 1 as well as branching to block 2.
        assert!(cfg.blocks[0].succs.iter().any(|&(d, k)| d == 1 && k == EdgeKind::Fallthrough));
        assert!(cfg.blocks[0].succs.iter().any(|&(d, k)| d == 2 && k == EdgeKind::BranchTaken));
        // L12 & S2: entry block 0 is first in rpo, and disconnected non-NOP block 3 is in entries & rpo.
        assert_eq!(cfg.rpo[0], 0);
        assert_eq!(cfg.entries, vec![0, 3]);
    }

    /// An unguarded `EXIT P1` got no fall-through edge, so the rows after it became a second
    /// entry that the verifier starts with nothing pending, and a load in flight across the EXIT was not seen.
    #[test]
    fn exit_ret_and_kill_with_a_predicate_operand_keep_their_fall_through() {
        // `EXIT P1`, `KILL P1` and `RET.REL P1, R2` transfer only when P1 holds, so the next row stays live, as in
        // rsi_core.sass_text.may_fall_through. A plain unguarded EXIT still ends its path.
        let p1 = Access {
            cell: CellId::Pred(1),
            port: PortId::Src { op: 0, word: 0 },
            kind: AccessKind::Use,
            flags: AccessFlags::PRED_DATA,
            reuse_slot: None,
            reuse_flagged: false,
        };
        for (m, sig, flow) in [("EXIT", "EXIT", FlowKind::Exit), ("KILL", "KILL", FlowKind::Trap), ("RET", "RET.REL.NODEC", FlowKind::Ret)] {
            let insts = vec![
                mk(0, "LDG", "LDG.E", FlowKind::Fallthrough, InstFlags::empty(), Guard::Always, None, None, vec![]),
                mk(1, m, sig, flow, InstFlags::FLOW_BREAK, Guard::Always, None, None, vec![p1]),
                mk(2, "IADD3", "IADD3", FlowKind::Fallthrough, InstFlags::empty(), Guard::Always, None, None, vec![]),
            ];
            let cfg = build_cfg(&insts, None);
            let (b, next) = (cfg.block_of_pc[1] as usize, cfg.block_of_pc[2]);
            assert!(cfg.blocks[b].succs.contains(&(next, EdgeKind::Fallthrough)), "{sig} P1 must fall through");
            assert_eq!(cfg.entries, vec![0], "{sig} P1 must not leave row 2 as a second entry");
        }
        let plain = vec![
            mk(0, "EXIT", "EXIT", FlowKind::Exit, InstFlags::FLOW_BREAK, Guard::Always, None, None, vec![]),
            mk(1, "IADD3", "IADD3", FlowKind::Fallthrough, InstFlags::empty(), Guard::Always, None, None, vec![]),
        ];
        assert_eq!(build_cfg(&plain, None).entries, vec![0, 1]);
    }

    #[test]
    fn resolved_call_rel_connects_ret_to_continuation_and_unresolved_bra_is_recorded() {
        // 0: CALL.REL to 2, 1: EXIT (caller continuation), 2: RET (callee)
        let insts = vec![
            mk(0, "CALL", "CALL.REL.NOINC", FlowKind::Call, InstFlags::FLOW_BREAK, Guard::Always, Some(32), None, vec![]),
            mk(1, "EXIT", "EXIT", FlowKind::Exit, InstFlags::FLOW_BREAK, Guard::Always, None, None, vec![]),
            mk(2, "RET", "RET.ABS.NODEC", FlowKind::Ret, InstFlags::FLOW_BREAK, Guard::Always, None, None, vec![]),
        ];
        let cfg = build_cfg(&insts, None);
        let call_b = cfg.block_of_pc[0] as usize;
        let cont_b = cfg.block_of_pc[1];
        let ret_b = cfg.block_of_pc[2] as usize;
        assert!(cfg.blocks[call_b].succs.iter().any(|&(d, k)| d == ret_b as u32 && k == EdgeKind::BranchTaken));
        assert!(!cfg.blocks[call_b].succs.iter().any(|&(d, k)| d == cont_b && k == EdgeKind::CallSkip));
        assert!(cfg.blocks[ret_b].succs.iter().any(|&(d, k)| d == cont_b && k == EdgeKind::CallReturn));

        // S8 / L11: unresolved direct branch (even if off + 16 would match another row!) is refused.
        let bad_bra = vec![
            mk(0, "BRA", "BRA", FlowKind::Branch { conditional: false }, InstFlags::FLOW_BREAK, Guard::Always, Some(999), None, vec![]),
            mk(1, "EXIT", "EXIT", FlowKind::Exit, InstFlags::FLOW_BREAK, Guard::Always, None, None, vec![]),
        ];
        let cfg2 = build_cfg(&bad_bra, None);
        assert_eq!(cfg2.unresolved_branch_pcs, vec![0]);
    }

    #[test]
    fn a_callee_that_calls_still_returns_to_its_caller_and_every_call_keeps_its_fall_through() {
        // 0: CALL F, 1: IADD3, 2: EXIT; F = 3: CALL G, 4: IADD3, 5: RET; G = 6: NOP, 7: RET. The walk from F must go
        // past F's own call to reach F's RET, or the caller's row 1 never sees what F did after calling G.
        let call = |idx: u32, off: i64| {
            mk(idx, "CALL", "CALL.REL.NOINC", FlowKind::Call, InstFlags::FLOW_BREAK, Guard::Always, Some(off), None, vec![])
        };
        let plain = |idx: u32, m: &str| {
            mk(idx, m, m, FlowKind::Fallthrough, InstFlags::empty(), Guard::Always, None, None, vec![])
        };
        let ret = |idx: u32| mk(idx, "RET", "RET.REL.NODEC", FlowKind::Ret, InstFlags::FLOW_BREAK, Guard::Always, None, None, vec![]);
        let exit = |idx: u32| mk(idx, "EXIT", "EXIT", FlowKind::Exit, InstFlags::FLOW_BREAK, Guard::Always, None, None, vec![]);
        let insts = vec![call(0, 48), plain(1, "IADD3"), exit(2), call(3, 48), plain(4, "IADD3"), ret(5), plain(6, "NOP"), ret(7)];
        let cfg = build_cfg(&insts, None);
        let edge = |from: usize, to: usize, kind: EdgeKind| {
            let (f, t) = (cfg.block_of_pc[from] as usize, cfg.block_of_pc[to]);
            cfg.blocks[f].succs.contains(&(t, kind))
        };
        assert!(edge(5, 1, EdgeKind::CallReturn), "F's RET must return to the caller's row 1");
        assert!(edge(7, 4, EdgeKind::CallReturn), "G's RET must return to F's row 4");
        assert!(edge(0, 1, EdgeKind::CallStraightLine) && edge(3, 4, EdgeKind::CallStraightLine));
        assert!(!edge(7, 1, EdgeKind::CallReturn), "G returns to F, never past F's row 4 to F's caller");

        // Three levels, F calls G and G calls H: each RET returns only to its own call's continuation, so no RET
        // skips code (a wait, say) that its caller runs after the call.
        let deep = vec![
            call(0, 48), plain(1, "IADD3"), exit(2), call(3, 48), plain(4, "NOP"), ret(5),
            call(6, 48), plain(7, "IADD3"), ret(8), plain(9, "NOP"), ret(10),
        ];
        let dcfg = build_cfg(&deep, None);
        let dedge = |from: usize, to: usize| {
            let (f, t) = (dcfg.block_of_pc[from] as usize, dcfg.block_of_pc[to]);
            dcfg.blocks[f].succs.contains(&(t, EdgeKind::CallReturn))
        };
        assert!(dedge(5, 1) && dedge(8, 4) && dedge(10, 7));
        assert!(!dedge(8, 1) && !dedge(10, 4) && !dedge(10, 1), "a nested RET must not skip its caller's rest");
        assert!(cfg.deep_call_pcs.is_empty() && dcfg.deep_call_pcs.is_empty());

        // Python's return stack is 8 deep. Recursion, direct (F calls F) and mutual (F calls G, G calls F), is as
        // deep as it likes: the calls on the cycle are listed, and not the first call into it.
        let direct = vec![call(0, 32), exit(1), plain(2, "IADD3"), call(3, -16), ret(4)];
        assert_eq!(build_cfg(&direct, None).deep_call_pcs, vec![3]);
        // X3 call-depth checks the pending events at each deep call and, once there is one, at every live RET (the
        // RET that pops the walk's lost frames), and at no other row. With no deep call it checks nowhere.
        let checked = |insts: &[TypedInst]| -> Vec<u32> {
            let c = build_cfg(insts, None);
            (0..insts.len() as u32).filter(|&pc| c.call_depth_check_at(insts, pc)).collect()
        };
        assert_eq!(checked(&direct[..]), vec![3, 4]);
        assert!(checked(&deep[..]).is_empty() && checked(&insts[..]).is_empty());
        let mutual = vec![call(0, 32), exit(1), call(2, 32), ret(3), call(4, -32), ret(5)];
        assert_eq!(build_cfg(&mutual, None).deep_call_pcs, vec![2, 4]);
        // Ten functions each calling the next: the calls at rows 0, 2, .., 18 are at levels 1 to 10, and those at
        // the ninth and tenth push a ninth and a tenth frame.
        let mut chain = vec![call(0, 32), exit(1)];
        for i in 1..10u32 {
            chain.extend([call(2 * i, 32), ret(2 * i + 1)]);
        }
        chain.extend([plain(20, "NOP"), ret(21)]);
        assert_eq!(build_cfg(&chain, None).deep_call_pcs, vec![16, 18]);
        // A callee that reaches no RET pushes no frame (Python's noret): the same ten functions, each exiting after
        // its call instead of returning, nest none.
        let mut noret = vec![call(0, 32), exit(1)];
        for i in 1..10u32 {
            noret.extend([call(2 * i, 32), exit(2 * i + 1)]);
        }
        noret.extend([plain(20, "NOP"), exit(21)]);
        assert!(build_cfg(&noret, None).deep_call_pcs.is_empty());
        // Both kinds in one chain: the fifth function exits after its call, so the call into it (row 8) pushes no
        // frame and the calls it leads to sit a level lower. Only row 18 pushes a ninth frame.
        let mut mixed = chain.clone();
        mixed[11] = exit(11);
        assert_eq!(build_cfg(&mixed, None).deep_call_pcs, vec![18]);

        // A callee that never returns: the CALL still falls through, with every event pending, as in Python.
        let noret = vec![call(0, 32), plain(1, "IADD3"), exit(2)];
        let cfg3 = build_cfg(&noret, None);
        let (c, n) = (cfg3.block_of_pc[0] as usize, cfg3.block_of_pc[1]);
        assert!(cfg3.blocks[c].succs.contains(&(n, EdgeKind::CallStraightLine)));
    }

    #[test]
    fn bsync_uses_reaching_bssy_not_dead_arms_and_upred_join_handles_unknown() {
        // 0: BSSY B0 -> 2, 1: BSYNC B0, 2: EXIT, 3: (dead branch arm) BSSY B0 -> 5, 4: EXIT, 5: EXIT
        let insts = vec![
            mk(0, "BSSY", "BSSY", FlowKind::SetSync, InstFlags::empty(), Guard::Always, Some(32), Some(0), vec![]),
            mk(1, "BSYNC", "BSYNC", FlowKind::Sync, InstFlags::FLOW_BREAK, Guard::Always, None, Some(0), vec![]),
            mk(2, "EXIT", "EXIT", FlowKind::Exit, InstFlags::FLOW_BREAK, Guard::Always, None, None, vec![]),
            mk(3, "BSSY", "BSSY", FlowKind::SetSync, InstFlags::empty(), Guard::Always, Some(32), Some(0), vec![]),
            mk(4, "EXIT", "EXIT", FlowKind::Exit, InstFlags::FLOW_BREAK, Guard::Always, None, None, vec![]),
            mk(5, "EXIT", "EXIT", FlowKind::Exit, InstFlags::FLOW_BREAK, Guard::Always, None, None, vec![]),
        ];
        let cfg = build_cfg(&insts, None);
        let bsync_b = cfg.block_of_pc[1] as usize;
        let conv_targets: Vec<u32> = cfg.blocks[bsync_b]
            .succs
            .iter()
            .filter(|&&(_, k)| k == EdgeKind::ConvSync)
            .map(|&(d, _)| d)
            .collect();
        // BSYNC B0 at pc=1 connects only to pc=2 (not the unreachable dead arm pc=5).
        assert_eq!(conv_targets, vec![cfg.block_of_pc[2]]);

        // L1: loop where entry arrives with Unknown UP0 and back edge defines UP0 -> Conflict at header!
        // 0: NOP (header), 1: UISETP UP0, 2: @UP0 BRA 0, 3: EXIT
        let up_def = Access {
            cell: CellId::UPred(0),
            port: PortId::Dst { op: 0, word: 0 },
            kind: AccessKind::Def,
            flags: AccessFlags::empty(),
            reuse_slot: None,
            reuse_flagged: false,
        };
        let loop_insts = vec![
            mk(0, "NOP", "NOP", FlowKind::Fallthrough, InstFlags::IS_NOP, Guard::Always, None, None, vec![]),
            mk(1, "UISETP", "UISETP", FlowKind::Fallthrough, InstFlags::WRITES_UNIFORM_PRED, Guard::Always, None, None, vec![up_def]),
            mk(
                2,
                "BRA",
                "BRA.U",
                FlowKind::Branch { conditional: true },
                InstFlags::BRANCH_CONDITIONAL | InstFlags::FLOW_BREAK,
                Guard::Pred { cell: CellId::UPred(0), negated: false, uniform: true },
                Some(-32),
                None,
                vec![],
            ),
            mk(3, "EXIT", "EXIT", FlowKind::Exit, InstFlags::FLOW_BREAK, Guard::Always, None, None, vec![]),
        ];
        let lcfg = build_cfg(&loop_insts, None);
        let upred = UniformPredAnalysis::analyze(&loop_insts, &lcfg);
        assert_eq!(upred.before_inst[0].preds[0].ver, UpVer::Conflict);
    }

    #[test]
    fn bssy_overwrite_noreturn_bpt_trap_and_warp_rearm() {
        // 1) Overwritten BSSY (kid=9170):
        //    0: BSSY B0 -> 5
        //    1: @P0 BRA -> 3
        //    2: BSSY B0 -> 6
        //    3: BSYNC B0          (linear predecessor BSSY is #2 -> 6; later #7 -> 9 must NOT leak!)
        //    4: EXIT
        //    5: EXIT
        //    6: EXIT
        //    7: BSSY B0 -> 9
        //    8: BSYNC B0
        //    9: EXIT
        let ov_insts = vec![
            mk(0, "BSSY", "BSSY", FlowKind::SetSync, InstFlags::empty(), Guard::Always, Some(5 * 16), Some(0), vec![]),
            mk(1, "BRA", "BRA", FlowKind::Branch { conditional: true }, InstFlags::BRANCH_CONDITIONAL | InstFlags::FLOW_BREAK, Guard::Pred { cell: CellId::Pred(0), negated: false, uniform: false }, Some(2 * 16), None, vec![]),
            mk(2, "BSSY", "BSSY", FlowKind::SetSync, InstFlags::empty(), Guard::Always, Some(4 * 16), Some(0), vec![]),
            mk(3, "BSYNC", "BSYNC", FlowKind::Sync, InstFlags::FLOW_BREAK, Guard::Always, None, Some(0), vec![]),
            mk(4, "EXIT", "EXIT", FlowKind::Exit, InstFlags::FLOW_BREAK, Guard::Always, None, None, vec![]),
            mk(5, "EXIT", "EXIT", FlowKind::Exit, InstFlags::FLOW_BREAK, Guard::Always, None, None, vec![]),
            mk(6, "EXIT", "EXIT", FlowKind::Exit, InstFlags::FLOW_BREAK, Guard::Always, None, None, vec![]),
            mk(7, "BSSY", "BSSY", FlowKind::SetSync, InstFlags::empty(), Guard::Always, Some(2 * 16), Some(0), vec![]),
            mk(8, "BSYNC", "BSYNC", FlowKind::Sync, InstFlags::FLOW_BREAK, Guard::Always, None, Some(0), vec![]),
            mk(9, "EXIT", "EXIT", FlowKind::Exit, InstFlags::FLOW_BREAK, Guard::Always, None, None, vec![]),
        ];
        let ov_cfg = build_cfg(&ov_insts, None);
        let b3 = ov_cfg.block_of_pc[3] as usize;
        let b3_conv: Vec<u32> = ov_cfg.blocks[b3]
            .succs
            .iter()
            .filter(|&&(_, k)| k == EdgeKind::ConvSync)
            .map(|&(d, _)| d)
            .collect();
        assert!(!b3_conv.contains(&ov_cfg.block_of_pc[9]), "BSYNC #3 must not get later BSSY #7 target: {b3_conv:?}");
        assert!(b3_conv.contains(&ov_cfg.block_of_pc[5]) && b3_conv.contains(&ov_cfg.block_of_pc[6]), "BSYNC #3 must keep reaching targets 5 & 6: {b3_conv:?}");

        // 2) A callee's BSSY/BSYNC must not fake deep recursion (kid=7900): `deep_call_pcs` stays empty.
        //    BSYNC #5 does pair with the caller's target #2, as the reference does on this exact program
        //    (tools/stall/barrier_flow.py). No MOV bakes the return address above CALL #1 and the RET names
        //    no register, so ReturnProof.proven(4, 6, [1]) is False (881-884, 647-667, 941-944) and ret_edges
        //    ties no RET to the callee (1270-1271). RET #6 then lands anywhere (1484-1487) and its carry joins
        //    `anyw` (1446-1447), which every block's entry takes in (1439), so BSYNC #2 also resumes at #6 and
        //    RET #6 carries #0's arming. A block starts after each BSSY (1147), so the final pairing
        //    `reach(5, inb | anyw)` (1501) is {#2, #6}. A proven return would not land and adds no such edge.
        //    0: BSSY B0 -> 2
        //    1: CALL.REL -> 4
        //    2: BSYNC B0
        //    3: EXIT
        //    4: BSSY B0 -> 6      (callee)
        //    5: BSYNC B0
        //    6: RET
        let callee_insts = vec![
            mk(0, "BSSY", "BSSY", FlowKind::SetSync, InstFlags::empty(), Guard::Always, Some(2 * 16), Some(0), vec![]),
            mk(1, "CALL", "CALL.REL", FlowKind::Call, InstFlags::FLOW_BREAK, Guard::Always, Some(3 * 16), None, vec![]),
            mk(2, "BSYNC", "BSYNC", FlowKind::Sync, InstFlags::FLOW_BREAK, Guard::Always, None, Some(0), vec![]),
            mk(3, "EXIT", "EXIT", FlowKind::Exit, InstFlags::FLOW_BREAK, Guard::Always, None, None, vec![]),
            mk(4, "BSSY", "BSSY", FlowKind::SetSync, InstFlags::empty(), Guard::Always, Some(2 * 16), Some(0), vec![]),
            mk(5, "BSYNC", "BSYNC", FlowKind::Sync, InstFlags::FLOW_BREAK, Guard::Always, None, Some(0), vec![]),
            mk(6, "RET", "RET", FlowKind::Ret, InstFlags::FLOW_BREAK, Guard::Always, None, None, vec![]),
        ];
        let callee_cfg = build_cfg(&callee_insts, None);
        assert!(callee_cfg.deep_call_pcs.is_empty(), "callee BSSY/BSYNC must not fake deep recursion: {:?}", callee_cfg.deep_call_pcs);
        let b5 = callee_cfg.block_of_pc[5] as usize;
        let b5_conv: Vec<u32> = callee_cfg.blocks[b5]
            .succs
            .iter()
            .filter(|&&(_, k)| k == EdgeKind::ConvSync)
            .map(|&(d, _)| d)
            .collect();
        assert!(
            b5_conv.contains(&callee_cfg.block_of_pc[2]) && b5_conv.contains(&callee_cfg.block_of_pc[6]),
            "BSYNC #5 pairs with #2 and #6 as barrier_flow._pair_walk does once RET #6 lands: {b5_conv:?}"
        );

        // 3) CALL.ABS + R2B/BPT.TRAP (kid=8031): the R2B re-arms B0 on the trap arm. The reference ignores R2B and
        //    pairs BSYNC #5 with no probe; Rust re-arms through it (REARMED, the stricter reading), which is never the
        //    entry bit that proves a trap, so the trap keeps its fall-through and BSYNC #5 stays unresolved.
        //    0: BSSY B0 -> 6
        //    1: @P0 BRA -> 5
        //    2: R2B B0 (clobbers barrier on trap arm)
        //    3: CALL.ABS (unrelated/noreturn)
        //    4: BPT.TRAP
        //    5: BSYNC B0
        //    6: EXIT
        let trap_insts = vec![
            mk(0, "BSSY", "BSSY", FlowKind::SetSync, InstFlags::empty(), Guard::Always, Some(6 * 16), Some(0), vec![]),
            mk(1, "BRA", "BRA", FlowKind::Branch { conditional: true }, InstFlags::BRANCH_CONDITIONAL | InstFlags::FLOW_BREAK, Guard::Pred { cell: CellId::Pred(0), negated: false, uniform: false }, Some(4 * 16), None, vec![]),
            mk(2, "R2B", "R2B", FlowKind::Fallthrough, InstFlags::empty(), Guard::Always, None, Some(0), vec![]),
            mk(3, "CALL", "CALL.ABS", FlowKind::Call, InstFlags::FLOW_BREAK, Guard::Always, None, None, vec![]),
            mk(4, "BPT", "BPT.TRAP", FlowKind::Trap, InstFlags::FLOW_BREAK, Guard::Always, None, None, vec![]),
            mk(5, "BSYNC", "BSYNC", FlowKind::Sync, InstFlags::FLOW_BREAK, Guard::Always, None, Some(0), vec![]),
            mk(6, "EXIT", "EXIT", FlowKind::Exit, InstFlags::FLOW_BREAK, Guard::Always, None, None, vec![]),
        ];
        let trap_cfg = build_cfg(&trap_insts, None);
        assert_eq!(trap_cfg.unresolved_bsync_pcs, vec![5], "the R2B's re-arm reaches BSYNC #5 through the trap");
        let b4_trap = trap_cfg.block_of_pc[4] as usize;
        assert!(trap_cfg.blocks[b4_trap].succs.iter().any(|&(_, k)| k == EdgeKind::Fallthrough), "an R2B proves no trap");

        // 4) Scoped warp_rearm: diverged lane exits BSSY region (target 4) and re-arms BSSY B0 -> 7 before BSYNC at 6.
        //    0: BSSY B0 -> 4
        //    1: @P0 BRA -> 4
        //    2: BSYNC B0
        //    3: BRA -> 8
        //    4: @P1 BRA -> 8
        //    5: BSSY B0 -> 7
        //    6: BSYNC B0
        //    7: EXIT
        //    8: EXIT
        let rearm_insts = vec![
            mk(0, "BSSY", "BSSY", FlowKind::SetSync, InstFlags::empty(), Guard::Always, Some(4 * 16), Some(0), vec![]),
            mk(1, "BRA", "BRA", FlowKind::Branch { conditional: true }, InstFlags::BRANCH_CONDITIONAL | InstFlags::FLOW_BREAK, Guard::Pred { cell: CellId::Pred(0), negated: false, uniform: false }, Some(3 * 16), None, vec![]),
            mk(2, "BSYNC", "BSYNC", FlowKind::Sync, InstFlags::FLOW_BREAK, Guard::Always, None, Some(0), vec![]),
            mk(3, "BRA", "BRA", FlowKind::Branch { conditional: false }, InstFlags::FLOW_BREAK, Guard::Always, Some(5 * 16), None, vec![]),
            mk(4, "BRA", "BRA", FlowKind::Branch { conditional: true }, InstFlags::BRANCH_CONDITIONAL | InstFlags::FLOW_BREAK, Guard::Pred { cell: CellId::Pred(1), negated: false, uniform: false }, Some(4 * 16), None, vec![]),
            mk(5, "BSSY", "BSSY", FlowKind::SetSync, InstFlags::empty(), Guard::Always, Some(2 * 16), Some(0), vec![]),
            mk(6, "BSYNC", "BSYNC", FlowKind::Sync, InstFlags::FLOW_BREAK, Guard::Always, None, Some(0), vec![]),
            mk(7, "EXIT", "EXIT", FlowKind::Exit, InstFlags::FLOW_BREAK, Guard::Always, None, None, vec![]),
            mk(8, "EXIT", "EXIT", FlowKind::Exit, InstFlags::FLOW_BREAK, Guard::Always, None, None, vec![]),
        ];
        let rearm_cfg = build_cfg(&rearm_insts, None);
        let b2 = rearm_cfg.block_of_pc[2] as usize;
        assert!(
            rearm_cfg.blocks[b2].succs.iter().any(|&(d, k)| k == EdgeKind::ConvSync && d == rearm_cfg.block_of_pc[7]),
            "warp_rearm must propagate downstream BSSY #5 target #7 back onto BSYNC #2"
        );

        // 5) Shared callee called from two sites with disjoint barriers (kid=2064):
        //    `CallReturn` must NOT smear caller B4=-1 from site 2 back onto site 1 (or vice versa). Each CALL bakes its
        //    return address in R20 and the RET returns through R20, so the reference's ReturnProof proves the RET
        //    returns below both CALLs; a RET that names no register would land anywhere and carry B2 unarmed.
        //    0: BSSY B4 -> 4       (site 1 arms B4)
        //    1: MOV R20, <row 3>
        //    2: CALL.REL -> 9
        //    3: BSYNC B4
        //    4: BSSY B2 -> 8       (site 2 arms B2; B4 is unarmed here!)
        //    5: MOV R20, <row 7>
        //    6: CALL.REL -> 9
        //    7: BSYNC B2
        //    8: EXIT
        //    9: BSSY B0 -> 11      (shared callee)
        //    10: BSYNC B0
        //    11: RET R20
        let shared_callee = vec![
            mk(0, "BSSY", "BSSY", FlowKind::SetSync, InstFlags::empty(), Guard::Always, Some(4 * 16), Some(4), vec![]),
            bake(1, 20, 3),
            mk(2, "CALL", "CALL.REL.NOINC", FlowKind::Call, InstFlags::FLOW_BREAK, Guard::Always, Some(7 * 16), None, vec![]),
            mk(3, "BSYNC", "BSYNC", FlowKind::Sync, InstFlags::FLOW_BREAK, Guard::Always, None, Some(4), vec![]),
            mk(4, "BSSY", "BSSY", FlowKind::SetSync, InstFlags::empty(), Guard::Always, Some(4 * 16), Some(2), vec![]),
            bake(5, 20, 7),
            mk(6, "CALL", "CALL.REL.NOINC", FlowKind::Call, InstFlags::FLOW_BREAK, Guard::Always, Some(3 * 16), None, vec![]),
            mk(7, "BSYNC", "BSYNC", FlowKind::Sync, InstFlags::FLOW_BREAK, Guard::Always, None, Some(2), vec![]),
            mk(8, "EXIT", "EXIT", FlowKind::Exit, InstFlags::FLOW_BREAK, Guard::Always, None, None, vec![]),
            mk(9, "BSSY", "BSSY", FlowKind::SetSync, InstFlags::empty(), Guard::Always, Some(2 * 16), Some(0), vec![]),
            mk(10, "BSYNC", "BSYNC", FlowKind::Sync, InstFlags::FLOW_BREAK, Guard::Always, None, Some(0), vec![]),
            ret_r20(11),
        ];
        let sc_cfg = build_cfg(&shared_callee, None);
        assert!(sc_cfg.landing_ret_pcs.is_empty(), "the proven RET returns below its CALLs: {:?}", sc_cfg.landing_ret_pcs);
        assert!(sc_cfg.unresolved_bsync_pcs.is_empty(), "shared callee must not smear caller barriers: {:?}", sc_cfg.unresolved_bsync_pcs);
        assert!(sc_cfg.deep_call_pcs.is_empty(), "shared callee must not create fake call-depth recursion: {:?}", sc_cfg.deep_call_pcs);
    }

    #[test]
    fn issue_6047_cond_op_always_false_and_unresolved_collectives() {
        let mk = |idx: u32, mnemonic: &str, flow: FlowKind, flags: InstFlags, bt: Option<i64>| TypedInst {
            idx,
            addr: (idx as u64) * 16,
            raw: 0,
            variant_id: 0,
            variant_key: mnemonic.to_string(),
            mnemonic: mnemonic.to_string(),
            full_sig: mnemonic.to_string(),
            sig_key: mnemonic.to_string(),
            pipe: PipeClass::Cbu,
            latency_class: LatencyClass::BarrierOnly,
            cover_pipe: sass_ir::CoverPipe::None,
            read_cover_queue: sass_ir::ReadCoverQueue::None,
            guard: Guard::Always,
            ctrl: CtrlWord::empty(),
            flow,
            branch_target: bt,
            jump_abs_target: None,
            conv_bar: None,
            depbar_sb: None,
            depbar_threshold: None,
            depbar_set_mask: 0,
            warpgroup_depbar_threshold: None,
            syncs_init_addr: None,
            mbar_addr: None,
            ur_affine: None,
            mov_literal: None,
            carrier_move: None,
            flags,
            rendered_ops_mask: 0,
            accesses: Vec::new(),
        };
        // Unpaired ENDCOLLECTIVE and backward WARPSYNC.COLLECTIVE must be flagged,
        // while COND_OP_ALWAYS_FALSE branch must fall through cleanly.
        let prog = vec![
            mk(0, "ENDCOLLECTIVE", FlowKind::CollectiveEnd, InstFlags::empty(), None),
            mk(1, "BRA", FlowKind::Branch { conditional: false }, InstFlags::FLOW_BREAK | InstFlags::COND_OP_ALWAYS_FALSE, Some(-16)),
            mk(2, "EXIT", FlowKind::Exit, InstFlags::FLOW_BREAK, None),
        ];
        let cfg = build_cfg(&prog, None);
        assert!(cfg.unresolved_collective_pcs.contains(&0));
        let b1 = cfg.block_of_pc[1] as usize;
        let b2 = cfg.block_of_pc[2] as usize;
        assert!(cfg.blocks[b1].succs.iter().any(|&(d, k)| d == b2 as u32 && k == EdgeKind::Fallthrough));
        assert!(cfg.reachable_from_entry0[b2], "COND_OP_ALWAYS_FALSE branch must reach fallthrough");
    }

    #[test]
    fn issue_6071_items4_and_7_collectives_and_cond_false_ret() {
        let p0 = Access {
            cell: CellId::Pred(0),
            port: PortId::Guard,
            kind: AccessKind::Use,
            flags: AccessFlags::PRED_DATA,
            reuse_slot: None,
            reuse_flagged: false,
        };
        // Item 4a: branch bypassing WARPSYNC.COLLECTIVE into ENDCOLLECTIVE must mark ENDCOLLECTIVE unresolved.
        let bypass_prog = vec![
            mk(0, "BRA", "BRA", FlowKind::Branch { conditional: true }, InstFlags::BRANCH_CONDITIONAL | InstFlags::FLOW_BREAK, Guard::Pred { cell: CellId::Pred(0), negated: false, uniform: false }, Some(3 * 16), None, vec![p0]),
            mk(1, "WARPSYNC", "WARPSYNC.COLLECTIVE", FlowKind::CollectiveStart, InstFlags::empty(), Guard::Always, Some(3 * 16), None, vec![]),
            mk(2, "IADD3", "IADD3", FlowKind::Fallthrough, InstFlags::empty(), Guard::Always, None, None, vec![]),
            mk(3, "ENDCOLLECTIVE", "ENDCOLLECTIVE", FlowKind::CollectiveEnd, InstFlags::empty(), Guard::Always, None, None, vec![]),
            mk(4, "EXIT", "EXIT", FlowKind::Exit, InstFlags::FLOW_BREAK, Guard::Always, None, None, vec![]),
        ];
        let bypass_cfg = build_cfg(&bypass_prog, None);
        assert!(bypass_cfg.unresolved_collective_pcs.contains(&3), "bypassed ENDCOLLECTIVE must be flagged: {:?}", bypass_cfg.unresolved_collective_pcs);

        // Item 4b: guarded @P0 WARPSYNC.COLLECTIVE leaves ENDCOLLECTIVE bypassable.
        let guarded_prog = vec![
            mk(0, "WARPSYNC", "WARPSYNC.COLLECTIVE", FlowKind::CollectiveStart, InstFlags::empty(), Guard::Pred { cell: CellId::Pred(0), negated: false, uniform: false }, Some(2 * 16), None, vec![p0]),
            mk(1, "IADD3", "IADD3", FlowKind::Fallthrough, InstFlags::empty(), Guard::Always, None, None, vec![]),
            mk(2, "ENDCOLLECTIVE", "ENDCOLLECTIVE", FlowKind::CollectiveEnd, InstFlags::empty(), Guard::Always, None, None, vec![]),
            mk(3, "EXIT", "EXIT", FlowKind::Exit, InstFlags::FLOW_BREAK, Guard::Always, None, None, vec![]),
        ];
        let guarded_cfg = build_cfg(&guarded_prog, None);
        assert!(guarded_cfg.unresolved_collective_pcs.contains(&2), "guarded WARPSYNC.COLLECTIVE must be flagged: {:?}", guarded_cfg.unresolved_collective_pcs);

        // Item 4c: disjoint if/else branches; only the unpaired else-arm ENDCOLLECTIVE is unresolved.
        let disjoint_prog = vec![
            mk(0, "BRA", "BRA", FlowKind::Branch { conditional: true }, InstFlags::BRANCH_CONDITIONAL | InstFlags::FLOW_BREAK, Guard::Pred { cell: CellId::Pred(0), negated: true, uniform: false }, Some(4 * 16), None, vec![p0]),
            mk(1, "WARPSYNC", "WARPSYNC.COLLECTIVE", FlowKind::CollectiveStart, InstFlags::empty(), Guard::Always, Some(4 * 16), None, vec![]),
            mk(2, "ENDCOLLECTIVE", "ENDCOLLECTIVE", FlowKind::CollectiveEnd, InstFlags::empty(), Guard::Always, None, None, vec![]),
            mk(3, "BRA", "BRA", FlowKind::Branch { conditional: false }, InstFlags::FLOW_BREAK, Guard::Always, Some(2 * 16), None, vec![]),
            mk(4, "ENDCOLLECTIVE", "ENDCOLLECTIVE", FlowKind::CollectiveEnd, InstFlags::empty(), Guard::Always, None, None, vec![]),
            mk(5, "EXIT", "EXIT", FlowKind::Exit, InstFlags::FLOW_BREAK, Guard::Always, None, None, vec![]),
        ];
        let disjoint_cfg = build_cfg(&disjoint_prog, None);
        assert_eq!(disjoint_cfg.unresolved_collective_pcs, vec![4]);
        let b4 = disjoint_cfg.block_of_pc[4] as usize;
        assert!(!disjoint_cfg.blocks[b4].succs.iter().any(|&(_, k)| k == EdgeKind::ConvSync));

        // Item 4d: cleanly nested collectives without fallthrough (0..=6 -> ENDCOLLECTIVE at 2 ConvSync to 4 -> EXIT at 3;
        // 4 -> ENDCOLLECTIVE ConvSync to 0 and 6).
        let nested_prog = vec![
            mk(0, "WARPSYNC", "WARPSYNC.COLLECTIVE", FlowKind::CollectiveStart, InstFlags::empty(), Guard::Always, Some(6 * 16), None, vec![]),
            mk(1, "WARPSYNC", "WARPSYNC.COLLECTIVE", FlowKind::CollectiveStart, InstFlags::empty(), Guard::Always, Some(3 * 16), None, vec![]),
            mk(2, "ENDCOLLECTIVE", "ENDCOLLECTIVE", FlowKind::CollectiveEnd, InstFlags::empty(), Guard::Always, None, None, vec![]),
            mk(3, "EXIT", "EXIT", FlowKind::Exit, InstFlags::FLOW_BREAK, Guard::Always, None, None, vec![]),
            mk(4, "ENDCOLLECTIVE", "ENDCOLLECTIVE", FlowKind::CollectiveEnd, InstFlags::empty(), Guard::Always, None, None, vec![]),
            mk(5, "EXIT", "EXIT", FlowKind::Exit, InstFlags::FLOW_BREAK, Guard::Always, None, None, vec![]),
            mk(6, "EXIT", "EXIT", FlowKind::Exit, InstFlags::FLOW_BREAK, Guard::Always, None, None, vec![]),
        ];
        let nested_cfg = build_cfg(&nested_prog, None);
        assert!(nested_cfg.unresolved_collective_pcs.is_empty(), "nested collectives must pair: {:?}", nested_cfg.unresolved_collective_pcs);
        let b0_n = nested_cfg.block_of_pc[0];
        let b1_n = nested_cfg.block_of_pc[1];
        let b2_n = nested_cfg.block_of_pc[2];
        let b4_n = nested_cfg.block_of_pc[4];
        let b6_n = nested_cfg.block_of_pc[6];
        assert!(!nested_cfg.blocks[b4_n as usize].preds.iter().any(|&(_, k)| k == EdgeKind::Fallthrough), "b4 must not have Fallthrough pred");
        assert!(nested_cfg.blocks[b2_n as usize].succs.contains(&(b4_n, EdgeKind::ConvSync)));
        assert!(nested_cfg.blocks[b2_n as usize].succs.contains(&(b1_n, EdgeKind::ConvSync)));
        assert!(nested_cfg.blocks[b4_n as usize].succs.contains(&(b0_n, EdgeKind::ConvSync)));
        assert!(nested_cfg.blocks[b4_n as usize].succs.contains(&(b6_n, EdgeKind::ConvSync)));
        assert!(!nested_cfg.blocks[b4_n as usize].succs.contains(&(b1_n, EdgeKind::ConvSync)));

        // Item 4a: BSSY/BSYNC jumping directly to ENDCOLLECTIVE bypasses WARPSYNC.COLLECTIVE -> must refuse.
        let bssy_bypass_prog = vec![
            mk(0, "BSSY", "BSSY", FlowKind::SetSync, InstFlags::empty(), Guard::Always, Some(3 * 16), Some(0), vec![]),
            mk(1, "BSYNC", "BSYNC", FlowKind::Sync, InstFlags::FLOW_BREAK, Guard::Always, None, Some(0), vec![]),
            mk(2, "WARPSYNC", "WARPSYNC.COLLECTIVE", FlowKind::CollectiveStart, InstFlags::empty(), Guard::Always, Some(2 * 16), None, vec![]),
            mk(3, "ENDCOLLECTIVE", "ENDCOLLECTIVE", FlowKind::CollectiveEnd, InstFlags::empty(), Guard::Always, None, None, vec![]),
            mk(4, "EXIT", "EXIT", FlowKind::Exit, InstFlags::FLOW_BREAK, Guard::Always, None, None, vec![]),
        ];
        let bssy_bypass_cfg = build_cfg(&bssy_bypass_prog, None);
        assert!(bssy_bypass_cfg.unresolved_collective_pcs.contains(&3), "BSYNC bypass into ENDCOLLECTIVE must refuse");
        let b3_by = bssy_bypass_cfg.block_of_pc[3] as usize;
        assert!(!bssy_bypass_cfg.blocks[b3_by].succs.iter().any(|&(_, k)| k == EdgeKind::ConvSync));

        // Unreachable dead NOP padding before ENDCOLLECTIVE is not an executable bypass,
        // while an unreachable non-NOP instruction IS an executable bypass.
        let dead_nop_prog = vec![
            mk(0, "WARPSYNC", "WARPSYNC.COLLECTIVE", FlowKind::CollectiveStart, InstFlags::empty(), Guard::Always, Some(4 * 16), None, vec![]),
            mk(1, "BRA", "BRA", FlowKind::Branch { conditional: false }, InstFlags::FLOW_BREAK, Guard::Always, Some(2 * 16), None, vec![]),
            mk(2, "NOP", "NOP", FlowKind::Fallthrough, InstFlags::IS_NOP, Guard::Always, None, None, vec![]),
            mk(3, "ENDCOLLECTIVE", "ENDCOLLECTIVE", FlowKind::CollectiveEnd, InstFlags::empty(), Guard::Always, None, None, vec![]),
            mk(4, "EXIT", "EXIT", FlowKind::Exit, InstFlags::FLOW_BREAK, Guard::Always, None, None, vec![]),
        ];
        let dead_nop_cfg = build_cfg(&dead_nop_prog, None);
        assert!(dead_nop_cfg.unresolved_collective_pcs.is_empty(), "dead NOP padding must not false-refuse collective: {:?}", dead_nop_cfg.unresolved_collective_pcs);

        let dead_nonnop_prog = vec![
            mk(0, "WARPSYNC", "WARPSYNC.COLLECTIVE", FlowKind::CollectiveStart, InstFlags::empty(), Guard::Always, Some(4 * 16), None, vec![]),
            mk(1, "BRA", "BRA", FlowKind::Branch { conditional: false }, InstFlags::FLOW_BREAK, Guard::Always, Some(2 * 16), None, vec![]),
            mk(2, "MOV", "MOV", FlowKind::Fallthrough, InstFlags::empty(), Guard::Always, None, None, vec![]),
            mk(3, "ENDCOLLECTIVE", "ENDCOLLECTIVE", FlowKind::CollectiveEnd, InstFlags::empty(), Guard::Always, None, None, vec![]),
            mk(4, "EXIT", "EXIT", FlowKind::Exit, InstFlags::FLOW_BREAK, Guard::Always, None, None, vec![]),
        ];
        let dead_nonnop_cfg = build_cfg(&dead_nonnop_prog, None);
        assert!(dead_nonnop_cfg.unresolved_collective_pcs.contains(&3), "unreachable non-NOP entry bypassing WARPSYNC.COLLECTIVE must refuse");

        // Item 7: COND_OP_ALWAYS_FALSE on RET creates no CallReturn edge and is not flagged as unauth_ret.
        let ret_prog = vec![
            mk(0, "CALL", "CALL.REL.NOINC", FlowKind::Call, InstFlags::FLOW_BREAK, Guard::Always, Some(2 * 16), None, vec![]),
            mk(1, "EXIT", "EXIT", FlowKind::Exit, InstFlags::FLOW_BREAK, Guard::Always, None, None, vec![]),
            mk(2, "NOP", "NOP", FlowKind::Fallthrough, InstFlags::empty(), Guard::Always, None, None, vec![]),
            mk(3, "RET", "RET", FlowKind::Ret, InstFlags::FLOW_BREAK | InstFlags::COND_OP_ALWAYS_FALSE, Guard::Always, None, None, vec![]),
            mk(4, "EXIT", "EXIT", FlowKind::Exit, InstFlags::FLOW_BREAK, Guard::Always, None, None, vec![]),
        ];
        let ret_cfg = build_cfg(&ret_prog, None);
        assert!(ret_cfg.unauth_ret_pcs.is_empty(), "never-taken RET must not trigger unauth_ret: {:?}", ret_cfg.unauth_ret_pcs);
        let b3 = ret_cfg.block_of_pc[3] as usize;
        assert!(!ret_cfg.blocks[b3].succs.iter().any(|&(_, k)| k == EdgeKind::CallReturn));
    }

    /// sb-raw and sb-war: the ENDCOLLECTIVE's back edge entered the block that ends with the
    /// WARPSYNC.COLLECTIVE, so a wait on a row before the W, in straight line, looked as if it lay on the loop
    /// path. Python's build_cfg makes the W row a leader, and the back edge then enters at the W itself.
    #[test]
    fn issue_6095_collective_back_edge_enters_at_the_warpsync() {
        let prog = vec![
            mk(0, "LDG", "LDG.E", FlowKind::Fallthrough, InstFlags::empty(), Guard::Always, None, None, vec![]),
            mk(1, "IADD3", "IADD3", FlowKind::Fallthrough, InstFlags::empty(), Guard::Always, None, None, vec![]),
            mk(2, "WARPSYNC", "WARPSYNC.COLLECTIVE", FlowKind::CollectiveStart, InstFlags::empty(), Guard::Always, Some((5 - 2) * 16), None, vec![]),
            mk(3, "SHFL", "SHFL.IDX", FlowKind::Fallthrough, InstFlags::empty(), Guard::Always, None, None, vec![]),
            mk(4, "ENDCOLLECTIVE", "ENDCOLLECTIVE", FlowKind::CollectiveEnd, InstFlags::empty(), Guard::Always, None, None, vec![]),
            mk(5, "EXIT", "EXIT", FlowKind::Exit, InstFlags::FLOW_BREAK, Guard::Always, None, None, vec![]),
        ];
        let cfg = build_cfg(&prog, None);
        assert!(cfg.unresolved_collective_pcs.is_empty(), "the region must pair: {:?}", cfg.unresolved_collective_pcs);
        let (bw, bpre) = (cfg.block_of_pc[2], cfg.block_of_pc[1]);
        assert_ne!(bw, bpre, "the W row must start its own block");
        assert_eq!(cfg.blocks[bw as usize].start_pc, 2);
        assert!(cfg.blocks[bpre as usize].succs.contains(&(bw, EdgeKind::Fallthrough)));
        let be = cfg.block_of_pc[4] as usize;
        assert!(cfg.blocks[be].succs.contains(&(bw, EdgeKind::ConvSync)), "the back edge must enter at the W row");
        assert!(cfg.blocks[be].succs.contains(&(cfg.block_of_pc[5], EdgeKind::ConvSync)));
        assert!(!cfg.blocks[be].succs.iter().any(|&(d, _)| d == bpre), "no edge may enter the rows before the W");
    }

    #[test]
    fn issue_6095_rets_that_land_anywhere() {
        let p0 = Guard::Pred { cell: CellId::Pred(0), negated: false, uniform: false };
        let p1 = Guard::Pred { cell: CellId::Pred(1), negated: false, uniform: false };
        let cond = InstFlags::BRANCH_CONDITIONAL | InstFlags::FLOW_BREAK;
        let brk = InstFlags::FLOW_BREAK;
        // 1) A function that returns itself (`barrier_flow._pair_walk`'s `toplevel()`): its RET lands anywhere with
        //    the entry state, where B0 is unarmed, so the BSYNC B0 the BSSY pairs becomes unresolved, as the
        //    reference reads it. An EXIT in the RET's place keeps the BSYNC paired.
        //    0: @P0 BRA -> 5;  1: BSSY B0 -> 4;  2: @P1 BRA -> 3;  3: BSYNC B0;  4: EXIT;  5: RET (or EXIT)
        let own_ret = |last: TypedInst| {
            vec![
                mk(0, "BRA", "BRA", FlowKind::Branch { conditional: true }, cond, p0, Some(5 * 16), None, vec![]),
                mk(1, "BSSY", "BSSY", FlowKind::SetSync, InstFlags::empty(), Guard::Always, Some(3 * 16), Some(0), vec![]),
                mk(2, "BRA", "BRA", FlowKind::Branch { conditional: true }, cond, p1, Some(16), None, vec![]),
                mk(3, "BSYNC", "BSYNC", FlowKind::Sync, brk, Guard::Always, None, Some(0), vec![]),
                mk(4, "EXIT", "EXIT", FlowKind::Exit, brk, Guard::Always, None, None, vec![]),
                last,
            ]
        };
        let ret = build_cfg(&own_ret(mk(5, "RET", "RET.REL.NODEC", FlowKind::Ret, brk, Guard::Always, None, None, vec![])), None);
        assert_eq!(ret.landing_ret_pcs, vec![5], "a RET the entry reaches lands anywhere");
        assert_eq!(ret.unresolved_bsync_pcs, vec![3], "the landing RET's unarmed B0 reaches the BSYNC");
        let exit = build_cfg(&own_ret(mk(5, "EXIT", "EXIT", FlowKind::Exit, brk, Guard::Always, None, None, vec![])), None);
        assert!(exit.landing_ret_pcs.is_empty() && exit.unresolved_bsync_pcs.is_empty(), "{:?}", exit.unresolved_bsync_pcs);

        // 2) A proven callee RET returns to its CALL, unless the function has a transfer no walk follows: the
        //    reference reads every indirect branch so (its callers file no jump-table landings), so the RET lands
        //    anywhere although this CFG resolved the BRX from its landings.
        //    0: MOV R20, <row 2>;  1: CALL.REL -> 4;  2: BRX (lands at 3) or a NOP;  3: EXIT;  4: RET R20
        let callee = |third: TypedInst| {
            vec![
                bake(0, 20, 2),
                mk(1, "CALL", "CALL.REL", FlowKind::Call, brk, Guard::Always, Some(3 * 16), None, vec![]),
                third,
                mk(3, "EXIT", "EXIT", FlowKind::Exit, brk, Guard::Always, None, None, vec![]),
                ret_r20(4),
            ]
        };
        let mut landings = ahash::AHashMap::new();
        landings.insert(2u32, vec![3u32]);
        let brx = mk(2, "BRX", "BRX", FlowKind::IndirectBranch, brk, Guard::Always, None, None, vec![]);
        let with_brx = build_cfg_with_options(&callee(brx), None, false, Some(&landings));
        assert!(with_brx.opaque_indirect_pcs.is_empty(), "the BRX resolves to its landing");
        assert_eq!(with_brx.landing_ret_pcs, vec![4], "an indirect branch makes every RET land anywhere");
        let nop = mk(2, "NOP", "NOP", FlowKind::Fallthrough, InstFlags::empty(), Guard::Always, None, None, vec![]);
        let plain = build_cfg(&callee(nop), None);
        assert!(plain.landing_ret_pcs.is_empty(), "a proven callee RET returns: {:?}", plain.landing_ret_pcs);

        // 3) The reference files landings only for a BRX, BRXU or JMX (sass_sched/cfg.py:281): a JMXU stays opaque.
        let jmxu = mk(2, "JMXU", "JMXU", FlowKind::IndirectBranch, brk, Guard::Always, None, None, vec![]);
        let with_jmxu = build_cfg_with_options(&callee(jmxu), None, false, Some(&landings));
        assert_eq!(with_jmxu.opaque_indirect_pcs, vec![2], "a JMXU never follows a table");
    }

    /// An indirect branch that the walk from the entry never meets made every RET land anywhere.
    /// The reference's `rets` (sass_sched/cfg.py:1062-1090) takes that looseness from the entry walk alone, and its
    /// ReturnProof there reads no other transfer as a way into a callee. A callee whose own walk meets a BRX still
    /// lands its RETs, because ReturnProof's region ends at the BRX (barrier_flow.py:705-707). Each BRX files a
    /// landing, so the words-only CFG pairs the CALLs with their RETs, as an authenticated ELF does.
    ///
    /// The RETs here first named no register and no MOV baked a return address, so the
    /// reference's ReturnProof fails for each (`_RET_RE`, barrier_flow.py:881-884) and lands it anywhere
    /// (`unproven`, cfg.py:1052-1053): RET 4 in case 1, RETs 3 and 5 in case 2. With the bakes, only B's RET lands.
    #[test]
    fn issue_6095_a_brx_off_the_entry_walk_lands_only_its_callees_rets() {
        let brk = InstFlags::FLOW_BREAK;
        let call = |idx: u32, to: u32| {
            mk(idx, "CALL", "CALL.REL", FlowKind::Call, brk, Guard::Always, Some(((to - idx) * 16) as i64), None, vec![])
        };
        let exit = |idx: u32| mk(idx, "EXIT", "EXIT", FlowKind::Exit, brk, Guard::Always, None, None, vec![]);
        let brx = |idx: u32| mk(idx, "BRX", "BRX", FlowKind::IndirectBranch, brk, Guard::Always, None, None, vec![]);
        let ret = |idx: u32| mk(idx, "RET", "RET.REL.NODEC", FlowKind::Ret, brk, Guard::Always, None, None, vec![]);

        // 1) A BRX nothing reaches, landing at an EXIT nothing reaches, and a callee.
        //    0: CALL.REL -> 4;  1: EXIT;  2: BRX (lands at 3);  3: EXIT;  4: RET
        let mut landings = ahash::AHashMap::new();
        landings.insert(2u32, vec![3u32]);
        let apart = build_cfg_with_options(&[call(0, 4), exit(1), brx(2), exit(3), ret(4)], None, false, Some(&landings));
        assert!(apart.unauth_ret_pcs.is_empty(), "{:?}", apart.unauth_ret_pcs);
        assert_eq!(apart.landing_ret_pcs, vec![4], "a RET that names no register lands anywhere");
        //    0: MOV R20, <row 2>;  1: CALL.REL -> 5;  2: EXIT;  3: BRX (lands at 4);  4: EXIT;  5: RET R20
        let mut landings = ahash::AHashMap::new();
        landings.insert(3u32, vec![4u32]);
        let baked = [bake(0, 20, 2), call(1, 5), exit(2), brx(3), exit(4), ret_r20(5)];
        let apart = build_cfg_with_options(&baked, None, false, Some(&landings));
        assert!(apart.landing_ret_pcs.is_empty(), "the proven RET returns to its CALL: {:?}", apart.landing_ret_pcs);

        // 2) A BRX inside callee B lands B's RET.
        //    0: CALL.REL -> 3 (A);  1: CALL.REL -> 4 (B);  2: EXIT;  3: RET;  4: BRX (lands at 5);  5: RET
        let mut landings = ahash::AHashMap::new();
        landings.insert(4u32, vec![5u32]);
        let inside = build_cfg_with_options(&[call(0, 3), call(1, 4), exit(2), ret(3), brx(4), ret(5)], None, false, Some(&landings));
        assert!(inside.unauth_ret_pcs.is_empty(), "{:?}", inside.unauth_ret_pcs);
        assert_eq!(inside.landing_ret_pcs, vec![3, 5], "neither RET names a register");
        //    With A's RET proven, only the RET past the BRX lands anywhere. B's own walk stops at the unguarded BRX
        //    and follows no table (`raw_succ` holds none), so the landing at 7 is not inside a callee for
        //    `into_callee` (cfg.py:1041-1054, 1080-1084) under either caller.
        //    0: MOV R20, <row 2>;  1: CALL.REL -> 5 (A);  2: MOV R20, <row 4>;  3: CALL.REL -> 6 (B);  4: EXIT;
        //    5: RET R20;  6: BRX (lands at 7);  7: RET R20
        let mut landings = ahash::AHashMap::new();
        landings.insert(6u32, vec![7u32]);
        let baked = [bake(0, 20, 2), call(1, 5), bake(2, 20, 4), call(3, 6), exit(4), ret_r20(5), brx(6), ret_r20(7)];
        let inside = build_cfg_with_options(&baked, None, false, Some(&landings));
        assert_eq!(inside.landing_ret_pcs, vec![7], "only the RET past the BRX lands anywhere");
    }

    /// A callee RET lands anywhere unless the reference's `ReturnProof.proven`
    /// (barrier_flow.py:876-944) shows it returns below every CALL of its callee, and a callee RET.REL whose base is
    /// not the function's first pc lands too (sass_sched/cfg.py:1055-1061). Each case breaks one condition of a
    /// proven program. Base: 0: MOV R20, <row 2>;  1: CALL.REL -> 3;  2: EXIT;  3: IADD3 writes R4;  4: RET R20.
    #[test]
    fn issue_6095_a_callee_ret_lands_unless_the_return_proof_holds() {
        let brk = InstFlags::FLOW_BREAK;
        let call = |idx: u32, to: u32| {
            mk(idx, "CALL", "CALL.REL", FlowKind::Call, brk, Guard::Always, Some((to as i64 - idx as i64) * 16), None, vec![])
        };
        let exit = |idx: u32| mk(idx, "EXIT", "EXIT", FlowKind::Exit, brk, Guard::Always, None, None, vec![]);
        let write = |idx: u32, r: u8| {
            mk(idx, "IADD3", "IADD3", FlowKind::Fallthrough, InstFlags::empty(), Guard::Always, None, None, vec![reg(r, AccessKind::Def, 0, 0)])
        };
        let nop = |idx: u32| mk(idx, "NOP", "NOP", FlowKind::Fallthrough, InstFlags::IS_NOP, Guard::Always, None, None, vec![]);
        let landing = |insts: &[TypedInst]| build_cfg(insts, None).landing_ret_pcs;

        let base = vec![bake(0, 20, 2), call(1, 3), exit(2), write(3, 4), ret_r20(4)];
        assert!(landing(&base).is_empty(), "the proven RET returns below its CALL");

        // The RET names no register (`_RET_RE`).
        let mut no_reg = base.clone();
        no_reg[4] = mk(4, "RET", "RET.REL.NODEC", FlowKind::Ret, brk, Guard::Always, None, None, vec![]);
        assert_eq!(landing(&no_reg), vec![4]);

        // No MOV bakes the return address above the CALL (`_bake`), or the one there bakes another row.
        let mut no_bake = base.clone();
        no_bake[0] = nop(0);
        assert_eq!(landing(&no_bake), vec![4]);
        let mut wrong_row = base.clone();
        wrong_row[0] = bake(0, 20, 3);
        assert_eq!(landing(&wrong_row), vec![4]);

        // A row between the bake and the CALL writes the baked register.
        // 0: MOV R20, <row 3>;  1: IADD3 writes R20;  2: CALL.REL -> 4;  3: EXIT;  4: IADD3 writes R4;  5: RET R20
        let rebaked = vec![bake(0, 20, 3), write(1, 20), call(2, 4), exit(3), write(4, 4), ret_r20(5)];
        assert_eq!(landing(&rebaked), vec![5]);

        // The callee writes the register its RET returns through.
        let mut clobbered = base.clone();
        clobbered[3] = write(3, 20);
        assert_eq!(landing(&clobbered), vec![4]);

        // A one-call-site callee may bake the address itself, as ptxas does.
        // 0: NOP;  1: CALL.REL -> 3;  2: EXIT;  3: MOV R20, <row 2>;  4: RET R20
        let own_bake = vec![nop(0), call(1, 3), exit(2), bake(3, 20, 2), ret_r20(4)];
        assert!(landing(&own_bake).is_empty(), "the callee's own literal names the row below its CALL");

        // Code enters the callee other than by its CALL: a branch no path from the entry reaches lands in it, or a
        // row a branch lands on falls into it (`_entered_by_calls`).
        // 0: MOV R20, <row 2>;  1: CALL.REL -> 4;  2: EXIT;  3: BRA -> 5;  4: IADD3 writes R4;  5: RET R20
        let bra = |idx: u32, to: u32| {
            mk(idx, "BRA", "BRA", FlowKind::Branch { conditional: false }, brk, Guard::Always, Some((to as i64 - idx as i64) * 16), None, vec![])
        };
        let branched_in = vec![bake(0, 20, 2), call(1, 4), exit(2), bra(3, 5), write(4, 4), ret_r20(5)];
        assert_eq!(landing(&branched_in), vec![5]);
        // 0: MOV R20, <row 2>;  1: CALL.REL -> 5;  2: EXIT;  3: BRA -> 4;  4: NOP;  5: IADD3 writes R4;  6: RET R20
        let fallen_in = vec![bake(0, 20, 2), call(1, 5), exit(2), bra(3, 4), nop(4), write(5, 4), ret_r20(6)];
        assert_eq!(landing(&fallen_in), vec![6]);

        // A CALL inside the callee whose own callee writes the register: the address does not survive it.
        // 0: MOV R20, <row 2>;  1: CALL.REL -> 3 (F);  2: EXIT;  3: CALL.REL -> 5 (G);  4: RET R20;  5: IADD3 writes
        // R20 (or R4);  6: RET R20. G's RET lands in both, as no MOV bakes the address above its CALL.
        let nested = |g_writes: u8| vec![bake(0, 20, 2), call(1, 3), exit(2), call(3, 5), ret_r20(4), write(5, g_writes), ret_r20(6)];
        assert_eq!(landing(&nested(20)), vec![4, 6]);
        assert_eq!(landing(&nested(4)), vec![6]);

        // A RET.REL's base must name the function's first pc.
        let based = |base_row: i64| {
            let mut insts = base.clone();
            insts[4].branch_target = Some(base_row * 16 - 4 * 16);
            insts
        };
        assert!(landing(&based(0)).is_empty(), "RET.REL R20 0x0 returns from the function's first pc");
        assert_eq!(landing(&based(1)), vec![4], "a base past the first pc returns outside the baked rows");
        // A text also spells the first pc as a displacement from the RET (`RET.REL R20 -0x40` at 0x40), and the
        // reference reads both spellings (`first in (lit, pc + lit)`), but both are the word `based(0)` builds.
        // This word's base is -0x40, minus the RET's own pc, which is no pc of the function. The reference takes it
        // for the first pc in a text that spells pcs, so this pins the port's caution, not the reference.
        let mut minus_pc = base.clone();
        minus_pc[4].branch_target = Some(-4 * 16 - 4 * 16);
        assert_eq!(landing(&minus_pc), vec![4], "a base of -0x40 is not the function's first pc");
    }

    /// The reference's ReturnProof walk stops below a CALL whose callee never
    /// returns (`call_never_returns`, barrier_flow.py:777-789 and 892-893), so a RET it reaches only past one is not
    /// proven and lands anywhere. Rust walked past it and proved the RET.
    /// 0: MOV R20, <row 2>;  1: CALL.REL -> 4 (F);  2: CALL.REL -> 7 (T);  3: EXIT;  4: CALL.REL -> 7;  5: IADD3 writes
    /// R4;  6: RET R20;  7: EXIT. T never returns, and two CALLs enter it.
    #[test]
    fn issue_6095_a_ret_reached_only_past_a_call_that_never_returns_lands() {
        let brk = InstFlags::FLOW_BREAK;
        let call = |idx: u32, to: u32| {
            mk(idx, "CALL", "CALL.REL", FlowKind::Call, brk, Guard::Always, Some((to as i64 - idx as i64) * 16), None, vec![])
        };
        let exit = |idx: u32| mk(idx, "EXIT", "EXIT", FlowKind::Exit, brk, Guard::Always, None, None, vec![]);
        let write = |idx: u32, r: u8| {
            mk(idx, "IADD3", "IADD3", FlowKind::Fallthrough, InstFlags::empty(), Guard::Always, None, None, vec![reg(r, AccessKind::Def, 0, 0)])
        };
        let program = |t: TypedInst| vec![bake(0, 20, 2), call(1, 4), call(2, 7), exit(3), call(4, 7), write(5, 4), ret_r20(6), t];
        let landing = |insts: &[TypedInst]| build_cfg(insts, None).landing_ret_pcs;

        assert_eq!(landing(&program(exit(7))), vec![6], "F's RET follows a CALL whose callee never returns");
        // Control: when T returns, F's RET is proven. T's own RET lands, as no MOV bakes an address above its CALLs.
        let t_ret = mk(7, "RET", "RET.REL.NODEC", FlowKind::Ret, brk, Guard::Always, None, None, vec![reg(20, AccessKind::Use, 0, 0)]);
        assert_eq!(landing(&program(t_ret)), vec![7], "a CALL whose callee returns does not stop the walk");
        // The reference names only an unguarded CALL whose callee two or more
        // CALLs enter, so a guarded CALL into T, or T entered by one CALL alone, does not stop the walk.
        let mut guarded = program(exit(7));
        guarded[4].guard = Guard::Pred { cell: CellId::Pred(0), negated: false, uniform: false };
        assert!(landing(&guarded).is_empty(), "@P0 CALL T may be skipped, so F's RET is proven");
        let mut one_caller = program(exit(7));
        one_caller[2] = mk(2, "NOP", "NOP", FlowKind::Fallthrough, InstFlags::IS_NOP, Guard::Always, None, None, vec![]);
        assert!(landing(&one_caller).is_empty(), "one CALL enters T, so F's RET is proven");
    }

    /// The fix rows' parity: the reference's ReturnProof follows the return address through a 32-bit stack
    /// slot at R1 plus a literal and through a `MOV Rd, Rs` copy (`_carriers` and `_proven`, barrier_flow.py:669-689
    /// and 876-944). The port that followed neither landed callee RETs the reference proves, and Rust's verifier then
    /// reported up to 60,000 records more on NVIDIA's own schedules than before (kernel 4451, sm_100a), where Python
    /// reports none. The spill case is the reference's own (`test_retaddr._SPILL`):
    /// 0: MOV R0, <row 3>;  1: STL [R1+0x8c], R0;  2: CALL.REL -> 5;  3: IADD3 writes R2;  4: EXIT;  5: <callee>;
    /// 6: LDL R2, [R1+0x8c];  7: RET R2.
    #[test]
    fn issue_6095_a_return_address_moved_through_a_stack_slot_or_a_copy_is_proven() {
        let brk = InstFlags::FLOW_BREAK;
        let call = |idx: u32, to: u32| {
            mk(idx, "CALL", "CALL.REL", FlowKind::Call, brk, Guard::Always, Some((to as i64 - idx as i64) * 16), None, vec![])
        };
        let exit = |idx: u32| mk(idx, "EXIT", "EXIT", FlowKind::Exit, brk, Guard::Always, None, None, vec![]);
        let write = |idx: u32, r: u8| {
            mk(idx, "IADD3", "IADD3", FlowKind::Fallthrough, InstFlags::empty(), Guard::Always, None, None, vec![reg(r, AccessKind::Def, 0, 0)])
        };
        let nop = |idx: u32| mk(idx, "NOP", "NOP", FlowKind::Fallthrough, InstFlags::IS_NOP, Guard::Always, None, None, vec![]);
        let local = |idx: u32, store: bool, sig: &str, off: u32, width: u8, r: u8| {
            let data = reg(r, if store { AccessKind::Use } else { AccessKind::Def }, if store { 1 } else { 0 }, 0);
            let addr = reg(1, AccessKind::Use, if store { 0 } else { 1 }, 0);
            TypedInst {
                carrier_move: Some(CarrierMove::Local { store, off: Some(off), width, reg: Some(r) }),
                ..mk(idx, sig.split('.').next().unwrap(), sig, FlowKind::Fallthrough, InstFlags::empty(), Guard::Always, None, None, vec![data, addr])
            }
        };
        let ret = |idx: u32, r: u8| {
            let uses = vec![reg(r, AccessKind::Use, 0, 0), reg(r + 1, AccessKind::Use, 0, 1)];
            mk(idx, "RET", "RET.REL.NODEC", FlowKind::Ret, brk, Guard::Always, None, None, uses)
        };
        let landing = |insts: &[TypedInst]| build_cfg(insts, None).landing_ret_pcs;
        let spill = |callee: TypedInst| {
            vec![
                bake(0, 0, 3),
                local(1, true, "STL", 0x8c, 4, 0),
                call(2, 5),
                write(3, 2),
                exit(4),
                callee,
                local(6, false, "LDL", 0x8c, 4, 2),
                ret(7, 2),
            ]
        };

        assert!(landing(&spill(nop(5))).is_empty(), "the address rides the slot the call site spills it to");
        // The callee stores over the slot, over part of it, or moves the frame: the address is lost.
        assert_eq!(landing(&spill(local(5, true, "STL", 0x8c, 4, 5))), vec![7]);
        assert_eq!(landing(&spill(local(5, true, "STL.U8", 0x8d, 1, 5))), vec![7]);
        assert_eq!(landing(&spill(write(5, 1))), vec![7]);
        // No spill above the CALL leaves nothing in the slot.
        let mut unspilled = spill(nop(5));
        unspilled[1] = nop(1);
        assert_eq!(landing(&unspilled), vec![7]);

        // A callee that calls on saves its address in another register and copies it back:
        // 0: MOV R20, <row 2>;  1: CALL.REL -> 3;  2: EXIT;  3: MOV R16, R20;  4: IADD3 writes R20;
        // 5: MOV R20, R16;  6: RET R20.
        let copy = |idx: u32, dst: u8, src: u8| TypedInst {
            carrier_move: Some(CarrierMove::Copy { dst, src }),
            ..mk(idx, "MOV", "MOV", FlowKind::Fallthrough, InstFlags::empty(), Guard::Always, None, None,
                 vec![reg(dst, AccessKind::Def, 0, 0), reg(src, AccessKind::Use, 1, 0)])
        };
        let saved = |back: TypedInst| vec![bake(0, 20, 2), call(1, 3), exit(2), copy(3, 16, 20), write(4, 20), back, ret_r20(6)];
        assert!(landing(&saved(copy(5, 20, 16))).is_empty(), "the copy carries the address back to R20");
        assert_eq!(landing(&saved(nop(5))), vec![6], "without the copy back, R20 holds what row 4 wrote");
    }

    /// The fix rows' parity: the reference reads a row no evidence attests through its rules' guess
    /// (`classify_cached(t, allow_guess=True)`), and the port read it as writing anything. On sm_80 kernel 11369 a
    /// callee shared by 30 CALLs opens with `WARPSYNC R9`, which the decoder flags unattested, so its proven
    /// `RET.REL.NODEC R6` landed anywhere and Rust's records on NVIDIA's own schedule grew from 187 to 6,259. Such a
    /// row writes what it names, its reads included: 0: MOV R20, <row 2>;  1: CALL.REL -> 3;  2: EXIT;
    /// 3: <unattested row>;  4: RET R20.
    #[test]
    fn issue_6095_an_unattested_row_writes_only_the_registers_it_names() {
        let brk = InstFlags::FLOW_BREAK;
        let call = mk(1, "CALL", "CALL.REL", FlowKind::Call, brk, Guard::Always, Some(2 * 16), None, vec![]);
        let exit = mk(2, "EXIT", "EXIT", FlowKind::Exit, brk, Guard::Always, None, None, vec![]);
        let unattested = |flags: InstFlags, r: u8| {
            mk(3, "WARPSYNC", "WARPSYNC", FlowKind::Fallthrough, flags, Guard::Always, None, None, vec![reg(r, AccessKind::Use, 0, 0)])
        };
        let landing = |row3: TypedInst| build_cfg(&[bake(0, 20, 2), call.clone(), exit.clone(), row3, ret_r20(4)], None).landing_ret_pcs;

        for flags in [InstFlags::RW_UNATTESTED, InstFlags::RW_RULE_GUESSED] {
            assert!(landing(unattested(flags, 9)).is_empty(), "WARPSYNC R9 leaves R20 holding the address ({flags:?})");
            assert_eq!(landing(unattested(flags, 20)), vec![4], "a guessed row naming R20 may write it ({flags:?})");
        }
        // An attested read of R20 writes nothing.
        assert!(landing(unattested(InstFlags::empty(), 20)).is_empty());
    }

    /// sm_89 test_bfind: functions no CALL reaches follow the kernel's EXIT. Their RETs land anywhere, which opens
    /// the function, so `barrier_flow._pair_walk` walks a landing RET's block from an empty state and every unreached
    /// root unarmed. A helper with no BSSY then returns an unarmed B0, which reaches the BSYNC. Before, the pairing
    /// never walked these rows, so the BSYNC stayed paired and nothing drained or refused there.
    #[test]
    fn issue_6095_unreached_functions_land_and_enter_unarmed() {
        let brk = InstFlags::FLOW_BREAK;
        let exit = mk(0, "EXIT", "EXIT", FlowKind::Exit, brk, Guard::Always, None, None, vec![]);
        let ret = |idx: u32| mk(idx, "RET", "RET.REL.NODEC", FlowKind::Ret, brk, Guard::Always, None, None, vec![]);
        let bssy = |idx: u32| {
            mk(idx, "BSSY", "BSSY", FlowKind::SetSync, InstFlags::empty(), Guard::Always, Some(2 * 16), Some(0), vec![])
        };
        let bsync = |idx: u32| mk(idx, "BSYNC", "BSYNC", FlowKind::Sync, brk, Guard::Always, None, Some(0), vec![]);
        let flo = mk(1, "FLO", "FLO.U32", FlowKind::Fallthrough, InstFlags::empty(), Guard::Always, None, None, vec![]);

        // 0: EXIT;  1: FLO;  2: RET (a helper);  3: BSSY B0 -> 5;  4: BSYNC B0;  5: RET
        let helper = build_cfg(&[exit.clone(), flo, ret(2), bssy(3), bsync(4), ret(5)], None);
        assert_eq!(helper.landing_ret_pcs, vec![2, 5], "a RET no CALL reaches lands anywhere");
        assert_eq!(helper.unresolved_bsync_pcs, vec![4], "the helper's landing RET carries an unarmed B0 to the BSYNC");

        // Control: without the helper every path to the BSYNC passes its BSSY, so it stays paired although its own RET
        // lands, as the reference's entry state arms nothing but the BSSY kills it.
        // 0: EXIT;  1: BSSY B0 -> 3;  2: BSYNC B0;  3: RET
        let alone = build_cfg(&[exit, bssy(1), bsync(2), ret(3)], None);
        assert_eq!(alone.landing_ret_pcs, vec![3]);
        assert!(alone.unresolved_bsync_pcs.is_empty(), "{:?}", alone.unresolved_bsync_pcs);
    }

    /// The pairing walk stops at a visit cap, and the RET landings, unreached roots and re-arms
    /// it learns after its first fixed point run only below the cap. A capped walk kept a BSYNC paired that the
    /// reference, whose walk has no cap (barrier_flow.py:1435-1498), may read as unresolved. A capped walk now reads
    /// every live BSYNC as unresolved, reached or not, and keeps its BSSYs' targets as edges.
    /// 0: BSSY B0 -> 2;  1: BSYNC B0;  2: EXIT
    #[test]
    fn issue_6095_a_capped_pairing_walk_reads_every_bsync_unresolved() {
        let prog = vec![
            mk(0, "BSSY", "BSSY", FlowKind::SetSync, InstFlags::empty(), Guard::Always, Some(2 * 16), Some(0), vec![]),
            mk(1, "BSYNC", "BSYNC", FlowKind::Sync, InstFlags::FLOW_BREAK, Guard::Always, None, Some(0), vec![]),
            mk(2, "EXIT", "EXIT", FlowKind::Exit, InstFlags::FLOW_BREAK, Guard::Always, None, None, vec![]),
        ];
        let full = build_cfg(&prog, None);
        assert!(full.unresolved_bsync_pcs.is_empty(), "uncapped, the BSSY pairs the BSYNC: {:?}", full.unresolved_bsync_pcs);
        assert_eq!(full.bsync_pairing_cap, None);

        // One visit: the walk pairs the BSYNC in the entry block, then stops at its cap before the next block.
        crate::cfg::PAIRING_VISIT_CAP.with(|c| c.set(Some(1)));
        let capped = build_cfg(&prog, None);
        crate::cfg::PAIRING_VISIT_CAP.with(|c| c.set(None));
        assert_eq!(capped.unresolved_bsync_pcs, vec![1], "a capped walk reads the BSYNC as unresolved");
        assert_eq!(capped.bsync_pairing_cap, Some(1));
        let b1 = capped.block_of_pc[1] as usize;
        assert!(
            capped.blocks[b1].succs.contains(&(capped.block_of_pc[2], EdgeKind::ConvSync)),
            "the BSYNC keeps its BSSY's target: {:?}",
            capped.blocks[b1].succs
        );
    }

    /// An ENDCOLLECTIVE no WARPSYNC.COLLECTIVE region holds gets `own` None in the reference's `collective_regions`
    /// (barrier_flow.py:358-364), and its pairing walk reads it as landing anywhere (1101-1103). It lands here with B0
    /// unarmed, and the landing joins every block start, the one after the BSSY included (1147, 1439), so the BSYNC
    /// is unresolved. Rust's pairing walked the row as plain code and kept the BSYNC paired. A NOP in its place keeps it
    /// paired in both. 0: ENDCOLLECTIVE (or NOP);  1: BSSY B0 -> 3;  2: BSYNC B0;  3: EXIT
    #[test]
    fn issue_6095_an_unpaired_endcollective_lands_anywhere_in_the_pairing() {
        let prog = |first: TypedInst| {
            vec![
                first,
                mk(1, "BSSY", "BSSY", FlowKind::SetSync, InstFlags::empty(), Guard::Always, Some(2 * 16), Some(0), vec![]),
                mk(2, "BSYNC", "BSYNC", FlowKind::Sync, InstFlags::FLOW_BREAK, Guard::Always, None, Some(0), vec![]),
                mk(3, "EXIT", "EXIT", FlowKind::Exit, InstFlags::FLOW_BREAK, Guard::Always, None, None, vec![]),
            ]
        };
        let end = mk(0, "ENDCOLLECTIVE", "ENDCOLLECTIVE", FlowKind::CollectiveEnd, InstFlags::empty(), Guard::Always, None, None, vec![]);
        let unpaired = build_cfg(&prog(end), None);
        assert_eq!(unpaired.unresolved_collective_pcs, vec![0], "no region holds the ENDCOLLECTIVE");
        assert_eq!(unpaired.unresolved_bsync_pcs, vec![2], "its landing carries an unarmed B0 to the BSYNC");

        let nop = mk(0, "NOP", "NOP", FlowKind::Fallthrough, InstFlags::empty(), Guard::Always, None, None, vec![]);
        let plain = build_cfg(&prog(nop), None);
        assert!(plain.unresolved_bsync_pcs.is_empty(), "{:?}", plain.unresolved_bsync_pcs);
    }

    #[test]
    fn issue_6338_item11_and_21_call_writes_skips_dead_code_after_never_returning_call() {
        // 0: CALL f; 1: EXIT;
        // f@2: CALL fatal (2 callers: rows 2 and 7); 3: MOV R20, R20 (dead! overwrites RA if walked);
        // 4: RET R20;
        // fatal@5: EXIT;
        // 6: CALL f; 7: CALL fatal; 8: EXIT
        let mut call_f = mk(0, "CALL", "CALL.REL.NOINC", FlowKind::Call, InstFlags::FLOW_BREAK, Guard::Always, Some(2 * 16), None, vec![]);
        call_f.accesses = vec![];
        let mut exit1 = mk(1, "EXIT", "EXIT", FlowKind::Exit, InstFlags::FLOW_BREAK, Guard::Always, None, None, vec![]);
        let call_fatal_nested = mk(2, "CALL", "CALL.REL.NOINC", FlowKind::Call, InstFlags::FLOW_BREAK, Guard::Always, Some(3 * 16), None, vec![]);
        let mut dead_write = mk(3, "MOV", "MOV", FlowKind::Fallthrough, InstFlags::empty(), Guard::Always, None, None, vec![
            Access { cell: CellId::Reg(20), port: PortId::Dst { op: 0, word: 0 }, kind: AccessKind::Def, flags: AccessFlags::empty(), reuse_flagged: false, reuse_slot: None }
        ]);
        dead_write.accesses.shrink_to_fit();
        let ret_f = mk(4, "RET", "RET", FlowKind::Ret, InstFlags::FLOW_BREAK, Guard::Always, None, None, vec![
            Access { cell: CellId::Reg(20), port: PortId::Src { op: 0, word: 0 }, kind: AccessKind::Use, flags: AccessFlags::empty(), reuse_flagged: false, reuse_slot: None }
        ]);
        let fatal_exit = mk(5, "EXIT", "EXIT", FlowKind::Exit, InstFlags::FLOW_BREAK, Guard::Always, None, None, vec![]);
        let mut call_f2 = call_f.clone();
        call_f2.idx = 6;
        call_f2.addr = 6 * 16;
        call_f2.branch_target = Some((-4 * 16i64) as i64);
        let mut call_fatal2 = call_fatal_nested.clone();
        call_fatal2.idx = 7;
        call_fatal2.addr = 7 * 16;
        call_fatal2.branch_target = Some((-2 * 16i64) as i64);
        exit1.idx = 1;
        let exit8 = mk(8, "EXIT", "EXIT", FlowKind::Exit, InstFlags::FLOW_BREAK, Guard::Always, None, None, vec![]);
        let insts = vec![call_f, exit1, call_fatal_nested, dead_write, ret_f, fatal_exit, call_f2, call_fatal2, exit8];
        let row_of_addr: ahash::AHashMap<u64, u32> = insts.iter().map(|i| (i.addr, i.idx)).collect();
        let tgt_of = vec![Some(2), None, Some(5), None, None, None, Some(2), Some(5), None];
        let mut proof = crate::ret_proof::ReturnProof::new(&insts, &row_of_addr, tgt_of, Vec::new(), false);
        assert!(proof.definitely_never_returns_for_test(2));
        let cw = proof.call_writes_for_test(0).expect("call_writes must resolve");
        assert!(!cw.contains(&20), "dead R20 write after never-returning nested CALL must be skipped");
    }

    /// sm_100a kernel 12385 (`compute_mode`) saves and restores its convergence barriers with BMOV, and no R/W
    /// annotation gives a BMOV's barrier operand an access, so the pairing never saw them: every BSYNC paired, and
    /// Rust's verify accepted P0 reads 3 to 5 cycles short that the reference's unresolved BSYNCs catch. The decoder
    /// now names the barrier a BMOV re-arms in `conv_bar`, and the pairing reads it as the reference reads the text
    /// (`barrier_flow._barrier_defs`): `BMOV.CLEAR Rd, Bn` and `BMOV Bn, Rs` each leave Bn a target nothing names.
    ///   0: BSSY B0 -> 4;  1: BMOV.32.CLEAR R14, B0;  2: BMOV.32 B0, R14;  3: BSYNC B0;  4: EXIT
    #[test]
    fn a_bmov_save_and_restore_leaves_the_bsync_unresolved() {
        let brk = InstFlags::FLOW_BREAK;
        let prog = |row1: TypedInst, row2: TypedInst| {
            vec![
                mk(0, "BSSY", "BSSY", FlowKind::SetSync, InstFlags::empty(), Guard::Always, Some(4 * 16), Some(0), vec![]),
                row1,
                row2,
                mk(3, "BSYNC", "BSYNC", FlowKind::Sync, brk, Guard::Always, None, Some(0), vec![]),
                mk(4, "EXIT", "EXIT", FlowKind::Exit, brk, Guard::Always, None, None, vec![]),
            ]
        };
        let save = mk(1, "BMOV", "BMOV.32.CLEAR", FlowKind::Fallthrough, InstFlags::empty(), Guard::Always, None, Some(0),
                      vec![reg(14, AccessKind::Def, 0, 0)]);
        let restore = mk(2, "BMOV", "BMOV.32", FlowKind::Fallthrough, InstFlags::empty(), Guard::Always, None, Some(0),
                         vec![reg(14, AccessKind::Use, 0, 0)]);
        let nop = |idx| mk(idx, "NOP", "NOP", FlowKind::Fallthrough, InstFlags::empty(), Guard::Always, None, None, vec![]);
        let plain = build_cfg(&prog(nop(1), nop(2)), None);
        assert!(plain.unresolved_bsync_pcs.is_empty(), "the region pairs: {:?}", plain.unresolved_bsync_pcs);
        for (row1, row2, what) in [(save.clone(), nop(2), "the save"), (nop(1), restore.clone(), "the restore"),
                                   (save, restore, "both")] {
            let cfg = build_cfg(&prog(row1, row2), None);
            assert_eq!(cfg.unresolved_bsync_pcs, vec![3], "{what} leaves B0 a target nothing names");
        }
    }

    /// a BMOV the reference's text rule cannot parse and that names no barrier (`BMOV.32 R0, ???63`) re-arms
    /// every barrier, so the BSYNC after it lands anywhere, as after `R2B` with no barrier named.
    #[test]
    fn a_bmov_that_rearms_every_barrier_leaves_the_bsync_unresolved() {
        let brk = InstFlags::FLOW_BREAK;
        let prog = |row1: TypedInst| {
            vec![
                mk(0, "BSSY", "BSSY", FlowKind::SetSync, InstFlags::empty(), Guard::Always, Some(3 * 16), Some(0), vec![]),
                row1,
                mk(2, "BSYNC", "BSYNC", FlowKind::Sync, brk, Guard::Always, None, Some(0), vec![]),
                mk(3, "EXIT", "EXIT", FlowKind::Exit, brk, Guard::Always, None, None, vec![]),
            ]
        };
        let bmov = |flags| mk(1, "BMOV", "BMOV.32", FlowKind::Fallthrough, flags, Guard::Always, None, None,
                              vec![reg(0, AccessKind::Def, 0, 0)]);
        let named_nothing = build_cfg(&prog(bmov(InstFlags::empty())), None);
        assert!(named_nothing.unresolved_bsync_pcs.is_empty(), "{:?}", named_nothing.unresolved_bsync_pcs);
        let every = build_cfg(&prog(bmov(InstFlags::BMOV_REARMS_EVERY_BAR)), None);
        assert_eq!(every.unresolved_bsync_pcs, vec![2]);
    }

    /// The reference re-arms through a BMOV whatever its guard (barrier_flow._pair_walk gens it, and only an
    /// unguarded one kills), so even `@!PT BMOV.32 B0, R2` leaves B0 a target nothing names.
    #[test]
    fn a_never_run_bmov_still_rearms_its_barrier() {
        let brk = InstFlags::FLOW_BREAK;
        let insts = vec![
            mk(0, "BSSY", "BSSY", FlowKind::SetSync, InstFlags::empty(), Guard::Always, Some(3 * 16), Some(0), vec![]),
            mk(1, "BMOV", "BMOV.32", FlowKind::Fallthrough, InstFlags::empty(), Guard::Never, None, Some(0),
               vec![reg(2, AccessKind::Use, 0, 0)]),
            mk(2, "BSYNC", "BSYNC", FlowKind::Sync, brk, Guard::Always, None, Some(0), vec![]),
            mk(3, "EXIT", "EXIT", FlowKind::Exit, brk, Guard::Always, None, None, vec![]),
        ];
        assert_eq!(build_cfg(&insts, None).unresolved_bsync_pcs, vec![2]);

        // The same BMOV inside a callee re-arms B0 for the caller too, as the reference's `ret_edges` carry every
        // callee gen back.
        // 0: BSSY B0 -> 4;  1: MOV R20, <row 3>;  2: CALL.REL -> 5;  3: BSYNC B0;  4: EXIT;  5: @!PT BMOV;  6: RET R20
        // The RET returns through R20, so it is proven and only the callee summary carries the BMOV back.
        let called = vec![
            mk(0, "BSSY", "BSSY", FlowKind::SetSync, InstFlags::empty(), Guard::Always, Some(4 * 16), Some(0), vec![]),
            bake(1, 20, 3),
            mk(2, "CALL", "CALL.REL.NOINC", FlowKind::Call, brk, Guard::Always, Some(3 * 16), None, vec![]),
            mk(3, "BSYNC", "BSYNC", FlowKind::Sync, brk, Guard::Always, None, Some(0), vec![]),
            mk(4, "EXIT", "EXIT", FlowKind::Exit, brk, Guard::Always, None, None, vec![]),
            mk(5, "BMOV", "BMOV.32", FlowKind::Fallthrough, InstFlags::empty(), Guard::Never, None, Some(0),
               vec![reg(2, AccessKind::Use, 0, 0)]),
            ret_r20(6),
        ];
        assert_eq!(build_cfg(&called, None).unresolved_bsync_pcs, vec![3], "the callee's BMOV reaches the BSYNC");
    }

    /// A BMOV's re-arm is a definition of its own in the reference (barrier_flow.py: `bit()` per gen), never the
    /// entry bit its trap proof needs (`add & entry`), so a re-arm that reaches a BPT.TRAP proves nothing: the trap
    /// may return, and the BSYNC its fall-through reaches still lands anywhere.
    #[test]
    fn a_bmov_rearm_that_reaches_a_trap_does_not_prove_the_trap_never_returns() {
        let brk = InstFlags::FLOW_BREAK;
        let cond = InstFlags::BRANCH_CONDITIONAL | brk;
        let pred = |p| Guard::Pred { cell: CellId::Pred(p), negated: false, uniform: false };
        let nop = |idx| mk(idx, "NOP", "NOP", FlowKind::Fallthrough, InstFlags::empty(), Guard::Always, None, None, vec![]);
        let insts = vec![
            mk(0, "BSSY", "BSSY", FlowKind::SetSync, InstFlags::empty(), Guard::Always, Some(10 * 16), Some(0), vec![]),
            mk(1, "BRA", "BRA", FlowKind::Branch { conditional: false }, brk, Guard::Always, Some(4 * 16), None, vec![]),
            // entered only by row 9's back edge
            mk(2, "BMOV", "BMOV.32", FlowKind::Fallthrough, InstFlags::empty(), Guard::Always, None, Some(0),
               vec![reg(2, AccessKind::Use, 0, 0)]),
            mk(3, "BRA", "BRA", FlowKind::Branch { conditional: true }, cond, pred(2), Some(16), None, vec![]),
            mk(4, "BPT", "BPT.TRAP", FlowKind::Trap, brk, Guard::Always, None, None, vec![]),
            nop(5),
            mk(6, "BSYNC", "BSYNC", FlowKind::Sync, brk, Guard::Always, None, Some(0), vec![]),
            nop(7),
            nop(8),
            mk(9, "BRA", "BRA", FlowKind::Branch { conditional: true }, cond, pred(1), Some(-7 * 16), None, vec![]),
            mk(10, "EXIT", "EXIT", FlowKind::Exit, brk, Guard::Always, None, None, vec![]),
        ];
        let cfg = build_cfg(&insts, None);
        let trap = cfg.block_of_pc[4] as usize;
        assert!(
            cfg.blocks[trap].succs.iter().any(|&(_, k)| k == EdgeKind::Fallthrough),
            "the trap may return, so it keeps its fall-through"
        );
        assert_eq!(cfg.unresolved_bsync_pcs, vec![6], "B0 re-armed by row 2 reaches the BSYNC through the trap");
    }

    /// The reference ends a block at every BSSY and BMOV row (barrier_flow.py:1147-1149), so its trap proof starts
    /// from the state at the trap, after a BMOV in the trap's own block, and that BMOV's bit is no entry bit.
    #[test]
    fn a_bmov_in_the_traps_own_block_does_not_prove_the_trap_never_returns() {
        let brk = InstFlags::FLOW_BREAK;
        let cond = InstFlags::BRANCH_CONDITIONAL | brk;
        let pred = |p| Guard::Pred { cell: CellId::Pred(p), negated: false, uniform: false };
        let insts = vec![
            mk(0, "BRA", "BRA", FlowKind::Branch { conditional: true }, cond, pred(0), Some(4 * 16), None, vec![]),
            mk(1, "BMOV", "BMOV.32", FlowKind::Fallthrough, InstFlags::empty(), Guard::Always, None, Some(0),
               vec![reg(2, AccessKind::Use, 0, 0)]),
            mk(2, "BPT", "BPT.TRAP", FlowKind::Trap, brk, Guard::Always, None, None, vec![]),
            mk(3, "BSYNC", "BSYNC", FlowKind::Sync, brk, Guard::Always, None, Some(0), vec![]),
            mk(4, "BSSY", "BSSY", FlowKind::SetSync, InstFlags::empty(), Guard::Always, Some(3 * 16), Some(0), vec![]),
            mk(5, "BRA", "BRA", FlowKind::Branch { conditional: true }, cond, pred(1), Some(-2 * 16), None, vec![]),
            mk(6, "BSYNC", "BSYNC", FlowKind::Sync, brk, Guard::Always, None, Some(0), vec![]),
            mk(7, "EXIT", "EXIT", FlowKind::Exit, brk, Guard::Always, None, None, vec![]),
        ];
        let cfg = build_cfg(&insts, None);
        let trap = cfg.block_of_pc[2] as usize;
        assert!(
            cfg.blocks[trap].succs.iter().any(|&(_, k)| k == EdgeKind::Fallthrough),
            "the trap may return, so it keeps its fall-through"
        );
        assert_eq!(cfg.unresolved_bsync_pcs, vec![3, 6], "row 1's re-arm of B0 reaches both BSYNCs");
    }

    /// The reference's re-arm walk counts a BMOV's bit as it counts a BSSY's (barrier_flow.py:1387-1419), so a
    /// lane that leaves the region and re-arms B0 with a BMOV leaves the BSYNC unresolved, with or without a second
    /// BSSY of B0 and whether the walk finishes or aborts.
    #[test]
    fn a_bmov_re_arm_by_a_lane_that_left_the_region_leaves_the_bsync_unresolved() {
        let brk = InstFlags::FLOW_BREAK;
        let cond = InstFlags::BRANCH_CONDITIONAL | brk;
        let pred = |p| Guard::Pred { cell: CellId::Pred(p), negated: false, uniform: false };
        let bmov = |idx| {
            mk(idx, "BMOV", "BMOV.32", FlowKind::Fallthrough, InstFlags::empty(), Guard::Always, None, Some(0),
               vec![reg(2, AccessKind::Use, 0, 0)])
        };
        let head = |rows: &mut Vec<TypedInst>| {
            rows.push(mk(0, "BSSY", "BSSY", FlowKind::SetSync, InstFlags::empty(), Guard::Always, Some(3 * 16), Some(0), vec![]));
            rows.push(mk(1, "BRA", "BRA", FlowKind::Branch { conditional: true }, cond, pred(0), Some(3 * 16), None, vec![]));
            rows.push(mk(2, "BSYNC", "BSYNC", FlowKind::Sync, brk, Guard::Always, None, Some(0), vec![]));
            rows.push(mk(3, "EXIT", "EXIT", FlowKind::Exit, brk, Guard::Always, None, None, vec![]));
        };

        // No second BSSY of B0, so only the BMOV can re-arm it.
        let mut walked = Vec::new();
        head(&mut walked);
        walked.push(bmov(4));
        walked.push(mk(5, "EXIT", "EXIT", FlowKind::Exit, brk, Guard::Always, None, None, vec![]));
        assert_eq!(build_cfg(&walked, None).unresolved_bsync_pcs, vec![2], "the walk finds row 4's BMOV");

        // An opaque BRX stops the walk, so every re-arm of B0 the function holds counts, the BMOV's too.
        let mut aborted = Vec::new();
        head(&mut aborted);
        aborted.push(mk(4, "BRX", "BRX", FlowKind::IndirectBranch, brk, Guard::Always, None, None, vec![]));
        aborted.push(mk(5, "BSSY", "BSSY", FlowKind::SetSync, InstFlags::empty(), Guard::Always, Some(2 * 16), Some(0), vec![]));
        aborted.push(bmov(6));
        aborted.push(mk(7, "EXIT", "EXIT", FlowKind::Exit, brk, Guard::Always, None, None, vec![]));
        assert_eq!(build_cfg(&aborted, None).unresolved_bsync_pcs, vec![2], "the aborted walk counts row 6's BMOV");
    }

    /// A BSSY whose target names no row arms a bit of its own in the reference, never the entry bit a trap proof
    /// needs, so a trap it reaches may still return.
    #[test]
    fn a_bssy_with_no_target_row_does_not_prove_a_trap_never_returns() {
        let brk = InstFlags::FLOW_BREAK;
        let cond = InstFlags::BRANCH_CONDITIONAL | brk;
        let pred = |p| Guard::Pred { cell: CellId::Pred(p), negated: false, uniform: false };
        let insts = vec![
            mk(0, "BSSY", "BSSY", FlowKind::SetSync, InstFlags::empty(), Guard::Always, Some(7 * 16), Some(0), vec![]),
            mk(1, "BRA", "BRA", FlowKind::Branch { conditional: true }, cond, pred(0), Some(4 * 16), None, vec![]),
            mk(2, "BSSY", "BSSY", FlowKind::SetSync, InstFlags::empty(), Guard::Always, Some(1000 * 16), Some(0), vec![]),
            mk(3, "BRA", "BRA", FlowKind::Branch { conditional: true }, cond, pred(2), Some(16), None, vec![]),
            mk(4, "BPT", "BPT.TRAP", FlowKind::Trap, brk, Guard::Always, None, None, vec![]),
            mk(5, "BSYNC", "BSYNC", FlowKind::Sync, brk, Guard::Always, None, Some(0), vec![]),
            mk(6, "NOP", "NOP", FlowKind::Fallthrough, InstFlags::empty(), Guard::Always, None, None, vec![]),
            mk(7, "EXIT", "EXIT", FlowKind::Exit, brk, Guard::Always, None, None, vec![]),
        ];
        let cfg = build_cfg(&insts, None);
        let trap = cfg.block_of_pc[4] as usize;
        assert!(
            cfg.blocks[trap].succs.iter().any(|&(_, k)| k == EdgeKind::Fallthrough),
            "the trap may return, so it keeps its fall-through"
        );
        assert_eq!(cfg.unresolved_bsync_pcs, vec![5], "row 2's bit reaches the BSYNC through the trap");
    }

    /// A BSSY whose label the reference never reads (`BSSY !P1, B0, 0x60`, barrier_flow.py `BSSY_RE`) gives the
    /// pairing no definition there, so its BSYNC stays unresolved; the same BSSY read plainly pairs.
    #[test]
    fn a_bssy_whose_label_the_reference_never_reads_leaves_its_bsync_unresolved() {
        let brk = InstFlags::FLOW_BREAK;
        let rows = |bssy_flags: InstFlags| {
            vec![
                mk(0, "BSSY", "BSSY", FlowKind::SetSync, bssy_flags, Guard::Always, Some(2 * 16), Some(0), vec![]),
                mk(1, "BSYNC", "BSYNC", FlowKind::Sync, brk, Guard::Always, None, Some(0), vec![]),
                mk(2, "EXIT", "EXIT", FlowKind::Exit, brk, Guard::Always, None, None, vec![]),
            ]
        };
        assert_eq!(build_cfg(&rows(InstFlags::empty()), None).unresolved_bsync_pcs, Vec::<u32>::new());
        assert_eq!(build_cfg(&rows(InstFlags::BSSY_LABEL_UNREAD), None).unresolved_bsync_pcs, vec![1]);
        // nor is it the linear pair of a BSYNC no walk reaches: 0: EXIT;  1: BSSY !P1, B0 -> 3;  2: BSYNC B0;  3: EXIT
        let unreached = vec![
            mk(0, "EXIT", "EXIT", FlowKind::Exit, brk, Guard::Always, None, None, vec![]),
            mk(1, "BSSY", "BSSY", FlowKind::SetSync, InstFlags::BSSY_LABEL_UNREAD, Guard::Always, Some(2 * 16), Some(0), vec![]),
            mk(2, "BSYNC", "BSYNC", FlowKind::Sync, brk, Guard::Always, None, Some(0), vec![]),
            mk(3, "EXIT", "EXIT", FlowKind::Exit, brk, Guard::Always, None, None, vec![]),
        ];
        assert_eq!(build_cfg(&unreached, None).unresolved_bsync_pcs, vec![2]);
    }

    /// The reference ignores R2B (barrier_flow.py:1127), so an R2B beside a trap leaves the BMOV's own bit as the
    /// state at the trap, and that bit proves nothing.
    #[test]
    fn an_r2b_beside_a_trap_does_not_turn_a_bmov_re_arm_into_a_proof() {
        let brk = InstFlags::FLOW_BREAK;
        let cond = InstFlags::BRANCH_CONDITIONAL | brk;
        let pred = |p| Guard::Pred { cell: CellId::Pred(p), negated: false, uniform: false };
        let insts = vec![
            mk(0, "BRA", "BRA", FlowKind::Branch { conditional: true }, cond, pred(0), Some(6 * 16), None, vec![]),
            mk(1, "BMOV", "BMOV.32", FlowKind::Fallthrough, InstFlags::empty(), Guard::Always, None, Some(0),
               vec![reg(2, AccessKind::Use, 0, 0)]),
            mk(2, "BRA", "BRA", FlowKind::Branch { conditional: true }, cond, pred(1), Some(7 * 16), None, vec![]),
            mk(3, "R2B", "R2B", FlowKind::Fallthrough, InstFlags::empty(), Guard::Always, None, Some(0), vec![]),
            mk(4, "BPT", "BPT.TRAP", FlowKind::Trap, brk, Guard::Always, None, None, vec![]),
            mk(5, "BSYNC", "BSYNC", FlowKind::Sync, brk, Guard::Always, None, Some(0), vec![]),
            mk(6, "BSSY", "BSSY", FlowKind::SetSync, InstFlags::empty(), Guard::Always, Some(3 * 16), Some(0), vec![]),
            mk(7, "BRA", "BRA", FlowKind::Branch { conditional: true }, cond, pred(2), Some(-2 * 16), None, vec![]),
            mk(8, "BSYNC", "BSYNC", FlowKind::Sync, brk, Guard::Always, None, Some(0), vec![]),
            mk(9, "EXIT", "EXIT", FlowKind::Exit, brk, Guard::Always, None, None, vec![]),
        ];
        let cfg = build_cfg(&insts, None);
        let trap = cfg.block_of_pc[4] as usize;
        assert!(
            cfg.blocks[trap].succs.iter().any(|&(_, k)| k == EdgeKind::Fallthrough),
            "the trap may return, so it keeps its fall-through"
        );
        assert_eq!(cfg.unresolved_bsync_pcs, vec![5, 8], "row 1's re-arm of B0 reaches both BSYNCs");
    }

    /// A BSSY whose target names no row arms a bit of its own in the reference, which the re-arm walk counts
    /// (barrier_flow.py:1418-1419).
    #[test]
    fn a_bssy_with_no_target_row_re_arms_for_a_lane_that_left() {
        let brk = InstFlags::FLOW_BREAK;
        let cond = InstFlags::BRANCH_CONDITIONAL | brk;
        let pred = |p| Guard::Pred { cell: CellId::Pred(p), negated: false, uniform: false };
        let unpaired = |idx| mk(idx, "BSSY", "BSSY", FlowKind::SetSync, InstFlags::empty(), Guard::Always, Some(1000 * 16), Some(0), vec![]);
        let exit = |idx| mk(idx, "EXIT", "EXIT", FlowKind::Exit, brk, Guard::Always, None, None, vec![]);

        // 0: BSSY B0 -> 3;  1: @P0 BRA -> 4;  2: BSYNC B0;  3: EXIT;  4: BSSY B0 -> no row;  5: EXIT
        let left = vec![
            mk(0, "BSSY", "BSSY", FlowKind::SetSync, InstFlags::empty(), Guard::Always, Some(3 * 16), Some(0), vec![]),
            mk(1, "BRA", "BRA", FlowKind::Branch { conditional: true }, cond, pred(0), Some(3 * 16), None, vec![]),
            mk(2, "BSYNC", "BSYNC", FlowKind::Sync, brk, Guard::Always, None, Some(0), vec![]),
            exit(3),
            unpaired(4),
            exit(5),
        ];
        assert_eq!(build_cfg(&left, None).unresolved_bsync_pcs, vec![2], "the walk finds row 4's bit");
    }

    /// A BSSY whose target names no row arms a bit of its own in the reference, which a proven RET carries back to
    /// its caller (barrier_flow.py:1267-1268).
    #[test]
    fn a_bssy_with_no_target_row_in_a_callee_re_arms_for_its_caller() {
        let brk = InstFlags::FLOW_BREAK;
        let unpaired = |idx| mk(idx, "BSSY", "BSSY", FlowKind::SetSync, InstFlags::empty(), Guard::Always, Some(1000 * 16), Some(0), vec![]);
        let exit = |idx| mk(idx, "EXIT", "EXIT", FlowKind::Exit, brk, Guard::Always, None, None, vec![]);

        // 0: BSSY B0 -> 4;  1: MOV R20, <row 3>;  2: CALL.REL -> 5;  3: BSYNC B0;  4: EXIT;  callee: [R2B B0;] BSSY B0
        // -> no row; RET R20. The RET is proven, so only the callee summary carries the bit back, with or without
        // the R2B.
        for with_r2b in [true, false] {
            let mut rows = vec![
                mk(0, "BSSY", "BSSY", FlowKind::SetSync, InstFlags::empty(), Guard::Always, Some(4 * 16), Some(0), vec![]),
                bake(1, 20, 3),
                mk(2, "CALL", "CALL.REL.NOINC", FlowKind::Call, brk, Guard::Always, Some(3 * 16), None, vec![]),
                mk(3, "BSYNC", "BSYNC", FlowKind::Sync, brk, Guard::Always, None, Some(0), vec![]),
                exit(4),
            ];
            if with_r2b {
                rows.push(mk(5, "R2B", "R2B", FlowKind::Fallthrough, InstFlags::empty(), Guard::Always, None, Some(0), vec![]));
            }
            let at = rows.len() as u32;
            rows.push(unpaired(at));
            rows.push(ret_r20(at + 1));
            assert_eq!(build_cfg(&rows, None).unresolved_bsync_pcs, vec![3], "the callee's bit reaches the BSYNC (R2B {with_r2b})");
        }
    }

    /// barrier_flow.py:1210-1250 (`trap_helpers`): once every trap ends its path, the reference ties a RET behind a
    /// trap to its CALLs only for a helper of one shape (the trap, `IMAD.MOV.U32 R21, RZ, RZ, 0x0`, `RET.REL R20` to
    /// pc 0, a bake straight above the CALL). Any other RET behind a trap lands anywhere, so the trap proves nothing
    /// and the BSYNC its fall-through reaches stays unresolved.
    #[test]
    fn a_ret_behind_a_trap_ties_to_its_calls_only_for_a_trap_helper() {
        let brk = InstFlags::FLOW_BREAK;
        let cond = InstFlags::BRANCH_CONDITIONAL | brk;
        let pred = |p| Guard::Pred { cell: CellId::Pred(p), negated: false, uniform: false };
        let trap = |idx| mk(idx, "BPT", "BPT.TRAP", FlowKind::Trap, brk, Guard::Always, None, None, vec![]);
        // 0: @P0 BRA -> 5;  1: BSSY B0 -> 7;  2: MOV R20, <row 4>;  3: CALL.REL -> 8;  4: BRA -> 6;  5: BPT.TRAP;
        // 6: BSYNC B0;  7: EXIT;  helper 8: BPT.TRAP;  9: IMAD.MOV.U32 R21, RZ, RZ, 0x0 (or 0x1);  10: RET.REL R20 0x0
        let rows = |zero: InstFlags| {
            vec![
                mk(0, "BRA", "BRA", FlowKind::Branch { conditional: true }, cond, pred(0), Some(5 * 16), None, vec![]),
                mk(1, "BSSY", "BSSY", FlowKind::SetSync, InstFlags::empty(), Guard::Always, Some(6 * 16), Some(0), vec![]),
                bake(2, 20, 4),
                mk(3, "CALL", "CALL.REL.NOINC", FlowKind::Call, brk, Guard::Always, Some(5 * 16), None, vec![]),
                mk(4, "BRA", "BRA", FlowKind::Branch { conditional: false }, brk, Guard::Always, Some(2 * 16), None, vec![]),
                trap(5),
                mk(6, "BSYNC", "BSYNC", FlowKind::Sync, brk, Guard::Always, None, Some(0), vec![]),
                mk(7, "EXIT", "EXIT", FlowKind::Exit, brk, Guard::Always, None, None, vec![]),
                trap(8),
                mk(9, "IMAD", "IMAD.MOV.U32", FlowKind::Fallthrough, zero, Guard::Always, None, None,
                   vec![reg(21, AccessKind::Def, 0, 0)]),
                mk(10, "RET", "RET.REL.NODEC", FlowKind::Ret, brk, Guard::Always, Some(-10 * 16), None,
                   vec![reg(20, AccessKind::Use, 0, 0), reg(21, AccessKind::Use, 0, 1)]),
            ]
        };
        let helper = build_cfg(&rows(InstFlags::IMAD_MOV_ZERO), None);
        assert_eq!(helper.unresolved_bsync_pcs, Vec::<u32>::new(), "the helper's RET returns below row 3, so trap 5 is proven");
        let other = build_cfg(&rows(InstFlags::empty()), None);
        assert_eq!(other.unresolved_bsync_pcs, vec![6], "a RET behind a trap of any other helper lands anywhere");
        let trap5 = other.block_of_pc[5] as usize;
        assert!(other.blocks[trap5].succs.iter().any(|&(_, k)| k == EdgeKind::Fallthrough), "trap 5 is not proven");
    }

    /// barrier_flow.py:1143-1144 and 1194: the reference's walk from a callee stops below a CALL whose callee never
    /// returns (`ends`), so a RET reached only past one stays untied once traps end their paths, and lands anywhere.
    #[test]
    fn a_ret_reached_only_past_a_call_that_never_returns_lands_once_traps_end() {
        let brk = InstFlags::FLOW_BREAK;
        let cond = InstFlags::BRANCH_CONDITIONAL | brk;
        let pred = |p| Guard::Pred { cell: CellId::Pred(p), negated: false, uniform: false };
        let trap = |idx| mk(idx, "BPT", "BPT.TRAP", FlowKind::Trap, brk, Guard::Always, None, None, vec![]);
        let call = |idx, to: i64| mk(idx, "CALL", "CALL.REL.NOINC", FlowKind::Call, brk, Guard::Always, Some(to * 16), None, vec![]);
        // 0: @P0 BRA -> 5;  1: BSSY B0 -> 7;  2: MOV R20, <row 4>;  3: CALL.REL -> 8;  4: BRA -> 6;  5: BPT.TRAP;
        // 6: BSYNC B0;  7: EXIT;  callee 8: @P1 BRA -> 12;  9: CALL.REL -> 14;  10: CALL.REL -> 14;  11: BRA -> 13;
        // 12: BPT.TRAP;  13: RET.REL R20 0x0;  14: EXIT. Two CALLs enter row 14, which never leaves, so rows 9 and 10
        // end their paths, and only the trap at row 12 is left on the way to the RET.
        let rows = vec![
            mk(0, "BRA", "BRA", FlowKind::Branch { conditional: true }, cond, pred(0), Some(5 * 16), None, vec![]),
            mk(1, "BSSY", "BSSY", FlowKind::SetSync, InstFlags::empty(), Guard::Always, Some(6 * 16), Some(0), vec![]),
            bake(2, 20, 4),
            call(3, 5),
            mk(4, "BRA", "BRA", FlowKind::Branch { conditional: false }, brk, Guard::Always, Some(2 * 16), None, vec![]),
            trap(5),
            mk(6, "BSYNC", "BSYNC", FlowKind::Sync, brk, Guard::Always, None, Some(0), vec![]),
            mk(7, "EXIT", "EXIT", FlowKind::Exit, brk, Guard::Always, None, None, vec![]),
            mk(8, "BRA", "BRA", FlowKind::Branch { conditional: true }, cond, pred(1), Some(4 * 16), None, vec![]),
            call(9, 5),
            call(10, 4),
            mk(11, "BRA", "BRA", FlowKind::Branch { conditional: false }, brk, Guard::Always, Some(2 * 16), None, vec![]),
            trap(12),
            mk(13, "RET", "RET.REL.NODEC", FlowKind::Ret, brk, Guard::Always, Some(-13 * 16), None,
               vec![reg(20, AccessKind::Use, 0, 0), reg(21, AccessKind::Use, 0, 1)]),
            mk(14, "EXIT", "EXIT", FlowKind::Exit, brk, Guard::Always, None, None, vec![]),
        ];
        let cfg = build_cfg(&rows, None);
        assert_eq!(cfg.unresolved_bsync_pcs, vec![6], "RET 13 lands anywhere, so trap 5 proves nothing");
        let trap5 = cfg.block_of_pc[5] as usize;
        assert!(cfg.blocks[trap5].succs.iter().any(|&(_, k)| k == EdgeKind::Fallthrough), "trap 5 is not proven");
    }

    /// The reference's `_collective_regions` (barrier_flow.py:314-365) gives an ENDCOLLECTIVE every region whose W may
    /// reach it and whose rows enclose it, and its walk reads every ENDCOLLECTIVE as reaching every row. W1 meets
    /// ENDCOLLECTIVE 2 at once, so it holds ENDCOLLECTIVE 6 too, although no edge leads from W1 to row 6.
    #[test]
    fn an_endcollective_goes_back_to_every_region_enclosing_it() {
        let brk = InstFlags::FLOW_BREAK;
        let bra = |pc: u32, to: i64, guard: Guard| {
            let cond = guard.may_skip();
            let flags = if cond { InstFlags::BRANCH_CONDITIONAL | brk } else { brk };
            mk(pc, "BRA", "BRA", FlowKind::Branch { conditional: cond }, flags, guard, Some((to - pc as i64) * 16), None, vec![])
        };
        let w = |pc: u32, label: i64| {
            mk(pc, "WARPSYNC", "WARPSYNC.COLLECTIVE", FlowKind::CollectiveStart, InstFlags::empty(), Guard::Always,
               Some((label - pc as i64) * 16), None, vec![])
        };
        let end = |pc: u32| mk(pc, "ENDCOLLECTIVE", "ENDCOLLECTIVE", FlowKind::CollectiveEnd, InstFlags::empty(), Guard::Always, None, None, vec![]);
        let plain = |pc: u32, m: &str| mk(pc, m, m, FlowKind::Fallthrough, InstFlags::empty(), Guard::Always, None, None, vec![]);
        let p0 = Guard::Pred { cell: CellId::Pred(0), negated: false, uniform: false };
        // 0: @P0 BRA 4;  1: WARPSYNC.COLLECTIVE -> 10;  2: ENDCOLLECTIVE;  3: BRA 10;  4: WARPSYNC.COLLECTIVE -> 8;
        // 5: LDG;  6: ENDCOLLECTIVE;  7: BRA 10;  8: NOP;  9: BRA 10;  10: IADD3;  11: EXIT
        let rows = vec![
            bra(0, 4, p0), w(1, 10), end(2), bra(3, 10, Guard::Always), w(4, 8), plain(5, "LDG"), end(6),
            bra(7, 10, Guard::Always), plain(8, "NOP"), bra(9, 10, Guard::Always), plain(10, "IADD3"),
            mk(11, "EXIT", "EXIT", FlowKind::Exit, brk, Guard::Always, None, None, vec![]),
        ];
        let cfg = build_cfg(&rows, None);
        let b6 = cfg.block_of_pc[6] as usize;
        for row in [1usize, 10, 4, 8] {
            let to = cfg.block_of_pc[row];
            assert!(
                cfg.unresolved_collective_pcs.contains(&6) || cfg.blocks[b6].succs.contains(&(to, EdgeKind::ConvSync)),
                "ENDCOLLECTIVE 6 goes to row {row}: {:?}, unresolved {:?}",
                cfg.blocks[b6].succs,
                cfg.unresolved_collective_pcs
            );
        }
    }

    /// barrier_flow.py:1259-1271 (`ret_edges`): with no trap at all, a RET is tied to its CALLs only when `rows_from`
    /// reaches it from the callee. The ReturnProof's region also resumes at a BREAK's labels, so it reaches a RET that
    /// walk does not when the only other way there is below a CALL that never returns; that RET lands anywhere.
    #[test]
    fn a_ret_the_callee_walk_does_not_reach_lands_with_no_trap() {
        let brk = InstFlags::FLOW_BREAK;
        let call = |idx, to: i64| mk(idx, "CALL", "CALL.REL.NOINC", FlowKind::Call, brk, Guard::Always, Some(to * 16), None, vec![]);
        let bssy = |idx, bar, to: i64| mk(idx, "BSSY", "BSSY", FlowKind::SetSync, InstFlags::empty(), Guard::Always, Some(to * 16), Some(bar), vec![]);
        let exit = |idx| mk(idx, "EXIT", "EXIT", FlowKind::Exit, brk, Guard::Always, None, None, vec![]);
        // 0: BSSY B0 -> 3;  1: MOV R20, <row 3>;  2: CALL.REL -> 6;  3: BSYNC B0;  4: CALL.REL -> 11;  5: EXIT;
        // callee 6: BSSY B1 -> 10;  7: BREAK B1;  8: CALL.REL -> 11;  9: BRA -> 10;  10: RET.REL R20 0x0;  11: EXIT.
        // Two CALLs enter row 11, which never leaves, so rows 4 and 8 end their paths and the walk from row 6 is
        // {6, 7, 8, 11}; only BREAK 7's resume at row 10 reaches the RET.
        let rows = vec![
            bssy(0, 0, 3),
            bake(1, 20, 3),
            call(2, 4),
            mk(3, "BSYNC", "BSYNC", FlowKind::Sync, brk, Guard::Always, None, Some(0), vec![]),
            call(4, 7),
            exit(5),
            bssy(6, 1, 4),
            mk(7, "BREAK", "BREAK", FlowKind::Fallthrough, InstFlags::empty(), Guard::Always, None, Some(1), vec![]),
            call(8, 3),
            mk(9, "BRA", "BRA", FlowKind::Branch { conditional: false }, brk, Guard::Always, Some(16), None, vec![]),
            mk(10, "RET", "RET.REL.NODEC", FlowKind::Ret, brk, Guard::Always, Some(-10 * 16), None,
               vec![reg(20, AccessKind::Use, 0, 0), reg(21, AccessKind::Use, 0, 1)]),
            exit(11),
        ];
        let cfg = build_cfg(&rows, None);
        assert!(cfg.landing_ret_pcs.contains(&10), "RET 10 lands anywhere: {:?}", cfg.landing_ret_pcs);
        assert_eq!(cfg.unresolved_bsync_pcs, vec![3], "RET 10 carries B0's entry bit to BSYNC 3");
    }

    /// The reference's `rows_from` follows a BSYNC's resume (`reach`), which this walk cannot during the pairing, so
    /// a RET reached only through one is tied there and lands here. Its landing must not open the function into a
    /// BSYNC the reference never reaches and reads unresolved (barrier_flow.py:1500-1504).
    #[test]
    fn a_ret_reached_only_through_a_bsync_resume_opens_nothing_the_reference_keeps_closed() {
        let brk = InstFlags::FLOW_BREAK;
        let bra = |pc: u32, to: i64| {
            mk(pc, "BRA", "BRA", FlowKind::Branch { conditional: false }, brk, Guard::Always, Some((to - pc as i64) * 16), None, vec![])
        };
        let bssy = |pc: u32, bar: u8, to: i64| {
            mk(pc, "BSSY", "BSSY", FlowKind::SetSync, InstFlags::empty(), Guard::Always, Some((to - pc as i64) * 16), Some(bar), vec![])
        };
        let bsync = |pc: u32, bar: u8| mk(pc, "BSYNC", "BSYNC", FlowKind::Sync, brk, Guard::Always, None, Some(bar), vec![]);
        let exit = |pc: u32| mk(pc, "EXIT", "EXIT", FlowKind::Exit, brk, Guard::Always, None, None, vec![]);
        let nop = |pc: u32| mk(pc, "NOP", "NOP", FlowKind::Fallthrough, InstFlags::empty(), Guard::Always, None, None, vec![]);
        // 0: BRA 6;  1: BRA 4 (dead);  2: BSYNC B1 (dead, no BSSY B1 above);  3: EXIT;  4: BSSY B1 -> 3;  5: BRA 2;
        // 6: BSSY B1 -> 10;  7: MOV R20, <row 9>;  8: CALL.REL -> 12;  9: NOP;  10: BSYNC B1;  11: EXIT;
        // callee 12: BSSY B2 -> 15;  13: BSYNC B2;  14: EXIT;  15: RET.REL R20 0x0 (reached by 13's resume only).
        // No dead row falls into the callee or the RET, so no entry bit reaches the RET's landing state.
        let rows = vec![
            bra(0, 6), bra(1, 4), bsync(2, 1), exit(3), bssy(4, 1, 3), bra(5, 2),
            bssy(6, 1, 10), bake(7, 20, 9),
            mk(8, "CALL", "CALL.REL.NOINC", FlowKind::Call, brk, Guard::Always, Some(4 * 16), None, vec![]),
            nop(9), bsync(10, 1), exit(11),
            bssy(12, 2, 15), bsync(13, 2), exit(14),
            mk(15, "RET", "RET.REL.NODEC", FlowKind::Ret, brk, Guard::Always, Some(-15 * 16), None,
               vec![reg(20, AccessKind::Use, 0, 0), reg(21, AccessKind::Use, 0, 1)]),
        ];
        let cfg = build_cfg(&rows, None);
        assert!(cfg.unresolved_bsync_pcs.contains(&2), "the dead BSYNC stays unresolved: {:?}", cfg.unresolved_bsync_pcs);
    }

    /// Rust's return proof ties fewer RETs than the reference's: here a BSSY label the reference never reads
    /// (`BSSY_LABEL_UNREAD`) names the RET, so Rust counts a way into the callee from outside and proves nothing. The
    /// reference ties the RET and its function stays closed, so the RET's landing here must open nothing either.
    #[test]
    fn a_ret_only_the_references_proof_ties_opens_nothing_it_keeps_closed() {
        let brk = InstFlags::FLOW_BREAK;
        let bra = |pc: u32, to: i64| {
            mk(pc, "BRA", "BRA", FlowKind::Branch { conditional: false }, brk, Guard::Always, Some((to - pc as i64) * 16), None, vec![])
        };
        let bssy = |pc: u32, bar: u8, to: i64, flags: InstFlags| {
            mk(pc, "BSSY", "BSSY", FlowKind::SetSync, flags, Guard::Always, Some((to - pc as i64) * 16), Some(bar), vec![])
        };
        let bsync = |pc: u32, bar: u8| mk(pc, "BSYNC", "BSYNC", FlowKind::Sync, brk, Guard::Always, None, Some(bar), vec![]);
        let exit = |pc: u32| mk(pc, "EXIT", "EXIT", FlowKind::Exit, brk, Guard::Always, None, None, vec![]);
        let nop = |pc: u32| mk(pc, "NOP", "NOP", FlowKind::Fallthrough, InstFlags::empty(), Guard::Always, None, None, vec![]);
        let plain = InstFlags::empty();
        // 0: BRA 6;  1: BRA 4 (dead);  2: BSYNC B1 (dead, no BSSY B1 above);  3: EXIT;  4: BSSY B1 -> 3;  5: BRA 2;
        // 6: BSSY B1 -> 11;  7: BSSY B0 -> 14 (label unread);  8: MOV R20, <row 10>;  9: CALL.REL -> 13;  10: NOP;
        // 11: BSYNC B1;  12: EXIT;  callee 13: NOP;  14: RET.REL R20 0x0
        let rows = vec![
            bra(0, 6), bra(1, 4), bsync(2, 1), exit(3), bssy(4, 1, 3, plain), bra(5, 2),
            bssy(6, 1, 11, plain), bssy(7, 0, 14, InstFlags::BSSY_LABEL_UNREAD), bake(8, 20, 10),
            mk(9, "CALL", "CALL.REL.NOINC", FlowKind::Call, brk, Guard::Always, Some(4 * 16), None, vec![]),
            nop(10), bsync(11, 1), exit(12), nop(13),
            mk(14, "RET", "RET.REL.NODEC", FlowKind::Ret, brk, Guard::Always, Some(-14 * 16), None,
               vec![reg(20, AccessKind::Use, 0, 0), reg(21, AccessKind::Use, 0, 1)]),
        ];
        let cfg = build_cfg(&rows, None);
        assert!(cfg.unresolved_bsync_pcs.contains(&2), "the dead BSYNC stays unresolved: {:?}", cfg.unresolved_bsync_pcs);
    }

    /// A live BRX with no authenticated jump table: a caller that files its table has the reference follow it, and
    /// its function stays closed, so the BRX's landing here must open nothing that the reference keeps closed. It
    /// lands with REARMED on every barrier, and the dead BSYNC stays unresolved.
    #[test]
    fn an_untabled_brx_opens_nothing_a_filed_table_keeps_closed() {
        let brk = InstFlags::FLOW_BREAK;
        let bra = |pc: u32, to: i64| {
            mk(pc, "BRA", "BRA", FlowKind::Branch { conditional: false }, brk, Guard::Always, Some((to - pc as i64) * 16), None, vec![])
        };
        let bssy = |pc: u32, bar: u8, to: i64| {
            mk(pc, "BSSY", "BSSY", FlowKind::SetSync, InstFlags::empty(), Guard::Always, Some((to - pc as i64) * 16), Some(bar), vec![])
        };
        let bsync = |pc: u32, bar: u8| mk(pc, "BSYNC", "BSYNC", FlowKind::Sync, brk, Guard::Always, None, Some(bar), vec![]);
        let exit = |pc: u32| mk(pc, "EXIT", "EXIT", FlowKind::Exit, brk, Guard::Always, None, None, vec![]);
        let nop = |pc: u32| mk(pc, "NOP", "NOP", FlowKind::Fallthrough, InstFlags::empty(), Guard::Always, None, None, vec![]);
        // 0: BRA 6;  1: BRA 4 (dead);  2: BSYNC B1 (dead, no BSSY B1 above);  3: EXIT;  4: BSSY B1 -> 3;  5: BRA 2;
        // 6: BSSY B1 -> 10;  7: NOP;  8: BRX R4 (its table would name row 9);  9: NOP;  10: BSYNC B1;  11: EXIT
        let rows = vec![
            bra(0, 6), bra(1, 4), bsync(2, 1), exit(3), bssy(4, 1, 3), bra(5, 2),
            bssy(6, 1, 10), nop(7),
            mk(8, "BRX", "BRX", FlowKind::IndirectBranch, brk, Guard::Always, None, None, vec![]),
            nop(9), bsync(10, 1), exit(11),
        ];
        let cfg = build_cfg(&rows, None);
        assert_eq!(cfg.opaque_indirect_pcs, vec![8], "no table proves the BRX");
        assert!(cfg.unresolved_bsync_pcs.contains(&2), "the dead BSYNC stays unresolved: {:?}", cfg.unresolved_bsync_pcs);
    }

    /// The scheduler's callers file no jump table, so the reference lands every live BRX anywhere with its own state
    /// (sass_sched/cfg.py:137-139), unarmed barriers included. A BRX whose table this CFG proves still lands so, with
    /// REARMED: following the table alone would arm B0 at row 1 and resolve BSYNC 2, which the reference leaves
    /// unresolved.
    #[test]
    fn a_tabled_brx_is_followed_and_still_lands_anywhere() {
        let brk = InstFlags::FLOW_BREAK;
        // 0: BRX R2 (its table names row 1);  1: BSSY B0 -> 3;  2: BSYNC B0;  3: EXIT
        let rows = vec![
            mk(0, "BRX", "BRX", FlowKind::IndirectBranch, brk, Guard::Always, None, None, vec![]),
            mk(1, "BSSY", "BSSY", FlowKind::SetSync, InstFlags::empty(), Guard::Always, Some(2 * 16), Some(0), vec![]),
            mk(2, "BSYNC", "BSYNC", FlowKind::Sync, brk, Guard::Always, None, Some(0), vec![]),
            mk(3, "EXIT", "EXIT", FlowKind::Exit, brk, Guard::Always, None, None, vec![]),
        ];
        let mut landings = ahash::AHashMap::new();
        landings.insert(0u32, vec![1u32]);
        let cfg = build_cfg_with_options(&rows, None, false, Some(&landings));
        assert!(cfg.opaque_indirect_pcs.is_empty(), "the table proves the BRX");
        assert!(cfg.unresolved_bsync_pcs.contains(&2), "the BRX still lands anywhere: {:?}", cfg.unresolved_bsync_pcs);

        // The landing carries REARMED, not only its own state. Dead BSYNC 2 has its linear BSSY at row 1, so with the
        // function closed (the table followed alone) it resolves to row 3, and a plain landing that enters row 1 resolves
        // it too, with the landing's B1 beside it; only REARMED leaves it unresolved.
        // 0: BRA 6;  1: BSSY B1 -> 3 (dead);  2: BSYNC B1 (dead);  3: EXIT;  4: NOP;  5: NOP;
        // 6: BSSY B1 -> 10;  7: NOP;  8: BRX R4 (its table names row 9);  9: NOP;  10: BSYNC B1;  11: EXIT
        let bra = |pc: u32, to: i64| {
            mk(pc, "BRA", "BRA", FlowKind::Branch { conditional: false }, brk, Guard::Always, Some((to - pc as i64) * 16), None, vec![])
        };
        let bssy = |pc: u32, bar: u8, to: i64| {
            mk(pc, "BSSY", "BSSY", FlowKind::SetSync, InstFlags::empty(), Guard::Always, Some((to - pc as i64) * 16), Some(bar), vec![])
        };
        let bsync = |pc: u32| mk(pc, "BSYNC", "BSYNC", FlowKind::Sync, brk, Guard::Always, None, Some(1), vec![]);
        let exit = |pc: u32| mk(pc, "EXIT", "EXIT", FlowKind::Exit, brk, Guard::Always, None, None, vec![]);
        let nop = |pc: u32| mk(pc, "NOP", "NOP", FlowKind::Fallthrough, InstFlags::empty(), Guard::Always, None, None, vec![]);
        let rows = vec![
            bra(0, 6), bssy(1, 1, 3), bsync(2), exit(3), nop(4), nop(5), bssy(6, 1, 10), nop(7),
            mk(8, "BRX", "BRX", FlowKind::IndirectBranch, brk, Guard::Always, None, None, vec![]),
            nop(9), bsync(10), exit(11),
        ];
        let mut landings = ahash::AHashMap::new();
        landings.insert(8u32, vec![9u32]);
        let cfg = build_cfg_with_options(&rows, None, false, Some(&landings));
        assert!(cfg.opaque_indirect_pcs.is_empty(), "the table proves the BRX");
        assert!(cfg.unresolved_bsync_pcs.contains(&2), "the dead BSYNC stays unresolved: {:?}", cfg.unresolved_bsync_pcs);
    }

    /// A caller that files a jump table landing inside a callee makes the reference's function loose, so every RET
    /// lands anywhere (`into_callee`, sass_sched/cfg.py:1080-1084 and 1090), g's proven RET 9 among them, though the
    /// walk from the entry never meets f's BRX. f's walk reaches row 7 past the guarded BRX, not by its table, which
    /// the reference's `callee_blocks` walk never follows.
    #[test]
    fn a_tabled_brx_in_a_callee_lands_every_ret() {
        let brk = InstFlags::FLOW_BREAK;
        let call = |pc: u32, to: i64| {
            mk(pc, "CALL", "CALL.REL.NOINC", FlowKind::Call, brk, Guard::Always, Some((to - pc as i64) * 16), None, vec![])
        };
        let nop = |pc: u32| mk(pc, "NOP", "NOP", FlowKind::Fallthrough, InstFlags::empty(), Guard::Always, None, None, vec![]);
        // 0: MOV R20, <row 2>;  1: CALL f (6);  2: MOV R20, <row 4>;  3: CALL g (8);  4: NOP;  5: EXIT;
        // f 6: @P0 BRX R8 (its table names row 7);  7: RET.REL R20;  g 8: NOP;  9: RET.REL R20
        let rows = vec![
            bake(0, 20, 2), call(1, 6), bake(2, 20, 4), call(3, 8), nop(4),
            mk(5, "EXIT", "EXIT", FlowKind::Exit, brk, Guard::Always, None, None, vec![]),
            mk(6, "BRX", "BRX", FlowKind::IndirectBranch, brk,
               Guard::Pred { cell: CellId::Pred(0), negated: false, uniform: false }, None, None, vec![]),
            ret_r20(7), nop(8), ret_r20(9),
        ];
        let mut landings = ahash::AHashMap::new();
        landings.insert(6u32, vec![7u32]);
        let cfg = build_cfg_with_options(&rows, None, false, Some(&landings));
        assert!(cfg.opaque_indirect_pcs.is_empty(), "the table proves the BRX");
        assert!(cfg.landing_ret_pcs.contains(&9), "g's RET lands too: {:?}", cfg.landing_ret_pcs);
    }

    /// Rust leaves some ENDCOLLECTIVEs unpaired that the reference pairs (a branch around the WARPSYNC.COLLECTIVE),
    /// and reads some BSYNCs unresolved that the reference resolves (an R2B, which the reference ignores). Such a
    /// landing opens the function where the reference's stays closed, so it lands with REARMED on every barrier and
    /// the dead BSYNC stays unresolved, as in the reference.
    #[test]
    fn a_landing_only_rust_makes_opens_nothing_the_reference_keeps_closed() {
        let brk = InstFlags::FLOW_BREAK;
        let pred = |p| Guard::Pred { cell: CellId::Pred(p), negated: false, uniform: false };
        let bra = |pc: u32, to: i64| {
            mk(pc, "BRA", "BRA", FlowKind::Branch { conditional: false }, brk, Guard::Always, Some((to - pc as i64) * 16), None, vec![])
        };
        let bssy = |pc: u32, bar: u8, to: i64| {
            mk(pc, "BSSY", "BSSY", FlowKind::SetSync, InstFlags::empty(), Guard::Always, Some((to - pc as i64) * 16), Some(bar), vec![])
        };
        let bsync = |pc: u32, bar: u8| mk(pc, "BSYNC", "BSYNC", FlowKind::Sync, brk, Guard::Always, None, Some(bar), vec![]);
        let exit = |pc: u32| mk(pc, "EXIT", "EXIT", FlowKind::Exit, brk, Guard::Always, None, None, vec![]);
        let nop = |pc: u32| mk(pc, "NOP", "NOP", FlowKind::Fallthrough, InstFlags::empty(), Guard::Always, None, None, vec![]);
        // 0: BRA 6;  1: BRA 4 (dead);  2: BSYNC B1 (dead, no BSSY B1 above);  3: EXIT;  4: BSSY B1 -> 3;  5: BRA 2
        let dead_head = || vec![bra(0, 6), bra(1, 4), bsync(2, 1), exit(3), bssy(4, 1, 3), bra(5, 2)];

        // 6: BSSY B1 -> 13;  7: @P0 BRA 10 (around the WARPSYNC);  8: WARPSYNC.COLLECTIVE -> 12;  9: NOP;
        // 10: ENDCOLLECTIVE;  11: BRA 13;  12: NOP;  13: BSYNC B1;  14: EXIT
        let mut rows = dead_head();
        rows.extend([
            bssy(6, 1, 13),
            mk(7, "BRA", "BRA", FlowKind::Branch { conditional: true }, InstFlags::BRANCH_CONDITIONAL | brk, pred(0), Some(3 * 16), None, vec![]),
            mk(8, "WARPSYNC", "WARPSYNC.COLLECTIVE", FlowKind::CollectiveStart, InstFlags::empty(), Guard::Always, Some(4 * 16), None, vec![]),
            nop(9),
            mk(10, "ENDCOLLECTIVE", "ENDCOLLECTIVE", FlowKind::CollectiveEnd, InstFlags::empty(), Guard::Always, None, None, vec![]),
            bra(11, 13), nop(12), bsync(13, 1), exit(14),
        ]);
        let cfg = build_cfg(&rows, None);
        assert!(cfg.unresolved_collective_pcs.contains(&10), "Rust leaves the bypassed ENDCOLLECTIVE unpaired");
        assert!(cfg.unresolved_bsync_pcs.contains(&2), "the dead BSYNC stays unresolved: {:?}", cfg.unresolved_bsync_pcs);

        // 6: BSSY B0 -> 10;  7: R2B B0;  8: BSSY B1 -> 11;  9: BSYNC B0;  10: BSYNC B1;  11: EXIT
        let mut rows = dead_head();
        rows.extend([
            bssy(6, 0, 10),
            mk(7, "R2B", "R2B", FlowKind::Fallthrough, InstFlags::empty(), Guard::Always, None, Some(0), vec![]),
            bssy(8, 1, 11), bsync(9, 0), bsync(10, 1), exit(11),
        ]);
        let cfg = build_cfg(&rows, None);
        assert!(cfg.unresolved_bsync_pcs.contains(&9), "the R2B leaves BSYNC 9 unresolved in Rust");
        assert!(cfg.unresolved_bsync_pcs.contains(&2), "the dead BSYNC stays unresolved: {:?}", cfg.unresolved_bsync_pcs);
    }

    /// A never-run BSYNC is a NOP to the reference (`dead_transfer`, sass_sched/cfg.py:152), so it resumes nowhere.
    /// Here `@!PT BSYNC B0` would resume at row 1 and carry row 3's B1 there, resolving dead BSYNC 1, which has no
    /// BSSY B1 above it and no walk reaches in the reference.
    #[test]
    fn a_never_run_bsync_resumes_nowhere() {
        let brk = InstFlags::FLOW_BREAK;
        let bssy = |pc: u32, bar: u8, to: i64| {
            mk(pc, "BSSY", "BSSY", FlowKind::SetSync, InstFlags::empty(), Guard::Always, Some((to - pc as i64) * 16), Some(bar), vec![])
        };
        let bsync = |pc: u32, bar: u8, guard| mk(pc, "BSYNC", "BSYNC", FlowKind::Sync, brk, guard, None, Some(bar), vec![]);
        let exit = |pc: u32| mk(pc, "EXIT", "EXIT", FlowKind::Exit, brk, Guard::Always, None, None, vec![]);
        // 0: BRA 3;  1: BSYNC B1 (dead);  2: EXIT;  3: BSSY B1 -> 2;  4: BSSY B0 -> 1;  5: @!PT BSYNC B0;  6: EXIT
        let rows = vec![
            mk(0, "BRA", "BRA", FlowKind::Branch { conditional: false }, brk, Guard::Always, Some(3 * 16), None, vec![]),
            bsync(1, 1, Guard::Always), exit(2), bssy(3, 1, 2), bssy(4, 0, 1), bsync(5, 0, Guard::Never), exit(6),
        ];
        let cfg = build_cfg(&rows, None);
        assert!(cfg.unresolved_bsync_pcs.contains(&1), "dead BSYNC 1 stays unresolved: {:?}", cfg.unresolved_bsync_pcs);
    }

    /// The reference's `ret_edges` returns the bits of every row `rows_from(f)` reaches, and that walk goes on at a
    /// BSYNC's `reach` (barrier_flow.py:1189-1193, 1254-1276). The callee's BMOV re-arms B0 only past its BSYNC's
    /// resume, so the RET carries REARMED back to the caller, and the caller's BSYNC reads unresolved.
    #[test]
    fn a_callee_rearm_past_its_bsync_resume_returns_to_the_caller() {
        let brk = InstFlags::FLOW_BREAK;
        let bra = |pc: u32, to: i64| {
            mk(pc, "BRA", "BRA", FlowKind::Branch { conditional: false }, brk, Guard::Always, Some((to - pc as i64) * 16), None, vec![])
        };
        let bssy = |pc: u32, bar: u8, to: i64| {
            mk(pc, "BSSY", "BSSY", FlowKind::SetSync, InstFlags::empty(), Guard::Always, Some((to - pc as i64) * 16), Some(bar), vec![])
        };
        let bsync = |pc: u32, bar: u8| mk(pc, "BSYNC", "BSYNC", FlowKind::Sync, brk, Guard::Always, None, Some(bar), vec![]);
        // 0: BSSY B0 -> 10;  1: BSYNC B0;  2: MOV R20, <row 4>;  3: CALL.REL -> 5;  4: BRA 1;
        // callee 5: BSSY B1 -> 8;  6: BSYNC B1;  7: RET.REL R20 0x0;  8: BMOV.32 B0, R2 (re-arms B0);  9: BRA 7;  10: EXIT
        let rows = vec![
            bssy(0, 0, 10), bsync(1, 0), bake(2, 20, 4),
            mk(3, "CALL", "CALL.REL.NOINC", FlowKind::Call, brk, Guard::Always, Some(2 * 16), None, vec![]),
            bra(4, 1),
            bssy(5, 1, 8), bsync(6, 1),
            mk(7, "RET", "RET.REL.NODEC", FlowKind::Ret, brk, Guard::Always, Some(-7 * 16), None,
               vec![reg(20, AccessKind::Use, 0, 0), reg(21, AccessKind::Use, 0, 1)]),
            mk(8, "BMOV", "BMOV.32", FlowKind::Fallthrough, InstFlags::empty(), Guard::Always, None, Some(0),
               vec![reg(2, AccessKind::Use, 0, 0)]),
            bra(9, 7),
            mk(10, "EXIT", "EXIT", FlowKind::Exit, brk, Guard::Always, None, None, vec![]),
        ];
        // (the entry's walk then meets unresolved BSYNC 1, so every RET lands in `landing_ret_pcs`, as in
        // `cfg.unknown_transfers`; the pairing ties RET 7, which the bake at row 2 proves)
        let cfg = build_cfg(&rows, None);
        assert!(cfg.unresolved_bsync_pcs.contains(&1), "B0 comes back re-armed: {:?}", cfg.unresolved_bsync_pcs);
    }

    /// Once the walk from a callee meets a row that lands, the reference's `rows_from` is None and the callee's
    /// returns carry every row's gen (barrier_flow.py:1187-1192, 1262-1268). So a mark that entered f through one
    /// CALL comes back below another CALL of f, which never held it. Here row 2's re-arm of B0 enters f through CALL
    /// 5, and returns below CALL 15, where BSYNC 16 must read unresolved.
    #[test]
    fn a_callee_that_lands_returns_every_mark_below_each_of_its_calls() {
        let brk = InstFlags::FLOW_BREAK;
        let bssy = |pc: u32, bar: u8, to: i64| {
            mk(pc, "BSSY", "BSSY", FlowKind::SetSync, InstFlags::empty(), Guard::Always, Some((to - pc as i64) * 16), Some(bar), vec![])
        };
        let bsync = |pc: u32, bar: u8| mk(pc, "BSYNC", "BSYNC", FlowKind::Sync, brk, Guard::Always, None, Some(bar), vec![]);
        let call = |pc: u32, to: i64| {
            mk(pc, "CALL", "CALL.REL.NOINC", FlowKind::Call, brk, Guard::Always, Some((to - pc as i64) * 16), None, vec![])
        };
        let ret = |pc: u32, r: u8| {
            mk(pc, "RET", "RET.REL.NODEC", FlowKind::Ret, brk, Guard::Always, Some(-(pc as i64) * 16), None,
               vec![reg(r, AccessKind::Use, 0, 0), reg(r + 1, AccessKind::Use, 0, 1)])
        };
        let exit = |pc: u32| mk(pc, "EXIT", "EXIT", FlowKind::Exit, brk, Guard::Always, None, None, vec![]);
        // 0: MOV R22, <row 2>;  1: CALL h (12);  2: BMOV.32 B0, R2;  3: BSSY B2 -> 19;  4: MOV R20, <row 6>;
        // 5: CALL f (7);  6: EXIT;
        // f 7: @P0 BRA 11;  8: BSSY B0 -> 10;  9: BSYNC B2 (resumes at 16 and 19);  10: NOP;  11: RET.REL R20;
        // (row 10 is no BSYNC B0: one there would let the re-arm walk run into BSYNC 17, abort and re-arm B0
        // anyway, so the test would not tell the return mask's fix apart)
        // h 12: BSSY B2 -> 16;  13: BSSY B0 -> 16;  14: MOV R20, <row 16>;  15: CALL f (7);  16: BSYNC B0;
        // 17: BSYNC B1 (never armed, so it lands);  18: RET.REL R22;  19: EXIT
        let rows = vec![
            bake(0, 22, 2), call(1, 12),
            mk(2, "BMOV", "BMOV.32", FlowKind::Fallthrough, InstFlags::empty(), Guard::Always, None, Some(0),
               vec![reg(2, AccessKind::Use, 0, 0)]),
            bssy(3, 2, 19), bake(4, 20, 6), call(5, 7), exit(6),
            mk(7, "BRA", "BRA", FlowKind::Branch { conditional: true }, InstFlags::BRANCH_CONDITIONAL | brk,
               Guard::Pred { cell: CellId::Pred(0), negated: false, uniform: false }, Some(4 * 16), None, vec![]),
            bssy(8, 0, 10), bsync(9, 2),
            mk(10, "NOP", "NOP", FlowKind::Fallthrough, InstFlags::empty(), Guard::Always, None, None, vec![]),
            ret(11, 20),
            bssy(12, 2, 16), bssy(13, 0, 16), bake(14, 20, 16), call(15, 7), bsync(16, 0), bsync(17, 1), ret(18, 22),
            exit(19),
        ];
        let cfg = build_cfg(&rows, None);
        assert!(cfg.unresolved_bsync_pcs.contains(&17), "B1 is never armed: {:?}", cfg.unresolved_bsync_pcs);
        assert!(cfg.unresolved_bsync_pcs.contains(&16), "B0 comes back re-armed below CALL 15: {:?}", cfg.unresolved_bsync_pcs);
    }

    /// An open callee returns every row's gen (barrier_flow.py:1262-1268), which holds the entry mark only where a
    /// register-target CALL lands with it (`callland`). Here f's walk lands at BSYNC 9, f opens, and the reference
    /// resolves BSYNC 5 to rows 5 and 13. Rust lands every unresolved BSYNC with REARMED (the wider
    /// rule, kept on purpose), which f's open return brings back below CALL 4, so BSYNC 5 reads unresolved,
    /// stricter than the reference. Every landing that opens a callee now carries REARMED or is a register-target
    /// CALL, so dropping the entry mark on an open return (`any_call_land`) changes no result today.
    #[test]
    fn an_open_callee_returns_rearmed_from_an_unresolved_bsync_landing() {
        let brk = InstFlags::FLOW_BREAK;
        let call = |pc: u32, to: i64| {
            mk(pc, "CALL", "CALL.REL.NOINC", FlowKind::Call, brk, Guard::Always, Some((to - pc as i64) * 16), None, vec![])
        };
        let bssy = |pc: u32, bar: u8, to: i64| {
            mk(pc, "BSSY", "BSSY", FlowKind::SetSync, InstFlags::empty(), Guard::Always, Some((to - pc as i64) * 16), Some(bar), vec![])
        };
        let bsync = |pc: u32, bar: u8| mk(pc, "BSYNC", "BSYNC", FlowKind::Sync, brk, Guard::Always, None, Some(bar), vec![]);
        let exit = |pc: u32| mk(pc, "EXIT", "EXIT", FlowKind::Exit, brk, Guard::Always, None, None, vec![]);
        let nop = |pc: u32| mk(pc, "NOP", "NOP", FlowKind::Fallthrough, InstFlags::empty(), Guard::Always, None, None, vec![]);
        // 0: MOV R20, <row 2>;  1: CALL f (7);  2: BSSY B5 -> 5;  3: MOV R20, <row 5>;  4: CALL f (7);  5: BSYNC B5;
        // 6: EXIT;  f 7: @P0 BRA 12;  8: BSSY B5 -> 13;  9: BSYNC B1 (never armed, so it lands);  10: NOP;  11: NOP;
        // 12: RET.REL R20;  13: EXIT
        let rows = vec![
            bake(0, 20, 2), call(1, 7), bssy(2, 5, 5), bake(3, 20, 5), call(4, 7), bsync(5, 5), exit(6),
            mk(7, "BRA", "BRA", FlowKind::Branch { conditional: true }, InstFlags::BRANCH_CONDITIONAL | brk,
               Guard::Pred { cell: CellId::Pred(0), negated: false, uniform: false }, Some(5 * 16), None, vec![]),
            bssy(8, 5, 13), bsync(9, 1), nop(10), nop(11), ret_r20(12), exit(13),
        ];
        let cfg = build_cfg(&rows, None);
        assert!(cfg.unresolved_bsync_pcs.contains(&9), "B1 is never armed: {:?}", cfg.unresolved_bsync_pcs);
        assert!(cfg.unresolved_bsync_pcs.contains(&5), "REARMED comes back below CALL 4: {:?}", cfg.unresolved_bsync_pcs);
    }

    /// `landing_ret_pcs` must land every RET `cfg.unknown_transfers` lands. The walk that ties RETs there runs after
    /// an unresolved BSYNC gets resume edges to every BSSY target of its barrier, wider than the reference's `reach`,
    /// so it follows no BSYNC resume edge at all (sass_sched/cfg.py:1336-1342 for the BSYNC edges, 1041-1054 and 1090
    /// for the callee walk and `rets`).
    #[test]
    fn an_unresolved_bsyncs_fallback_edges_tie_no_ret() {
        let brk = InstFlags::FLOW_BREAK;
        let cond = InstFlags::BRANCH_CONDITIONAL | brk;
        let pred = |p| Guard::Pred { cell: CellId::Pred(p), negated: false, uniform: false };
        let call = |pc: u32, to: i64| {
            mk(pc, "CALL", "CALL.REL.NOINC", FlowKind::Call, brk, Guard::Always, Some((to - pc as i64) * 16), None, vec![])
        };
        let exit = |pc: u32| mk(pc, "EXIT", "EXIT", FlowKind::Exit, brk, Guard::Always, None, None, vec![]);
        // 0: MOV R20, <row 2>;  1: CALL.REL -> 4;  2: CALL.REL -> 11 (a second live CALL of row 11);  3: EXIT;
        // callee 4: @P0 BRA 7;  5: CALL.REL -> 11 (row 11 never returns);  6: BRA 9;  7: BSYNC B0 (never armed);
        // 8: EXIT;  9: BSSY B0 -> 10;  10: RET.REL R20 0x0;  11: EXIT
        let rows = vec![
            bake(0, 20, 2), call(1, 4), call(2, 11), exit(3),
            mk(4, "BRA", "BRA", FlowKind::Branch { conditional: true }, cond, pred(0), Some(3 * 16), None, vec![]),
            call(5, 11),
            mk(6, "BRA", "BRA", FlowKind::Branch { conditional: false }, brk, Guard::Always, Some(3 * 16), None, vec![]),
            mk(7, "BSYNC", "BSYNC", FlowKind::Sync, brk, Guard::Always, None, Some(0), vec![]),
            exit(8),
            mk(9, "BSSY", "BSSY", FlowKind::SetSync, InstFlags::empty(), Guard::Always, Some(16), Some(0), vec![]),
            mk(10, "RET", "RET.REL.NODEC", FlowKind::Ret, brk, Guard::Always, Some(-10 * 16), None,
               vec![reg(20, AccessKind::Use, 0, 0), reg(21, AccessKind::Use, 0, 1)]),
            exit(11),
        ];
        let cfg = build_cfg(&rows, None);
        assert!(cfg.landing_ret_pcs.contains(&10), "RET 10 lands: {:?}", cfg.landing_ret_pcs);
    }

    /// The reference's callee walk fills `unproven` along `raw_succ`, which takes an ENDCOLLECTIVE back to its
    /// WARPSYNC.COLLECTIVE (sass_sched/cfg.py:1041-1054, 1350-1353). f's walk goes from ENDCOLLECTIVE 9 to row 5 and
    /// meets g's RET 7, which f's ReturnProof does not prove, so RET 7 lands anywhere even though g's proof ties it.
    /// Rust leaves ENDCOLLECTIVE 9 unpaired, because the entry reaches it without passing row 5.
    #[test]
    fn a_callee_walk_takes_an_unpaired_endcollective_back_to_its_warpsync() {
        let brk = InstFlags::FLOW_BREAK;
        let call = |pc: u32, to: i64| {
            mk(pc, "CALL", "CALL.REL.NOINC", FlowKind::Call, brk, Guard::Always, Some((to - pc as i64) * 16), None, vec![])
        };
        let nop = |pc: u32| mk(pc, "NOP", "NOP", FlowKind::Fallthrough, InstFlags::empty(), Guard::Always, None, None, vec![]);
        let exit = |pc: u32| mk(pc, "EXIT", "EXIT", FlowKind::Exit, brk, Guard::Always, None, None, vec![]);
        // 0: MOV R20, <row 2>;  1: CALL.REL -> 8 (f);  2: MOV R20, <row 4>;  3: CALL.REL -> 6 (g);  4: EXIT;
        // 5: WARPSYNC.COLLECTIVE -> 10 (no path from the entry);  g 6: NOP;  7: RET.REL R20 0x0;
        // f 8: NOP;  9: ENDCOLLECTIVE;  10: EXIT
        let rows = vec![
            bake(0, 20, 2), call(1, 8), bake(2, 20, 4), call(3, 6), exit(4),
            mk(5, "WARPSYNC", "WARPSYNC.COLLECTIVE", FlowKind::CollectiveStart, InstFlags::empty(), Guard::Always, Some(5 * 16), None, vec![]),
            nop(6),
            mk(7, "RET", "RET.REL.NODEC", FlowKind::Ret, brk, Guard::Always, Some(-7 * 16), None,
               vec![reg(20, AccessKind::Use, 0, 0), reg(21, AccessKind::Use, 0, 1)]),
            nop(8),
            mk(9, "ENDCOLLECTIVE", "ENDCOLLECTIVE", FlowKind::CollectiveEnd, InstFlags::empty(), Guard::Always, None, None, vec![]),
            exit(10),
        ];
        let cfg = build_cfg(&rows, None);
        assert!(cfg.unresolved_collective_pcs.contains(&9), "ENDCOLLECTIVE 9 is unpaired: {:?}", cfg.unresolved_collective_pcs);
        assert!(cfg.landing_ret_pcs.contains(&7), "f's walk meets RET 7, which f's proof does not prove: {:?}", cfg.landing_ret_pcs);
    }

    /// `raw_succ` draws a WARPSYNC.COLLECTIVE's edge to its label whatever its direction (sass_sched/cfg.py:1343-1349),
    /// so g's walk goes from its W at row 8 back to row 6 and meets f's RET 7. g's ReturnProof does not prove it, so
    /// RET 7 is in the reference's `unproven` and lands anywhere, even though f's proof ties it.
    #[test]
    fn a_callee_walk_takes_a_backward_collective_label() {
        let brk = InstFlags::FLOW_BREAK;
        let cond = InstFlags::BRANCH_CONDITIONAL | brk;
        let pred = |p| Guard::Pred { cell: CellId::Pred(p), negated: false, uniform: false };
        let call = |pc: u32, to: i64| {
            mk(pc, "CALL", "CALL.REL.NOINC", FlowKind::Call, brk, Guard::Always, Some((to - pc as i64) * 16), None, vec![])
        };
        let ret = |pc: u32, r: u8| {
            mk(pc, "RET", "RET.REL.NODEC", FlowKind::Ret, brk, Guard::Always, Some(-(pc as i64) * 16), None,
               vec![reg(r, AccessKind::Use, 0, 0), reg(r + 1, AccessKind::Use, 0, 1)])
        };
        // 0: MOV R20, <row 2>;  1: CALL.REL -> 3 (f);  2: EXIT;
        // f 3: MOV R22, <row 5>;  4: CALL.REL -> 8 (g);  5: @P0 BRA 8;  6: NOP;  7: RET.REL R20 0x0;
        // g 8: WARPSYNC.COLLECTIVE -> 6 (a backward label);  9: RET.REL R22 0x0
        let rows = vec![
            bake(0, 20, 2), call(1, 3),
            mk(2, "EXIT", "EXIT", FlowKind::Exit, brk, Guard::Always, None, None, vec![]),
            bake(3, 22, 5), call(4, 8),
            mk(5, "BRA", "BRA", FlowKind::Branch { conditional: true }, cond, pred(0), Some(3 * 16), None, vec![]),
            mk(6, "NOP", "NOP", FlowKind::Fallthrough, InstFlags::empty(), Guard::Always, None, None, vec![]),
            ret(7, 20),
            mk(8, "WARPSYNC", "WARPSYNC.COLLECTIVE", FlowKind::CollectiveStart, InstFlags::empty(), Guard::Always, Some(-2 * 16), None, vec![]),
            ret(9, 22),
        ];
        let cfg = build_cfg(&rows, None);
        assert!(cfg.landing_ret_pcs.contains(&7), "g's walk meets RET 7, which g's proof does not prove: {:?}", cfg.landing_ret_pcs);
    }

    /// The reference's `_pair_walk` follows a WARPSYNC.COLLECTIVE to its label whatever its direction (`extra`,
    /// barrier_flow.py:1096-1100). So B0, armed at row 5 for row 7, reaches BSYNC 2 through W 6's label at row 1, and
    /// BSYNC 2 resumes at rows 4 and 7. Rust must give BSYNC 2 row 7 too, or leave it unresolved.
    #[test]
    fn a_backward_collective_label_carries_barriers_to_the_bsync_above() {
        let brk = InstFlags::FLOW_BREAK;
        let bssy = |pc: u32, to: i64| {
            mk(pc, "BSSY", "BSSY", FlowKind::SetSync, InstFlags::empty(), Guard::Always, Some((to - pc as i64) * 16), Some(0), vec![])
        };
        let nop = |pc: u32| mk(pc, "NOP", "NOP", FlowKind::Fallthrough, InstFlags::empty(), Guard::Always, None, None, vec![]);
        // 0: BSSY B0 -> 4;  1: NOP;  2: BSYNC B0;  3: EXIT;  4: NOP;  5: BSSY B0 -> 7;
        // 6: WARPSYNC.COLLECTIVE -> 1 (a backward label);  7: EXIT
        let rows = vec![
            bssy(0, 4), nop(1),
            mk(2, "BSYNC", "BSYNC", FlowKind::Sync, brk, Guard::Always, None, Some(0), vec![]),
            mk(3, "EXIT", "EXIT", FlowKind::Exit, brk, Guard::Always, None, None, vec![]),
            nop(4), bssy(5, 7),
            mk(6, "WARPSYNC", "WARPSYNC.COLLECTIVE", FlowKind::CollectiveStart, InstFlags::empty(), Guard::Always, Some(-5 * 16), None, vec![]),
            mk(7, "EXIT", "EXIT", FlowKind::Exit, brk, Guard::Always, None, None, vec![]),
        ];
        let cfg = build_cfg(&rows, None);
        assert!(cfg.unresolved_collective_pcs.contains(&6), "a backward label holds no ENDCOLLECTIVE: {:?}", cfg.unresolved_collective_pcs);
        let b2 = cfg.block_of_pc[2] as usize;
        let resumes_at_7 = cfg.blocks[b2].succs.iter().any(|&(d, k)| k == EdgeKind::ConvSync && d == cfg.block_of_pc[7]);
        assert!(
            resumes_at_7 || cfg.unresolved_bsync_pcs.contains(&2),
            "BSYNC 2 must resume at row 7 or stay unresolved: {:?} {:?}", cfg.blocks[b2].succs, cfg.unresolved_bsync_pcs
        );
    }

    /// barrier_flow.py:1233 reads `_falls_through` for the row above a trap helper: `EXIT P1` there may fall into the
    /// helper, so it is no helper, and its RET behind the trap lands anywhere.
    #[test]
    fn a_trap_helper_below_an_exit_with_a_predicate_operand_is_no_helper() {
        let brk = InstFlags::FLOW_BREAK;
        let cond = InstFlags::BRANCH_CONDITIONAL | brk;
        let pred = |p| Guard::Pred { cell: CellId::Pred(p), negated: false, uniform: false };
        let trap = |idx| mk(idx, "BPT", "BPT.TRAP", FlowKind::Trap, brk, Guard::Always, None, None, vec![]);
        let p1 = Access {
            cell: CellId::Pred(1),
            port: PortId::Src { op: 0, word: 0 },
            kind: AccessKind::Use,
            flags: AccessFlags::PRED_DATA,
            reuse_slot: None,
            reuse_flagged: false,
        };
        // The helper test's rows with `EXIT P1` at row 8, which no path reaches, above the helper at rows 9 to 11.
        let rows = |above: Vec<Access>| {
            vec![
                mk(0, "BRA", "BRA", FlowKind::Branch { conditional: true }, cond, pred(0), Some(5 * 16), None, vec![]),
                mk(1, "BSSY", "BSSY", FlowKind::SetSync, InstFlags::empty(), Guard::Always, Some(6 * 16), Some(0), vec![]),
                bake(2, 20, 4),
                mk(3, "CALL", "CALL.REL.NOINC", FlowKind::Call, brk, Guard::Always, Some(6 * 16), None, vec![]),
                mk(4, "BRA", "BRA", FlowKind::Branch { conditional: false }, brk, Guard::Always, Some(2 * 16), None, vec![]),
                trap(5),
                mk(6, "BSYNC", "BSYNC", FlowKind::Sync, brk, Guard::Always, None, Some(0), vec![]),
                mk(7, "EXIT", "EXIT", FlowKind::Exit, brk, Guard::Always, None, None, vec![]),
                mk(8, "EXIT", "EXIT", FlowKind::Exit, brk, Guard::Always, None, None, above),
                trap(9),
                mk(10, "IMAD", "IMAD.MOV.U32", FlowKind::Fallthrough, InstFlags::IMAD_MOV_ZERO, Guard::Always, None, None,
                   vec![reg(21, AccessKind::Def, 0, 0)]),
                mk(11, "RET", "RET.REL.NODEC", FlowKind::Ret, brk, Guard::Always, Some(-11 * 16), None,
                   vec![reg(20, AccessKind::Use, 0, 0), reg(21, AccessKind::Use, 0, 1)]),
            ]
        };
        assert_eq!(build_cfg(&rows(vec![]), None).unresolved_bsync_pcs, Vec::<u32>::new(), "below a plain EXIT it is a helper");
        assert_eq!(build_cfg(&rows(vec![p1]), None).unresolved_bsync_pcs, vec![6], "below EXIT P1 it is no helper");
    }

    /// An R2B a block above a trap reaches the trap's state too, and the reference, which ignores R2B, leaves the
    /// BMOV's own bit there, so the R2B's re-arm must not read as the entry bit that proves the trap.
    #[test]
    fn an_r2b_a_block_above_a_trap_does_not_prove_it() {
        let brk = InstFlags::FLOW_BREAK;
        let cond = InstFlags::BRANCH_CONDITIONAL | brk;
        let pred = |p| Guard::Pred { cell: CellId::Pred(p), negated: false, uniform: false };
        let insts = vec![
            mk(0, "BRA", "BRA", FlowKind::Branch { conditional: true }, cond, pred(0), Some(6 * 16), None, vec![]),
            mk(1, "BMOV", "BMOV.32", FlowKind::Fallthrough, InstFlags::empty(), Guard::Always, None, Some(0),
               vec![reg(2, AccessKind::Use, 0, 0)]),
            mk(2, "R2B", "R2B", FlowKind::Fallthrough, InstFlags::empty(), Guard::Always, None, Some(0), vec![]),
            mk(3, "BRA", "BRA", FlowKind::Branch { conditional: true }, cond, pred(1), Some(6 * 16), None, vec![]),
            mk(4, "BPT", "BPT.TRAP", FlowKind::Trap, brk, Guard::Always, None, None, vec![]),
            mk(5, "BSYNC", "BSYNC", FlowKind::Sync, brk, Guard::Always, None, Some(0), vec![]),
            mk(6, "BSSY", "BSSY", FlowKind::SetSync, InstFlags::empty(), Guard::Always, Some(3 * 16), Some(0), vec![]),
            mk(7, "BRA", "BRA", FlowKind::Branch { conditional: true }, cond, pred(2), Some(-2 * 16), None, vec![]),
            mk(8, "BSYNC", "BSYNC", FlowKind::Sync, brk, Guard::Always, None, Some(0), vec![]),
            mk(9, "EXIT", "EXIT", FlowKind::Exit, brk, Guard::Always, None, None, vec![]),
        ];
        let cfg = build_cfg(&insts, None);
        let trap = cfg.block_of_pc[4] as usize;
        assert!(
            cfg.blocks[trap].succs.iter().any(|&(_, k)| k == EdgeKind::Fallthrough),
            "the trap may return, so it keeps its fall-through"
        );
        assert_eq!(cfg.unresolved_bsync_pcs, vec![5, 8], "row 1's re-arm of B0 reaches both BSYNCs");
    }

    /// A CALL whose callee never returns (two CALLs enter it, and it only exits) ends its path in the reference's
    /// pairing walk (barrier_flow.py:1143-1144), so the BSSY above the CALL never reaches the BSYNC below it, which no
    /// BSSY above pairs linearly: it reads unresolved, and a trap whose only way on is that CALL is not proven.
    #[test]
    fn a_call_that_never_returns_ends_the_pairing_walk() {
        let brk = InstFlags::FLOW_BREAK;
        let cond = InstFlags::BRANCH_CONDITIONAL | brk;
        let pred = |p| Guard::Pred { cell: CellId::Pred(p), negated: false, uniform: false };
        let bra = |pc: u32, to: i64| {
            mk(pc, "BRA", "BRA", FlowKind::Branch { conditional: false }, brk, Guard::Always, Some((to - pc as i64) * 16), None, vec![])
        };
        let call = |pc: u32, to: i64| {
            mk(pc, "CALL", "CALL.REL", FlowKind::Call, brk, Guard::Always, Some((to - pc as i64) * 16), None, vec![])
        };
        let bssy = |pc: u32, to: i64| {
            mk(pc, "BSSY", "BSSY", FlowKind::SetSync, InstFlags::empty(), Guard::Always, Some((to - pc as i64) * 16), Some(0), vec![])
        };
        let bsync = |pc: u32| mk(pc, "BSYNC", "BSYNC", FlowKind::Sync, brk, Guard::Always, None, Some(0), vec![]);
        let exit = |pc: u32| mk(pc, "EXIT", "EXIT", FlowKind::Exit, brk, Guard::Always, None, None, vec![]);

        // 0: BRA 4;  1: CALL 8;  2: BSYNC B0;  3: EXIT;  4: BSSY B0 -> 3;  5: BRA 1;  6: CALL 8;  7: EXIT;  8: EXIT
        let plain = vec![bra(0, 4), call(1, 8), bsync(2), exit(3), bssy(4, 3), bra(5, 1), call(6, 8), exit(7), exit(8)];
        assert_eq!(build_cfg(&plain, None).unresolved_bsync_pcs, vec![2]);

        // The dead-row cover stops there too, so rows 2 and 3 are dead roots of their own, entered unarmed once the
        // RET lands: 0: BSSY B0 -> 6;  1: RET;  2: CALL 8;  3: BSYNC B0;  4: EXIT;  5: CALL 8;  6: EXIT;  7: EXIT;  8: EXIT
        let ret = mk(1, "RET", "RET.REL.NODEC", FlowKind::Ret, brk, Guard::Always, None, None, vec![]);
        let opened = vec![bssy(0, 6), ret, call(2, 8), bsync(3), exit(4), call(5, 8), exit(6), exit(7), exit(8)];
        assert_eq!(build_cfg(&opened, None).unresolved_bsync_pcs, vec![3]);

        // 0: @P0 BRA 5;  1: BPT.TRAP;  2: CALL 10;  3: BSYNC B0;  4: EXIT;  5: BSSY B0 -> 4;  6: BRA 2;  7: CALL 10;
        // 8: EXIT;  9: EXIT;  10: EXIT
        let trapped = vec![
            mk(0, "BRA", "BRA", FlowKind::Branch { conditional: true }, cond, pred(0), Some(5 * 16), None, vec![]),
            mk(1, "BPT", "BPT.TRAP", FlowKind::Trap, brk, Guard::Always, None, None, vec![]),
            call(2, 10), bsync(3), exit(4), bssy(5, 4), bra(6, 2), call(7, 10), exit(8), exit(9), exit(10),
        ];
        let cfg = build_cfg(&trapped, None);
        let trap = cfg.block_of_pc[1] as usize;
        assert!(
            cfg.blocks[trap].succs.iter().any(|&(_, k)| k == EdgeKind::Fallthrough),
            "the trap's only way on is the CALL that never returns, so nothing proves it"
        );
        assert_eq!(cfg.unresolved_bsync_pcs, vec![3]);

        // A CALL the reference may end but Rust cannot prove does: the callee's never-run RET is a NOP there, so its
        // callee never returns and rows 1-5 go unreached, where BSYNC 2 (no linear BSSY above it) reads unresolved.
        // 0: CALL 9;  1: BRA 4;  2: BSYNC B0;  3: EXIT;  4: BSSY B0 -> 3;  5: BRA 2;  6: CALL 9;  7: EXIT;  8: EXIT;
        // 9: @!PT RET;  10: EXIT. Past row 0 the BSSY at row 4 would pair BSYNC 2, so the walk must not just go on.
        let dead_ret = mk(9, "RET", "RET.REL.NODEC", FlowKind::Ret, brk, Guard::Never, None, None, vec![]);
        let unproven = vec![
            call(0, 9), bra(1, 4), bsync(2), exit(3), bssy(4, 3), bra(5, 2), call(6, 9), exit(7), exit(8), dead_ret, exit(10),
        ];
        assert_eq!(build_cfg(&unproven, None).unresolved_bsync_pcs, vec![2], "an unproven end lands anywhere");
    }

    /// An unguarded BMOV that re-arms every barrier kills each one, as the reference's does (barrier_flow.py:1133-1140),
    /// so the entry mark it covers cannot prove the trap below it, and both BSYNCs read unresolved.
    #[test]
    fn an_every_barrier_bmov_above_a_trap_does_not_prove_it() {
        let brk = InstFlags::FLOW_BREAK;
        let cond = InstFlags::BRANCH_CONDITIONAL | brk;
        let pred = |p| Guard::Pred { cell: CellId::Pred(p), negated: false, uniform: false };
        // 0: @P0 BRA -> 6;  1: BMOV (every barrier);  2: NOP;  3: @P1 BRA -> 9;  4: BPT.TRAP;  5: BSYNC B0;
        // 6: BSSY B0 -> 9;  7: @P2 BRA -> 5;  8: BSYNC B0;  9: EXIT
        let insts = vec![
            mk(0, "BRA", "BRA", FlowKind::Branch { conditional: true }, cond, pred(0), Some(6 * 16), None, vec![]),
            mk(1, "BMOV", "BMOV.32", FlowKind::Fallthrough, InstFlags::BMOV_REARMS_EVERY_BAR, Guard::Always, None, None,
               vec![reg(0, AccessKind::Def, 0, 0)]),
            mk(2, "NOP", "NOP", FlowKind::Fallthrough, InstFlags::empty(), Guard::Always, None, None, vec![]),
            mk(3, "BRA", "BRA", FlowKind::Branch { conditional: true }, cond, pred(1), Some(6 * 16), None, vec![]),
            mk(4, "BPT", "BPT.TRAP", FlowKind::Trap, brk, Guard::Always, None, None, vec![]),
            mk(5, "BSYNC", "BSYNC", FlowKind::Sync, brk, Guard::Always, None, Some(0), vec![]),
            mk(6, "BSSY", "BSSY", FlowKind::SetSync, InstFlags::empty(), Guard::Always, Some(3 * 16), Some(0), vec![]),
            mk(7, "BRA", "BRA", FlowKind::Branch { conditional: true }, cond, pred(2), Some(-2 * 16), None, vec![]),
            mk(8, "BSYNC", "BSYNC", FlowKind::Sync, brk, Guard::Always, None, Some(0), vec![]),
            mk(9, "EXIT", "EXIT", FlowKind::Exit, brk, Guard::Always, None, None, vec![]),
        ];
        let cfg = build_cfg(&insts, None);
        let trap = cfg.block_of_pc[4] as usize;
        assert!(
            cfg.blocks[trap].succs.iter().any(|&(_, k)| k == EdgeKind::Fallthrough),
            "the trap may return, so it keeps its fall-through"
        );
        assert_eq!(cfg.unresolved_bsync_pcs, vec![5, 8]);
    }

    /// A BSYNC no pairing walk reaches is paired with its linear BSSY alone, and reads unresolved when no BSSY of its
    /// barrier comes before it (barrier_flow.py:1500-1504, `un or not ts`).
    #[test]
    fn a_bsync_no_walk_reaches_is_unresolved_without_a_bssy_above_it() {
        let brk = InstFlags::FLOW_BREAK;
        let exit = |pc| mk(pc, "EXIT", "EXIT", FlowKind::Exit, brk, Guard::Always, None, None, vec![]);
        let bsync = |pc| mk(pc, "BSYNC", "BSYNC", FlowKind::Sync, brk, Guard::Always, None, Some(0), vec![]);
        // 0: EXIT;  1: BSYNC B0;  2: EXIT
        let bare = build_cfg(&vec![exit(0), bsync(1), exit(2)], None);
        assert_eq!(bare.unresolved_bsync_pcs, vec![1]);
        // 0: BSSY B0 -> 3;  1: EXIT;  2: BSYNC B0;  3: EXIT
        let bssy = mk(0, "BSSY", "BSSY", FlowKind::SetSync, InstFlags::empty(), Guard::Always, Some(3 * 16), Some(0), vec![]);
        let linear = build_cfg(&vec![bssy, exit(1), bsync(2), exit(3)], None);
        assert!(linear.unresolved_bsync_pcs.is_empty(), "{:?}", linear.unresolved_bsync_pcs);
        // 0: EXIT;  1: @!PT BSSY B0 -> 3;  2: BSYNC B0;  3: EXIT: a never-run BSSY is a NOP to the reference
        let never = mk(1, "BSSY", "BSSY", FlowKind::SetSync, InstFlags::empty(), Guard::Never, Some(2 * 16), Some(0), vec![]);
        let dead = build_cfg(&vec![exit(0), never, bsync(2), exit(3)], None);
        assert_eq!(dead.unresolved_bsync_pcs, vec![2]);
    }

    /// When the re-arm walk stops at a jump it cannot follow, every arm of the barrier the function holds counts,
    /// a BSSY whose target names no row among them (barrier_flow.py:1413).
    #[test]
    fn an_aborted_re_arm_walk_counts_a_bssy_with_no_target_row() {
        let brk = InstFlags::FLOW_BREAK;
        let cond = InstFlags::BRANCH_CONDITIONAL | brk;
        let pred = |p| Guard::Pred { cell: CellId::Pred(p), negated: false, uniform: false };
        // 0: BSSY B0 -> 3;  1: @P0 BRA -> 4;  2: BSYNC B0;  3: EXIT;  4: BRX;  5: BSSY B0 -> no row;  6: EXIT
        let insts = vec![
            mk(0, "BSSY", "BSSY", FlowKind::SetSync, InstFlags::empty(), Guard::Always, Some(3 * 16), Some(0), vec![]),
            mk(1, "BRA", "BRA", FlowKind::Branch { conditional: true }, cond, pred(0), Some(3 * 16), None, vec![]),
            mk(2, "BSYNC", "BSYNC", FlowKind::Sync, brk, Guard::Always, None, Some(0), vec![]),
            mk(3, "EXIT", "EXIT", FlowKind::Exit, brk, Guard::Always, None, None, vec![]),
            mk(4, "BRX", "BRX", FlowKind::IndirectBranch, brk, Guard::Always, None, None, vec![]),
            mk(5, "BSSY", "BSSY", FlowKind::SetSync, InstFlags::empty(), Guard::Always, Some(1000 * 16), Some(0), vec![]),
            mk(6, "EXIT", "EXIT", FlowKind::Exit, brk, Guard::Always, None, None, vec![]),
        ];
        assert_eq!(build_cfg(&insts, None).unresolved_bsync_pcs, vec![2], "the aborted walk counts row 5's bit");
    }
}
