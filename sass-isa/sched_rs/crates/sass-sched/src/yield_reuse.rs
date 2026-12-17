//! `yl_pace` yield selection and sound `.reuse` automaton synthesis.

use ahash::AHashSet;
use sass_cfg::Cfg;
use sass_ir::{AccessFlags, AccessKind, CtrlWord, InstFlags, PipeClass, TypedInst};
use sass_policy::PinSpec;
use sass_schema_bin::compiler::CompiledSchema;

#[inline]
fn is_always_y1(mnemonic: &str) -> bool {
    matches!(
        mnemonic,
        "CALL"
            | "BSYNC"
            | "NANOSLEEP"
            | "DMMA"
            | "UTCQMMA"
            | "ATOM"
            | "ATOMG"
            | "ATOMS"
            | "REDG"
            | "REDUX"
            | "CCTL"
            | "UTMACCTL"
            | "ARRIVES"
            | "QSPC"
            | "QMMA"
            | "STAS"
            | "BRX"
            | "BRXU"
            | "MATCH"
            | "PREEXIT"
            | "UTMAPF"
            | "UCGABAR_ARV"
            | "BMOV"
            | "B2R"
            | "BREV"
            | "MOVM"
            | "UTCCP"
            | "UGETNEXTWORKID"
            | "UVIRTCOUNT"
            | "OMMA"
            | "UTCOMMA"
            | "FCHK"
            | "CGAERRBAR"
    )
}

#[inline]
fn is_always_y0(mnemonic: &str) -> bool {
    matches!(mnemonic, "ERRBAR" | "RPCMOV")
}

/// Apply silicon-proven yield rules (`YIELD.md` encoding invariants, `ALWAYS_Y1`/`ALWAYS_Y0`,
/// `RULE-L` dependency waits and indirect-transfer yields under mimicry, plus `yl_pace` periodic
/// warp switch marks to prevent high-occupancy starvation) while obeying `ControlLegality`.
#[allow(clippy::too_many_arguments)]
pub fn assign_yields(
    schema: &CompiledSchema,
    cfg: &Cfg,
    insts: &[TypedInst],
    words: &[u128],
    ctrls: &mut [CtrlWord],
    pins: &PinSpec,
    ultraslow: bool,
    mimicry_yield: bool,
) {
    let n = insts.len();
    for blk in &cfg.blocks {
        let start = blk.start_pc as usize;
        let end = (blk.end_pc as usize).min(n);
        let mut since_switch: u32 = 0;

        for i in start..end {
            if pins.at(i).yield_bit {
                let st = ctrls[i].stall as u32;
                if !ctrls[i].yield_bit || (ctrls[i].write_bar >= 6 && st >= 5) {
                    since_switch = 0;
                } else {
                    since_switch = since_switch.saturating_add(st.max(1));
                }
                continue;
            }
            let inst = &insts[i];
            let is_depbar = inst.flags.contains(InstFlags::IS_DEPBAR);
            let st = ctrls[i].stall;

            // Encoding invariants & ALWAYS_Y0 (0 exceptions across 136M instructions in YIELD.md).
            // If `pin.reuse_mask` is non-zero on a non-DEPBAR instruction, clearing `yield_bit`
            // without clearing `reuse_mask` creates an illegal `(yield=0, reuse!=0)` control word.
            let pinned_reuse_needs_y1 =
                !is_depbar && pins.at(i).reuse_mask && ctrls[i].reuse_mask != 0;
            if ultraslow
                || st == 0
                || st >= 12
                || is_depbar
                || (!pinned_reuse_needs_y1 && is_always_y0(&inst.mnemonic))
            {
                ctrls[i].yield_bit = pinned_reuse_needs_y1 && !is_depbar && st > 0 && st < 12;
                if !is_depbar && !pins.at(i).reuse_mask {
                    ctrls[i].reuse_mask = 0;
                }
                since_switch = 0;
                continue;
            }

            let has_reuse = ctrls[i].reuse_mask != 0;
            let force_y1 = has_reuse
                || is_always_y1(&inst.mnemonic)
                || inst.guard.is_never()
                || st == 1;

            let mut want_y1 = if force_y1 {
                true
            } else if ctrls[i].wait_mask != 0 && st >= 6 {
                false
            } else if ctrls[i].write_bar < 6 {
                // Scoreboard allocation leans y=1 (RULE-S, 96.8-99.98%).
                true
            } else if mimicry_yield {
                // RULE-L: fixed-latency producer with distance-1 RAW consumer at stall >= 3 yields (`y=0`).
                let next_in_bb = (i + 1 < end).then(|| &insts[i + 1]);
                let raw_dist1 = st >= 3
                    && next_in_bb.is_some_and(|nxt| {
                        inst.defs()
                            .any(|d| nxt.uses().any(|u| !u.port.is_guard() && u.cell == d.cell))
                    });
                let pre_indirect = inst.mnemonic == "LEPC"
                    || next_in_bb.is_some_and(|nxt| {
                        matches!(nxt.mnemonic.as_str(), "CALL" | "BRX" | "BRXU")
                    });
                let wait_yield =
                    ctrls[i].wait_mask != 0 && st >= 5 && !inst.flags.contains(InstFlags::FLOW_BREAK);
                !(raw_dist1 || pre_indirect || wait_yield)
            } else {
                true
            };

            // `yl_pace` (proven on B300 silicon): on dense ALU streams, emit a warp switch (`y=0`)
            // on a stall-2 unscoreboarded row once >= 10 issue cycles elapsed since the last switch,
            // skipping the 7 rows immediately before `BAR` and `FLOW_BREAK` rows.
            if want_y1
                && !force_y1
                && st == 2
                && ctrls[i].write_bar >= 6
                && !inst.flags.contains(InstFlags::FLOW_BREAK)
                && since_switch >= 10
            {
                let near_bar = ((i + 1)..end.min(i + 8)).any(|k| insts[k].mnemonic == "BAR");
                if !near_bar {
                    want_y1 = false;
                }
            }

            let pipe_ok = matches!(
                inst.pipe,
                PipeClass::Alu
                    | PipeClass::Fma
                    | PipeClass::FmaHeavy
                    | PipeClass::Int
                    | PipeClass::Fp16
                    | PipeClass::Fp64
                    | PipeClass::Xu
                    | PipeClass::Udp
                    | PipeClass::Lsu
                    | PipeClass::Adu
                    | PipeClass::Tex
                    | PipeClass::Tensor
                    | PipeClass::Cbu
                    | PipeClass::Fe
            ) || inst.flags.contains(InstFlags::FLOW_BREAK)
                || inst.flags.contains(InstFlags::IS_NOP);

            let legal_y1 = if want_y1 && pipe_ok {
                if let Some(ref ctl) = schema.control_legality {
                    let printed = inst.declared_reuse_slots_mask();
                    let declares = inst.flags.contains(InstFlags::HAS_EXPLICIT_REUSE);
                    let packed = ctrls[i].pack_into_u128(words[i], is_depbar);
                    let rm = if is_depbar || pins.at(i).reuse_mask {
                        ctrls[i].reuse_mask
                    } else {
                        0
                    };
                    let legal_mask = ctl.legal_stalls(
                        &inst.variant_key,
                        packed,
                        true,
                        rm,
                        printed,
                        declares,
                        inst.rendered_ops_mask,
                    );
                    ((legal_mask >> st) & 1) != 0
                } else {
                    true
                }
            } else {
                false
            };

            ctrls[i].yield_bit = want_y1 && pipe_ok && legal_y1;
            if !ctrls[i].yield_bit && !is_depbar && !pins.at(i).reuse_mask {
                ctrls[i].reuse_mask = 0;
            }
            if !ctrls[i].yield_bit || (ctrls[i].write_bar >= 6 && st >= 5) {
                since_switch = 0;
            } else {
                since_switch = since_switch.saturating_add(st as u32);
            }
        }
    }
}

/// Which later read `synthesize_and_prune_reuse` may set a `.reuse` flag for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReuseSynthesis {
    /// Set no flag, and clear the mask of every row that is neither pinned nor a `DEPBAR`.
    Off,
    /// The next read through the slot: any other register read there ends the scan.
    NextInSlot,
    /// The next read through the slot of the register's own bank. The cache keeps one entry per (slot, register
    /// parity) (YIELD.md §5), so a read of a register of the other parity leaves the entry and the scan goes on.
    NextInBank,
}

/// Synthesize `.reuse` flags only on provably stale-free same-block operand cache hits,
/// OR prune unsafe `.reuse` bits on existing rows (never touching `DEPBAR` bits `122..125`).
pub fn synthesize_and_prune_reuse(
    schema: &CompiledSchema,
    cfg: &Cfg,
    insts: &[TypedInst],
    words: &[u128],
    ctrls: &mut [CtrlWord],
    pins: &PinSpec,
    synthesis: ReuseSynthesis,
) {
    for blk in &cfg.blocks {
        let start = blk.start_pc as usize;
        let end = blk.end_pc as usize;
        for i in start..end {
            let inst = &insts[i];
            if inst.flags.contains(InstFlags::IS_DEPBAR) {
                continue;
            }
            if pins.at(i).reuse_mask {
                continue;
            }
            if !ctrls[i].yield_bit
                || synthesis == ReuseSynthesis::Off
                || !inst.flags.contains(InstFlags::HAS_EXPLICIT_REUSE)
                || inst.guard.may_skip()
                || inst.flags.contains(InstFlags::FLOW_BREAK)
                || inst.latency_class != sass_ir::LatencyClass::Fixed
                || ctrls[i].write_bar < 6
                || ctrls[i].read_bar < 6
            {
                ctrls[i].reuse_mask = 0;
                continue;
            }

            // Collect cells defined by `inst` itself so we never set `.reuse` on a self-overwritten register!
            let i_written: AHashSet<_> = inst.defs().map(|d| d.cell).collect();

            // Only enable `.reuse` on single-word 32-bit `Reg` slot `s` reading `cell` if:
            // 1) `inst` is unguarded, non-flow-break, unbarriered `Fixed`, does not write `cell`, and reads a single `Reg` in slot `s`;
            // 2) A subsequent unguarded `Fixed` instruction `j` in the SAME basic block reads only that exact `cell` in slot `s`;
            // 3) NO intervening instruction writes `cell`, clears `yield_bit`, waits, breaks flow, or re-uses slot `s` for another cell
            //    (under `NextInBank`: for another cell of the same parity);
            // 4) `ControlLegality` permits setting slot `s` at `(stall, yield_bit)`.
            let mut mask = 0u8;
            let printed = inst.declared_reuse_slots_mask();
            for slot in 0..4u8 {
                let slot_uses: Vec<_> = inst.uses().filter(|u| u.reuse_slot == Some(slot)).collect();
                // Never reuse a multiword operand: the checks below watch one register, so a write of another of its
                // words would go unseen. Each word carries the slot, the first marked WIDE_LO (decoder push_cell_span).
                if slot_uses.len() != 1 || slot_uses[0].flags.contains(AccessFlags::WIDE_LO) {
                    continue;
                }
                let cell = slot_uses[0].cell;
                let sass_ir::CellId::Reg(reg) = cell else {
                    continue;
                };
                if i_written.contains(&cell) {
                    continue;
                }
                let mut safe_hit = false;
                for j in (i + 1)..end.min(i + 8) {
                    let nxt = &insts[j];
                    if ctrls[j].wait_mask != 0 || nxt.flags.contains(InstFlags::FLOW_BREAK)
                    {
                        break;
                    }
                    let slot_readers: Vec<_> = nxt
                        .uses()
                        .filter(|u| u.reuse_slot == Some(slot))
                        .collect();
                    // A wide operand reads both banks, so it ends the scan whatever its base register.
                    let reads_other_bank = synthesis == ReuseSynthesis::NextInBank
                        && slot_readers.iter().all(|u| {
                            matches!(u.cell, sass_ir::CellId::Reg(r) if (r ^ reg) & 1 == 1)
                                && !u.flags.intersects(AccessFlags::WIDE_LO | AccessFlags::WIDE_HI)
                        });
                    if !slot_readers.is_empty() && !reads_other_bank {
                        if !nxt.guard.may_skip()
                            && slot_readers.len() == 1
                            && slot_readers[0].cell == cell
                            && !slot_readers[0].flags.contains(AccessFlags::WIDE_LO)
                        {
                            safe_hit = true;
                        }
                        break;
                    }
                    // A raw yield of zero drops entries *after* this row reads.
                    // It can be the consumer, but no later row can hit (YIELD.md §5).
                    if !ctrls[j].yield_bit || nxt
                        .accesses
                        .iter()
                        .any(|a| a.kind == AccessKind::Def && a.cell == cell)
                    {
                        break;
                    }
                }
                if safe_hit {
                    let cand_mask = mask | (1u8 << slot);
                    let packed = ctrls[i].pack_into_u128(words[i], false);
                    let legal = schema.control_legality.as_ref().is_none_or(|ctl| {
                        let m = ctl.legal_stalls(
                            &inst.variant_key,
                            packed,
                            ctrls[i].yield_bit,
                            cand_mask,
                            printed,
                            true,
                            inst.rendered_ops_mask,
                        );
                        ((m >> ctrls[i].stall) & 1) != 0
                    });
                    if legal {
                        mask = cand_mask;
                    }
                }
            }
            ctrls[i].reuse_mask = mask;
        }
    }
}
