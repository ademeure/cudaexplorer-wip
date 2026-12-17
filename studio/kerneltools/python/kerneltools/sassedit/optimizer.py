"""The SASS pane's Rust search and its checked cubin edits.

A request owns its architecture, schema and effort. The Rust proposal has no
authority to ship a word. The editor must apply and verify it as usual.
"""
from __future__ import annotations

import re
from pathlib import Path

from rsi_core import ctrl, sass_text
from kerneltools.sassedit import (attrs, cubin, edit_cli, jsonl, linked_edit, resize, reuse_auto, reuse_cache, sched,
                                  textedit)
from kerneltools.sassedit import reschedule as rs

EFFORT = ("fast", "balanced", "thorough")
# docs/KTIME_PLAN.md, "THE DEFERRED BARRIER", issue at least six cycles after BAR on sm_120a.
_PASS = frozenset("MOV FADD FFMA HFMA2 FMNMX IADD3 IMAD LEA LOP3 SHF SEL PRMT IABS I2FP F2FP "
                  "R2UR UIADD3 ULEA USHF ULOP3".split())
_LAUNCH = frozenset("UTMALDG UTCHMMA UTCQMMA UTCOMMA UTCCP".split())
_PURE = frozenset("MOV UMOV VIADD IADD3 IMAD LEA LOP3 SHF UIADD3 ULEA UIMAD USHF ULOP3".split())
_MOV = re.compile(r"UMOV UR(\d+), (URZ|UR\d+|0x[\da-fA-F]+|\d+)")
_POLL = re.compile(r"SYNCS\.PHASECHK\.TRANS64\.TRYWAIT P([0-6]), .+")
_RETRY = re.compile(r"@!P([0-6]) BRA 0x[\da-fA-F]+")
_JUMP = re.compile(r"BRA 0x[\da-fA-F]+")


def _native(request, **kwargs):
    engine = sched._stall_fn("optimize", "rs_backend")
    if engine is None:
        raise ValueError("Rust optimizer unavailable (sass_sched.rs_backend)")
    try:
        return engine(request, **kwargs)
    except (OSError, RuntimeError) as e:
        raise ValueError(f"Rust optimizer unavailable: {e}") from e


def _pure(text, writes):
    # No guard, predicate result, carry, special state, packed/partial or
    # implicit pair destination. Don't speculate constant or special reads.
    if (rs.root_of(text) not in _PURE or len(writes) != 1 or "[" in text or
            rs._PRED_OPERAND.search(text) or ".X " in text or ".X." in text):
        return False
    if rs.root_of(text) == "MOV" and rs._dest_block(text, writes) is None:
        return False
    return re.fullmatch(r"U?R\d+", text.split(None, 1)[1].split(",")[0]) is not None


def _facts(rows, pinned, coalesce=False):
    """All explicit entries must resolve. A register jump can land in a retry block."""
    # Mark baked return points as additional unknown entries. The strict
    # retargeter independently proves every return address before resizing.
    texts = [t for _, t, _ in rows]
    returns = linked_edit.return_points(texts, 0) if any("CALL" in t for t in texts) else set()
    facts = []
    for i, (slot, text, enc) in enumerate(rows):
        if slot != i:
            return None
        text = text.replace(".reuse", "")
        bare = rs._analyze.strip_pred(text)
        root = rs.root_of(bare)
        if root in {"BRX", "BRXU", "JMX", "JMXU", "JMP", "BMOV", "CALLA", "CALLU", "RETU", "LEPC", "ULEPC"}:
            return None
        if root != "RET" and reuse_cache.transfer_target(text) in ("absolute", "register"):
            return None
        if root == "RET" and not (returns and re.fullmatch(r"RET\.REL\.NODEC R\d+ 0x0", bare)):
            return None
        d, r = rs.pair_defs_reads(text)
        fields = cubin.decode_control(enc)
        f = dict(reads=sorted(r), writes=sorted(d), pinned=i in pinned and "EIATTR_MBARRIER_INSTR_OFFSETS" not in pinned[i],
                 pure=_pure(text, d) and not fields["wait_mask"] and fields["wr_barrier"] == 7
                 and fields["rd_barrier"] == 7,
                 # after a guarded EXIT the warp can run its other lanes before the ones that stay
                 opaque=root not in rs._PLAIN_ROOTS | {"BRA", "NOP", "EXIT"} or root == "EXIT" and text != "EXIT",
                 stops=bool(_JUMP.fullmatch(text)) or text == "EXIT")
        if coalesce and f["pure"] and not (".HI" in text or ".WIDE" in text):
            f["scalar"] = True
        if i in returns:
            f.update(opaque=True, pinned=True)
        target = sass_text.PCREL_RE.match(text)
        if target:
            addr = int(target["target"], 0)
            if addr % 16 or not 0 <= addr // 16 < len(rows):
                return None
            f["target"] = addr // 16
        elif root in ("BRA", "BSSY", "CALL"):
            return None
        if m := _MOV.fullmatch(text):
            dst, src = m.groups()
            v = 0 if src == "URZ" else (-1-int(src[2:]) if src.startswith("UR") else int(src, 0))
            f["uniform"] = [int(dst), v]
            # Do not erase a possibly unrelated scoreboard wait or token.
            f["pinned"] |= not f["pure"]
        if m := _POLL.fullmatch(text):
            f["poll"] = [text, int(m[1])]
        if m := _RETRY.fullmatch(text):
            f["retry"] = int(m[1])
        if _JUMP.fullmatch(text):
            f["jump"] = True
        if text == "YIELD":
            f["yield_op"] = True
        facts.append(f)
    return facts


def _rewrite(data, kernel, mode, rows, clean, arch):
    """Remove only proven redundant definitions and exclusively owned cold paths.

    The retry becomes a new backward branch anchored to the original hot poll.
    The original branch is gone, so success-path calculations keep their origins.
    A single strict retarget and apply fixes every PC, table and edited seam.
    """
    removed = set(clean["uniform"])
    branch_at, pending = {}, set()
    renamed = {}
    for i, old, new in clean["renames"]:
        head, tail = rows[i][1].replace(".reuse", "").split(",", 1)
        new_source = "URZ" if new is None else f"UR{new}"
        tail, count = re.subn(rf"\bUR{old}\b", new_source, tail)
        if not count:
            raise ValueError("A uniform use was implicit.")
        renamed[i] = head + "," + tail
        pending.add(i)
    for f in clean["folds"]:
        if f["cold"]:
            first, last = f["cold"]
            removed.update(range(first, last + 1))
        removed.add(f["branch"])
        branch_at[f["through"]] = f
        # A bare redirection requests the original branch controls. The
        # editor may still need to refill the surrounding program.
        if f["through"] > f["branch"] + 1:
            pending.update(range(f["poll"], f["through"] + 1))
    for i in clean["uniform"]:
        pending.update((i-1, i+1))
    with cubin.deferred_verify():
        encodings = {i: int.from_bytes(cubin.assemble(t, arch, oracle_verify=True), "little")
                     for i, t in renamed.items()}
    def transform(words, origins, marks):
        out, order = [], []
        for i, w in enumerate(words):
            if f := branch_at.get(i):
                a = attrs._attrs_with_branch_target("", f["poll"] * 16)
                if f["branch"] in pending:
                    a = attrs._attrs_with_sched_pending(a)
                out.append((words[f["branch"]], "new", a))
                order.append(f["branch"])
            if i not in removed:
                a = attrs._attrs_with_sched_pending(marks[i]) if i in pending else marks[i]
                out.append((encodings.get(i, w), origins[i], a))
                order.append(i)
        return out, order

    result, order = resize_program(data, kernel, mode, rows, transform)
    return result, order, renamed


def resize_program(data, kernel, mode, rows, transform):
    """Apply a source-checked resize, anchoring every PC before the final fill."""
    with textedit._scratch("kbox_optimize_") as tmp:
        root = Path(tmp)
        src, dump = root / "before.cubin", root / "dump"
        src.write_bytes(data)
        run = edit_cli._run_workflow
        run(["dump", str(src), str(dump)])
        entry = edit_cli._resize_pick_kernel(str(dump), kernel)
        listing = dump / entry["sass"]
        words, origins, marks, meta = jsonl._read_text_program_with_meta(listing)
        if len(words) != len(rows) or any(
                w != int.from_bytes(rows[i][2], "little") or int(origins[i], 0) != 16*i for i, w in enumerate(words)):
            raise ValueError("the optimizer's listing differs from the editor dump")
        out, order = transform(words, origins, marks)
        staged, fixed = root / "changed.jsonl", root / "fixed.jsonl"
        staged.write_text(jsonl._build_program_text(*(list(x) for x in zip(*out)), source_meta=meta))
        run(["retarget-branches", str(staged), str(fixed), "--strict", "--json",
             *resize.jump_table_argv(str(dump), entry, str(listing))])
        resize.ldgsts_gate(str(listing), str(fixed), allow_hazard=False, arch=resize.ldgsts_arch(str(src)))
        listing.write_bytes(fixed.read_bytes())
        patched = root / "after.cubin"
        # an internal caller, not a person's SASS edit, so the fill runs today's record (kept_words.NOT_ASKED)
        run(["apply-project", str(dump), str(patched), str(root / "redump"), "--oracle-gate",
             "--sched-mode", mode, "--no-sched-kept-words"])
        result = patched.read_bytes()
    return result, order


def _verify(rows, arch, mode):
    texts = [r[1] for r in rows]
    enc = [r[2] for r in rows]
    addrs = [16*r[0] for r in rows]
    proof = sched.verify_emitted(texts, enc, addrs, arch, mode)
    if proof["status"] != "clean":
        raise ValueError("floor check: " + str(proof.get("hazards") or proof.get("notice"))[:220])
    bars = sched.verify_written(texts, [int.from_bytes(e, "little") for e in enc], addrs, arch, mode)
    if bars:
        raise ValueError("scoreboard check: " + str(bars)[:220])
    return proof


def _decode(data, kernel):
    return rs.rows_from_sass(edit_cli.disasm_text(None, kernel, data=data), data, kernel)


def _price(rows, arch):
    texts = [r[1] for r in rows]
    his = [int.from_bytes(r[2][8:], "little") for r in rows]
    return (rs.replay_cycles(texts, his, arch), rs.replay_cycles(texts, his, arch, rs.MISS_CYCLES),
            sum(ctrl.get(h, "stall", hi=True) for h in his))


def _report(before, after, order, arch, proof, facts, region=None, *, renamed=0, regcount=None):
    lo, hi = region or (0, len(after)-1)
    if "coalesced" in facts:
        # Linear replay would charge for both arms of the alignment guard.
        total = delta = None
        stalls = sum(ctrl.get(int.from_bytes(e, "little"), "stall") for _, _, e in before)
    else:
        cy, miss, stalls = _price(before, arch)
        new, new_miss, total = _price(after, arch)
        delta = total - stalls
        facts["predicted_cycles"] = dict(before=cy, after=new, before_miss=miss,
                                         after_miss=new_miss, miss_cycles=rs.MISS_CYCLES)
    # Deleting rows changes addresses without moving the surviving instructions.
    retained = [i for i in order if i is not None]
    moved = sum(i != j for i, j in zip(retained, sorted(retained)))
    return dict(region=(lo, hi), n_region=hi-lo+1, n_moved=moved, n_renamed=renamed,
                model_makespan=total, static_stall_sum_before=stalls, stall_cycle_delta=delta,
                regcount=regcount, order=order[lo:hi+1], applied=True, verification=proof,
                sched=dict(engine="sass_sched", tier="optimizer"), plan=facts)


def _record_edits(report, before, after, notes):
    facts = report["plan"]
    if notes:
        facts.setdefault("notes", []).extend(notes)
    if report["applied"]:
        report["intended"] = [(i, t) for i, t, _ in after]
        report["n_patched"] = sum(i >= len(before) or e != before[i][2] for i, (_, _, e) in enumerate(after))
    if "reuse_added" in facts:
        facts["reuse_before"] = sum(t.count(".reuse") for _, t, _ in before)
        facts["reuse_after"] = sum(t.count(".reuse") for _, t, _ in after)


class Search:
    def __init__(self, effort, arch):
        self.effort = effort
        self.arch = arch
        try:
            self.ports = reuse_cache.schema_ports(arch)
        except reuse_cache.UNAVAILABLE as exc:
            raise ValueError(f"The optimizer cannot read the operand ports for {arch}.") from exc
        self.notes = []

    @staticmethod
    def uniform_setup(text):
        # For an untimed uniform producer, retain every original RAW gap.
        # Exclude readers with predication, carry, or other implicit inputs.
        return (rs.root_of(text) in {"UMOV", "R2UR", "UIADD3", "ULEA", "USHF", "ULOP3"}
                and not rs._PRED_OPERAND.search(text) and "[" not in text and ".X" not in rs.opcode_of(text))

    @staticmethod
    def launch(text):
        # An unguarded tcgen05 can read an accumulator-enable predicate.
        # No other admitted row can write it. A guard still ends a run.
        return rs.root_of(text) in _LAUNCH and not text.startswith("@")

    def order(self, rows, graph, defs, flow):
        deferred = False
        if flow and flow[1] and self.arch == "sm_120a":
            row_before = flow[0][flow[1]-1]
            deferred = (row_before[1].startswith("BAR.SYNC.DEFER_BLOCKING ") and
                        cubin.decode_control(row_before[2])["stall"] >= 6)
        for (_, text, enc), node, written in zip(rows, graph, defs):
            root = rs.root_of(text)
            ports = [-1]*4
            operands = text.split(None, 1)[-1].replace(".reuse", "").split(",")
            for p in self.ports.ports(int.from_bytes(enc, "little")).reads:
                if p.kind == "R" and p.operand < len(operands):
                    # Renamed candidates carry the old encoding until selected.
                    m = re.fullmatch(r"[-~|]*R(\d+)\|?", operands[p.operand].strip())
                    if m and int(m[1]) not in written:
                        ports[p.port] = int(m[1])
            node.update(ports=ports, passes=root in _PASS,
                        launch=root in _LAUNCH or root in rs._LOAD_BASES, asynchronous=root in _LAUNCH)
        result = _native({"order": dict(rows=graph, effort=EFFORT.index(self.effort), deferred=deferred)})
        if result:
            base = 0
            for row in graph:
                if not deferred or not row["passes"]:
                    break
                base += 1
            prior = sum(i for i, node in enumerate(graph) if node["asynchronous"])
            issued = sum(i for i, j in enumerate(result["order"]) if graph[j]["asynchronous"])
            old_hits = sum(x >= 0 and x == y for a, b in zip(graph, graph[1:])
                           for x, y in zip(a["ports"], b["ports"]))
            self.gain = result["base_cycles"] - result["cycles"]
            self.extra = (result["base_miss_cycles"] - result["miss_cycles"],
                          result["overlap"] - base, prior - issued, result["hits"] - old_hits)
        return (result["order"], result["stalls"]) if result else None

    def cleanup(self, data, rows, kernel, mode, pinned, force, rename=True):
        if not any("UMOV " in t or ".TRYWAIT " in t for _, t, _ in rows):
            return None
        facts = _facts(rows, pinned, coalesce=rename and self.effort == "thorough")
        if not facts:
            self.notes.append("Unresolved control flow prevented instruction removal.")
            return None
        clean = _native({"cleanup": facts})
        if not force:  # with nothing hoisted, a fold only shortens the listing and loses the retry's YIELD
            clean["folds"] = [f for f in clean["folds"] if f["through"] > f["branch"] + 1]
        if not any(clean.values()):
            return None
        try:
            result, order, renamed = _rewrite(data, kernel, mode, rows, clean, self.arch)
            after = _decode(result, kernel)
            if len(after) != len(order):
                raise ValueError("resizing introduced additional rows")
            positions = {old: i for i, old in enumerate(order)}
            if any(after[positions[i]][1].replace(".reuse", "") != wanted for i, wanted in renamed.items()):
                raise ValueError("a coalesced uniform operand differs after assembly")
            for f in clean["folds"]:
                target = positions[f["poll"]]
                branch = after[positions[f["branch"]]][1]
                if not _RETRY.fullmatch(branch) or int(branch.split()[-1], 0) != target * 16:
                    raise ValueError("retry branch does not land at its poll")
            proof = _verify(after, self.arch, mode)
        except (ValueError, RuntimeError) as e:
            # Workflow errors can include the temporary dump's local path.
            why = re.sub(r"/[^ ]+\.jsonl:", "listing:", str(e))
            self.notes.append("Instruction removal refused: " + why[:360])
            return None
        # The price counts every listed row once. A warp whose polls pass never runs a fold's cold
        # rows, so deleting them is no saving.
        cold = {i for f in clean["folds"] if f["cold"] for i in range(f["cold"][0], f["cold"][1] + 1)}
        hot = [row for i, row in enumerate(rows) if i not in cold]
        if not force and _price(after, self.arch)[:2] > _price(hot, self.arch)[:2]:
            self.notes.append("The shorter schedule would cost more predicted cycles.")
            return None
        info = dict(removed_uniform=len(clean["uniform"]), uniform_uses_renamed=len(renamed),
                    folded_retries=sum(bool(f["cold"]) for f in clean["folds"]),
                    hoisted=sum(f["through"] - f["branch"] - 1 for f in clean["folds"]))
        return result, after, order, proof, info

    def adjacent_hits(self, rows):
        """Count flagged reads consumed on the same port in the next instruction.

        A hint on a dead operand isn't an argument against a better order.
        The timing model doesn't price register-bank conflicts, so it can't
        settle a trade between issue time and a useful cache hit.
        """
        hits = 0
        for (_, t, e), (_, nxt, enc) in zip(rows, rows[1:]):
            if ".reuse" not in t or nxt.startswith("@") or t.startswith("@"):
                continue
            w = int.from_bytes(e, "little")
            if reuse_cache.drops(t, w):
                continue
            used = {(p.port, p.reg) for p in self.ports.ports(int.from_bytes(enc, "little")).reads
                    if p.kind == "R"}
            mask = ctrl.get(w, "reuse")
            hits += sum(1 for p in self.ports.ports(w).reads if p.kind == "R" and mask & (1 << p.port)
                        and (p.port, p.reg) in used)
        return hits

    def reuse(self, data, kernel, rows, mode, region, *, banks=None):
        if banks is not None and not banks:
            return None
        try:
            return self._reuse(data, kernel, rows, mode, region, banks)
        except (ValueError, *reuse_cache.UNAVAILABLE) as exc:
            self.notes.append("Reuse refused. " + str(exc)[:320])
            return None

    def _reuse(self, data, kernel, rows, mode, region, banks):
        """Synthesize on final encodings, then prove validity until the next flush.

        Limit the distance to a proved flush so checking many flags is linear
        even on a hand-written kernel with no yield for thousands of rows.
        """
        texts = [t for _, t, _ in rows]
        words = [int.from_bytes(e, "little") for _, _, e in rows]
        lo, hi = region or (0, len(rows)-1)
        masks = _native("reuse", arch=self.arch, words=words)
        if len(masks) != len(rows):
            raise ValueError("reuse planner returned a different row count")
        if banks is not None:
            # Intersect with local conflict witnesses. A subset of a legal
            # reuse mask need not itself be legal.
            masks = [m if m & banks.get(i, 0) == m else 0 for i, m in enumerate(masks)]
        candidates = {}
        drop = len(rows)
        for i in reversed(range(len(words))):
            if reuse_cache.drops(texts[i], words[i]):
                drop = i
            if (lo <= i < hi and (not region or drop <= hi) and masks[i] and drop-i <= 32 and
                    not ctrl.get(words[i], "reuse") and not rs._is_depbar(texts[i])):
                if banks is not None and len(candidates) == 16:
                    break
                candidates[i] = masks[i]
                words[i] = ctrl.put(words[i], "reuse", masks[i])
        if not candidates:
            return None
        # The second judge, reuse_cache's rule, keeps a row's whole mask or none of it.
        candidates = reuse_auto.judged(texts, words, self.arch, candidates)
        if not candidates:
            return None
        patches = {rows[i][0]: words[i].to_bytes(16, "little") for i in candidates}
        result = cubin.patch_words(data, kernel, patches)
        after = _decode(result, kernel)
        if (len(rows) != len(after) or any(e2 != patches.get(i, e) or
                t.replace(".reuse", "") != t2.replace(".reuse", "") or
                (j in candidates and t2.count(".reuse") != candidates[j].bit_count())
                for j, ((i, t, e), (_, t2, e2)) in enumerate(zip(rows, after)))):
            raise ValueError("reuse did not decode to the proposed operands and flags")
        return result, after, _verify(after, self.arch, mode), sum(m.bit_count() for m in candidates.values())


def local_free(rows, runs, regcount):
    """Registers killed before their next read on every exit from a run, below `regcount`, the edit's register budget.

    Scan back only through known fallthroughs. Do not consume a conditional
    or partial definition as a kill. Exclude everything this run names.
    """
    ends = {hi: lo for lo, hi in runs}
    by_start = {}
    dead = set()
    for i in reversed(range(len(rows))):
        if i in ends:
            lo = ends[i]
            used = {x for _, text, _ in rows[lo:i+1] for x in set.union(*rs.pair_defs_reads(text))}
            by_start[lo] = dead - used
        t = rows[i][1]
        base = rs.root_of(rs._analyze.strip_pred(t))
        if base not in rs._PLAIN_ROOTS:
            dead.clear()
            continue
        writes, reads = rs.pair_defs_reads(t)
        block = rs._dest_block(t, writes)
        if block and block[0] + block[1] <= regcount - rs.RESERVED_TOP_REGS:
            dead.update(range(block[0], block[0] + block[1]))
        dead.difference_update(reads)
    return by_start


def finish(data, original, kernel, search, mode, region, rename, force, result, report):
    """Read back the proposed order, then try one resize and one reuse pass."""
    arch = search.arch
    facts = report.setdefault("plan", {})
    facts["effort"] = search.effort
    if (report.get("verification") or {}).get("schedule") == "unchecked" or report.get("sched_infeasible"):
        return result, report
    rows = original
    if report["applied"]:
        decoded = edit_cli.disasm_text(None, kernel, data=result)
        if rs.decode_back_mismatches(result, kernel, report["intended"], decoded):
            raise ValueError("order did not decode to the proposed instructions")
        rows = rs.rows_from_sass(decoded, result, kernel)
    tied = facts.pop("tied_order", False)
    if not region and search.effort != "fast":
        pinned, why = rs._listed_rows(result, kernel)
        if not why and (clean := search.cleanup(result, rows, kernel, mode, pinned, force, rename)):
            result, rows, order, proof, info = clean
            if report["applied"]:
                lo, hi = report["region"]
                order = [report["order"][i-lo] if lo <= i <= hi else i for i in order]
            facts.update(info)
            report = _report(original, rows, order, arch, proof, facts, renamed=report["n_renamed"],
                             regcount=report["regcount"])
            tied = False

    reused = search.reuse(result, kernel, rows, mode, region)
    if report["n_moved"] and not force:
        before_hits = search.adjacent_hits(original)
        after_hits = search.adjacent_hits(reused[1] if reused else rows)
        if after_hits < before_hits:
            why = (f"The new order reduces adjacent .reuse hits from {before_hits} to {after_hits}. "
                   "Use Force to compare it on the GPU.")
            # Discard the order and its statistics. Missing hints on the
            # original order may still be useful.
            facts = {k: facts[k] for k in ("budget", "runs", "effort", "blocked_by") if k in facts}
            report = rs._unchanged(*(region or (0, len(original)-1)), why, plan=facts)
            rows, result, tied = original, data, False
            reused = search.reuse(data, kernel, original, mode, region)
            if reused:
                search.notes.append(why)
    if reused:
        result, rows, proof, facts["reuse_added"] = reused
        if report["applied"]:
            report["verification"] = proof
        else:
            report = _report(original, rows, list(range(len(rows))), arch, proof, facts, region)
    if tied and _tie_score(rows, search) <= _tie_score(original, search):
        facts.pop("regions", None)
        facts.pop("reuse_added", None)
        return data, rs._unchanged(*(region or (0, len(original)-1)),
                                   "No improvement in waits or operand reuse.", plan=facts)
    _record_edits(report, original, rows, search.notes)
    return result, report


def _tie_score(rows, search):
    passed = False
    overlap = launch = 0
    for i, t, e in rows:
        if passed and rs.root_of(t) in _PASS:
            overlap += 1
        else:
            passed = (search.arch == "sm_120a" and t.startswith("BAR.SYNC.DEFER_BLOCKING ")
                      and cubin.decode_control(e)["stall"] >= 6)
        if search.launch(t):
            launch += i
    return overlap, -launch, search.adjacent_hits(rows)
