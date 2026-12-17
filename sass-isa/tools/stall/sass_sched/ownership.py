"""Ownership: whether a finding of an edited kernel sits on rows the edit changed ("yours") or on
rows it left exactly as the original kernel had them ("compiled"). This is the classifier of the
mixed mode (docs/sched/STALL-REVIEW.md section 5), which the preset
``conservative_edits`` names through ``rsi_core.sched_presets.Preset.compiled``. Today it only
labels findings and changes no verdict.

"compiled" is a fact about the rows of the finding's window, and no claim that the pair is safe:

- The original is the kernel the caller gives, which for the fill is its reference or else its
  pre-edit kernel. Nothing here proves that ptxas compiled it, so after an earlier edit the label
  can name that edit's spacing. A caller that needs ptxas's own bytes proves it first
  (``verdict.compiled``, as compiled_own's callers do).
- Only the window's rows are compared. A row inserted or changed before the producer can still
  change when the producer issues, which is why compiled_own has its clause 5, so the label does
  not say that the pair's timing is unchanged.
- A fill record of a read below NVIDIA's contract carries the rule raw, war or waw like any other
  and no field tells it apart, so it can be labelled "compiled" too. The label never says that a
  floor or the contract is met.

It is an allow-list. A finding is "compiled" only when every clause below holds, and "yours"
otherwise, including whenever a clause cannot be decided. Here "the original" is that given
kernel's program, as its texts and 128-bit words, and ``origin[k]`` is the original row that
edited row ``k`` came from, or None for a row the edit inserted.

1. The edit leaves every branch reading what the original's read (vouch.branches_turned) and
   leaves the program's control flow as it was (cfg.control_flow_change), so it cannot change
   whether an untouched pair runs or add a way into a loop. Either test failing or raising makes
   every finding of the kernel "yours".
2. The finding is a straight-line fixed-latency record: an Infeasibility whose rule is raw, war,
   waw or raw_or_dep, or a surface Spacing record of the verifier's walk (family VERIFY) whose
   kind is raw, war or waw, with no route and not NVIDIA's contract record. Every loop-carried,
   scoreboard, guard, contract, drain and other record is "yours".
3. It names a producer row p before its consumer row c, and its spacing is the sum of the judged
   stalls on rows p..c-1 (for a Spacing record, its path is exactly those rows, counted in
   stalls), so the window p..c is the run of rows the finding was timed on.
4. Every row of the window, both ends included, is its original row bit for bit (all 128 bits,
   so the stall, yield, scoreboards, waits and reuse flags too, and a row whose stall the fill
   raised is "yours"), and the window's rows are consecutive in both programs: origin[k] is
   origin[p] + (k - p) for every k in p..c. So no row was inserted, removed or moved inside the
   window, and a neighbour whose spacing the change moved cannot be "compiled".
5. The window is clean: no row from p to c waits on a scoreboard, sets one or is a yield point
   (raw yield bit 0), and no row from p + 1 to c is a block leader (vouch.join_rows; an unknown
   join set makes every finding "yours").
6. No row from p to c-1 moves control and the consumer is no transfer the CFG does not model and
   no jump to a register (compiled_own's clause 4), and nothing in the window decides whether
   the pair runs (vouch.run_decided: no guard on either end, no guarded interior writer of the
   pair's register, no conditional interior transfer).
"""

from __future__ import annotations

import analyze_deps
import contract_guard
from rsi_core.ctrl import BARRIER_NONE

from . import compiled_own, vouch
from .surface import STALL, VERIFY

YOURS, COMPILED = "yours", "compiled"
#: the fill's straight-line fixed-latency rules that may be "compiled" (clause 2)
STRAIGHT_RULES = ("raw", "war", "waw", "raw_or_dep")


def labeller(texts, words, original, origin, *, addrs=None, arch=None, lepc=None):
    """A function from one finding of the edited kernel to YOURS or COMPILED, by the module
    docstring's clauses. ``texts`` and ``words`` are the edited kernel's scheduler texts and
    128-bit words as they were judged (the candidate's control fields in the high words).
    ``original`` is ``(texts, words)`` of the original kernel, and ``origin`` gives each edited
    row's original row or None. ``addrs`` are the edited rows' pcs (16 per row by default);
    ``arch`` and ``lepc`` go to the control-flow tests. The kernel-wide tests run once, here, and
    an input they cannot read makes every finding "yours" instead of raising."""
    try:
        n = len(texts)
        addrs = list(addrs) if addrs is not None else [16 * k for k in range(n)]
        bare = [str(t).split(";", 1)[0].strip() for t in texts]
        o_texts, o_words = [str(t).split(";", 1)[0].strip() for t in original[0]], list(original[1])
        origin = list(origin)
        ok = len(words) == len(origin) == len(addrs) == n and len(o_texts) == len(o_words)
        metas = analyze_deps.refine_metas(bare, [analyze_deps.classify_cached(t)
                                                 for t in bare]) if ok else None
        joins = vouch.join_rows(bare, addrs, metas, lepc) if ok else None
        flow_kept = ok and joins is not None and _flow_kept(bare, addrs, metas, o_texts,
                                                            origin, arch, lepc)
        if flow_kept:
            joins = frozenset(joins)
            ctrls = [analyze_deps.decode_ctrl(w >> 64) for w in words]
    except Exception:  # noqa: BLE001 - an unreadable kernel owns nothing for ptxas
        flow_kept = False
    if not flow_kept:
        return lambda rec: YOURS

    def same_row(k, q):
        # clause 4: the original row bit for bit, text and all 128 bits
        return isinstance(q, int) and 0 <= q < len(o_words) and \
            words[k] == o_words[q] and bare[k] == o_texts[q]

    def label(rec):
        try:
            got = _window(rec, n)
            if got is None:
                return YOURS
            p, c, reg, spacing = got
            window = range(p, c)
            if spacing != sum(ctrls[k][0] for k in window):                        # clause 3
                return YOURS
            q0 = origin[p]
            if not isinstance(q0, int) or not all(
                    origin[k] == q0 + (k - p) and same_row(k, q0 + (k - p))
                    for k in range(p, c + 1)):                                     # clause 4
                return YOURS
            if any(ctrls[k][4] or ctrls[k][2] != BARRIER_NONE or ctrls[k][3] != BARRIER_NONE
                   or not ctrls[k][1] for k in range(p, c + 1)) or \
                    any(k in joins for k in range(p + 1, c + 1)):                  # clause 5
                return YOURS
            if any(compiled_own._moves_control(bare[k]) for k in window) or \
                    compiled_own._unmodeled(bare[c]) or compiled_own._no_row_target(bare[c]) or \
                    vouch.run_decided(bare, p, c, reg, metas):                     # clause 6
                return YOURS
            return COMPILED
        except Exception:  # noqa: BLE001 - what cannot be decided is the edit's
            return YOURS
    return label


def _flow_kept(texts, addrs, metas, o_texts, origin, arch, lepc):
    # clause 1: both control-flow tests the fill's vouch reads, against the whole original
    reference = (o_texts, [], [16 * q for q in range(len(o_texts))],
                 {"original": o_texts, "origin": origin})
    if vouch.branches_turned(reference, texts, addrs, metas) is not None:
        return False
    from . import cfg
    return cfg.control_flow_change(o_texts, list(texts), origin, after_addrs=list(addrs),
                                   lepc=lepc, arch=arch) is None


def _window(rec, n):
    """(producer row, consumer row, register, spacing) of a straight-line finding (clauses 2 and
    3), or None. A Spacing record must also be the verifier's, unrouted, timed in stalls on
    exactly the rows from its producer to the row before its consumer."""
    if hasattr(rec, "family"):
        p, c = rec.producer, rec.consumer
        if rec.family != VERIFY or rec.kind not in ("raw", "war", "waw") or \
                isinstance(rec.raw, contract_guard.ContractRecord) or rec.route is not None or \
                rec.unit != STALL or not _rows_ok(p, c, n) or rec.path != tuple(range(p, c)):
            return None
        return p, c, rec.reg, rec.spacing
    p, c = rec.i, rec.j
    if rec.rule not in STRAIGHT_RULES or not _rows_ok(p, c, n) or rec.achieved is None:
        return None
    return p, c, rec.reg, rec.achieved


def _rows_ok(p, c, n):
    return isinstance(p, int) and isinstance(c, int) and 0 <= p < c < n
