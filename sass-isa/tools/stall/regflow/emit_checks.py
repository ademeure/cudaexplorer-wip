"""The checks on what a regflow rewrite emits: the listing of a cubin with its labels resolved, the
refusals a row list must pass before it is applied, and the comparison of an applied cubin with its
plan, by text and by control word. Nothing here runs the SASS editor: kerneltools.regflow_emit drives
it, a layer above regflow, and calls these."""
import json
import os
import re
import sys

_ADDR = re.compile(r"/\*([0-9a-f]{4,})\*/")
_LBL = re.compile(r"^\s*(\.L_[\w$]+):")
_REF = re.compile(r"`\((\.L_[\w$]+)\)")
_REUSE = re.compile(r"\.reuse\b")


def extract_sass(cubin):
    """(addrs, texts) from the cached nvdisasm -c wrapper, labels resolved to
    hex targets."""
    tools = os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))))
    if tools not in sys.path:
        sys.path.insert(0, tools)
    from rsi_core import nvdisasm as nvd
    out = nvd.disasm(cubin, "-c", timeout=120)
    label_addr, pending, insts = {}, [], []
    for ln in out.splitlines():
        m = _LBL.match(ln)
        if m:
            pending.append(m.group(1))
            continue
        a = _ADDR.search(ln)
        if a and "*/" in ln:
            addr = int(a.group(1), 16)
            text = ln.split("*/", 1)[1].strip().rstrip(";").strip()
            if not text:
                continue
            for p in pending:
                label_addr[p] = addr
            pending = []
            insts.append((addr, text))

    def sub(m):
        return "0x%x" % label_addr[m.group(1)]

    return ([a for a, _ in insts],
            [_REF.sub(sub, t) for _, t in insts])


def norm(s):
    return " ".join(s.strip().rstrip(";").split())


def strip_reuse_text(s):
    return _REUSE.sub("", s)


def strip_reuse_row(row):
    if root_of(row.get("s", "")) == "DEPBAR":
        # DEPBAR's ctrl bits 58-61 are its scoreboard immediate, not reuse:
        # popping the field would corrupt the wait count
        return
    row.pop("u", None)
    row["s"] = strip_reuse_text(row["s"])


def texts_match(jsonl_s, text):
    """Match a jsonl `s` field (label refs) against a regflow text (hex
    targets), label refs wildcarded but the mnemonic prefix exact."""
    a, b = norm(jsonl_s), norm(text)
    if a == b:
        return True
    # QRC renders targets as L_<hexaddr>, regflow as absolute hex: compare the
    # addresses; mnemonics must agree exactly
    ma = re.fullmatch(r"(.+?)\s+L_([0-9a-fA-F]+)", a)
    mb = re.fullmatch(r"(.+?)\s+0x([0-9a-fA-F]+)", b)
    return (ma is not None and mb is not None
            and ma.group(1) == mb.group(1)
            and int(ma.group(2), 16) == int(mb.group(2), 16))


# indirect transfers resolve through byte-offset EIATTR tables: never reorderable
_INDIRECT_ROOTS = frozenset(("BRX", "BRXU", "JMX", "JMXU"))

# Roots whose value semantics regflow cannot verify yet: pairs.py's FFMA2 lane
# routing is naming-derived (`lane_model_validated: False`) and only silicon can
# catch a wrong lane order. Flip together with pairs.py's flag after a parity
# run on an FFMA2-capable part (FFMA2 does not launch on sm_120a).
_LANE_MODEL_GATED = frozenset(("FFMA2",))


def root_of(text):
    """Opcode root of a SASS text ('@!P0 BRX.U R2 ...' -> 'BRX')."""
    toks = text.split()
    if toks and toks[0].startswith("@"):
        toks = toks[1:]
    return toks[0].split(".")[0] if toks else ""


def refuse_indirect_rows(rows, what):
    """A layout change shifts byte offsets, so a kernel with BRX/JMX jump
    tables refuses: keyed on the `indirect_targets` field's presence and on
    indirect roots in the row texts."""
    for i, r in enumerate(rows):
        if "indirect_targets" in r \
                or root_of(r.get("s", "")) in _INDIRECT_ROOTS:
            raise RuntimeError(
                "%s: kernel has an indirect-branch jump-table row (%d); "
                "changing the row layout cannot preserve the EIATTR "
                "byte-offset table — refusing" % (what, i))


def check_dup_text_signatures(rows):
    """Equal-text rows must be identical outside the positional fields (`c`,
    labels, `old_pc`), since text matching may permute them; else refuse."""
    groups = {}
    for i, r in enumerate(rows):
        groups.setdefault(norm(r.get("s", "")), []).append(i)
    for s, idxs in groups.items():
        if len(idxs) < 2:
            continue
        sigs = {json.dumps({k: v for k, v in rows[i].items()
                            if k not in ("c", "labels", "old_pc")},
                           sort_keys=True) for i in idxs}
        if len(sigs) > 1:
            raise RuntimeError(
                "apply_move: rows %s share text %r but differ outside "
                "control fields — equal-text permutation would be "
                "unsound, refusing" % (idxs, s[:60]))


def repin_labels(rows, order):
    """Re-pin jsonl label definitions to positions before a reorder (mutates
    ``rows``; ``order[pos]`` = original row at pos). Labels ride rows, but the
    plan is position-bound: a hoist above a leader moved fp64_mixed's backedge
    targets and diverged on sm_120a (task the reported case). Each label set moves to the row
    now at its original position. Rows with ``indirect_targets`` (field present,
    even empty) or indirect roots refuse any non-identity reorder: the ELF-side
    jump table cannot be re-pinned."""
    n = len(rows)
    if sorted(order) != list(range(n)):
        raise RuntimeError("apply_move: order is not a permutation of "
                           "0..%d" % (n - 1))
    if order == list(range(n)):
        return
    if any("indirect_targets" in r for r in rows) \
            or any(root_of(r.get("s", "")) in _INDIRECT_ROOTS
                   for r in rows):
        raise RuntimeError(
            "apply_move: kernel has indirect-branch jump-table rows "
            "(indirect_targets field / BRX-class root); reordering "
            "cannot preserve the EIATTR byte-offset table — refusing")
    labels_at_pos = [rows[k].get("labels") for k in range(n)]
    for r in rows:
        r.pop("labels", None)
    for k, labs in enumerate(labels_at_pos):
        if labs:
            rows[order[k]]["labels"] = labs


def verify_encoded_targets(cubin, expected_texts, context="apply_move"):
    """The applied cubin must re-disassemble to the planned listing position by
    position; with labels resolved to hex this compares every branch's encoded
    target. Parity cannot see a mis-aimed branch on an untested path."""
    _addrs, got = extract_sass(cubin)
    if len(got) != len(expected_texts):
        raise RuntimeError(
            "%s self-check: applied cubin has %d instructions, plan has "
            "%d" % (context, len(got), len(expected_texts)))
    bad = [(i, expected_texts[i], got[i]) for i in range(len(got))
           if norm(expected_texts[i]) != norm(got[i])]
    if bad:
        raise RuntimeError(
            "%s self-check: applied cubin diverges from the verified "
            "plan at %d position(s): %s" % (
                context, len(bad),
                "; ".join("pos %d plan=%r encoded=%r" % b
                          for b in bad[:4])))
    # Text equality proves only targets extract_sass resolved; a symbolic
    # pc-relative ref compares equal while its encoding may be stale: refuse.
    unresolved = [(i, t) for i, t in enumerate(got) if "`(" in t]
    if unresolved:
        raise RuntimeError(
            "%s self-check: %d unresolved symbolic pc-relative ref(s) "
            "survive label resolution (first: pos %d %r) — encoded-"
            "target equality cannot be proven, refusing" % (
                context, len(unresolved), unresolved[0][0],
                unresolved[0][1][:60]))


def packed_stalls_yields(packed_his):
    """(stalls, yields) from packed high words (stall bits 41-44, yield 45)."""
    his = [int(h, 16) if isinstance(h, str) else int(h)
           for h in packed_his]
    return ([(h >> 41) & 0xF for h in his],
            [(h >> 45) & 0x1 for h in his])


def assert_ctrl_legal(texts, stalls, yields, where, addrs=None,
                       trusted=None):
    """fill_ctrl.assert_legal_encoding on regflow's emission paths. Computed
    rows are never attested (``trusted`` None); apply_rewrites attests only rows
    ridden verbatim from the dump. Raises AssertionError before any byte lands."""
    tools = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if tools not in sys.path:
        sys.path.insert(0, tools)
    from fill_ctrl import assert_legal_encoding
    assert_legal_encoding(list(texts), list(stalls), list(yields),
                          where=where, addrs=addrs,
                          trusted_unresolved_bra=trusted)


def plan_packed_his(plan):
    """Scheduler plan dict -> packed high words (hex, bits 41-57)."""
    return ["0x%x" % ((plan["stalls"][i] << 41)
                      | (plan["yields"][i] << 45)
                      | (plan["wrtdb"][i] << 46)
                      | (plan["readb"][i] << 49)
                      | (plan["watdb"][i] << 52))
            for i in range(len(plan["stalls"]))]


def verify_encoded_ctrl(cubin, packed_his, context="apply_move"):
    """The applied cubin's control fields (bits 41-57) must equal the plan's,
    position by position, read back from the ELF (verify_encoded_targets is
    text-only and cannot see a corrupted word)."""
    tools = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if tools not in sys.path:
        sys.path.insert(0, tools)
    import extract_dataset
    _path, kernels, err = extract_dataset.parse_cubin(cubin)
    if err or len(kernels) != 1:
        raise RuntimeError(
            "%s ctrl self-check: parse_cubin: %s"
            % (context, err or "expected 1 kernel, got %d" % len(kernels)))
    got = kernels[0].get("his") or []
    want = [int(h, 16) if isinstance(h, str) else int(h)
            for h in packed_his]
    if len(got) != len(want):
        raise RuntimeError(
            "%s ctrl self-check: applied cubin has %d instructions, "
            "plan has %d" % (context, len(got), len(want)))
    mask = 0x1FFFF << 41
    bad = [(i, want[i] & mask, got[i] & mask) for i in range(len(got))
           if (got[i] & mask) != (want[i] & mask)]
    if bad:
        raise RuntimeError(
            "%s ctrl self-check: emitted control words diverge from the "
            "verified plan at %d position(s): %s"
            % (context, len(bad),
               "; ".join("pos %d plan=0x%x encoded=0x%x" % b
                         for b in bad[:4])))


def validate_rewrites(rewrites):
    """Front gate on a rewrite list: refuse lane-model-gated roots; return the
    deletion indices ([idx, old, None] rows)."""
    deleted = set()
    for idx, _old, new in rewrites:
        if new is None:
            deleted.add(idx)
            continue
        root = root_of(new)
        if root in _LANE_MODEL_GATED:
            raise RuntimeError(
                "rewrite %d emits %s: its lane model is unvalidated "
                "(pairs.py `lane_model_validated: False` — closed-loop/"
                "assemble verification cannot see a wrong lane order), "
                "refusing silicon application" % (idx, root))
    return deleted
