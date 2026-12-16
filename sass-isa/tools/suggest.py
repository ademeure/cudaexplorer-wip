#!/usr/bin/env python3
"""Lenient "is-this-what-you-meant" layer over the strict SASS assembler.

Turns the strict assembler's refusals into ranked repair suggestions (adopt, fuse, move, permute,
subst, drop), or a precise diagnosis when none is honest. Deterministic, no model call. Every
produced word is read back in one independent nvdisasm probe: only a candidate nvdisasm prints is
offered; nvdisasm printing the input itself is a schema-writer defect, not a correction; anything
else is a schema disagreement. Each correction carries a semantic risk tier, and the engine abstains
from auto-apply on a meaning change or a tie. PC-relative lines get verdict "unsupported-context".
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import re
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.path.normpath(os.path.join(_HERE, "..", "gates"))):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import modcombo as MC  # noqa: E402  (the token->variant support index)
# is_pc_relative: does the target immediate depend on the instruction address? A single-IC
# probe cannot verify these.
from rsi_core.nvdisasm import is_pc_relative  # noqa: E402
from rsi_core.sass_text import squash_ws  # noqa: E402

SUGGEST_VERSION = 3
MAX_CANDIDATES = 64
DEFAULT_K = 3
_DISTANCE_CAP = 2
_MAX_PERMS = 6
_MAX_MOVE_TARGETS = 4
_MAX_NEAR = 3

_FAMILY_RANK = {"adopt": 0, "fuse": 1, "move": 2, "permute": 3,
                "subst": 4, "drop": 5}
_RISK_RANK = {"typo": 0, "semantic": 1}

# Tokens that change what the instruction means, grouped by axis. Deliberately over-inclusive: a
# false "semantic" costs a confirmation click, a false "typo" corrupts registers.
_RISK_TABLES = (
    ("width", {"8", "16", "32", "64", "128", "256", "U8", "S8", "U16", "S16",
               "U32", "S32", "U64", "S64", "X4", "X8", "X16", "E", "64BIT",
               "32BIT", "16BIT", "WIDE"}),
    ("type", {"F16", "F32", "F64", "BF16", "TF32", "E4M3", "E5M2", "E2M1",
              "E2M3", "E3M2", "U8", "S8", "U16", "S16", "U32", "S32", "HI",
              "LO", "H0", "H1", "B0", "B1", "B2", "B3", "SIGNED", "UNSIGNED"}),
    ("cache", {"CONSTANT", "STRONG", "WEAK", "MMIO", "EF", "EL", "LU", "EU",
               "NA", "WT", "CI", "PRIVATE", "BYPASS", "LTC64B", "LTC128B",
               "CACHE", "NC", "DEFAULT", "FIRST", "LAST", "EVICT_FIRST",
               "EVICT_LAST", "EVICT_NORMAL", "NO_ALLOCATE"}),
    ("scope", {"CTA", "SM", "GPU", "SYS", "VC", "GRID", "CLUSTER"}),
    ("rounding", {"RN", "RZ", "RM", "RP", "RE", "RC", "FTZ", "SAT", "TRUNC",
                  "FLOOR", "CEIL", "NAN", "XORSIGN", "ABS", "NEG", "RELU",
                  "NTZ", "MMA", "CLAMP", "WRAP"}),
)
_PCREL_SCOPE = (
    "PC-relative: the target immediate renders against the instruction's "
    "ADDRESS, which a single-instruction request does not carry, so the "
    "oracle probe that backs every suggestion here cannot compare it "
    "(sass_assemble masks exactly that immediate). No round-trip claim is "
    "made for this line.")

_PRED_TOK_RE = re.compile(r"^U?P(?:\d+|T)$")
_REG_TOK_RE = re.compile(r"^(?:UR|R)(?:\d+|Z)$")

# The refusal's canonical decode text is the most valuable repair hint; it has two spellings.
_CANONICAL_RE = re.compile(r"canonical '([^']+)' != input")
_DECODED_RE = re.compile(r"decoded '([^']+)'")
_NO_WRITER_RE = re.compile(r"no writer for missing token '([^']+)'")
_SHAPE_RE = re.compile(r"unmatched sub-operand atom|operand\(s\) had no slot")

_PRED_RE = re.compile(r"^\s*(@!?U?P(?:\d+|T))\s+")
_DOT_RE = re.compile(r"\.([A-Za-z0-9_?]+)")
_ATOM_RE = re.compile(r"(?<![A-Za-z0-9_.])((?:UR|R|UP|P)(?:Z|T|\d+))")


def _token_distance(a: str, b: str) -> int:
    """Token-level symmetric difference; ranks an operand-mutating adopt below a modifier re-attach."""
    return len(MC.text_tokens(a) ^ MC.text_tokens(b))


def semantic_delta(a: str, b: str, known=()) -> dict:
    """What changing `a` into `b` does to the instruction's meaning.

    `known` is the position alphabet: replacing a token outside it is a spelling repair, which keeps
    `.STRNG -> .STRONG` in the typo tier while `.64 -> .128` is not.
    """
    ta, tb = MC.text_tokens(a), MC.text_tokens(b)
    removed, added = sorted(ta - tb), sorted(tb - ta)
    known = {t.upper() for t in known}
    unknown_removed = [t for t in removed if t not in known]
    # Only if the replacement looks like the same word: `.3Q` -> `.HI` is a different instruction,
    # and it was being auto-applied on the mutation benchmark.
    spelling_repair = False
    if len(removed) == len(added) == 1 and removed[0] in unknown_removed:
        thresh = 1 if len(removed[0]) <= 3 else 2
        close = _edit_distance(removed[0], added[0], cap=thresh) <= thresh
        # And only off any semantic axis: `.RN` -> `.RZ` is one edit that swaps the rounding mode.
        axes_out = {n for n, tbl in _RISK_TABLES if removed[0] in tbl}
        axes_in = {n for n, tbl in _RISK_TABLES if added[0] in tbl}
        spelling_repair = close and not (axes_out & axes_in)
    judged = [] if spelling_repair else [t for t in removed + added
                                         if t not in unknown_removed]
    cats = set()

    def _classify(t, out):
        hit = False
        for name, table in _RISK_TABLES:
            if t in table:
                out.add(name)
                hit = True
        if not hit and _PRED_TOK_RE.match(t):
            out.add("predicate")
            hit = True
        elif not hit and _REG_TOK_RE.match(t):
            out.add("operand")
            hit = True
        return hit

    for t in judged:
        if not _classify(t, cats):
            cats.add("modifier")
    if Line(a).pred != Line(b).pred:
        cats.add("predicate")

    # Moved tokens are not free: `LDG.E R24, [R14.64+0x100]` -> `LDG.E.64 R24, [R14+0x100]` keeps
    # every token but changes access and address width.
    pa, pb = _placements(a), _placements(b)
    moved = sorted({t for t in (ta & tb) if pa.get(t) != pb.get(t)})
    for t in moved:
        cats.add("attachment")
        _classify(t, cats)

    # A token set cannot see a repeated operand disappear (LEA.X lost a source and was auto-
    # applied).
    la, lb = Line(a), Line(b)
    ca, cb = _atom_counts(la), _atom_counts(lb)
    if ca != cb or la.rest.count(",") != lb.rest.count(","):
        cats.add("operand")
    return {
        "added": added, "removed": removed, "moved": moved,
        "categories": sorted(cats),
        "attachment_only": bool(moved) and not removed and not added,
        "spelling_repair": spelling_repair,
        "risk": "semantic" if cats else "typo",
    }


def _atom_counts(line: "Line") -> dict:
    out: dict = {}
    for name, _end, _k in line.atom_slots():
        out[name] = out.get(name, 0) + 1
    return out


def _placements(text: str) -> dict:
    """{TOKEN: 'head' or the atom it suffixes}; same tokens at different placements are different
    bits."""
    ln = Line(text)
    out: dict = {}
    for m in ln.head_mods:
        out.setdefault(m.upper(), set()).add("head")
    slots = ln.atom_slots()
    for tok, span, atom in ln.suffix_tokens():
        # The last slot whose name matches and ends at or before the dot.
        key = atom.upper()
        occ = 0
        for name, end, k in slots:
            if name == key and end <= span[0]:
                occ = k
        out.setdefault(tok.upper(), set()).add(f"{key}#{occ}")
    return out


def _edit_distance(a: str, b: str, cap: int = _DISTANCE_CAP) -> int:
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if abs(la - lb) > cap:
        return cap + 1
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * lb
        best = i
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1,
                         prev[j - 1] + (ca != cb))
            best = min(best, cur[j])
        if best > cap:
            return cap + 1
        prev = cur
    return prev[lb]


class Line:
    """One SASS line split for surgery: pred, mnemonic, head_mods, rest. Every candidate is built
    through it."""

    def __init__(self, text: str):
        self.raw = (text or "").strip()
        if self.raw.endswith(";"):
            self.raw = self.raw[:-1].rstrip()
        m = _PRED_RE.match(self.raw)
        self.pred = m.group(1) if m else None
        body = self.raw[m.end():] if m else self.raw
        parts = body.split(None, 1)
        head = parts[0] if parts else ""
        self.rest = parts[1].strip() if len(parts) > 1 else ""
        hp = [p for p in head.split(".") if p]
        self.mnemonic = hp[0] if hp else ""
        self.head_mods = hp[1:]

    @property
    def base(self) -> str:
        return self.mnemonic.upper()

    def render(self, head_mods=None, rest=None) -> str:
        hm = self.head_mods if head_mods is None else list(head_mods)
        rs = self.rest if rest is None else rest
        out = ".".join([self.mnemonic] + hm)
        if self.pred:
            out = f"{self.pred} {out}"
        if rs:
            out += f" {rs}"
        return out

    def suffix_tokens(self):
        """Dotted tokens in the operand text, excluding numbers: an atom starts with a letter
        (`R4.64` vs `0.5`)."""
        out = []
        for m in _DOT_RE.finditer(self.rest):
            i = m.start() - 1
            while i >= 0 and (self.rest[i].isalnum() or self.rest[i] == "_"):
                i -= 1
            atom = self.rest[i + 1:m.start()]
            if not atom or not atom[0].isalpha():
                continue
            out.append((m.group(1), m.span(), atom))
        return out

    def atom_slots(self):
        """[(atom, end, occurrence)]: which occurrence of a repeated register a modifier hangs off
        is different bits."""
        seen: dict = {}
        out = []
        for m in _ATOM_RE.finditer(self.rest):
            name = m.group(1).upper()
            k = seen.get(name, 0)
            seen[name] = k + 1
            out.append((name, m.end(), k))
        return out

    def atoms(self):
        return [(m.group(1), m.end()) for m in _ATOM_RE.finditer(self.rest)]


def _position_alphabets(idx: "MC.SupportIndex", base: str):
    """(head, operand) alphabets of `base` as {UPPERCASE: printed spelling}. The value keeps the
    decoder's casing: a case-sensitive alphabet once made `.reues` drop instead of becoming
    `.reuse`. The candidate must carry the printed spelling or the assembler never sees the
    token."""
    head, op = {}, {}
    for vk in idx.by_base.get(base, ()):
        for c in idx.carriers.get(vk, ()):
            tgt = head if c.where == "instruction" else op
            for token, spelling in c.spellings():
                tgt.setdefault(token, spelling)
    return head, op


def _near_tokens(token: str, alphabet, n: int = _MAX_NEAR):
    """Nearest alphabet tokens (printed spellings) by (edit distance, spelling)."""
    tok = token.upper()
    if not isinstance(alphabet, dict):
        alphabet = {a.upper(): a for a in alphabet}
    scored = []
    for up, orig in alphabet.items():
        d = _edit_distance(tok, up)
        if 0 < d <= _DISTANCE_CAP:
            scored.append((d, orig))
    scored.sort()
    return [a for _d, a in scored[:n]], {a: d for d, a in scored[:n]}


def _fused_spellings(idx: "MC.SupportIndex", base: str, run):
    """Fused group values whose bits equal the union of a stacked flag run on one atom (H1.B1 ->
    B3)."""
    want = tuple(t.upper() for t in run)
    out, seen = [], set()
    for vk in idx.by_base.get(base, ()):
        flags = {}
        groups = []
        for c in idx.carriers.get(vk, ()):
            if c.where == "instruction":
                continue
            if c.kind == "flag":
                for ch in c.choices:
                    for t in ch.tokens:
                        flags.setdefault(t, ch.writes)
            elif c.kind == "group":
                groups.append(c)
        if not all(t in flags for t in want):
            continue
        ic = 0
        bits = set()
        for t in want:
            for wins, val in flags[t]:
                ic = MC._write(ic, wins, val)
                for st, ln in wins:
                    bits.update(range(st, st + ln))
        for g in groups:
            gbits = {b for st, ln in g.bits for b in range(st, st + ln)}
            if not bits <= gbits:
                continue
            for ch in g.named(MC._read(ic, g.bits)):
                if ch.name and ch.tokens and set(ch.tokens) != set(want):
                    key = (ch.name, g.label)
                    if key not in seen:
                        seen.add(key)
                        out.append({"name": ch.name, "vk": vk,
                                    "carrier": g.label,
                                    "bits": [list(b) for b in g.bits]})
    return out


def _encodes_input_row(base_row, cand, oracle_text, distance):
    return dict(base_row, schema_spelling=cand["text"],
                oracle_text=oracle_text, distance=distance,
                presentation="not-a-correction", edits=cand["edits"],
                finding=("nvdisasm reads these bytes as YOUR text — the input "
                         "is nvdisasm-canonical and the schema merely spells "
                         "the same bytes differently. This is a schema WRITER "
                         "defect, not a syntax error; the alternate spelling "
                         "is an internal alias, never the correct syntax to "
                         "type."))


def _mk(text, family, cost, edits, resolves=None):
    return {"text": re.sub(r"\s+", " ", text).strip(), "family": family,
            "cost": cost, "edits": edits, "resolves": resolves}


def generate_candidates(idx: "MC.SupportIndex", line: Line, *, reasons=(),
                        oracle_reading: str | None = None,
                        limit: int = MAX_CANDIDATES, with_total: bool = False):
    """Every deterministic repair of `line`, best family first, deduped, capped at `limit`; no
    assembler or oracle. with_total also returns the pre-cap count so the caller can say
    search_truncated."""
    base = line.base
    head_alpha, op_alpha = _position_alphabets(idx, base)
    cands = []

    adopted = []
    for r in reasons:
        for rx in (_CANONICAL_RE, _DECODED_RE):
            m = rx.search(r)
            if m:
                adopted.append((m.group(1).rstrip("; ").strip(), r))
    if oracle_reading:
        adopted.append((oracle_reading.rstrip("; ").strip(),
                        "nvdisasm reads the produced bytes as this text"))
    for text, why in adopted:
        # An adopt can silently drop an operand register; spell out the token delta.
        lost = sorted(MC.text_tokens(line.raw) - MC.text_tokens(text))
        gained = sorted(MC.text_tokens(text) - MC.text_tokens(line.raw))
        delta = " ".join([f"-{t}" for t in lost] + [f"+{t}" for t in gained])
        cands.append(_mk(text, "adopt", 0,
                         [f"adopt the canonical spelling: {text!r}"
                          + (f" (changes: {delta})" if delta else "")], why))

    suffixes = line.suffix_tokens()
    runs = []
    for i in range(len(suffixes) - 1):
        t1, (s1, e1), a1 = suffixes[i]
        t2, (s2, e2), _a2 = suffixes[i + 1]
        if e1 == s2:
            runs.append(((t1, t2), (s1, e2), a1))
    for run, (s, e), atom in runs:
        for f in _fused_spellings(idx, base, run):
            rest = line.rest[:s] + "." + f["name"] + line.rest[e:]
            cands.append(_mk(
                line.render(rest=rest), "fuse", 1,
                [f"fuse .{'.'.join(run)} on {atom} -> .{f['name']} "
                 f"(carrier {f['carrier']}@{f['bits']}, e.g. {f['vk']})"],
                None))

    for tok, (s, e), atom in suffixes:
        up = tok.upper()
        stripped = line.rest[:s] + line.rest[e:]
        # The target position may print the token with different casing (`.reuse`).
        if up in head_alpha:
            spelled = head_alpha[up]
            cands.append(_mk(
                line.render(head_mods=line.head_mods + [spelled],
                            rest=stripped),
                "move", 1, [f"move .{tok}: {atom} -> instruction head"]))
        if up in op_alpha:
            spelled = op_alpha[up]
            for tatom, pos in line.atoms()[:_MAX_MOVE_TARGETS]:
                if pos == s:
                    continue
                npos = pos - (e - s) if pos > e else pos
                moved = stripped[:npos] + "." + spelled + stripped[npos:]
                cands.append(_mk(line.render(rest=moved), "move", 1,
                                 [f"move .{tok}: {atom} -> {tatom}"]))
    for tok in line.head_mods:
        if tok.upper() not in op_alpha:
            continue
        spelled = op_alpha[tok.upper()]
        hm = [t for t in line.head_mods if t != tok]
        for tatom, pos in line.atoms()[:_MAX_MOVE_TARGETS]:
            moved = line.rest[:pos] + "." + spelled + line.rest[pos:]
            cands.append(_mk(line.render(head_mods=hm, rest=moved), "move", 1,
                             [f"move .{tok}: instruction head -> {tatom}"]))

    for m in re.finditer(r"\[([^\][]+)\]", line.rest):
        atoms = m.group(1).split("+")
        if not 2 <= len(atoms) <= 3:
            continue
        for perm in itertools.permutations(atoms):
            if perm == tuple(atoms):
                continue
            inner = "+".join(perm).replace("+-", "+-")
            rest = line.rest[:m.start(1)] + inner + line.rest[m.end(1):]
            cands.append(_mk(line.render(rest=rest), "permute", 1,
                             [f"reorder address atoms: [{m.group(1)}] -> "
                              f"[{inner}]"]))
            if sum(1 for c in cands if c["family"] == "permute") >= _MAX_PERMS:
                break

    known = {**head_alpha, **op_alpha}
    for tok in line.head_mods:
        if tok.upper() in known:
            continue
        near, dist = _near_tokens(tok, head_alpha or known)
        for a in near:
            hm = [a if t == tok else t for t in line.head_mods]
            cands.append(_mk(line.render(head_mods=hm), "subst", dist[a],
                             [f"replace head .{tok} -> .{a} "
                              f"(distance {dist[a]})"]))
        hm = [t for t in line.head_mods if t != tok]
        cands.append(_mk(line.render(head_mods=hm), "drop", 2,
                         [f"drop unknown head token .{tok}"]))
    for tok, (s, e), atom in suffixes:
        if tok.upper() in known:
            continue
        near, dist = _near_tokens(tok, op_alpha or known)
        for a in near:
            rest = line.rest[:s] + "." + a + line.rest[e:]
            cands.append(_mk(line.render(rest=rest), "subst", dist[a],
                             [f"replace {atom}.{tok} -> {atom}.{a} "
                              f"(distance {dist[a]})"]))
        rest = line.rest[:s] + line.rest[e:]
        cands.append(_mk(line.render(rest=rest), "drop", 2,
                         [f"drop unknown token .{tok} from {atom}"]))

    norm_in = squash_ws(line.raw)
    cands.sort(key=lambda c: (_FAMILY_RANK[c["family"]], c["cost"]))
    out, seen, total = [], {norm_in}, 0
    for c in cands:
        key = squash_ws(c["text"])
        if key in seen:
            continue
        seen.add(key)
        total += 1
        if len(out) < limit:
            out.append(c)
    return (out, total) if with_total else out


def _token_carriers(idx: "MC.SupportIndex", base: str, up: str):
    """(rows for up to six carriers of `base` that print the token `up`, whether every choice of
    every such carrier printing it has a render precondition)."""
    rows = []
    all_gated = True
    for vk in idx.by_base.get(base, ()):
        for c in idx.carriers.get(vk, ()):
            if up not in c.all_tokens:
                continue
            whens = c.whens(up)
            gated = bool(whens) and all(w is not None for w in whens)
            all_gated = all_gated and gated
            if len(rows) >= 6:
                continue
            row = {"vk": vk, "carrier": c.label, "kind": c.kind,
                   "where": c.where,
                   "bits": [list(b) for b in c.bits]}
            # emit_when-gated: when every choice printing this token has a render precondition,
            # the gate is part of the answer.
            if gated:
                row["when"] = whens[0]
            rows.append(row)
    return rows, all_gated


def diagnose(idx: "MC.SupportIndex", line: Line, reasons) -> list[dict]:
    """Findings for tokens no suggestion can honestly repair.

    `reasons` holds one refusal per candidate variant; only reasons[0] is the preferred one, so each
    finding says `from_primary`. An unattributed alternative's reason fired on 755/755 prod1 SM80
    rows.
    """
    base = line.base
    head_alpha, op_alpha = _position_alphabets(idx, base)
    known = {**head_alpha, **op_alpha}
    out = []
    primary = (list(reasons)[0] if reasons else "")
    primary_toks = {m.group(1)
                    for m in [_NO_WRITER_RE.search(primary)] if m}
    gap_toks = sorted({m.group(1)
                       for r in reasons for m in [_NO_WRITER_RE.search(r)]
                       if m})
    for tok in gap_toks:
        rows, gated = _token_carriers(idx, base, tok.upper())
        if rows:
            if gated:
                # "No writer" and "the gate is not satisfied by this line" are indistinguishable
                # from the refusal: say both, claim neither.
                out.append({
                    "kind": "gated-token", "token": tok,
                    "from_primary": tok in primary_toks,
                    "finding": (
                        f"'{tok}' is printable only under a render "
                        f"precondition (see the carriers' `when`). Either "
                        f"this line's format context does not satisfy that "
                        f"gate — change the source format, not the token — "
                        f"or the writer for the gated shape is missing. The "
                        f"strict refusal alone cannot tell these apart."),
                    "carriers": rows})
            else:
                out.append({
                    "kind": "writer-gap", "token": tok,
                    "from_primary": tok in primary_toks,
                    "finding": (
                        f"the assembler reported no writer for '{tok}' on the "
                        f"variant(s) it tried, yet the schema's own carriers "
                        f"print it on the decode side — a decode-only shape. "
                        f"On this evidence the schema producer is the thing "
                        f"to fix, not the input text"),
                    "carriers": rows})
        else:
            near, _d = _near_tokens(tok, known)
            out.append({
                "kind": "no-carrier", "token": tok,
                "from_primary": tok in primary_toks,
                "finding": (f"no carrier of any {base} variant on this arch "
                            f"prints '{tok}'"),
                "nearest": near})
    for tok in list(line.head_mods) + [t for t, _s, _a in
                                       line.suffix_tokens()]:
        up = tok.upper()
        if up in known or up in {g.upper() for g in gap_toks} or up.isdigit():
            continue
        if not idx.by_base.get(base):
            continue
        near, _d = _near_tokens(tok, known)
        out.append({"kind": "unknown-token", "token": tok,
                    "finding": (f"'{tok}' is not printable by any carrier "
                                f"of {base} on this arch"),
                    "nearest": near})
    # Operand-shape gap: every variant left address atoms unmatched, so the schema has no writer for
    # this operand form. Attachment-writer gap: every token is writable, but only at another
    # attachment than the decoder printed (prod1 SM80's largest class).
    m = _DECODED_RE.search(primary)
    if m and "attachment/order mismatch" in primary:
        decoded = m.group(1).rstrip("; ").strip()
        pa, pb = _placements(line.raw), _placements(decoded)
        moved = sorted({t for t in (set(pa) & set(pb)) if pa[t] != pb[t]})
        out.append({
            "kind": "attachment-writer-gap",
            "token": ", ".join(moved) or "(attachment)",
            "from_primary": True,
            "decoded": decoded,
            "moved": moved,
            "finding": (
                f"the schema can write every token of this line, but its "
                f"writer only places {', '.join(moved) or 'them'} where its "
                f"own decoder does NOT — the assembler's preferred candidate "
                f"decodes as {decoded!r}. An attachment-writer gap: the fix "
                f"is the schema producer, and any suggestion offered here "
                f"changes which field carries the token."),
        })

    shape = [r for r in reasons if _SHAPE_RE.search(r)]
    shape_primary = bool(_SHAPE_RE.search(primary))
    if shape and (shape_primary or not out):
        atoms = [line.rest[m.start(1):m.end(1)]
                 for m in re.finditer(r"\[([^\][]+)\]", line.rest)]
        out.append({
            "kind": "operand-shape", "token": ", ".join(atoms) or line.rest,
            "from_primary": shape_primary,
            "finding": (
                f"the {base} variant(s) the strict assembler tried left the "
                f"input's address atoms unmatched "
                f"(strict: {shape[0].split(':', 1)[-1].strip()!r}) — the "
                f"operand-FORM sibling of a token writer gap. Evidence from "
                f"the candidates tried, not a proof that no {base} variant "
                f"anywhere can absorb them; any suggestion offered is the "
                f"nearest verified form, not this form"),
        })
    if base and not idx.by_base.get(base):
        near = [b for b in sorted(idx.by_base)
                if 0 < _edit_distance(base, b) <= _DISTANCE_CAP][:5]
        out.append({"kind": "unknown-mnemonic", "token": base,
                    "finding": f"no variant with base name {base!r}",
                    "nearest": near})
    return out


class Suggester:
    """One schema's lenient front door over the shared resident assembler and modcombo index."""

    def __init__(self, schema_path=None, *, arch=None, assembler=None,
                 schema=None):
        import sass_assemble as SA
        self._SA = SA
        if assembler is None:
            if schema_path is None:
                raise ValueError("need a schema_path or an assembler")
            assembler = SA.SassAssembler(schema_path, arch=arch)
        self.asm = assembler
        self.schema = schema if schema is not None else self.asm.schema
        self.arch = arch or self.schema.get("arch") or ""
        # Most schemas carry no _meta.schema_sha256, so hash the loaded bytes.
        self.schema_sha = str(((self.schema.get("_meta") or {})
                               .get("schema_sha256")) or "")
        self.schema_identity = "meta" if self.schema_sha else "absent"
        if not self.schema_sha and schema_path and os.path.isfile(schema_path):
            import hashlib
            h = hashlib.sha256()
            with open(schema_path, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            self.schema_sha = h.hexdigest()
            self.schema_identity = "file-sha256"
        self.idx = MC.support_index(self.schema)

    def _text_match(self, oracle_text: str, norm_want: str) -> bool:
        """Same allowances as the strict gate: elided null terms, a spelled-out trailing PT."""
        SA = self._SA
        got = squash_ws(oracle_text)
        return got == norm_want \
            or SA.strip_null_terms(got) == norm_want \
            or got == SA.strip_trailing_default_pred(norm_want)

    def _oracle_texts(self, ics) -> dict:
        """{ic: nvdisasm text} from our own probe; the strict gate's pass is not evidence for what
        we display. Raises when the oracle is unreachable."""
        want = sorted({i for i in ics if i is not None})
        if not want:
            return {}
        try:
            return self.asm._oracle_decode(want)
        except AttributeError:
            import synthlib as S
            return S.oracle_batch(want, arch=self.asm.oracle_arch())

    def suggest(self, text, *, control=None, k=DEFAULT_K,
                limit=MAX_CANDIDATES, strict_error=None, llm=None) -> dict:
        """Ranked, oracle-verified did-you-mean suggestions for `text`.

        `strict_error` skips re-assembling `text`. `llm` (None reads SASS_SUGGEST_LLM) may only
        re-rank or annotate; a contract breach falls back to the deterministic order.
        """
        SA = self._SA
        t0 = time.time()
        norm_in = squash_ws(text)
        pcrel = is_pc_relative(text)

        def _base(**kw):
            out = {"ok": True, "input": text, "arch": self.arch,
                   "suggestions": [], "encodes_input": [],
                   "schema_disagreements": [], "diagnosis": [],
                   "auto_apply_id": None, "abstain": None,
                   "suggest_version": SUGGEST_VERSION,
                   "semantics_version": MC.SEMANTICS_VERSION,
                   # So a logged payload is never re-read against another schema.
                   "schema_sha256": self.schema_sha,
                   "schema_identity": self.schema_identity}
            out.update(kw)
            out["seconds"] = round(time.time() - t0, 3)
            return out

        def _unverified(reason, diag=(), err=None):
            """Diagnoses still stand; suggestions never degrade into unverified guesses."""
            return _base(assembles=False, verdict="verification-unavailable",
                         verification_incomplete=True,
                         strict_error=(str(err).split("\n")[0][:300]
                                       if err else None),
                         diagnosis=list(diag),
                         unsupported_context={
                             "kind": "oracle-unavailable", "finding": reason,
                             "remedy": ("restore nvdisasm / tools/oracle.py; "
                                        "no suggestion is shown unverified")})

        oracle_reading = None
        if strict_error is None:
            try:
                r = self.asm.assemble(text, control=control,
                                      oracle_verify=True)
                out = _base(assembles=True, verdict="assembles",
                            result={"ic_hex": f"{r['ic']:032x}",
                                    "vk": r["vk"], "sass": r["sass"]})
                if pcrel:
                    # Consumers keying on unsupported_context must see it on assembled lines too.
                    out["verification_scope"] = _PCREL_SCOPE
                    out["unsupported_context"] = {
                        "kind": "pc-relative-target",
                        "mnemonic": Line(text).base,
                        "finding": _PCREL_SCOPE,
                        "remedy": ("supply the instruction address / section "
                                   "context to verify the target immediate")}
                return out
            except SA.OracleUnavailableError as e:
                return _unverified(str(e).split("\n")[0][:300], (), e)
            except SA.AssembleError as e:
                strict_error = e
        if isinstance(strict_error, SA.OracleMismatchError):
            oracle_reading = strict_error.oracle_sass
        reasons = list(getattr(strict_error, "reasons", []) or [])
        line = Line(text)
        diagnosis = diagnose(self.idx, line, reasons)
        head = str(strict_error).split("\n")[0][:300]
        if isinstance(strict_error, SA.OracleMismatchError) \
                and strict_error.ic is not None:
            # The schema wrote a word nvdisasm reads as something else: a finding in its own right,
            # or such rows (prod1 SM75 ULEA) land in the silent bucket.
            diagnosis = [{
                "kind": "input-oracle-mismatch",
                "token": line.base,
                "ic_hex": f"{strict_error.ic:032x}",
                "vk": strict_error.vk,
                "schema_text": squash_ws(strict_error.schema_sass or ""),
                "oracle_text": squash_ws(strict_error.oracle_sass or ""),
                "finding": (
                    "your text assembles to bytes nvdisasm reads as a "
                    "DIFFERENT instruction: the schema's writer and the "
                    "oracle disagree about this encoding. The bytes are "
                    "refused (never silently emitted); the fix is the schema "
                    "producer, not the input text."),
            }] + diagnosis

        # The target immediate renders against the instruction address, which this API does not
        # carry.
        if pcrel:
            return _base(assembles=False, verdict="unsupported-context",
                         strict_error=head, reasons=reasons[:8],
                         diagnosis=diagnosis,
                         unsupported_context={
                             "kind": "pc-relative",
                             "mnemonic": line.base,
                             "finding": _PCREL_SCOPE,
                             "remedy": ("supply the instruction address / "
                                        "section context, or edit this line "
                                        "in the strict assembler where the "
                                        "target is resolved")})

        cands, cand_total = generate_candidates(
            self.idx, line, reasons=reasons, oracle_reading=oracle_reading,
            limit=limit, with_total=True)
        # A subst can turn a legal line into a branch.
        cands = [c for c in cands if not is_pc_relative(c["text"])]
        _ha, _oa = _position_alphabets(self.idx, line.base)
        known = set(_ha) | set(_oa)

        suggestions, encodes_input, disagreements, tripwires = [], [], [], []
        if cands:
            try:
                results = self.asm.assemble_batch(
                    [c["text"] for c in cands], control=control,
                    oracle_verify=True)
            except SA.OracleUnavailableError as e:
                return _unverified(str(e).split("\n")[0][:300], diagnosis,
                                   strict_error)
            produced = []
            for c, r in zip(cands, results):
                if isinstance(r, dict):
                    produced.append((c, r["ic"], r["vk"], r["sass"], None))
                elif isinstance(r, SA.OracleMismatchError) and r.ic is not None:
                    # The gate refused these bytes, but what they are is still an answer.
                    produced.append((c, r.ic, r.vk, r.schema_sass,
                                     r.oracle_sass))
                # One independent probe decides all three outcomes.
            try:
                oracle = self._oracle_texts([p[1] for p in produced])
            except SA.OracleUnavailableError as e:
                return _unverified(str(e).split("\n")[0][:300], diagnosis,
                                   strict_error)
            # Several candidates may share a word; show it once, preferring nvdisasm's exact
            # spelling.
            by_ic: dict = {}
            for p in produced:
                by_ic.setdefault(p[1], []).append(p)
            chosen = []
            for ic, group in by_ic.items():
                got_here = oracle.get(ic)
                pick = group[0]
                if got_here is not None:
                    for g in group:
                        if squash_ws(g[0]["text"]) == squash_ws(got_here):
                            pick = g
                            break
                chosen.append(pick)
            for c, ic, vk, canon, claim in chosen:
                got = oracle.get(ic)
                # The assembler's retry keeps each row's first refusal while later rounds re-
                # assemble it; if our probe disagrees with the claim the pairing is broken, so drop
                # the candidate loudly.
                if claim is not None and got is not None \
                        and squash_ws(claim) != squash_ws(got):
                    tripwires.append({
                        "kind": "oracle-reading-pairing",
                        "ic_hex": f"{ic:032x}", "vk": vk,
                        "assembler_said": squash_ws(claim),
                        "our_probe_said": squash_ws(got),
                        "finding": ("the strict gate's oracle reading for "
                                    "these bytes disagrees with an "
                                    "independent probe of the same word — a "
                                    "retry-bookkeeping defect; candidate "
                                    "dropped")})
                    continue
                base_row = {"family": c["family"], "cost": c["cost"],
                            "ic_hex": f"{ic:032x}", "vk": vk,
                            "canonical": canon}
                # Exact readings decide first: a gate allowance must never dress the author's own
                # text up as a correction.
                n_got = squash_ws(got) if got is not None else None
                exact_input = n_got is not None and n_got == norm_in
                exact_cand = (n_got is not None
                              and n_got == squash_ws(c["text"]))
                if got is None:
                    disagreements.append(dict(
                        base_row, text=c["text"], kind="oracle-rejects",
                        oracle_text=None,
                        finding="nvdisasm rejects the bytes this candidate "
                                "assembles to"))
                elif exact_input and not exact_cand:
                    encodes_input.append(_encodes_input_row(
                        base_row, c, n_got, _token_distance(text, c["text"])))
                elif exact_cand or (self._text_match(got, squash_ws(c["text"]))
                                    and not self._text_match(got, norm_in)):
                    sd = semantic_delta(text, c["text"], known)
                    # A token loss destroys intent: never auto-applied, whatever the family
                    # (`.reues` was dropped, not fixed).
                    loses = len(sd["removed"]) > len(sd["added"])
                    confirm = (sd["risk"] == "semantic"
                               or c["family"] == "drop" or loses)
                    row = dict(base_row, text=c["text"],
                               distance=_token_distance(text, c["text"]),
                               edits=c["edits"], verify="oracle-confirmed",
                               oracle_text=squash_ws(got),
                               semantic_delta=sd, risk=sd["risk"],
                               requires_confirmation=confirm)
                    if c.get("resolves"):
                        row["resolves"] = c["resolves"]
                    suggestions.append(row)
                elif self._text_match(got, norm_in):
                    encodes_input.append(_encodes_input_row(
                        base_row, c, n_got, _token_distance(text, c["text"])))
                else:
                    disagreements.append(dict(
                        base_row, text=c["text"], kind="schema-disagreement",
                        oracle_text=squash_ws(got),
                        finding="nvdisasm reads these bytes as a THIRD text: "
                                "our schema and the oracle disagree about "
                                "this encoding"))

        suggestions.sort(key=lambda s: (_RISK_RANK[s["risk"]], s["distance"],
                                        s["cost"], _FAMILY_RANK[s["family"]],
                                        s["text"]))
        encodes_input.sort(key=lambda s: (s["distance"], s["cost"],
                                          _FAMILY_RANK[s["family"]],
                                          s["schema_spelling"]))
        for i, s in enumerate(suggestions):
            s["id"] = i

        # Never auto-apply a meaning change or pick between equally close, materially different
        # repairs.
        abstain = None
        if suggestions:
            top = suggestions[0]
            if top["requires_confirmation"] and top["risk"] != "semantic":
                abstain = {"reason": "information-loss",
                           "categories": [],
                           "finding": ("the best candidate DROPS a token the "
                                       "author wrote — confirm explicitly, "
                                       "never auto-applied")}
            elif top["risk"] == "semantic":
                abstain = {"reason": "semantic-change",
                           "categories": top["semantic_delta"]["categories"],
                           "finding": ("the best candidate changes "
                                       + "/".join(top["semantic_delta"]
                                                  ["categories"])
                                       + " — explicit confirmation required, "
                                         "never auto-applied")}
            else:
                rivals = [s["id"] for s in suggestions[1:]
                          if s["risk"] == "typo"
                          and (s["distance"], s["cost"]) == (top["distance"],
                                                             top["cost"])
                          and s["semantic_delta"] != top["semantic_delta"]]
                if rivals:
                    ids = [top["id"]] + rivals[:3]
                    abstain = {"reason": "ambiguous", "ids": ids,
                               "finding": ("two materially different repairs "
                                           "are equally close — pick one "
                                           "explicitly")}
                    # `.T16` is one edit from both `.S16` and `.U16`.
                    for s in suggestions:
                        if s["id"] in ids:
                            s["requires_confirmation"] = True
        if encodes_input:
            # nvdisasm prints the author's text for these bytes: nothing to correct.
            abstain = {"reason": "input-is-canonical", "categories": [],
                       "finding": ("nvdisasm reads bytes we can produce as "
                                   "YOUR text: the input is not the defect, "
                                   "so nothing is auto-applied")}
            diagnosis = [{
                "kind": "schema-writer-defect",
                "token": encodes_input[0]["schema_spelling"],
                "finding": encodes_input[0]["finding"],
                "ic_hex": encodes_input[0]["ic_hex"],
                "vk": encodes_input[0]["vk"],
            }] + diagnosis
            verdict = "input-is-canonical"
        elif suggestions:
            verdict = "corrections"
        elif diagnosis:
            verdict = "diagnosis-only"
        else:
            verdict = "no-answer"

        payload = _base(
            assembles=False, verdict=verdict, strict_error=head,
            reasons=reasons[:8],
            suggestions=suggestions[:k],
            encodes_input=encodes_input[:k],
            schema_disagreements=disagreements[:3],
            schema_disagreements_total=len(disagreements),
            candidates_considered=len(cands),
            candidates_generated=cand_total,
            search_truncated=cand_total > len(cands),
            candidates_verified=len(suggestions) + len(encodes_input),
            diagnosis=diagnosis,
            abstain=abstain,
            tripwires=tripwires,
            # The LLM layer reorders the display list only; it can never move this.
            auto_apply_id=(suggestions[0]["id"]
                           if suggestions and abstain is None else None),
        )
        if llm is None:
            try:
                import suggest_llm
                llm = suggest_llm.enabled()
            except ImportError:
                llm = False
        if llm:
            import suggest_llm
            payload = suggest_llm.rerank_payload(payload)
        payload["seconds"] = round(time.time() - t0, 3)
        return payload


_PROVENANCE = {
    "tiers": ["corpus", "oracle-verified", "hypothesis", "refuted"],
    "oracle": ("not-run — this endpoint is pure schema work (safe per "
               "keystroke). A per-form nvdisasm verdict costs one "
               "modcombo synth/confirm call: tools/modcombo.py confirm, "
               "POST /api/modcombo_synth {oracle:true}"),
    "silicon": ("unknown — nvdisasm acceptance is not silicon legality; "
                "known-bad encodings live in schemas/<arch>/"
                "silicon_legality.json (tools/sass_legality.py)"),
    "warning": ("a token listed here is SCHEMA-LEGAL, not attested: without "
                "a corpus count or an oracle pass it is a HYPOTHESIS and "
                "must not be rendered like a fact."),
}


def _head_evidence_index(att: dict | None, vk: str):
    if not att:
        return None
    hc = (att.get("head_combos") or {}).get(vk)
    if hc is None:
        return []
    return [({p.upper() for p in str(h).split(".") if p}, int(n))
            for h, n in hc.items()]


def _token_evidence(heads, toks, tok: str, where: str) -> dict:
    """Corpus evidence is per (vk, head); operand tokens stay hypotheses until an oracle pass."""
    if where != "instruction":
        return {"tier": "hypothesis", "corpus_rows": None,
                "why": ("operand-modifier combinations are not jointly "
                        "counted in corpus_attest; a head count is NOT "
                        "evidence for this token")}
    if heads is None:
        return {"tier": "hypothesis", "corpus_rows": None,
                "why": "no corpus_attest.json for this arch"}
    if not heads:
        # An unattested variant on an attested arch is worth saying.
        return {"tier": "hypothesis", "corpus_rows": 0,
                "why": ("this variant has no attested corpus rows on this "
                        "arch, so nothing here is witnessed")}
    want = set(toks) | {tok.upper()}
    rows = sum(n for parts, n in heads if want <= parts)
    if rows:
        return {"tier": "corpus", "corpus_rows": rows,
                "granularity": MC._GRANULARITY}
    return {"tier": "hypothesis", "corpus_rows": 0,
            "why": ("schema-legal, but no witnessed instruction head on this "
                    "arch carries this combination")}


def _completion_rows(idx: "MC.SupportIndex", vk: str, toks, heads) -> list[dict]:
    """completions' rows for `vk`: each carrier's remaining alphabet, its relation to `toks` and
    each shown token's evidence in `heads`."""
    rows = []
    for c in idx.carriers.get(vk, ()):
        avail = sorted(c.all_tokens - set(toks))
        used = sorted(t for t in toks if t in c.all_tokens)
        if not avail and not used:
            continue
        shown = avail[:32]
        # A group carrier holds one value: its other tokens are alternatives, not additions
        # (`LDG.64.128`).
        exclusive = c.kind in ("group", "conditional")
        relation = ("always-printed" if c.kind == "constant"
                    else "replaces " + ".".join(used)
                    if exclusive and used else "adds")
        # A compound value (`STRONG.SYS`) prints several tokens, so with STRONG requested SYS is
        # an addition.
        per_tok = {}
        if exclusive and used:
            same_choice = c.printed_with(used)
            for t in shown:
                per_tok[t] = ("adds (same value)"
                              if t.upper() in same_choice
                              else "replaces " + ".".join(used))
        rows.append({"carrier": c.label, "kind": c.kind,
                     "where": c.where,
                     "bits": [list(b) for b in c.bits],
                     "tokens": shown, "tokens_total": len(avail),
                     "supplies": used,
                     "mutually_exclusive": exclusive,
                     "relation": relation,
                     "token_relation": per_tok,
                     "evidence": {t: _token_evidence(heads, toks, t, c.where)
                                  for t in shown}})
    return rows


def completions(schema: dict, mnemonic: str, mods="", *, limit: int = 10,
                index: "MC.SupportIndex | None" = None,
                attest: dict | None = None) -> dict:
    """For each variant of `mnemonic` supporting the partial token set, each carrier's remaining
    alphabet with window evidence and provenance tier (from the arch's corpus_attest.json)."""
    idx = index or MC.support_index(schema)
    base = (mnemonic or "").strip().upper()
    if not base:
        return {"ok": False, "error": "no mnemonic given"}
    if not idx.by_base.get(base):
        near = [b for b in sorted(idx.by_base)
                if 0 < _edit_distance(base, b) <= _DISTANCE_CAP][:5]
        return {"ok": False, "error": f"no variant with base name {base!r}",
                "nearest": near}
    toks = MC.normalize(mods) if mods else ()
    if toks:
        bad = MC.check_tokens(toks)
        if bad:
            return {"ok": False, "error": bad}
        res = MC.query(schema, toks, mnemonic=base, index=idx)
        hits = res["hits"]
    else:
        hits = [{"vk": vk} for vk in sorted(idx.by_base[base])]
    variants = []
    for h in hits[:limit]:
        vk = h["vk"]
        heads = _head_evidence_index(attest, vk)
        variants.append({"vk": vk,
                         "ins_key": idx.ins_key.get(vk) or "",
                         "carriers": _completion_rows(idx, vk, toks, heads),
                         "corpus_rows_variant": int(
                             ((attest or {}).get("variants") or {})
                             .get(vk, {}).get("rows") or 0) if attest else None})
    out = {"ok": True, "mnemonic": base, "mods": list(toks),
           "variants": variants, "variants_total": len(hits),
           "truncated": len(hits) > limit,
           "provenance": dict(_PROVENANCE,
                              corpus_attest=("loaded" if attest else
                                             "absent — every token is a "
                                             "hypothesis")),
           "semantics_version": MC.SEMANTICS_VERSION}
    if toks and not hits:
        out["unsatisfiable"] = MC.explain_unsat(schema, toks, mnemonic=base,
                                                index=idx)
    return out


def _print_suggest(res: dict) -> None:
    if res.get("assembles"):
        r = res["result"]
        print(f"assembles cleanly: {r['ic_hex']}  {r['vk']}  {r['sass']}")
        if res.get("verification_scope"):
            print(f"  NOTE: {res['verification_scope']}")
        return
    print(f"STRICT REFUSAL: {res.get('strict_error')}")
    if res.get("verdict") == "unsupported-context":
        u = res.get("unsupported_context") or {}
        print(f"  UNSUPPORTED CONTEXT [{u.get('kind')}]: {u.get('finding')}")
        print(f"      remedy: {u.get('remedy')}")
    # The strongest answer is not a correction: nvdisasm prints the author's text for these bytes.
    for e in res.get("encodes_input") or []:
        print("  YOUR TEXT IS NVDISASM-CANONICAL — schema writer defect, "
              "not a syntax error")
        print(f"      bytes {e['ic_hex']}  ({e['vk']})")
        print(f"      nvdisasm reads them as: {e['oracle_text']}")
        print(f"      internal schema spelling (NOT the syntax to type): "
              f"{e['schema_spelling']}")
    for s in res.get("suggestions") or []:
        risk = "" if s.get("risk") == "typo" else \
            f"   [CONFIRM: changes {'/'.join(s['semantic_delta']['categories'])}]"
        print(f"  did you mean [{s['family']}] {s['text']}{risk}")
        print(f"      bytes {s['ic_hex']}  ({s['vk']}, {s['verify']})")
        for e in s["edits"]:
            print(f"      - {e}")
        if s.get("oracle_text"):
            print(f"      nvdisasm: {s['oracle_text']}")
    if res.get("abstain"):
        print(f"  ABSTAINING [{res['abstain']['reason']}]: "
              f"{res['abstain']['finding']}")
    if res.get("schema_disagreements_total"):
        print(f"  {res['schema_disagreements_total']} candidate(s) dropped: "
              f"nvdisasm disagreed with the schema about their bytes")
        for d in res.get("schema_disagreements") or []:
            print(f"      {d['text']}  -> nvdisasm: {d.get('oracle_text')}")
    if not (res.get("suggestions") or res.get("encodes_input")):
        print("  no oracle-verified suggestion exists")
    for d in res.get("diagnosis") or []:
        print(f"  DIAGNOSIS [{d['kind']}] {d['token']}: {d['finding']}")
        for c in d.get("carriers") or []:
            gate = f" ONLY WHEN {c['when']}" if c.get("when") else ""
            print(f"      printable by {c['carrier']} ({c['where']}, "
                  f"bits {c['bits']}) e.g. {c['vk']}{gate}")
        if d.get("nearest"):
            print(f"      nearest: {', '.join(d['nearest'])}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("suggest", help="did-you-mean for a refused SASS line")
    s.add_argument("--arch", default="sm_103a")
    s.add_argument("--repo", default=os.path.dirname(_HERE))
    s.add_argument("--schema", help="explicit schema.json (overrides "
                                    "--repo/--arch resolution)")
    s.add_argument("--text", required=True)
    s.add_argument("--k", type=int, default=DEFAULT_K)
    s.add_argument("--json", action="store_true")

    c = sub.add_parser("complete", help="mnemonic + partial modifier set -> "
                                        "legal completions with evidence")
    c.add_argument("--arch", default="sm_103a")
    c.add_argument("--repo", default=os.path.dirname(_HERE))
    c.add_argument("--schema")
    c.add_argument("--mnemonic", required=True)
    c.add_argument("--mods", default="")
    c.add_argument("--limit", type=int, default=10)
    c.add_argument("--json", action="store_true")

    args = ap.parse_args(argv)
    if args.schema:
        path = args.schema
    else:
        if MC.cli_arch_refused(args.arch, as_json=args.json):
            return 2
        path = os.path.join(args.repo, "schemas", args.arch, "schema.json")
    if not os.path.isfile(path):
        print(f"no schema at {path}", file=sys.stderr)
        return 2

    if args.cmd == "complete":
        with open(path) as f:
            schema = json.load(f)
        try:
            att = MC.load_attest(args.repo, args.arch)
        except Exception:
            att = None
        res = completions(schema, args.mnemonic, args.mods, limit=args.limit,
                          attest=att)
        if args.json:
            print(json.dumps(res, indent=1))
            return 0 if res.get("ok") else 1
        if not res.get("ok"):
            print(f"REFUSED: {res['error']}"
                  + (f" (nearest: {', '.join(res['nearest'])})"
                     if res.get("nearest") else ""), file=sys.stderr)
            return 1
        print(f"{res['mnemonic']} + {'.'.join(res['mods']) or '(nothing)'}: "
              f"{res['variants_total']} variant(s)")
        for v in res["variants"]:
            print(f"  {v['vk']}")
            for r in v["carriers"]:
                sup = (f"  <- {r['relation']}"
                       if r["supplies"] and r.get("mutually_exclusive")
                       else f"  <- supplies {'.'.join(r['supplies'])}"
                       if r["supplies"] else "")
                more = (f" (+{r['tokens_total'] - len(r['tokens'])} more)"
                        if r["tokens_total"] > len(r["tokens"]) else "")
                # `corpus N` is evidence; a bare token is a hypothesis.
                ev = r.get("evidence") or {}
                shown = []
                for t in r["tokens"]:
                    e = ev.get(t) or {}
                    if e.get("tier") == "corpus":
                        shown.append(f"{t}[corpus {e['corpus_rows']}]")
                    else:
                        shown.append(f"{t}[hypothesis]")
                print(f"      {r['carrier']} ({r['where']}, bits {r['bits']})"
                      f": {', '.join(shown)}{more}{sup}")
        print(f"  provenance: {res['provenance']['corpus_attest']}; "
              f"oracle {res['provenance']['oracle'].split(' — ')[0]}")
        return 0

    sg = Suggester(path, arch=args.arch if not args.schema else None)
    res = sg.suggest(args.text, k=args.k)
    if args.json:
        print(json.dumps(res, indent=1))
    else:
        _print_suggest(res)
    return 0 if res.get("assembles") or res.get("suggestions") else 1


if __name__ == "__main__":
    raise SystemExit(main())
