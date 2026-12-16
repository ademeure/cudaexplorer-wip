"""Read instruction dependencies and a kernel's reference schedule."""

import re

import analyze_deps

from analyze_deps import (BRANCH_TGT_RE, CTRL_FLOW,  # noqa: F401
                          block_leaders, decode_ctrl, kind_of)

GUARD_TXT_RE = re.compile(r"^\s*@(!?)(U?P)(\d+|T)\s")

MAX_D = 33

UNSET = object()

def full_sig(text):
    """Full opcode token (all dotted mods), guard, `.reuse` and `;` dropped.
    Any whitespace separates tokens (D97); `EXIT;` matched no table (D146)."""
    parts = text.split(None, 1)
    if parts and parts[0].startswith("@"):
        parts = parts[1].split(None, 1) if len(parts) > 1 else []
    tok = parts[0].split(";", 1)[0].replace(".reuse", "") if parts else ""
    # a transfer that can never happen (`BRA.U !UPT`) is a NOP (analyze_deps.dead_transfer)
    if tok and analyze_deps.dead_transfer(tok.split("?", 1)[0].split(".", 1)[0], text):
        return "NOP"
    return tok

def low_reg(regs):
    """Numerically lowest R/UR register in ``regs``, the pair/quad base (a
    string min ranks "R10" below "R9")."""
    best, bk = None, None
    for r in regs:
        if r[:2] == "UR" and r[2:].isdigit():
            k = (1, int(r[2:]))
        elif r[:1] == "R" and r[1:].isdigit():
            k = (0, int(r[1:]))
        else:
            continue
        if bk is None or k < bk:
            bk, best = k, r
    return best

def guard_reg_of(text):
    """The @guard register name ('P3'/'UP0') or None (PT/no guard)."""
    m = GUARD_TXT_RE.match(text)
    if m is None or m.group(3) == "T":
        return None
    return m.group(2) + m.group(3)

_WHOLE_PRED_RE = re.compile(r"\bU?PR\b")

def guard_only_reg(text):
    """The @guard register when the row reads it only as its guard, else None: no guard,
    or an operand that reads it too (the row without its guard prefix reads it, or names
    the whole predicate file PR / UPR).  A guard read is sampled before the row issues,
    an operand read is not, so only a guard-only read takes the guard-read WAR
    (stall_laws.war_kind; 2026-10-24 review)."""
    g = guard_reg_of(text)
    if g is None:
        return None
    rest = GUARD_TXT_RE.sub("", text, count=1)
    if _WHOLE_PRED_RE.search(rest):
        return None
    try:
        reads = analyze_deps.classify_cached(rest)[0]
    except Exception:       # noqa: BLE001 -- an unreadable operand list is not guard-only
        return None
    return None if g in reads else g

_CAP = 15

def mine_reference_floors(arch, texts, addrs, metas, fsigs, ctrls, reached=None):
    """Per-pair clean-window floors from one reference kernel's own words
    (partial fill: conservative mode learns the original's floors). No
    histogram guard: it is ground truth for its own pairs. Keyed like
    floors_strict, plus a HALF: a widening fixed-latency producer forwards its
    low result before its high one (IMAD.WIDE -> IADD3: ~3 vs ~5), so a single
    min would under-serve a high-half consumer. ``reached``, when known, is the
    set of rows a run reaches: a row outside it is no word NVIDIA ran, so it
    records nothing and ends every window (a dead pair after a CALL whose callee
    exits once lowered a live pair's floor). A window whose every slot is at the
    stall cap (15) records nothing either: nothing spaced it further, so its
    spacing says nothing of the pair's floor, and a saturated window short of
    its floor is a hazard whoever wrote it (spv-04). Returns
    ``{cls: {key: floor}}`` for raw, waw, war."""
    n = len(texts)
    a2i = {ad: i for i, ad in enumerate(addrs)}
    leaders = set()
    for i in range(n):
        if metas[i][3] in CTRL_FLOW:
            if i + 1 < n:
                leaders.add(i + 1)
            m = BRANCH_TGT_RE.search(texts[i])
            if m:
                tg = a2i.get(int(m.group(1), 16))
                if tg is not None:
                    leaders.add(tg)
    clock = 0
    last_w = {}      # reg -> (clock, fsig, clean, low_reg base, P_idx)
    last_r = {}      # reg -> (clock, fsig, clean, P_idx)
    last_set = [-1] * 6   # scoreboard b -> index of its most recent setter
    ph = {"raw": {}, "waw": {}, "war": {}}

    def _bump(cls, key, half, D):
        d = ph[cls]
        k = (key, half)
        if k not in d or D < d[k]:
            d[k] = D

    for i in range(n):
        # An address gap (rows left out of the reference) hides their cycles,
        # and a reference floor overrides the mined tiers down (D153: LOP3 ->
        # SHF mined at 1), so a gap ends every window, as a leader does.
        dead = reached is not None and i not in reached
        if dead or i in leaders or (i > 0 and addrs[i] != addrs[i - 1] + 16):
            last_w.clear()
            last_r.clear()
            last_set = [-1] * 6
        stall, wrtdb, readb, watdb = ctrls[i][0], ctrls[i][2], ctrls[i][3], \
            ctrls[i][4]
        if dead:
            clock += stall
            continue
        reads, writes, sk, root, barrier = metas[i]
        fs = fsigs[i]
        # A wait dirties P's window only if its scoreboard was set inside the
        # window; a wait on a set at or before P covers another dependency.
        # Runs before recording, so the consumer's own wait counts.
        if watdb != 0:
            for bb in range(6):
                if watdb & (1 << bb):
                    S = last_set[bb]
                    if S < 0:
                        continue
                    for d in (last_w, last_r):
                        for r2 in list(d):
                            e = d[r2]
                            if e[2] and e[-1] < S:      # producer idx < set idx
                                d[r2] = e[:2] + (False,) + e[3:]
        # Guarded rows record nothing and poison their registers: guarded
        # pairs may never co-execute, and a guarded write blurs ownership.
        guarded = texts[i].lstrip().startswith("@")
        if guarded:
            for r in writes:
                last_w.pop(r, None)
            for r in reads:
                last_r.pop(r, None)
        for r in (() if guarded else reads):
            lw = last_w.get(r)
            if lw is not None and lw[2]:
                D = clock - lw[0]
                if 0 < D <= MAX_D and D < _CAP * (i - lw[4]):
                    kd = kind_of(r)
                    if kd in ("R", "UR"):    # role-kinds (.G/.D) skipped
                        half = 0 if (lw[3] is None or r == lw[3]) else 1
                        _bump("raw", (arch, lw[1], kd, fs), half, D)
        for r in (() if guarded else writes):
            lw = last_w.get(r)
            if lw is not None and lw[2]:
                D = clock - lw[0]
                if 0 < D <= MAX_D and D < _CAP * (i - lw[4]):
                    half = 0 if (lw[3] is None or r == lw[3]) else 1
                    _bump("waw", (arch, lw[1], fs), half, D)
            lr = last_r.get(r)
            if lr is not None and lr[2]:
                D = clock - lr[0]
                if 0 < D <= MAX_D and D < _CAP * (i - lr[3]):
                    _bump("war", (arch, lr[1], fs), 0, D)
        if barrier or root == "DEPBAR":
            # DEPBAR orders by scoreboard immediate, invisible to the wait rule:
            # a full clean-state clear.
            last_w.clear()
            last_r.clear()
            last_set = [-1] * 6
        if wrtdb != 7:
            last_set[wrtdb] = i
        if readb != 7:
            last_set[readb] = i
        if wrtdb == 7 and readb == 7 and not guarded:
            # fixed-latency, unscoreboarded, unguarded producer
            base = low_reg(writes)   # numeric pair/quad base (half 0)
            for r in writes:
                last_w[r] = (clock, fs, True, base, i)
            for r in reads:
                last_r[r] = (clock, fs, True, i)
        else:
            # An ineligible row still supersedes the value (as in mine_kernel).
            for r in writes:
                last_w.pop(r, None)
            if readb != 7:
                for r in reads:
                    last_r.pop(r, None)
        clock += stall
    # keyed per half: strict key + (half,)
    out = {"raw": {}, "waw": {}, "war": {}}
    for cls in out:
        for (key, half), D in ph[cls].items():
            out[cls][key + (half,)] = D
    return out
