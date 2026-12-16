"""The pinned-control hazard gate. An edit that writes control words as given bypasses the scheduler
of record, so the scheduler checks the result before anything is written: a short or uncovered
dependency refuses, naming the fix, unless --allow-hazard. When the check cannot run, the edit
refuses too, and --allow-hazard writes the words with a warning."""
from __future__ import annotations

import re

from rsi_core import ctrl as _ctrl
from rsi_core.edit_suspension import cubin_sm as _elf_sm


ALLOW_HAZARD = "--allow-hazard (MCP: allow_hazard=true)"

# allow_hazard=SCHED_FORCE is KernelScope sass_textedit's sched_force: it writes floor and
# scoreboard findings, each on a HAZARD line, and nothing else allow_hazard=True writes (an encoding or
# LDGSTS finding, a walk cut at its visit cap, a scoreboard record of a place the walk could not follow, a check
# that could not run)
SCHED_FORCE = "sched"
_FLOOR_KINDS = ("raw", "war", "waw", "raw_or_dep", "contract", "bar")
# scoreboard records that say the walk could not follow, not that it found a hazard: X3 (call-depth folds the walk
# at a cap, call-unresolved stops at a call it cannot enter, transfer-unresolved at a branch or return it cannot
# resolve) and a note that did not parse. sched_force never writes them.
_UNKNOWN_SCOREBOARD = ("scoreboard X3", "scoreboard ?")


def _allows(allow, kinds, whole=True) -> bool:
    """Whether ``allow`` (an allow_hazard) writes findings of these ``kinds`` (sched_check's). SCHED_FORCE
    writes them only from a ``whole`` check: none whose walk of the words' own waits was cut or did not run,
    and no scoreboard record of a place the walk could not follow."""
    return allow is True or (allow == SCHED_FORCE and whole and all(
        (str(k).startswith("scoreboard ") and str(k) not in _UNKNOWN_SCOREBOARD)
        or str(k).removesuffix("-loop") in _FLOOR_KINDS for k in kinds))


def kernel_words(data, kernel):
    return [int.from_bytes(e, "little") for _i, _o, e in _cubin.CubinText(data).instructions(kernel)]


def _edit_sm(data, arch=None):
    sm = _elf_sm(data)
    if sm is not None:
        return sm
    m = re.match(r"sm_(\d+)", arch or "")
    return int(m.group(1)) if m else None


def ldgsts_rule_arch(data, arch=None):
    """The arch the LDGSTS fill rule reads for a cubin, or None (the rule then applies: fail closed)."""
    sm = _edit_sm(data, arch)
    return "sm_%d" % sm if sm else None


# spacing tags a newcomer cannot read off the name (RAW / WAR / WAW stay bare)
_SPACING_WORDS = {
    "contract": "NVIDIA's contract: ptxas never spaces this pair closer",
    "bar": "an issue floor after [%(p)d], such as a BAR's, register dependency or not",
    "raw_or_dep": "a fixed-latency register dependency",
}


def _note_words(h, p, c):
    """The scheduler's scoreboard note (``nosb,cls=R,floor-met``) in words, or ""."""
    note = str(h.get("note") or "")
    toks = [t.strip() for t in note.split(",")]
    kind = h["kind"]
    words = []
    if "nosb" in toks:
        words.append("[%d] sets no %s scoreboard" % (p, "read" if kind == "scoreboard S4" else "write"))
    elif kind == "scoreboard S1" and isinstance(h.get("bar"), int) and 0 <= h["bar"] <= 5:
        words.append("[%d] does not wait on SB%d" % (c, h["bar"]))
    exit_ = next((t for t in toks if t.endswith("write in flight at EXIT")), None)
    if exit_:
        words.append("its %s is still in flight when the warp exits, and a uniform-register "
                     "write must land before EXIT" % exit_[:-len(" in flight at EXIT")])
    if "floor-met" in toks:
        words.append("the gap meets the documented WAR floor, which excuses only the input "
                     "kernel's own rows, not a pair the edit adds")
    elif "held" in toks and "unsb-overflow" in toks:
        words.append("more reads without a read scoreboard were pending than the check tracks "
                     "one by one, so it folded the oldest into one record ending at [%d] and "
                     "cannot name the reader of this register: no gap is safe without a read "
                     "scoreboard; only the input kernel's own window, unchanged or lengthened, "
                     "is accepted" % p)
    elif "held" in toks:
        words.append("[%d] holds its sources until it reads them late (a DMMA or a 64-bit "
                     "convert on this arch, or an mbarrier poll or token-setting invalidate "
                     "until its own completion wait), so no gap is safe without a read "
                     "scoreboard or that wait; only the input kernel's own window, unchanged "
                     "or lengthened, is accepted" % p)
    elif "sub-floor" in toks:
        words.append("the gap is below the documented WAR floor")
    if "lane-disjoint" in toks:
        words.append("the two rows' guards pick different lanes")
    return "; ".join(words)


def _stall_fix(lo, hi, need, stalls):
    if lo == hi:
        cur = stalls[lo] if stalls is not None and 0 <= lo < len(stalls) else None
        if isinstance(cur, int) and cur + need <= 15:
            new = cur + need
            return "raise the stall on [%d] by %d, S%d -> S%d%s" % (
                lo, need, cur, new, " with Y (S12-S15 need Y)" if new >= 12 else "")
        return "raise the stall on [%d] by %d (at most S15)" % (lo, need)
    return "raise the stalls in [%d..%d] by %d in total (each row at most S15)" % (lo, hi, need)


def _listed(found):
    """The findings a refusal lists, each once: an inferred (``guessed``) record drops when a named one
    says the same (the CONTRACT record and its RAW twin)."""
    named = {(f["producer"], f["consumer"], f.get("reg"), f.get("achieved"), f.get("floor"))
             for f in found if not f.get("guessed")}
    return [f for f in found
            if not (f.get("guessed") and (f["producer"], f["consumer"], f.get("reg"),
                                          f.get("achieved"), f.get("floor")) in named)]


def _distinct_lines(found, rows, stalls=None, ctl=None):
    """Each finding's line once (``_listed``)."""
    return [_hazard_line(f, rows, stalls, ctl=ctl) for f in _listed(found)]


def _word_ctl(words):
    try:
        decoded = [_cubin.decode_control_word(int(w)) for w in words]
        return [{k: int(d[k]) for k in ("stall", "wr_barrier", "rd_barrier", "wait_mask")} for d in decoded]
    except (TypeError, ValueError, KeyError):
        return None


def _need(f):
    if f.get("floor") is None or f.get("achieved") is None:
        return 0
    return f["floor"] - f["achieved"]


# a wait covers these at any spacing, so their fix leads the pair: the pair's spacing records are
# moot once the wait is there
_COVER_KINDS = ("scoreboard S1", "scoreboard S4")


def _lead_first(found):
    """For each pair one record leads: an uncovered result or source read (S1 / S4), whose wait covers
    the pair at any spacing, else the spacing record short by the most cycles. The refusal's first
    line is then the one fix that is enough."""
    groups: dict = {}
    for f in found:
        groups.setdefault((f["producer"], f["consumer"]), []).append(f)
    out = []
    for fs in groups.values():
        cover = [f for f in fs if f["kind"] in _COVER_KINDS]
        top = cover[0] if cover else max(fs, key=_need)
        out += ([top] + [f for f in fs if f is not top]) if cover or _need(top) > 0 else fs
    return out


def _hazard_line(h, rows, stalls=None, ctl=None):
    """``stalls`` lets a one-row fix name the new stall; ``ctl`` (_word_ctl) lets a scoreboard fix name
    one a later row already waits on. A finding with an ``owner`` (the mixed mode's label of a refused
    fill's record) leads with it, as the ``sched_refusal`` record's text does."""
    if stalls is None and ctl is not None:
        stalls = [c["stall"] for c in ctl]
    line = _hazard_line_body(h, rows, stalls, ctl)
    if h.get("worse_than_input"):
        why = h["worse_than_input"]
        line += (" [the input kernel carries this record; the edit may shorten its window: %s]"
                 % (why if isinstance(why, str) else "a row on it issues sooner"))
    return _audit.owned(h.get("owner"), line)


# rows that end or redirect a path: no scoreboard is suggested across one
_FLOW_ROOTS = frozenset({"BRA", "BRX", "JMP", "JMX", "CALL", "RET", "BSSY", "BSYNC", "BREAK",
                         "WARPSYNC", "ENDCOLLECTIVE", "KILL", "BPT", "YIELD"})


def _short_by(p, c, stalls):
    """Rows [p..c-1] stall less than 2 cycles in all: a wait at [c] would come too soon to be seen (S7)."""
    return (stalls is not None and 0 <= p < c <= len(stalls) and sum(stalls[p:c]) < 2)


def _two_cycles(p, c, stalls):
    return (", at least 2 cycles after [%d] (S2 on [%d]: a wait sooner is not seen, S7)"
            % (p, p) if _short_by(p, c, stalls) else "")


def _waited_bar(p, c, rows, ctl, stalls):
    """(row, scoreboard): the first row in (p, c], on the straight line from [p] and at least 2 cycles
    after it, that already waits on a scoreboard [p] could set; None when no row does."""
    if ctl is None or not (0 <= p < c < len(ctl)) or len(rows) != len(ctl):
        return None
    soon = 0  # scoreboards waited on less than 2 cycles after [p]:
    for k in range(p + 1, c + 1):  # [p] setting one would make that wait an S7
        m = ctl[k]["wait_mask"] & 0x3F
        if m and _short_by(p, k, stalls):
            soon |= m
        elif m & ~soon:
            free = m & ~soon
            return k, (free & -free).bit_length() - 1
        if k < c and _sched_check._opcode(rows[k]).split(".", 1)[0] in _FLOW_ROOTS:
            return None
    return None


def _hazard_line_body(h, rows, stalls=None, ctl=None):
    p, c = h["producer"], h["consumer"]

    def row(k):
        return "[%d] %s" % (k, _sched_check._opcode(rows[k]) if 0 <= k < len(rows) else "?")

    reg = " on %s" % h["reg"] if h.get("reg") else ""
    where = ("%s -> %s%s" % (row(p), row(c), reg)) if p != c else row(c) + reg
    if h.get("guessed"):
        where += " (producer row inferred from its opcode)"
    kind = h["kind"]
    if kind == _sched.LDGSTS_FILL_KIND:
        return ("%s: %s; fix: keep or add `%s` rows between the store and the LDGSTS (ptxas "
                "puts three directly before it; a NOP or a stall does not replace them)"
                % (row(c), h.get("note") or "a shared-memory store reaches it with no filler",
                   _ldgsts.FILLER))
    if kind == "encoding":
        note = str(h["note"]).replace("illegal control word: illegal encoding", "illegal control word")
        if "stall=0 on ordinary op" in note:
            fix = "give it a stall of S1 or more (S0 only on a padding NOP or a self-branch)"
        elif re.search(r"yield=1, stall=\d+>=12", note):
            fix = "add Y to its span (S12-15 need Y), or lower the stall to S11"
        else:
            fix = ("a word the hardware encodes (S12-15 need Y; S0 only on a padding NOP or a "
                   "self-branch)")
        return "%s: %s; fix: %s" % (where, note, fix)
    # a scoreboard the words never wait on before the use (sched_check_words 2b): the fix restores the
    # wait
    bar = h.get("bar")
    wait = ("fix: make [%d] wait on SB%d, the %%sscoreboard [%d] sets (B%d)%s, or "
            "drain SB%d on a row between them (a B%d wait, DEPBAR.LE SB%d, 0x0)"
            % (c, bar, p, bar, _two_cycles(p, c, stalls), bar, bar, bar)
            ) if isinstance(bar, int) and 0 <= bar <= 5 else None

    def nosb_fix(field, letter):
        # an insert cannot edit a later row, so a scoreboard a row up to [c] already waits on is named;
        # span letters only, as an MCP caller cannot pass a CLI flag (c14)
        fix = ("fix: give [%d] a %s scoreboard (%s<n>) and make [%d] wait on it (B<n>)%s"
               % (p, field, letter, c, _two_cycles(p, c, stalls)))
        got = _waited_bar(p, c, rows, ctl, stalls)
        if got:
            fix += ("; or %s%d alone, no other row edited: [%d] already waits on B%d"
                    % (letter, got[1], got[0], got[1]))
        return fix
    if kind == "scoreboard X3" and h.get("sb_kind") in ("call-unresolved", "call-depth"):
        return ("%s: a register result or source read is still in flight at this %s, whose "
                "callee the check cannot follow and may read or overwrite it (X3 %s); fix: "
                "wait on every scoreboard still pending there (B<n> on [%d] or a row before "
                "it), as the scheduler drains them at a call"
                % (row(c), h["note"] or "call", h.get("sb_kind") or "", c))
    words = _note_words(h, p, c)
    words = "; " + words if words else ""
    if kind == "scoreboard S1":
        what = ("is overwritten before the variable-latency result lands" if
                str(h.get("sb_kind") or "").startswith("waw") else
                "no scoreboard wait covers the variable-latency result")
        return ("%s: %s%s (S1: %s); %s"
                % (where, what, words, h["note"], wait % "" if wait else
                   nosb_fix("write", "W")))
    if kind == "scoreboard S4":
        return ("%s: overwritten before a read scoreboard covers [%d]'s source read%s (S4: %s); "
                "%s" % (where, p, words, h["note"], wait % "read " if wait else
                        nosb_fix("read", "R")))
    if kind == "scoreboard S6" and wait and p != c:
        # a completion token (S6): the FENCE / SYNCS row sets it, the consumer must wait on it
        return ("%s: the completion token SB%d that [%d] sets is not waited (S6: %s); %s"
                % (where, bar, p, h["note"], wait % "token "))
    if kind == "scoreboard S6" and p != c and h.get("sb_kind") == "missing-wrtdb":
        return ("%s: [%d] sets no completion token, and [%d] needs it (S6: %s); fix: give "
                "[%d] a write scoreboard (W<n>) and make [%d] wait on it (B<n>)"
                % (where, p, c, h["note"], p, c))
    if kind == "scoreboard S7":
        # the all-pinned fill's record of the wait it needs: what that wait would hit, never "[c] waits"
        # of a row written B-
        sets = ({ctl[p]["wr_barrier"], ctl[p]["rd_barrier"]} - {7}
                if ctl is not None and 0 <= p < len(ctl) else set())
        unwaited = (ctl is not None and 0 <= c < len(ctl)
                    and not any((ctl[c]["wait_mask"] >> b) & 1 for b in sets if b < 6))
        said = ("the wait [%d] needs on the scoreboard [%d] sets would come less than 2 cycles "
                "after the set" % (c, p) if unwaited else
                "[%d] waits on the scoreboard [%d] sets less than 2 cycles after the set"
                % (c, p))
        return ("%s: %s, which the hardware does not see (S7: %s); fix: make the stalls in "
                "[%d..%d] sum to at least 2 (S2 on [%d])"
                % (where, said, h["note"], p, max(p, c - 1), p))
    if kind in ("scoreboard S2", "scoreboard S3"):
        return ("%s: this opcode cannot set a scoreboard (%s: %s); fix: clear its W/R (drop "
                "them from its span, or set both scoreboards to 7, none)"
                % (where, kind.split()[1], h["note"]))
    if kind.startswith("scoreboard"):
        return "%s: %s (%s)" % (where, kind, h["note"])
    if h.get("floor") is not None and h.get("achieved") is not None:
        need = h["floor"] - h["achieved"]
        lo, hi = p, max(p, c - 1)
        if p >= c:  # loop-carried (p == c: a row reads its own last-iteration write)
            fix = ("raise the stalls on the loop path from [%d] around the back edge to [%d] "
                   "by %d in total" % (p, c, need))
        elif h["floor"] > 15 * (hi - lo + 1):
            # the rows between cannot absorb it at S15 each
            fix = ("insert NOP rows between [%d] and [%d] (each row counts at most S15) to add "
                   "%d cycles" % (p, c, need))
        else:
            fix = _stall_fix(lo, hi, need, stalls)
        base = kind[:-len("-loop")] if kind.endswith("-loop") else kind
        gloss = _SPACING_WORDS.get(base)
        gloss = " (%s)" % (gloss % {"p": p}) if gloss else ""
        return "%s: %s spacing %d < floor %d cycles%s; fix: %s" % (
            where, kind.upper(), h["achieved"], h["floor"], gloss, fix)
    return "%s: %s (%s)" % (where, kind, h["note"])


def _same_row(idx):
    return idx


# the producer's scoreboard that a covering wait waits on: an S1 record's result, an S4 record's source read
_COVER_SET = {"scoreboard S1": "wr_barrier", "scoreboard S4": "rd_barrier"}


def lost_waits(listed, before, after, origin_of, rows) -> str | None:
    """The one-sentence cause of a refusal's uncovered scoreboard records when the edit took off the
    wait that covered them in the input kernel, else None. ``listed``: the records the refusal lists
    (``_listed``); ``rows``: the edited kernel's texts.

    A record counts when it is an S1 or S4 on scoreboard 0-5 whose producer sits above its consumer in
    the edited kernel, which the input did not carry already (``worse_than_input``), and whose
    producer's input row set that scoreboard (S1 for its result, S4 for its source read). Every input
    row from the producer to the consumer must still be in the edited kernel as the same instruction,
    side by side in its own order (a row the edit added or moved between them may write a register or
    a guard predicate the pair reads), and none before the consumer a control transfer or a DEPBAR
    (which drains scoreboards itself), so the input had this very dependency on this very path. Its
    covering wait is the first wait on the scoreboard after the producer, since the scoreboard check
    (verify_barriers) retires every pending set of a scoreboard at its first wait, and it counts only
    when the hardware sees it: at least 2 cycles after the producer and after any later set of the
    scoreboard (S7). The sentence names the one such wait the edit took off, by scoreboard and row, that
    was shown to cover the most listed records, and counts those records alone, as "at least" that many when not
    all, since the scoreboard check has cover rules this walk does not follow (a wait on a later load
    of the same in-order queue). A deleted row is never named: without the input's text there is no
    telling whether the row changed the dependency itself."""
    if origin_of is None or not listed:
        return None
    ctl_before, ctl_after = _word_ctl(before), _word_ctl(after)
    if ctl_before is None or ctl_after is None or len(rows) != len(after):
        return None
    after_of = {}
    for i in range(len(after)):
        o = origin_of(i)
        if o is not None:
            after_of.setdefault(o, i)

    # every opcode root that can send control elsewhere, and DEPBAR, which waits on scoreboards itself: past
    # one, the next wait on the scoreboard is no longer known to be the one on the path
    stops = _FLOW_ROOTS | _sched_check._RUN_ENDS | {"DEPBAR"}

    def same(k):  # input row k is still there, as the same instruction
        a = after_of.get(k)
        return a is not None and not (int(before[k]) ^ int(after[a])) & ~_ctrl.CTRL_MASK

    def straight(k):  # ... and is no stop
        return same(k) and _sched_check._opcode(rows[after_of[k]]).split(".", 1)[0] not in stops
    # (scoreboard, input row) -> the indices in ``listed`` of the records whose covering wait that row held
    covered: dict = {}
    for j, f in enumerate(listed):
        bar, field = f.get("bar"), _COVER_SET.get(f["kind"])
        if (field is None or not isinstance(bar, int) or not 0 <= bar <= 5 or f.get("worse_than_input")
                or not f["producer"] < f["consumer"]):
            continue
        p, c = origin_of(f["producer"]), origin_of(f["consumer"])
        if (p is None or c is None or not 0 <= p < c < len(ctl_before) or ctl_before[p][field] != bar
                or not same(c) or not all(straight(k) for k in range(p, c))
                or not all(after_of[k + 1] == after_of[k] + 1 for k in range(p, c))
                or (after_of[p], after_of[c]) != (f["producer"], f["consumer"])):
            continue
        since = 0  # cycles since the latest set of the scoreboard, the producer's first
        for r in range(p + 1, c + 1):
            since += ctl_before[r - 1]["stall"]
            if (ctl_before[r]["wait_mask"] >> bar) & 1:
                if since >= 2 and not (ctl_after[after_of[r]]["wait_mask"] >> bar) & 1:
                    covered.setdefault((bar, r), set()).add(j)
                break  # the first wait on the scoreboard retires the producer's set, seen or not
            if bar in (ctl_before[r]["wr_barrier"], ctl_before[r]["rd_barrier"]):
                since = 0
    if not covered:
        return None
    bar, r = max(sorted(covered), key=lambda k: len(covered[k]))  # a tie: the lowest scoreboard, then row
    a = after_of[r]
    # "[N]" is the edited kernel's numbering and "input row [N]" the input's, which the page keeps
    n = len(covered[(bar, r)])
    return "[%d]%s waited on SB%d in the input kernel, and the edit took that wait off it; in the input " \
           "kernel that wait covered %s" % (
               a, "" if a == r else ", which is input row [%d]," % r, bar,
               "every dependency below" if n == len(listed) else "at least %d of the dependencies below" % n)


def _pinned_check(before, after, *, data, kernel, edited, origin_of=_same_row, arch=None):
    return _sched.pinned_edit_hazards(
        before, after, sm=_edit_sm(data, arch), label=kernel or "kernel", edited=edited,
        origin_of=origin_of)


# the way out of a pinned-insert refusal for the MCP tool sass_resize, which has no command-line flag
MCP_RESIZE_TAIL = (
    "Or change the inserted rows' span to what the fix names (sass_resize span, e.g. '{S4 W1}'; "
    "the raw stall/wait_mask/wr_barrier/rd_barrier fields are the same pin), or leave span and "
    "those fields out and the scheduler of record places the words; allow_hazard=true returns "
    "the cubin anyway, and the kernel may then compute wrong values")


class CheckUnavailable(ValueError):
    """The scheduler could not judge these words. No hazard was established."""


def hazard_gate(before, after, *, data, kernel, edited, origin_of=_same_row, arch=None,
                allow_hazard=False, out=None, res=None, mcp=False, stamp=None):
    """The scheduler of record's check of an edit that writes control words as given
    (``sched.pinned_edit_hazards``; ``res``: that check, already run). A finding refuses (ValueError,
    nothing written) unless ``allow_hazard``, and so does a walk cut at its visit cap, whose verdict
    is unknown (an allowed write sets ``stamp["hazards_unchecked"]``). A check that cannot run
    refuses too, and an allowed write of it carries a warning. ``allow_hazard=SCHED_FORCE`` writes
    floor and scoreboard findings alone, and refuses the rest as False does. ``mcp`` words a refusal
    in sass_resize's keys. Returns the lines to report."""
    if res is None:
        res = _pinned_check(before, after, data=data, kernel=kernel, edited=edited,
                            origin_of=origin_of, arch=arch)
    dest = " to %s" % out if out else ""
    flag = _flag(allow_hazard, mcp)  # the HAZARD lines' override
    lines = (_distinct_lines(_lead_first(res["hazards"]), res["rows"], ctl=_word_ctl(after))
             if res["ok"] else [])
    kinds = [f["kind"] for f in res["hazards"]] if res["ok"] else []
    whole = not res.get("truncated") and not res.get("unchecked")  # sched_force writes from a whole check
    # a refusal names the wait the edit removed first, when it removed one
    cause = (lost_waits(_listed(res["hazards"]), before, after, origin_of, res["rows"])
             if lines and not _allows(allow_hazard, kinds, whole) else None)
    cut = _refuse_unless_allowed(lines, res.get("truncated"), res.get("unchecked"), allow=allow_hazard,
                                 kinds=kinds, whole=whole, dest=dest, mcp=mcp, stamp=stamp, cause=cause)
    if not res["ok"]:
        if "unverified" not in res:
            if allow_hazard is not True:
                # a check that cannot run refuses, as exact_gate's does; only the override writes
                raise CheckUnavailable(
                    "the scheduler of record could not check the edited control words (%s); "
                    "nothing written%s; %s writes them unchecked"
                    % (res["error"], dest, "allow_hazard=true" if mcp else ALLOW_HAZARD))
            return cut + ["WARNING: written as given, NOT checked: the scheduler of record "
                          "could not check the edited control words (%s)" % res["error"]]
        return cut + (["WARNING: written as given, findings NOT verified: %s; each finding "
                       "below may predate the edit" % res["error"]]
                      + ["UNVERIFIED: " + ln for ln in _distinct_lines(
                          _lead_first(res["unverified"]), res["rows"], ctl=_word_ctl(after))])
    # the check ran but could not walk the words' own waits (an older sass_sched): its findings stand,
    # and the write says what it did not check
    part = (["WARNING: written as given, its scoreboard waits NOT checked: %s"
             % res["unchecked"]] if res.get("unchecked") and not cut else [])
    return cut + part + ["HAZARD (written anyway, %s): %s" % (flag, ln) for ln in lines]


def _incomplete(why):
    return "the scheduler of record's hazard check is incomplete: %s" % (why or _sched.truncated_why())


TRUNCATED_KIND = "truncated"


def truncated_refusal(why, *, dest="", mcp=False, override=None, stall_only=False) -> ValueError:
    """The refusal of a check whose walk of the words' own scoreboard waits stopped at its visit cap:
    the verdict is unknown (kind ``truncated``, `kbox sass` exits 2). It says in plain words that the
    walk cannot finish (a kernel too large on this arch, or an unresolved transfer multiplying its paths,
    as ktime's check advises), what still applies (``stall_only``: apply-project lets an
    edit that only lengthens stalls through, plan._monotone_edit) and what the override writes.
    KernelScope's sass_textedit rewrites the ALLOW_HAZARD words; ``override`` replaces them where the
    caller takes no such flag."""
    still = (", but an edit that only lengthens stalls, without adding, removing or moving a row, "
             "still applies" if stall_only else "")
    return _common.refusal(TRUNCATED_KIND, (
        "refused: %s, so a dependency past the cut is unchecked; nothing written%s. The hazard walk "
        "cannot finish on this kernel: it is too large for the walk on this arch, or a transfer the walk "
        "cannot resolve multiplies its paths%s; %s"
        % (_incomplete(why), dest, still, override or (
            "%s writes it anyway, marked UNCHECKED, and the kernel may then compute wrong values"
            % ("allow_hazard=true" if mcp else ALLOW_HAZARD)))))


def unchecked_write(why, *, mcp=False, stamp=None, truncated=True) -> list[str]:
    """The ``UNCHECKED`` line of an allowed write of a walk cut at its visit cap (``truncated``) or of one
    that could not run; also sets ``stamp`` and the session fact."""
    why = why or _sched.truncated_why()
    if stamp is not None:
        stamp["hazards_unchecked"] = why
    _session.note("hazards_unchecked", why)
    return ["UNCHECKED (written anyway, %s): %s"
            % ("allow_hazard=true" if mcp else "--allow-hazard", _incomplete(why) if truncated else why)]


def shipped_walk_gate(words, *, sm, label, allow_hazard, mcp=False, stamp=None,
                      out=None, before=None, origin_of=None, src_data=None,
                      kernel=None, reuse_cleared_elsewhere=False) -> list[str]:
    """The gate of an apply that ran no hazard gate on the words it ships (a flagless insert, a delete,
    a reuse-only control, a scheduler-placed text edit): ``sched.shipped_hazards``, the walk
    apply-project's own gate runs. A record the input ``before`` did not carry, or carried
    no worse, refuses, as do a truncated walk and one that cannot run; ``allow_hazard`` writes them
    with ``HAZARD`` / ``UNCHECKED`` lines. A .reuse flag the rule must clear (the walk's ``stale_reuse``,
    the reported case's backstop) refuses with no override, because the caller's clear ran on these words with these
    origins, so a finding means two judgments of one edit disagree. ``reuse_cleared_elsewhere`` leaves that
    judgment out, where a clear judges the words with origins this gate does not have: the control verb, whose
    words write_patched's patch_words clears after this walk, and an insert or delete (resize) whose fill added
    NOP pads, which can move its apply-project plan's row map off ``origin_of``'s count by place.
    ``src_data``/``kernel`` lay the jump-table landings both walks read."""
    origin_rows = landings = None
    if before is not None and origin_of is not None:
        origin_rows = [origin_of(i) for i in range(len(words))]
    if src_data is not None and kernel is not None and origin_rows is not None:
        landings = _sched.landings_pair(src_data, kernel, list(words), list(before), origin_rows, sm=sm)
    got = _sched.shipped_hazards(list(words), sm=sm, label=label, input_words=before,
                                 origin_rows=origin_rows, landings=landings or (None, None),
                                 judge_reuse=not reuse_cleared_elsewhere)
    if got.get("stale_reuse") and not reuse_cleared_elsewhere:
        from kerneltools.sassedit import reuse_cache as _reuse
        raise _reuse.shipped_refusal(got["stale_reuse"], route="this edit", why=(
            "the clear it ran left them, so two judgments of one edit disagree: report it with the kernel"))
    dest = " to %s" % out if out else ""
    flag = "allow_hazard=true" if mcp else "--allow-hazard"
    if "unavailable" in got:
        why = "the scheduler of record could not walk the words (%s)" % got["unavailable"]
        if allow_hazard is not True:
            raise CheckUnavailable("%s; nothing written%s; %s writes them unchecked" % (why, dest, flag))
        return unchecked_write(why, mcp=mcp, stamp=stamp, truncated=False)
    found = got.get("hazards") or ()
    lines = [f["line"] for f in found]
    # the walk's records are all scoreboard records (verify_barriers' rules)
    cut = _refuse_unless_allowed(lines, got.get("truncated"), got.get("truncated"), allow=allow_hazard,
                                 kinds=["scoreboard %s" % f.get("rule") for f in found], dest=dest, mcp=mcp,
                                 stamp=stamp, note=got.get("one_sided"))
    return cut + ["HAZARD (written anyway, %s): %s" % (_flag(allow_hazard, mcp), ln) for ln in lines]


def _flag(allow, mcp) -> str:
    """The override a HAZARD line names: the one that wrote it."""
    return "sched_force" if allow == SCHED_FORCE else "allow_hazard=true" if mcp else "--allow-hazard"


def _refuse_unless_allowed(lines, truncated, why, *, allow, dest, mcp, stamp, kinds=(), whole=True,
                           cause=None, note=None) -> list[str]:
    """Refuse findings unless ``allow`` writes their ``kinds`` (``_allows``), and a walk cut at its visit
    cap (what lies past the cut is unknown, never a pass) unless ``allow`` is True; an allowed cut walk
    returns its UNCHECKED line. ``cause`` leads the list of findings when it is known (``lost_waits``);
    ``note`` goes to ``hazard_refusal``. The refusal's ``forceable`` says whether SCHED_FORCE writes these
    findings: False under SCHED_FORCE itself, for a cut walk and for any kind it does not write."""
    if lines and not _allows(allow, kinds, whole and not truncated):
        err = hazard_refusal(lines, dest=dest, why=cause, tail=MCP_RESIZE_TAIL if mcp else None,
                             note=note)
        # the gate would write these findings with sched_force; it does not say the apply would then succeed
        # (KernelScope's sass_textedit offers the force only where this is True)
        err.forceable = _allows(SCHED_FORCE, kinds, whole and not truncated)  # type: ignore[attr-defined]
        raise err
    if not truncated:
        return []
    if allow is not True:
        raise truncated_refusal(why, dest=dest, mcp=mcp)
    return unchecked_write(why, mcp=mcp, stamp=stamp)


def exact_gate(before, after, *, data, kernel, edited, origin_of=_same_row, allow_hazard=False,
               out=None, mcp=False, stamp=None):
    """hazard_gate for rows shipped as written (``--sched-mode exact``): this gate is then the only
    check, so one that cannot run refuses too, unless ``allow_hazard``."""
    res = _pinned_check(before, after, data=data, kernel=kernel, edited=edited, origin_of=origin_of)
    why = (None if res.get("truncated")  # hazard_gate's refusal says why
           else res.get("error") if not res["ok"] and "unverified" not in res
           else res.get("unchecked") if res["ok"] and not res["hazards"] else None)
    if why and allow_hazard is not True:
        # unwalked waits are the part of the check exact mode rests on
        raise CheckUnavailable(
            "the scheduler of record could not check the rows written as given (%s); nothing "
            "written%s; %s writes them unchecked" % (why, " to %s" % out if out else "",
                                                     "allow_hazard=true" if mcp else ALLOW_HAZARD))
    return hazard_gate(before, after, data=data, kernel=kernel, edited=edited,
                       origin_of=origin_of, allow_hazard=allow_hazard, out=out, res=res, mcp=mcp,
                       stamp=stamp)


def hazard_refusal(lines, *, dest="", why=None, tail=None, note=None) -> ValueError:
    """The gate's refusal: the first finding and its fix on the first line (an agent reads one line),
    then every finding and the ways out. Kind ``hazard``: `kbox sass` exits 1 on it, 2 on anything else.
    ``note``: why the findings count as the edit's (the shipped-words gate's ``one_sided``)."""
    n = len(lines)
    more = " (+%d more below)" % (n - 1) if n > 1 else ""
    count = "%d dependenc%s the scheduler of record calls unsafe" % (n, "y" if n == 1 else "ies")
    body = ("%s; nothing written%s. The %s:\n  %s" % (why, dest, count, "\n  ".join(lines)) if why
            else "the edit leaves %s%s; nothing written%s:\n  %s" % (
                count, " (%s)" % note if note else "", dest, "\n  ".join(lines)))
    return _common.refusal("hazard", "refused: %s%s\n%s\n%s" % (
        lines[0], more, body,
        tail or ("Or drop the explicit control and let the scheduler place the words (insert "
                 "without --stall/--wait-mask/--wr-barrier/--rd-barrier or a span, text-edit "
                 "--ctrl-mode auto); %s writes it anyway, and the kernel may then compute "
                 "wrong values" % ALLOW_HAZARD)))


def _allowed_kinds(allow_hazard, notes) -> list[str]:
    """``allow_hazard`` only when it let a finding or a truncated walk through: a clean call's bytes are
    a strict call's."""
    return (["allow_hazard"] if allow_hazard and any(
        ln.startswith(("HAZARD", "UNCHECKED")) for ln in notes or ()) else [])


from kerneltools.sassedit import common as _common  # noqa: E402
from kerneltools.sassedit import cubin as _cubin  # noqa: E402
from kerneltools.sassedit import ldgsts_guard as _ldgsts  # noqa: E402
from kerneltools.sassedit import sched as _sched  # noqa: E402
from kerneltools.sassedit import sched_audit as _audit  # noqa: E402
from kerneltools.sassedit import sched_check as _sched_check  # noqa: E402
from kerneltools.sassedit import session as _session  # noqa: E402
