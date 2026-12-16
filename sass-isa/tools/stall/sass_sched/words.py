"""Control-word layout, packing and reference-free neutralization."""

from __future__ import annotations

import math
from numbers import Integral, Real
import os
import re

from yield_predict import lroot
from rsi_core import ctrl as _ctrl
from rsi_core.sass_text import LABEL_REF_RE, PCREL_RE


def _hi_shift(field):
    """Where ``field`` starts in a high control word, from rsi_core.ctrl's one layout."""
    return _ctrl.CTRL_FIELDS[field][0] - _ctrl.HI_SHIFT


def _field_bits(field):
    """All the shifted values of a small control field, indexed by its raw bits."""
    return tuple(_ctrl.put(0, field, i, hi=True) for i in range(1 << _ctrl.CTRL_FIELDS[field][1]))


STALL_SHIFT, STALL_MASK = _hi_shift("stall"), 0xF
YIELD_SHIFT = _hi_shift("yield")
WRTDB_SHIFT, READB_SHIFT, WATDB_SHIFT = _hi_shift("wbar"), _hi_shift("rbar"), _hi_shift("wait")
_TIMING_MASK = _ctrl.field_mask("stall", hi=True) | _ctrl.field_mask("yield", hi=True)
BARRIER_MASK = (_ctrl.SCHED_MASK >> _ctrl.HI_SHIFT) & ~_TIMING_MASK
_STALL_BITS, _YIELD_BITS = _field_bits("stall"), _field_bits("yield")
_W_BITS, _R_BITS, _WAIT_BITS = _field_bits("wbar"), _field_bits("rbar"), _field_bits("wait")


# A reference-free Scheduler never reads the input's control words: custom SASS
# has no prior schedule, and a plan that is good only because it copies NVIDIA's
# is not the product. reference_free_inputs is the one choke point; tiers that
# pin, inherit or restore input words raise ReferenceFreeError. DEPBAR's bits
# 58-61 are encoding, not operand reuse, so a DEPBAR keeps them.
REFERENCE_FREE_ENV = "SASS_SCHED_REFERENCE_FREE"
REUSE_SHIFT = _hi_shift("reuse")
REUSE_MASK = _ctrl.field_mask("reuse", hi=True)
CTRL_MASK = _ctrl.CTRL_MASK >> _ctrl.HI_SHIFT    # bits 41-61
_REUSE_TEXT_RE = re.compile(r"\.reuse\b")


class ReferenceFreeError(RuntimeError):
    """A reference-free Scheduler was asked for a tier that reads the input's control words."""


def _refuse_reference_free(sched, what):
    """Reads the flag with a default, so an object built without __init__ counts as off."""
    if getattr(sched, "reference_free", False):
        raise ReferenceFreeError(
            "%s reads the input's control words (it pins, inherits or "
            "restores them); a reference-free Scheduler never does -- use "
            "schedule_kernel, whose barriers and yields are generated from "
            "scratch" % what)


def _refuse_variant(sched, what):
    """hardware and ultraslow schedule whole kernels only: a tier that keeps the input's
    control words cannot give their floors or their maximum stalls."""
    variant = getattr(sched, "variant", None)
    if variant in ("hardware", "ultraslow"):
        raise ValueError("%s keeps input control words; mode=%r schedules a whole kernel "
                         "only (schedule_kernel)" % (what, variant))


def reference_free_default(env=None) -> bool:
    """``SASS_SCHED_REFERENCE_FREE``: "1" on, unset or "0" off, anything else raises."""
    raw = str((os.environ if env is None else env).get(
        REFERENCE_FREE_ENV, "") or "").strip()
    if raw in ("", "0"):
        return False
    if raw == "1":
        return True
    raise ValueError("%s=%r: use 1 or 0" % (REFERENCE_FREE_ENV, raw))


#: a row's 6-bit scoreboard wait mask in its high word (bits 52-57)
WAIT_KEEP_MASK = _ctrl.field_mask("wait", hi=True)


def reference_free_word(hi: int, depbar: bool = False, nop: bool = False) -> int:
    """The neutral high word: stall 0, yield 0, wrtdb 7, readb 7, watdb 0, reuse 0.
    A DEPBAR keeps bits 58-61. A NOP that waits is a fence (ptxas 13.5's) that nothing else would
    put back, so it waits on every scoreboard; only whether it waits is read, never which."""
    keep = REUSE_MASK if depbar else 0
    fence = WAIT_KEEP_MASK if nop and hi & WAIT_KEEP_MASK else 0
    return (hi & ~(CTRL_MASK & ~keep)) | fence \
        | (7 << WRTDB_SHIFT) | (7 << READB_SHIFT)


def reference_free_text(text: str) -> str:
    """``text`` without its ``.reuse`` suffixes."""
    return _REUSE_TEXT_RE.sub("", text)


def reference_free_inputs(texts, his):
    """(texts, his) with every trace of the input's control words removed."""
    t2 = [reference_free_text(t) for t in texts]
    return t2, [reference_free_word(h, lroot(t) == "DEPBAR",
                                    _is_nop(t))
                for t, h in zip(t2, his, strict=True)]


class InvalidScoreboard(ValueError):
    """A barrier field cannot name a scoreboard on this machine."""


def check_barrier_indices(his, wrtdb=None, readb=None):
    """Check the indices the scheduler will actually read, after any overrides.

    Each SET field is three bits wide, but the hardware has six slots and
    7 means no SET. A wait mask of 6 is legal and waits for slots 1 and 2.
    Raw instruction tools still need to encode every bit pattern.
    """
    for name, shift, values in (("wrtdb", WRTDB_SHIFT, wrtdb), ("readb", READB_SHIFT, readb)):
        if values is None:
            for i, h in enumerate(his):
                if (h >> shift) & 7 == 6:
                    raise InvalidScoreboard(f"reserved {name}=6 at instruction {i}")
        else:
            for i, v in enumerate(values):
                if ((type(v) is not int and (isinstance(v, bool) or not isinstance(v, Integral)))
                        or not (0 <= v <= 5 or v == 7)):
                    raise InvalidScoreboard(f"invalid {name}={v!r} at instruction {i} (use 0..5 or 7)")


def illegal_yield(stall, yld):
    return yld == 1 and (stall == 0 or stall >= 12)


def check_verify_fields(his, stalls, ylds, wrtdb, readb, watdb):
    """Check field widths and return the rows with illegal stall/yield pairs.

    Callers can still probe short spacings and get their hazards, including
    at stall zero with yield zero.
    """
    n = len(his)
    for name, values, field in (("stalls", stalls, "stall"), ("ylds", ylds, "yield"),
                                ("wrtdb", wrtdb, None), ("readb", readb, None),
                                ("watdb", watdb, "wait")):
        if values is None:
            continue
        if len(values) != n:
            # Keep the existing exception type for short overrides.
            error = IndexError if len(values) < n else ValueError
            raise error(f"Scheduler.verify: {len(values)} {name} values for {n} instructions")
        if field is not None:  # SETs have a narrower domain, checked below.
            # Validate the column without constructing a throwaway word for
            # every row. Let ctrl.put handle scalar conversions and errors.
            limit = 1 << _ctrl.CTRL_FIELDS[field][1]
            for i, v in enumerate(values):
                if type(v) is int and 0 <= v < limit:
                    continue
                try:
                    _ctrl.put(0, field, v, hi=True)
                except ValueError as exc:
                    raise ValueError(f"Scheduler.verify: instruction {i}: {exc}") from exc
    check_barrier_indices(his, wrtdb, readb)
    bad = []
    for i, h in enumerate(his):
        yld = ylds[i] if ylds is not None else (h >> YIELD_SHIFT) & 1
        stall = stalls[i] if stalls is not None else (h >> STALL_SHIFT) & STALL_MASK
        if illegal_yield(stall, yld):
            bad.append(i)
    return bad


# Encoding legality (FIX_PLAN B7), audited on the emission path: yield 1
# requires a stall in 1..11 (YIELD.md). Stall 0 is illegal except on these roots
# (1.10M mined sites, no counter-example) and a self-branch BRA.
_LEGAL_ZERO_STALL = frozenset(("NOP", "USETMAXREG", "ERRBAR", "MEMBAR"))


def _zero_stall_bra(text, addr, trusted):
    """A self-branch or a label from a validated word. A numeric target
    must name the current PC even on a trusted row."""
    branch = PCREL_RE.fullmatch(text.strip())
    if branch is None:
        return trusted and LABEL_REF_RE.search(text) is not None
    try:
        return int(branch["target"], 0) == addr
    except ValueError:
        return trusted and not branch["target"].lstrip("-").isdigit()


def _plain_timing(stall, yld):
    """The common integer case. A zero stall still needs the instruction check."""
    return (type(stall) is int and type(yld) is int and 0 <= stall <= STALL_MASK
            and (yld == 0 or (yld == 1 and 0 < stall < 12)))


def assert_legal_encoding(texts, stalls, yields, where="", addrs=None,
                          trusted_unresolved_bra=None):
    """Raise AssertionError (explicitly, so ``python -O`` keeps it) on the first
    illegal (stall, yield) pair. ``addrs`` enables the self-BRA check;
    ``trusted_unresolved_bra`` (bool or row mask) attests rows ridden from
    nvdisasm-validated input, where a label-rendered stall-0 BRA passes.
    Never attest computed rows."""
    n = len(stalls)
    for field, rows in (("texts", texts), ("yields", yields), ("addresses", addrs)):
        if rows is not None and len(rows) != n:
            raise AssertionError(f"{where} {len(rows)} {field} for {n} stalls")
    for i in range(n):
        st = stalls[i]
        y = yields[i] if yields is not None else 0
        if _plain_timing(st, y) and st:
            continue
        loc = f"{where} inst {i} ({texts[i][:48]!r})" if texts else \
            f"{where} inst {i}"
        # the stall field is 4 bits: 16 would land as 0, illegal and spacing lost
        if isinstance(st, bool) or not isinstance(st, Integral) or not (0 <= st <= 15):
            raise AssertionError(
                f"unencodable stall={st} (4-bit field, 0..15) at {loc}")
        if isinstance(y, bool) or not isinstance(y, Integral) or y not in (0, 1):
            raise AssertionError(f"unencodable yield={y} (1 bit) at {loc}")
        if illegal_yield(st, y):
            raise AssertionError(
                f"illegal encoding (yield=1, stall={st}) at {loc}")
        if texts is None or st != 0:
            continue
        # the root before any ";" (workflow texts carry one: "ERRBAR;")
        root = lroot(texts[i].split(";", 1)[0].strip())
        if root == "BRA":
            # without addrs, or for an attested label-rendered target, a self
            # branch cannot be told apart: do not trip
            a = addrs[i] if addrs is not None else None
            trusted = (trusted_unresolved_bra[i]
                       if hasattr(trusted_unresolved_bra, "__getitem__")
                       else bool(trusted_unresolved_bra))
            legal0 = a is None or _zero_stall_bra(texts[i], a, trusted)
        else:
            legal0 = root in _LEGAL_ZERO_STALL
        if not legal0:
            raise AssertionError(
                f"illegal encoding (stall=0 on ordinary op) at {loc}")


def _timing(h, stall, yld, keep_input=False):
    # A measured floor rounds up. No other control field permits rounding.
    if type(stall) is not int:
        if isinstance(stall, bool) or not isinstance(stall, Real) or not 0 <= stall <= STALL_MASK:
            raise ValueError(f"invalid stall floor {stall!r}")
        stall = math.ceil(stall)
    # The scheduler writes entire columns of Python ints. Clear each group
    # once per row, keeping ctrl.put for scalar conversions and diagnostics.
    if _plain_timing(stall, yld):
        return (h & ~_TIMING_MASK) | _STALL_BITS[stall] | _YIELD_BITS[yld]
    out = _ctrl.put(h, "stall", stall, hi=True)
    out = _ctrl.put(out, "yield", yld, hi=True)
    if illegal_yield(stall, yld) and not (keep_input and out == h):
        raise ValueError(f"illegal encoding (yield=1, stall={stall})")
    return out


def _barriers(h, wrtdb, readb, watdb):
    if (type(wrtdb) is int and type(readb) is int and type(watdb) is int
            and 0 <= wrtdb <= 7 and 0 <= readb <= 7 and 0 <= watdb <= 63):
        return (h & ~BARRIER_MASK) | _W_BITS[wrtdb] | _R_BITS[readb] | _WAIT_BITS[watdb]
    h = _ctrl.put(h, "wbar", wrtdb, hi=True)
    h = _ctrl.put(h, "rbar", readb, hi=True)
    return _ctrl.put(h, "wait", watdb, hi=True)


def pack_word(h, stall=None, yld=None, wrtdb=None, readb=None, watdb=None):
    """Replace control fields of one high word. ``stall``+``yld`` go together,
    as do the three barrier fields; None leaves a group untouched."""
    if stall is not None or yld is not None:
        h = _timing(h, stall, yld)
    if wrtdb is not None or readb is not None or watdb is not None:
        h = _barriers(h, wrtdb, readb, watdb)
    return h


def pack_rows(his, *, timing=None, barriers=None, reuse_masks=None, clear_reuse_rows=None,
              refused=False, keep_input_timing=False):
    """Replace complete columns of a schedule, one value per input instruction.

    Validate the shape even when the input words are shorter. Otherwise a
    missing tail silently drops its planned waits. A missing group keeps
    the input fields, but every row of a supplied group must be present.
    Only a refused plan can retain a reserved slot for diagnosis. A failed
    partial fill can also show an illegal timing pair already in the input.
    """
    def check(name, rows):
        if rows is None or len(rows) != len(his):
            n = 0 if rows is None else len(rows)
            raise ValueError(f"{n} {name} values for {len(his)} instructions")

    if timing is not None:
        stalls, ylds = timing
        check("stall", stalls)
        check("yield", ylds)
    if barriers is not None:
        wrtdb, readb, watdb = barriers
        check("wrtdb", wrtdb)
        check("readb", readb)
        check("watdb", watdb)
    if reuse_masks is not None:
        check("reuse mask", reuse_masks)
    if clear_reuse_rows is not None:
        check("clear reuse", clear_reuse_rows)
    out = []
    for i, h in enumerate(his):
        try:
            if timing is not None:
                h = _timing(h, stalls[i], ylds[i], refused and keep_input_timing)
            if barriers is not None:
                h = _barriers(h, wrtdb[i], readb[i], watdb[i])
            if reuse_masks is not None and reuse_masks[i] is not None:
                h = _ctrl.put(h, "reuse", reuse_masks[i], hi=True)
            elif clear_reuse_rows is not None and clear_reuse_rows[i]:
                h &= ~REUSE_MASK
        except ValueError as exc:
            raise ValueError(f"instruction {i}: {exc}") from exc
        out.append(h)
    if not refused:
        check_barrier_indices(out)
    return out


def is_fence_nop(text, hi: int) -> bool:
    """A NOP that waits on a scoreboard: ptxas 13.5's fence (fast.is_fence). Its wait is program
    meaning, not a schedule, and no dependency would put it back."""
    return _is_nop(text) and bool(hi & WAIT_KEEP_MASK)


def _is_nop(text) -> bool:
    """A row that runs and is a NOP as the scheduler reads it (fast._opcode, so a dead transfer
    such as ``BRA.U !UPT`` counts, and ``NOP;`` or ``NOP\\t;`` too; ``@!PT NOP`` never runs)."""
    from . import fast
    return fast._opcode(text or "")[0] == "NOP" and not fast.never_runs(text or "")


def strip_barrier_bits(hi: int, text=None) -> int:
    """Neutralize the barrier fields of one high word (wrtdb=7, readb=7, watdb=0). Given the row's
    ``text``, a waiting NOP keeps a wait on every scoreboard (is_fence_nop): callers that hold the
    texts pass them."""
    out = pack_word(hi, wrtdb=7, readb=7, watdb=0)
    return out | WAIT_KEEP_MASK if text is not None and is_fence_nop(text, hi) else out
