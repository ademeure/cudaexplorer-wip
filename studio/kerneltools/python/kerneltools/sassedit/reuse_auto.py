"""The .reuse flags a kernel may gain: Inline SASS's ``auto_reuse`` block option and the SASS pane's optimizer.

A flag is safe when no later read can take a stale value from its cache entry, and it pays when a later read takes
the entry at all. Two judges that share no code decide each flag, and a
flag ships only when both keep it:

  - proposed(): the Rust scheduler's cache model (sass-sched yield_reuse.rs ``synthesize_and_prune_reuse``, through
    the editor planner's "reuse_banks" request). It marks a read of a single-word R register that its row does not
    write, on an unguarded fixed-latency row that keeps issuing (raw yield 1) and sets no scoreboard, when the
    next row that reads a register of the same parity through the same slot, within 7 rows of the same basic
    block, is unguarded and reads the same register, with no yielding row, no write of the register, no
    scoreboard wait and no flow break before it. The cache keeps one entry per (slot, register parity), so a read
    of the other parity through the slot leaves the entry, and a wide operand, which reads
    both, ends the scan. So every flag it marks is a hit its model proves, and it never marks RZ, a uniform
    register or a row's own destination.
  - judged(): reuse_cache's rule, which judges each proposed flag as it judges a hand-written one, under the most
    persistent cache entry: no write of the register and no transfer before the entry's first measured drop.

auto_reuse also leaves out three classes of flag that both judges accept but no probe has measured: usual().

A row takes its whole proposed mask or nothing, because a subset of a legal mask need not be a legal encoding.

    proposed(words, arch) -> the Rust model's slot mask for each row
    judged(texts, words, arch, candidates) -> the candidate rows reuse_cache's rule keeps
    usual(texts, words, arch, candidates) -> the candidate rows whose flags are of a class ptxas uses
    add(words, sm, kernel=..., rows=...) -> what auto_reuse changes: {row: word}, and the note naming each flag
    shipped(note, words) -> the note with only the flags the shipped words hold
"""
from __future__ import annotations

import re
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from rsi_core import ctrl as _ctrl
from kerneltools.sassedit import reuse_cache as _reuse

_ROW_COUNT = "the Rust reuse planner returned a different row count"
#: the half-precision roots: HADD2, HFMA2, HMUL2, HMNMX2, HSET2 and HSETP2
_HALF = re.compile(r"H[A-Z]+2")
#: how many rows after a read the Rust model looks for the read that takes its entry (yield_reuse.rs)
REACH = 7
#: the roots whose read of the other parity through a slot no probe has measured, so nothing shows that it leaves the
#: entry, and a hit past one is left out whichever rows it joins: ptxas set none of the 51 such flags in the
#: kernels it was compared on, and the silicon probe's RTX PRO 6000 (sm_120a) has no IMMA.8816, the only form they came in
UNPROBED_PAST_OTHER = frozenset({"IMMA"})


def proposed(words: Sequence[int], arch: str) -> List[int]:
    """The Rust cache model's slot mask (bit k = bit 122 + k) for each row of the kernel ``words``, read from the
    words as they are: their stalls, yields and scoreboards. The flags ``words`` already hold are not read, so a
    row's mask is what the model would set there from nothing. ValueError when the Rust planner cannot run."""
    from kerneltools.sassedit import sched as _sched
    engine = _sched._stall_fn("optimize", "rs_backend")
    if engine is None:
        raise ValueError("Rust optimizer unavailable (sass_sched.rs_backend)")
    try:
        masks = engine("reuse_banks", arch=arch, words=list(words))
    except (OSError, RuntimeError) as e:
        raise ValueError(f"Rust optimizer unavailable: {e}") from e
    if len(masks) != len(words):
        raise ValueError(_ROW_COUNT)
    return masks


def judged(texts: Sequence[str], words: Sequence[int], arch: str, candidates: Dict[int, int]) -> Dict[int, int]:
    """``candidates`` ({row: slot mask}) less every row with a flag that reuse_cache's rule does not keep, a bit no
    reuse port names included. The rule walks each set flag to its first drop, so the copy it reads holds the
    candidates' flags only, and a long yield-free input's own flags cost no walk. Raises one of
    reuse_cache.UNAVAILABLE when the rule's model cannot load."""
    if not candidates:
        return {}
    checked = [_ctrl.put(w, "reuse", candidates.get(i, 0)) for i, w in enumerate(words)]
    failed = {d.row for d in _reuse.decisions(texts, checked, _reuse.SlotModel(arch)) if not d.keep}
    return {i: m for i, m in candidates.items() if i not in failed}


def usual(texts: Sequence[str], words: Sequence[int], arch: str, candidates: Dict[int, int]) -> Dict[int, int]:
    """``candidates`` ({row: slot mask}) less every row with a flag of a class that NVIDIA's compiler next to never
    sets and no probe has measured. Three such classes are known from ptxas's own kernels: a hit past a MEMBAR, a hit between a half-precision row
    (an HFMA2.MMA too) and any other, and a hit past an IMMA that reads the other parity through the slot
    (UNPROBED_PAST_OTHER). The cache rule calls each a hit, but that rule was measured on none of them."""
    if not candidates:
        return {}
    model = _reuse.SlotModel(arch)

    def root(i: int) -> str:
        return _reuse.root_of(texts[i])

    def half(i: int) -> bool:
        return _HALF.fullmatch(root(i)) is not None

    def known(i: int, slot: int) -> bool:
        reg = (model.ports_of(words[i], texts[i]) or {}).get(slot)
        unprobed_between = False
        for j in range(i + 1, min(i + 1 + REACH, len(words))):
            ports = model.ports_of(words[j], texts[j])
            if root(j) == "MEMBAR" or ports is None:
                return False            # with no ports, nothing says whether row j takes the entry
            if reg is not None and ports.get(slot) == reg:
                return not unprobed_between and half(i) == half(j)
            # another register through the slot, which the model looks past only when it is of the other parity
            other = ports.get(slot) not in (None, _reuse.RZ)
            unprobed_between = unprobed_between or (other and root(j) in UNPROBED_PAST_OTHER)
        return False
    return {i: m for i, m in candidates.items() if all(known(i, s) for s in range(4) if (m >> s) & 1)}


def add(words: Sequence[int], sm: int, *, kernel: str, rows: Iterable[int],
        model_words: Optional[Sequence[int]] = None) -> Tuple[Dict[int, int], Optional[dict]]:
    """What auto_reuse adds to kernel ``kernel``'s words at SM ``sm``: ``{row: its word with the new flags}`` over
    ``rows``, the rows the mode may flag, and the note that names each flag (None when none is added). The mode
    adds nothing to a row that already holds a flag. ``model_words`` is the scheduler's view of ``words`` where the
    two differ (a raw word that ships stall 0 reads as stall 1 there, plan._raw_sched_view): the Rust model reads
    it, because its decoder refuses a control word the scheduler's encoding rule refuses, and reuse_cache's rule
    reads the words that ship. A proposed word must decode to its old text with one .reuse mark per new flag and
    nothing else changed, because a schema may choose a variant on a reuse bit (reuse_cache.check_redecoded); a row
    whose word does not is left as it was. Refuses (kind reuse_check_unavailable) when a judge cannot run, because
    the block asked for flags that nothing can then prove. An SM with no operand schema (sm_86, sm_87) has no judge
    and gains no flag."""
    from kerneltools.sassedit import common as _common
    from kerneltools.sassedit import sched as _sched
    rows = sorted(i for i in set(rows) if not _ctrl.get(words[i], "reuse"))
    if not rows:
        return {}, None
    try:
        texts, schema = _reuse.decoded_texts(words, sm, kernel=kernel)
    except _reuse.UNAVAILABLE as e:
        raise _reuse.unavailable(kernel, e) from None
    if not schema:
        return {}, None
    arch = _sched._sched_arch_for_sm(sm)
    try:
        masks = proposed(words if model_words is None else model_words, arch)
    except _reuse.UNAVAILABLE as e:
        raise _reuse.unavailable(kernel, e) from None
    except ValueError as e:
        # the reason names what failed and no more: an engine's own message can hold a library path. A planner
        # that answered for another row count is a fault of the planner, and the refusal says so
        why = _ROW_COUNT if str(e) == _ROW_COUNT else "the Rust reuse planner is unavailable" + (
            " (%s)" % type(e.__cause__).__name__ if e.__cause__ is not None else "")
        raise _common.refusal(_reuse.UNAVAILABLE_KIND, (
            "%s: kernel %s: auto_reuse cannot run (%s), so it can prove no flag. Drop auto_reuse from the block, or "
            "restart the CLI or the server" % (_reuse.UNAVAILABLE_KIND, kernel, why))) from None
    try:
        kept = usual(texts, words, arch, judged(texts, words, arch, {
            i: masks[i] for i in rows if masks[i] and _reuse.root_of(texts[i]) != "DEPBAR"}))
    except _reuse.UNAVAILABLE as e:
        raise _reuse.unavailable(kernel, e) from None
    new = {i: _ctrl.put(words[i], "reuse", m) for i, m in kept.items()}
    if not new:
        return {}, None
    shipped = [new.get(i, w) for i, w in enumerate(words)]
    try:
        again = _sched.decode_texts(shipped, sm)
    except _reuse.UNAVAILABLE as e:
        raise _reuse.unavailable(kernel, e) from None
    for i in sorted(new):
        if (again[i].replace(".reuse", "") != texts[i].replace(".reuse", "")
                or again[i].count(".reuse") != kept[i].bit_count()):
            del new[i]
    flags = []
    for i in sorted(new):
        ports = _reuse.word_ports(arch, new[i], again[i]) or {}
        flags += [{"row": i, "register": _reuse.reg_name(ports[s][1]) if s in ports else "?",
                   "slot": _reuse.SLOT_NAMES[s]} for s in range(4) if (kept[i] >> s) & 1]
    return new, ({"kernel": kernel, "flags": flags} if flags else None)


def shipped(note: dict, words: Sequence[int]) -> Optional[dict]:
    """``note`` (add's) with only the flags the kernel's ``words`` hold, None when none is left. The stale check
    judges every flag of an edit after add() ran, so the note is read against the words that ship."""
    flags = [f for f in note["flags"]
             if (words[f["row"]] >> (_reuse.REUSE_BIT0 + _reuse.SLOT_NAMES.index(f["slot"]))) & 1]
    return dict(note, flags=flags) if flags else None


def note_line(note: dict, limit: Optional[int] = None) -> str:
    """One line naming each flag a note added, the first ``limit`` only when given."""
    flags = list(note.get("flags") or ())
    shown = flags if limit is None else flags[:limit]
    return "auto_reuse set %d .reuse flag(s) in %s: %s" % (
        len(flags), note.get("kernel"), ", ".join(
            "row %d %s slot %s" % (f["row"], f["register"], f["slot"]) for f in shown)
        + (" ..." if len(shown) < len(flags) else ""))
